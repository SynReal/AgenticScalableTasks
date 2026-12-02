"""Common execution entry for pi0.5 and privileged agents.

Producers own model decoding and target selection. This layer owns the single
RLinf action boundary used by both providers. The Agent may observe privileged
state through the wrapper bridge, but it never gets a second simulator.
"""
from __future__ import annotations

import json
import os
import numpy as np
from pathlib import Path

try:
    from .model_agent import ModelAgent, ResponsesClient, load_model_config, validate_program
    from .continuous_execution import compile_trajectory, compile_pick_place
except ImportError:  # Direct execution/import from the existing RLinf launcher.
    from model_agent import ModelAgent, ResponsesClient, load_model_config, validate_program
    from continuous_execution import compile_trajectory, compile_pick_place

ACTION_TERMS = ('arm_x', 'arm_y', 'arm_z', 'arm_roll', 'arm_pitch', 'arm_yaw',
                'gripper', 'base_x', 'base_y', 'base_yaw', 'torso', 'base_mode')
SOURCES = ('pi05', 'agent')


class RobotActionExecutor:
    def __init__(self, env, *, source, boundary='robosuite-native', record=None, before_step=None):
        if source not in SOURCES or boundary not in ('robosuite-native', 'rlinf-prepared'):
            raise ValueError('Unknown action source or boundary')
        self.env, self.source, self.boundary, self.record = env, source, boundary, record
        self.before_step = before_step
        self.sequence = 0

    def contract(self):
        result = {'schema': 'robot-action-execution/1', 'source': self.source,
                  'boundary': self.boundary, 'terms': list(ACTION_TERMS),
                  'dimension': 12, 'frequency_hz': 20,
                  'normalization': 'producer-adapter-owned', 'step_sequence': self.sequence}
        if self.boundary == 'robosuite-native':
            low, high = self.env.action_spec
            if np.shape(low) != (12,) or np.shape(high) != (12,):
                raise ValueError('PandaOmron requires the native 12D action contract')
            if float(self.env.control_freq) != 20:
                raise ValueError('PandaOmron control frequency differs from 20 Hz')
            result.update(low=np.asarray(low).tolist(), high=np.asarray(high).tolist())
        return result

    def step(self, action):
        portable = action.detach().cpu().numpy() if hasattr(action, 'detach') else action
        values = np.asarray(portable)
        expected = (12,) if self.boundary == 'robosuite-native' else (1, 12)
        if values.shape != expected or values.dtype.kind not in 'fiu' or not np.isfinite(values).all():
            raise ValueError(f'Expected finite {self.boundary} action shape {expected}; raw model outputs are not accepted')
        if self.boundary == 'robosuite-native':
            self.contract()
            low, high = self.env.action_spec
            if np.any(values < low) or np.any(values > high):
                raise ValueError('Action exceeds native controller bounds')
        # Freeze evidence before env.step can reuse / modify its input buffer.
        evidence = {'source': self.source, 'boundary': self.boundary,
                    'sequence': self.sequence, 'action': values.copy().tolist()}
        if self.before_step is not None:
            self.before_step()
        if self.boundary == 'rlinf-prepared':
            # Both pi0.5 and Agent enter the same RLinf single-environment
            # boundary. Preserve the original tensor/device/dtype.
            result = self.env.step(action, auto_reset=False)
        else:
            result = self.env.step(action)
        self.sequence += 1
        if self.record is not None:
            self.record(evidence, result)
        return result


class Pi05ActionSource:
    """Keep the existing installed RLinf prepare_actions call authoritative."""
    def __init__(self, model, prepare_actions, env_config, model_config):
        self.model, self.prepare = model, prepare_actions
        self.env_config, self.model_config = env_config, model_config

    def chunk(self, observation):
        keys = ('main_images', 'wrist_images', 'extra_view_images', 'states', 'task_descriptions')
        policy_obs = {key: observation[key] for key in keys if key in observation}
        actions, _ = self.model.predict_action_batch(policy_obs, mode='eval')
        return self.prepare(raw_chunk_actions=actions, env_type=self.env_config.env_type,
            model_type=self.model_config.model_type, num_action_chunks=int(self.model_config.num_action_chunks),
            action_dim=int(self.model_config.action_dim), env_cfg=self.env_config)

    def split_chunk(self, chunk):
        """Convert RLinf's [environment, horizon, action] chunk to one-step items."""
        shape = getattr(chunk, 'shape', ())
        if len(shape) != 3 or shape[0] != 1 or shape[2] != 12:
            raise ValueError(f'RLinf prepared chunk must have shape (1, horizon, 12), got {shape}')
        # Preserve CUDA tensors and their device; shape inspection must not
        # attempt NumPy conversion of the upstream policy output.
        return [chunk[:, index] for index in range(shape[1])]


class AgentTarget:
    """A model-authored world-frame target waiting for live controller conversion."""

    def __init__(self, position_world, rotation_world, gripper):
        self.position_world = np.asarray(position_world, dtype=float)
        self.rotation_world = np.asarray(rotation_world, dtype=float)
        self.gripper = int(gripper)


def _native_env(env):
    """Find the single RoboCasa environment inside common RLinf wrappers."""
    candidates, pending, seen = [], [env], set()
    attributes = ('envs', 'env', 'venv', 'unwrapped', '_env', 'base_env')
    while pending and len(candidates) < 32:
        candidate = pending.pop(0)
        identity = id(candidate)
        if identity in seen:
            continue
        seen.add(identity)
        candidates.append(candidate)
        for attribute in attributes:
            value = getattr(candidate, attribute, None)
            if value is None:
                continue
            if isinstance(value, (list, tuple)):
                pending.extend(value[:1])
            else:
                pending.append(value)
    for candidate in candidates:
        if all(hasattr(candidate, name) for name in ('robots', 'sim', '_check_success')):
            return candidate
    raise RuntimeError('Agent requires a native RoboCasa environment with robots, sim and _check_success')


def _single_bridge_value(value):
    """Unpack RLinf's one-environment get_env_attr result."""
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return value[0]
    if hasattr(value, 'shape') and getattr(value, 'shape', ())[:1] == (1,):
        try:
            return value[0]
        except (IndexError, TypeError):
            pass
    return value


def _controller_delta_from_state(controller, target_position, target_rotation):
    """Convert a world-frame target using the installed OSC controller values."""
    if controller.get('name') != 'OSC_POSE' or controller.get('input_type') != 'delta':
        raise RuntimeError('Agent requires the native OSC_POSE delta controller')
    rotation = np.asarray(controller['ref_ori_mat'], dtype=float)
    position = np.asarray(controller['ref_pos'], dtype=float)
    desired_rotation = np.asarray(target_rotation, dtype=float)
    if controller.get('input_ref_frame') == 'base':
        origin = np.asarray(controller['origin_ori'], dtype=float)
        delta_position = origin.T @ (target_position - position)
        rotation, desired_rotation = origin.T @ rotation, origin.T @ desired_rotation
    elif controller.get('input_ref_frame') == 'world':
        delta_position = target_position - position
    else:
        raise RuntimeError('Unknown native OSC reference frame')
    from scipy.spatial.transform import Rotation
    angular = Rotation.from_matrix(desired_rotation @ rotation.T).as_rotvec()
    desired = np.concatenate((delta_position, angular))
    out_min = np.broadcast_to(np.asarray(controller['output_min'], dtype=float), (6,))
    out_max = np.broadcast_to(np.asarray(controller['output_max'], dtype=float), (6,))
    in_min = np.broadcast_to(np.asarray(controller['input_min'], dtype=float), (6,))
    in_max = np.broadcast_to(np.asarray(controller['input_max'], dtype=float), (6,))
    if np.any(out_max <= out_min) or np.any(in_max <= in_min):
        raise RuntimeError('Native OSC controller ranges are invalid')
    return np.clip((desired - out_min) / (out_max - out_min) * (in_max - in_min) + in_min,
                   in_min, in_max)


class RoboCasaRuntimeBridge:
    """Read/control the active RoboCasa instance without cloning its simulator.

    RLinf can keep the actual RoboCasa env behind a vectorized worker. In that
    case the launcher installs ``synreal_agent_state`` on the native task and
    exposes it through ``get_env_attr``. This bridge deliberately has no
    snapshot fallback: if neither native access nor the official bridge exists,
    Agent execution fails explicitly.
    """

    def __init__(self, env):
        self.env = env
        try:
            self.native = _native_env(env)
        except RuntimeError:
            self.native = None
        self.get_env_attr = getattr(env, 'get_env_attr', None)
        if self.native is None and not callable(self.get_env_attr):
            raise RuntimeError('Agent requires the active RoboCasa runtime bridge')

    @property
    def is_native(self):
        return self.native is not None

    def state(self, observation=None, *, measured_success=None):
        if self.native is not None:
            return _native_state(self.native, observation or {}, measured_success=measured_success)
        raw = self.get_env_attr('synreal_agent_state', id=0)
        state = _single_bridge_value(raw)
        if not isinstance(state, dict):
            raise RuntimeError('RLinf RoboCasa privileged-state bridge returned no state')
        return state

    def inspect(self, name):
        if self.native is not None:
            return _inspect_native_entity(self.native, name)
        state = self.state()
        for body in state.get('bodies', []):
            if body.get('name') == name:
                return body
        raise ValueError(f'Unknown native body: {name}')

    def success(self, state=None):
        current = state or self.state()
        return bool(current.get('native_success', False))

    def gripper_opening(self, state=None):
        current = state or self.state()
        value = current.get('gripper_opening_m', .04)
        return float(np.clip(float(value), 0., .04))

    def action(self, target):
        if self.native is not None:
            return _native_action(self.native, target)
        state = self.state()
        action = _controller_delta_from_state(
            state['controller'], target.position_world, target.rotation_world,
        )
        vector = np.zeros(12, dtype=float)
        vector[:6] = action
        vector[6] = target.gripper
        vector[11] = -1.
        low = np.asarray(state.get('action_low', np.full(12, -1.)), dtype=float)
        high = np.asarray(state.get('action_high', np.full(12, 1.)), dtype=float)
        if low.shape != (12,) or high.shape != (12,):
            raise RuntimeError('RLinf RoboCasa bridge returned invalid action bounds')
        if np.any(vector < low) or np.any(vector > high):
            raise ValueError('Agent native action exceeds RoboCasa controller bounds')
        return vector


def _native_state(native, observation, *, measured_success=None):
    sim, robot = native.sim, native.robots[0]
    site = getattr(robot, 'eef_site_id', {}).get('right')
    if site is None:
        raise RuntimeError('Native robot does not expose the right eef site')
    model, data = sim.model, sim.data
    bodies = []
    for index in range(int(model.nbody)):
        name = model.body(index).name
        if name:
            bodies.append({'name': name, 'position': np.asarray(data.xpos[index]).tolist(),
                           'parent': model.body(int(model.body_parentid[index])).name})
    contacts = []
    for contact in data.contact[:int(data.ncon)]:
        contacts.append({
            'geoms': [model.geom(int(contact.geom1)).name, model.geom(int(contact.geom2)).name],
            'distance': float(contact.dist),
        })
    controller = robot.composite_controller.part_controllers.get('right')
    if controller is None:
        raise RuntimeError('Agent requires the native right-arm OSC controller')
    controller.update(force=True)
    low, high = native.action_spec
    return {
        'sim_time': float(data.time),
        'eef_position': np.asarray(data.site_xpos[site]).tolist(),
        'eef_rotation': np.asarray(data.site_xmat[site]).reshape(3, 3).tolist(),
        'bodies': bodies,
        'contacts': contacts[:160],
        'joint_positions': np.asarray(data.qpos).tolist(),
        'joint_limits': np.asarray(model.jnt_range).tolist(),
        'observation_keys': sorted(observation.keys()) if isinstance(observation, dict) else [],
        'native_success': bool(native._check_success()) if measured_success is None else measured_success,
        'success_predicate': 'RoboCasa original task predicate',
        'task_semantics': getattr(native, 'predicate_bindings', {}),
        'native_task_state': native.task_state_summary() if callable(getattr(native, 'task_state_summary', None)) else {},
        'joints': [
            {'name': model.joint(i).name, 'position': float(data.qpos[model.jnt_qposadr[i]]),
             'range': np.asarray(model.jnt_range[i]).tolist(),
             'type': 'slide' if int(model.jnt_type[i]) == 2 else 'hinge',
             'body_name': model.body(int(model.jnt_bodyid[i])).name,
             'limited': bool(model.jnt_limited[i]),
             'anchor_world': np.asarray(data.xanchor[i]).tolist(),
             'velocity': float(data.qvel[model.jnt_dofadr[i]]),
             'damping': float(model.dof_damping[model.jnt_dofadr[i]]),
             'frictionloss': float(model.dof_frictionloss[model.jnt_dofadr[i]]),
             'stiffness': float(model.jnt_stiffness[i]),
             'passive_force': float(data.qfrc_passive[model.jnt_dofadr[i]]),
             'bias_force': float(data.qfrc_bias[model.jnt_dofadr[i]]),
             'axis_world': np.asarray(data.xaxis[i]).tolist()}
            for i in range(model.njnt) if int(model.jnt_type[i]) in (2, 3)
        ],
        'accepted': False,
        'gripper_opening_m': .04,
        'action_low': np.asarray(low, dtype=float).tolist(),
        'action_high': np.asarray(high, dtype=float).tolist(),
        'controller': {
            'name': controller.name,
            'input_type': controller.input_type,
            'input_ref_frame': controller.input_ref_frame,
            'ref_pos': np.asarray(controller.ref_pos).tolist(),
            'ref_ori_mat': np.asarray(controller.ref_ori_mat).tolist(),
            'origin_ori': np.asarray(controller.origin_ori).tolist(),
            'input_min': np.asarray(controller.input_min).tolist(),
            'input_max': np.asarray(controller.input_max).tolist(),
            'output_min': np.asarray(controller.output_min).tolist(),
            'output_max': np.asarray(controller.output_max).tolist(),
        },
        'control': {'hz': int(getattr(native, 'control_freq', 20)), 'base': 'fixed',
                    'gripper_open': -1, 'gripper_close': 1},
    }


def _inspect_native_entity(native, name):
    sim = native.sim
    try:
        body_id = int(sim.model.body(name).id)
    except (AttributeError, KeyError, ValueError):
        raise ValueError(f'Unknown native body: {name}') from None
    geoms = []
    descendants = {body_id}
    for i in range(body_id + 1, sim.model.nbody):
        if int(sim.model.body_parentid[i]) in descendants:
            descendants.add(i)
    for index in range(int(sim.model.ngeom)):
        if int(sim.model.geom_bodyid[index]) in descendants:
            geoms.append({
                'name': sim.model.geom(index).name,
                'type': int(sim.model.geom_type[index]),
                'size': np.asarray(sim.model.geom_size[index]).tolist(),
                'position': np.asarray(sim.data.geom_xpos[index]).tolist(),
                'rotation': np.asarray(sim.data.geom_xmat[index]).reshape(3, 3).tolist(),
                'collision': bool(sim.model.geom_contype[index] or sim.model.geom_conaffinity[index]),
            })
    return {'name': name, 'position': np.asarray(sim.data.xpos[body_id]).tolist(),
            'rotation': np.asarray(sim.data.xmat[body_id]).reshape(3, 3).tolist(), 'geoms': geoms}


def _native_action(native, target):
    robot = native.robots[0]
    controller = robot.composite_controller.part_controllers.get('right')
    if controller is None:
        raise RuntimeError('Agent requires the native right-arm OSC controller')
    controller.update(force=True)
    action = robot.composite_controller.create_action_vector({
        'right': _controller_delta_from_state({
            'name': controller.name, 'input_type': controller.input_type,
            'input_ref_frame': controller.input_ref_frame,
            'ref_pos': np.asarray(controller.ref_pos).tolist(),
            'ref_ori_mat': np.asarray(controller.ref_ori_mat).tolist(),
            'origin_ori': np.asarray(controller.origin_ori).tolist(),
            'input_min': np.asarray(controller.input_min).tolist(),
            'input_max': np.asarray(controller.input_max).tolist(),
            'output_min': np.asarray(controller.output_min).tolist(),
            'output_max': np.asarray(controller.output_max).tolist(),
        }, target.position_world, target.rotation_world),
        'right_gripper': np.array([target.gripper], dtype=float),
        'base_mode': -1,
    })
    values = np.asarray(action, dtype=float)
    low, high = native.action_spec
    if values.shape != (12,) or not np.isfinite(values).all():
        raise ValueError('Agent native action must be a finite 12D vector')
    if np.any(values < np.asarray(low)) or np.any(values > np.asarray(high)):
        raise ValueError('Agent native action exceeds RoboCasa controller bounds')
    return values


class AgentActionSource:
    """Model-driven provider for the same native RoboCasa runtime.

    The model authors every waypoint through the Responses tool harness. This
    provider only exposes measured state, validates the returned program,
    performs trajectory timing, and converts each target immediately before
    the active native controller step. It never falls back to Pi0.5 or a
    task-specific rule template.
    """
    def __init__(self, env, *, task=None, config_path=None, client=None):
        self.env = env
        self.bridge = RoboCasaRuntimeBridge(env)
        self.native = self.bridge.native
        self.robot = self.native.robots[0] if self.native is not None else None
        self.config_path = Path(config_path or os.environ.get(
            'AST_MODEL_CONFIG',
            Path(__file__).resolve().parents[3] / '.synreal' / 'agent' / 'model.env'))
        config = {} if client is not None else load_model_config(self.config_path)
        self.config = config
        self.client = client or ResponsesClient(config)
        self.task = task or self._task_metadata()
        self.agent = None
        self.pending_call = None
        self.finished = False
        self.program_number = 0
        self.last_state = None
        self.reported_model = None
        self._ensure_agent()

    def _task_metadata(self):
        metadata_path = os.environ.get('AST_RUN_METADATA_PATH', '')
        metadata = {}
        if metadata_path:
            try:
                metadata = json.loads(Path(metadata_path).read_text())
            except (OSError, ValueError):
                metadata = {}
        episode = {}
        try:
            if self.native is None:
                state = self.bridge.state()
                instruction = state.get('task_description') or metadata.get('taskName') or metadata.get('taskId')
                return {
                    'instruction': instruction,
                    'episode_metadata': state.get('episode_metadata', {}),
                    'run_metadata': metadata,
                    'task_id': metadata.get('taskId'),
                    'task_version_id': metadata.get('taskVersionId'),
                }
            episode = dict(self.native.get_ep_meta() or {})
        except (AttributeError, TypeError, ValueError):
            pass
        instruction = episode.get('lang') or metadata.get('taskName') or metadata.get('taskId')
        return {
            'instruction': instruction,
            'episode_metadata': episode,
            'run_metadata': metadata,
            'task_id': metadata.get('taskId'),
            'task_version_id': metadata.get('taskVersionId'),
        }

    def _ensure_agent(self):
        if self.agent is not None:
            return
        state = self._state(self._observation_hint())
        self.agent = ModelAgent(self.client, self.task, state)
        self.reported_model = self.agent.reported_model

    def _observation_hint(self):
        return {}

    def _sim(self):
        if self.native is None:
            raise RuntimeError('RLinf bridge does not expose a direct simulator')
        return self.native.sim

    def _eef_site(self):
        if self.robot is None:
            raise RuntimeError('RLinf bridge does not expose native robot handles')
        site = getattr(self.robot, 'eef_site_id', {}).get('right')
        if site is None:
            raise RuntimeError('Native robot does not expose the right eef site')
        return int(site)

    def _gripper_opening(self):
        if self.native is None:
            return self.bridge.gripper_opening(self.last_state)
        sim = self._sim()
        gripper = getattr(self.robot, 'gripper', {}).get('right')
        joints = list(getattr(gripper, 'joints', []) or [])
        if not joints:
            return 0.04
        values = []
        for name in joints:
            try:
                joint = sim.model.joint(name).id
                qadr = sim.model.jnt_qposadr[joint]
                values.append(abs(float(sim.data.qpos[qadr])))
            except (AttributeError, KeyError, ValueError, IndexError):
                continue
        return float(np.clip(np.mean(values) if values else 0.04, 0., .04))

    def _state(self, observation):
        return self.bridge.state(observation)

    def _current_state(self, observation):
        self.last_state = self._state(observation)
        return self.last_state

    def _inspect(self, name):
        return self.bridge.inspect(name)

    def _native_action(self, target):
        target_position = np.asarray(target.position_world, dtype=float)
        target_rotation = np.asarray(target.rotation_world, dtype=float)
        if target_position.shape != (3,) or target_rotation.shape != (3, 3):
            raise ValueError('Agent target pose has invalid shape')
        if not np.isfinite(target_position).all() or not np.isfinite(target_rotation).all():
            raise ValueError('Agent target pose is non-finite')
        # Refresh immediately before every physical step. This matters while
        # an already-authored trajectory is being consumed: OSC reference
        # poses are measured, not frozen at planning time.
        self.last_state = self.bridge.state()
        return np.asarray(self.bridge.action(target), dtype=float).reshape(1, 12)

    def to_action(self, target):
        if not isinstance(target, AgentTarget):
            raise ValueError('Agent provider returned an invalid target')
        return self._native_action(target)

    def split_chunk(self, chunk):
        if not isinstance(chunk, list):
            raise ValueError('Agent trajectory must be a list of targets')
        return chunk

    def _run_model_until_program(self, observation):
        state = self._current_state(observation)
        if self.pending_call is not None:
            self.agent.result(self.pending_call, state)
            self.pending_call = None
        while True:
            call, arguments = self.agent.next()
            self.reported_model = self.agent.reported_model
            name = call['name']
            if name == 'observe':
                self.agent.result(call, state)
                continue
            if name == 'inspect_entity':
                try:
                    result = self._inspect(arguments['name'])
                except (ValueError, KeyError, TypeError) as error:
                    result = {'error': str(error)}
                self.agent.result(call, result)
                continue
            if name == 'finish':
                if not self.bridge.success(state):
                    self.agent.result(call, {'error': 'Original RoboCasa predicate is still false; '
                                             'inspect feedback and continue, or report a failed attempt.',
                                             'state': state})
                    continue
                self.finished = True
                return [AgentTarget(state['eef_position'], state['eef_rotation'], -1)]
            if name == 'run_manipulation':
                try:
                    body = self._inspect(arguments['body_name'])
                    geoms = [geom for geom in body.get('geoms', [])
                             if geom.get('name') == arguments['geom_name']]
                    if not geoms:
                        raise ValueError(
                            f"Unknown manipulation geometry: {arguments['geom_name']}")
                    rows = {
                        'rationale': arguments['rationale'],
                        'contact_body_names': [arguments['body_name']],
                        'waypoints': [
                            {'position_world': (
                                np.asarray(geoms[0]['position']) +
                                np.asarray(arguments['approach_offset_world']) -
                                np.asarray(state.get('gripper_geometry', [{}])[-1]
                                           .get('palm_to_pad_world') or [0, 0, 0])
                            ).tolist(), 'rotation_world': arguments['rotation_world'],
                             'gripper': -1, 'steps': 30},
                            {'position_world': (
                                np.asarray(geoms[0]['position']) +
                                np.asarray(arguments['contact_offset_world']) -
                                np.asarray(state.get('gripper_geometry', [{}])[-1]
                                           .get('palm_to_pad_world') or [0, 0, 0])
                            ).tolist(), 'rotation_world': arguments['rotation_world'],
                             'gripper': -1, 'steps': 24},
                            {'position_world': (
                                np.asarray(geoms[0]['position']) +
                                np.asarray(arguments['contact_offset_world']) -
                                np.asarray(state.get('gripper_geometry', [{}])[-1]
                                           .get('palm_to_pad_world') or [0, 0, 0])
                            ).tolist(), 'rotation_world': arguments['rotation_world'],
                             'gripper': int(arguments['gripper']), 'steps': 24},
                            {'position_world': (
                                np.asarray(geoms[0]['position']) +
                                np.asarray(arguments['contact_offset_world']) -
                                np.asarray(state.get('gripper_geometry', [{}])[-1]
                                           .get('palm_to_pad_world') or [0, 0, 0]) +
                                np.asarray(arguments['pull_axis_world']) /
                                np.linalg.norm(arguments['pull_axis_world']) *
                                float(arguments['pull_distance_m'])
                            ).tolist(), 'rotation_world': arguments['rotation_world'],
                             'gripper': int(arguments['gripper']), 'steps': 60},
                        ],
                    }
                    program, _trajectory = compile_trajectory(
                        rows, state, self._gripper_opening(),
                        frequency=float(getattr(self.native, 'control_freq', 20)))
                except (KeyError, TypeError, ValueError, RuntimeError) as error:
                    self.agent.result(call, {'error': str(error), 'state': state})
                    continue
                self.pending_call = call
                self.contact_body_names = [arguments['body_name']]
                self.program_number += 1
                return [AgentTarget(item['position_world'], item['rotation_world'], item['gripper'])
                        for item in program]
            if name == 'run_pick_place':
                try:
                    object_entity = self._inspect(arguments['object_body_name'])
                    target_entity = self._inspect(arguments['target_body_name'])
                    program, _contacts, _trajectory = compile_pick_place(
                        arguments, state, object_entity, target_entity,
                        self._gripper_opening(),
                        frequency=float(getattr(self.native, 'control_freq', 20)))
                except (KeyError, TypeError, ValueError, RuntimeError) as error:
                    self.agent.result(call, {'error': str(error), 'state': state})
                    continue
                self.pending_call = call
                self.contact_body_names = [arguments['object_body_name']]
                self.program_number += 1
                return [AgentTarget(item['position_world'], item['rotation_world'], item['gripper'])
                        for item in program]
            if name != 'run_program':
                raise RuntimeError(f'Unsupported Agent tool: {name}')
            try:
                validate_program(arguments)
                opening = self._gripper_opening()
                program, _trajectory = compile_trajectory(arguments, state, opening,
                    frequency=float(getattr(self.native, 'control_freq', 20)))
            except (ValueError, RuntimeError) as error:
                self.agent.result(call, {'error': str(error), 'state': state})
                continue
            self.pending_call = call
            self.contact_body_names = arguments.get('contact_body_names', [])
            self.program_number += 1
            return [AgentTarget(item['position_world'], item['rotation_world'], item['gripper'])
                    for item in program]

    def chunk(self, observation):
        if self.finished:
            raise RuntimeError('Agent has already finished this native episode')
        return self._run_model_until_program(observation)


class SameRuntimeControl:
    """Switch action providers at a control-step boundary, never reset the env.

    Both providers must produce the executor's SAME action boundary. They receive
    the current observation on activation, not the previous provider's backlog.
    Existing runtime owns rendering, recording and environment lifetime.
    """
    def __init__(self, executor, providers, executors=None):
        self.executor = executor
        self.providers = dict(providers)
        self.executors = dict(executors or {executor.source: executor})
        for source, provider in self.providers.items():
            if source not in self.executors:
                self.executors[source] = executor
        self.generation = 0
        self.queue = []
        if executor.source not in self.providers:
            raise ValueError('Current control provider missing')

    def select(self, source):
        if source not in self.providers or source not in SOURCES:
            raise ValueError('Requested provider is not installed in this runtime')
        if source != self.executor.source:
            previous = self.providers[self.executor.source]
            if callable(getattr(previous, 'cancel', None)):
                previous.cancel()
            self.generation += 1
            self.queue.clear()
            self.executor = self.executors[source]
            self.executor.source = source
        return {'model':source, 'generation':self.generation, 'sameRuntime':True,
                'controlStep':self.executor.sequence}

    def step(self, observation):
        if not self.queue:
            generation = self.generation
            source = self.executor.source
            provider = self.providers[source]
            chunk = provider.chunk(observation)
            if chunk is None:
                return None  # Planning never produces idle physics/recording steps.
            # A slow model response must never execute after a model switch.
            if generation != self.generation:
                return None
            if hasattr(provider, 'split_chunk'):
                chunk = provider.split_chunk(chunk)
            else:
                chunk = list(chunk)
            if not chunk:
                raise ValueError('Provider returned no actions')
            self.queue.extend(chunk)
        provider = self.providers[self.executor.source]
        item = self.queue.pop(0)
        if hasattr(provider, 'to_action'):
            item = provider.to_action(item)
        if self.executor.boundary == 'robosuite-native':
            item = np.asarray(item).reshape(12)
        return self.executor.step(item)
