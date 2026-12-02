"""Physics guards and deterministic replay for local native task episodes."""
from __future__ import annotations

import h5py
import json
import mujoco
import numpy as np


def contact_pair(model, geoms):
    return {'geoms': [model.geom(g).name for g in geoms],
            'bodies': [model.body(int(model.geom_bodyid[g])).name for g in geoms]}


class RobotContactViolation(RuntimeError):
    def __init__(self, message, pair, depth, intended, force=None):
        super().__init__(f"{message}: {pair['geoms']}")
        self.contact = dict(pair, penetration_m=depth, declared_finger_contact=intended)
        if force is not None:
            self.contact['force_n'] = force


class NativePhysicsGuard:
    """Inspect actual contacts and dynamics; intended contact is fingers only."""

    def __init__(self, env):
        self.env = env
        self.model, self.data = env.sim.model._model, env.sim.data._data
        m, d = self.model, self.data
        self.warnings = d.warning.number.copy()
        self.robot_bodies = {
            i for i in range(m.nbody)
            if m.body(i).name.startswith(("robot0_", "gripper0_", "mobilebase0_"))
        }
        self.fingers = {
            i for i in range(m.ngeom)
            if int(m.geom_bodyid[i]) in self.robot_bodies and "finger" in m.geom(i).name
        }
        # Wheels/base are meant to touch the floor. Preserve only preexisting
        # support pairs, never a blanket robot/environment exemption.
        self.support = set()
        for c in d.contact[:d.ncon]:
            pair = frozenset((int(c.geom1), int(c.geom2)))
            names = [m.geom(int(g)).name for g in pair]
            if any("floor" in n for n in names) and any("wheel" in n for n in names):
                self.support.add(pair)
        self.targets = set()
        self.samples = 0
        self.max_penetration = self.max_force = self.max_joint_speed = 0.
        arm = env.robots[0].composite_controller.part_controllers["right"]
        self.arm_joints = np.asarray(arm.qvel_index, dtype=int)
        self.arm_positions = np.asarray(arm.qpos_index, dtype=int)
        self.arm_limits = m.jnt_range[np.asarray(arm.joint_index, dtype=int)]

    def allow(self, names):
        m = self.model
        bodies = set()
        for name in names:
            body = int(m.body(name).id)
            if body in self.robot_bodies:
                raise ValueError("Intended contact must name a non-robot body")
            bodies.add(body)
        for i in range(m.nbody):
            if int(m.body_parentid[i]) in bodies:
                bodies.add(i)
        self.targets = {i for i in range(m.ngeom) if int(m.geom_bodyid[i]) in bodies}

    def check(self):
        m, d = self.model, self.data
        self.samples += 1
        if not all(np.isfinite(a).all() for a in (d.qpos, d.qvel, d.qacc, d.ctrl)):
            raise RuntimeError("Nonfinite native physics")
        if np.any(d.warning.number > self.warnings):
            raise RuntimeError("MuJoCo numerical warning")
        speed = float(np.max(np.abs(d.qvel[self.arm_joints])))
        self.max_joint_speed = max(self.max_joint_speed, speed)
        if speed > 2.:
            raise RuntimeError(f"Arm joint speed {speed:.3f} rad/s exceeds 2 rad/s")
        q = d.qpos[self.arm_positions]
        if np.any(q < self.arm_limits[:, 0] - .01) or np.any(q > self.arm_limits[:, 1] + .01):
            raise RuntimeError("Arm joint position exceeds native limits")
        for index, c in enumerate(d.contact[:d.ncon]):
            a, b = int(c.geom1), int(c.geom2)
            robot = [int(m.geom_bodyid[g]) in self.robot_bodies for g in (a, b)]
            if not any(robot) or frozenset((a, b)) in self.support:
                continue
            depth = max(0., -float(c.dist))
            self.max_penetration = max(self.max_penetration, depth)
            intended = (a in self.fingers and b in self.targets or
                        b in self.fingers and a in self.targets)
            force = np.zeros(6)
            mujoco.mj_contactForce(m, d, index, force)
            magnitude = float(np.linalg.norm(force[:3]))
            self.max_force = max(self.max_force, magnitude)
            if depth > .003:
                raise RobotContactViolation(f"Robot penetration {depth:.5f} m", contact_pair(m, (a,b)), depth, intended, magnitude)
            if not intended and depth > .0005:
                raise RobotContactViolation(f"Unexpected robot contact {depth:.5f} m", contact_pair(m, (a,b)), depth, intended, magnitude)
            if magnitude > 80.:
                raise RobotContactViolation(f"Robot contact force {magnitude:.2f} N", contact_pair(m, (a,b)), depth, intended, magnitude)

    def summary(self):
        return {"samples": self.samples, "max_penetration_m": self.max_penetration,
                "max_contact_force_n": self.max_force, "max_joint_speed_rad_s": self.max_joint_speed}


def validate_native_episode(path, model, *, tolerance=1e-7, goal=None, native_env=None, cancelled=None):
    """Replay applied physics controls against every recorded state boundary.

    Use the same split-step sequence as RobotEnv. Warm-start/integration state
    matters; qpos alone is insufficient for deterministic MuJoCo replay.
    """
    with h5py.File(path, "r") as f:
        if not f.attrs.get("complete", False):
            raise ValueError("Recording is incomplete")
        schema = f.attrs.get("schema", "")
        if isinstance(schema, bytes):
            schema = schema.decode("utf-8", "replace")
        formal = schema == 'synreal-formal-native/2'
        period = float(f.attrs.get('control_timestep', .05)) if formal else .05
        substeps = int(f.attrs.get('physics_substeps', 25)) if formal else 25
        if formal and (not np.isfinite(period) or period <= 0 or substeps < 1
                       or not np.isclose(period, substeps * model.opt.timestep, rtol=0, atol=1e-10)):
            raise ValueError('Recorded physics/control cadence differs from native model')
        count = len(f["actions/native"])
        if f["actions/native"].shape != (count, 12):
            raise ValueError("Native actions must have 12 components")
        planning_hold = f.get("actions/planning_hold")
        if planning_hold is None:
            if formal or schema in ("synreal-local-native/2", "synreal-local-native/3"):
                raise ValueError("Recording lacks actions/planning_hold")
            planning_count = 0
        else:
            if len(planning_hold) != count:
                raise ValueError("Planning hold labels do not match native action count")
            planning_count = int(np.count_nonzero(planning_hold[:]))
            if planning_count:
                raise ValueError(
                    "Planning hold samples are not valid training actions "
                    f"({planning_count}/{count})"
                )
        dynamic = f.get("actions/dynamic")
        if dynamic is None:
            if formal or schema in ("synreal-local-native/2", "synreal-local-native/3"):
                raise ValueError("Recording lacks actions/dynamic")
            dynamic_count = None
            dynamic_ratio = None
        else:
            if len(dynamic) != count:
                raise ValueError("Dynamic action labels do not match native action count")
            dynamic_count = int(np.count_nonzero(dynamic[:]))
            dynamic_ratio = dynamic_count / count if count else 0.0
        for name in ("actions/native", "observations/qpos", "observations/qvel",
                     "observations/integration_state", "physics/ctrl"):
            if name not in f or not np.isfinite(f[name][:]).all():
                raise ValueError(f"Missing or nonfinite recording: {name}")
        times = f["observations/time"][:]
        if not count or len(times) != count + 1 or not np.allclose(np.diff(times), period):
            raise ValueError("Native action/observation timing is not aligned with the control cadence")
        for group, length in (("actions", count), ("observations", count + 1)):
            if any(len(d) != length for d in f[group].values()):
                raise ValueError(f"Incomplete {group} recording")
        offsets = f["observations/physics_offset"][:]
        if (offsets[0] != 0 or offsets[-1] != len(f["physics/ctrl"])
                or np.any(np.diff(offsets) != substeps)):
            raise ValueError("Physics labels do not cover the complete episode")
        if "observations/integration_state" not in f:
            raise ValueError("Recording lacks integration states")
        if formal or schema == 'synreal-local-native/3':
            from pathlib import Path
            import hashlib
            frozen = Path(path).parent/'scene.mjb'
            if not frozen.is_file() or hashlib.sha256(frozen.read_bytes()).hexdigest() != f.attrs.get('scene_digest'):
                raise ValueError('Missing or mismatched recorded scene')
            for field in ('body_xpos','body_xquat','main_camera'):
                if 'observations/'+field not in f or not np.isfinite(f['observations/'+field][:]).all():
                    raise ValueError('Missing scene state: '+field)
        else:
            for camera in ("agentview", "rightview", "wrist"):
                if "observations/" + camera + "_rgb" not in f:
                    raise ValueError(f"Missing recorded camera: {camera}")
        if "observations/image_time" in f and not np.array_equal(
                f["observations/image_time"][:], times):
            raise ValueError("Camera frames and states have different timestamps")
        data = native_env.sim.data._data if native_env is not None else mujoco.MjData(model)
        semantic_log = f['physics/semantic_operations_json'][()] if formal else f.attrs.get('native_semantic_operations','[]')
        semantics = {int(x['operation']):x for x in json.loads(semantic_log)}
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        mujoco.mj_setState(model, data, f["observations/integration_state"][0], spec)
        # Do not forward here: the saved integration state already contains the
        # solver warm start *after* the observation's forward calls. An extra
        # forward changes that state and eventually changes contact dynamics.
        operations = f.get("physics/operations")
        if operations is not None:
            operation_offsets = f["observations/operation_offset"][:]
            initial_ops = int(operation_offsets[0])
            if (initial_ops != 0 and not (native_env is not None and
                    all(int(k) == 5 for k in operations[:initial_ops]))) or operation_offsets[-1] != len(operations):
                raise ValueError("Physics operation log is incomplete")
            if len(f["physics/operation_ctrl"]) != len(operations):
                raise ValueError("Physics operation controls are incomplete")
        else:
            # /1 was emitted by this runtime before operation tracing. It used
            # one action forward, one observation forward and a state refresh
            # every four controls. Only that exact known protocol is replayed.
            if schema != "synreal-local-native/1":
                raise ValueError("Unknown physics replay protocol")
        maximum = 0.
        for step in range(count):
            if cancelled is not None and cancelled():
                raise InterruptedError('Recording validation cancelled')
            if operations is not None:
                start, end = map(int, operation_offsets[step:step + 2])
                kinds = operations[start:end]
                if np.count_nonzero(kinds == 3) != int(offsets[step + 1] - offsets[step]):
                    raise ValueError("Physics operations and applied controls disagree")
                operation_ctrl = f["physics/operation_ctrl"][start:end]
                if (not np.isfinite(operation_ctrl).all() or not np.array_equal(
                        operation_ctrl[kinds == 3],
                        f["physics/ctrl"][int(offsets[step]):int(offsets[step + 1])])):
                    raise ValueError("Physics operation controls differ from applied controls")
                for operation_index,(kind, ctrl) in enumerate(zip(kinds, operation_ctrl),start):
                    data.ctrl[:] = ctrl
                    if kind == 1:
                        mujoco.mj_forward(model, data)
                    elif kind == 2:
                        mujoco.mj_step1(model, data)
                    elif kind == 3:
                        mujoco.mj_step2(model, data)
                    elif kind == 4 and native_env is not None:
                        native_env.native.timestep += 1
                        native_env.native.cur_time += native_env.control_timestep
                        native_env.native._post_action(np.asarray(semantics[operation_index]['action']))
                    elif kind == 5 and native_env is not None:
                        native_env._check_success()
                    else:
                        raise ValueError("Unknown physics operation")
            else:
                action = f["actions/native"][step]
                if action[-1] <= 0:  # Native base-mode action bypasses arm conversion.
                    mujoco.mj_forward(model, data)
                controls = f["physics/ctrl"][int(offsets[step]):int(offsets[step + 1])]
                for ctrl in controls:
                    mujoco.mj_step1(model, data)
                    data.ctrl[:] = ctrl
                    mujoco.mj_step2(model, data)
                mujoco.mj_forward(model, data)
                if (step + 1) % 4 == 0:
                    mujoco.mj_forward(model, data)
            for name in ("qpos", "qvel"):
                error = float(np.max(np.abs(getattr(data, name) - f["observations/" + name][step + 1])))
                maximum = max(maximum, error)
                if error > tolerance:
                    raise ValueError(f"Replay diverged at control step {step}: {name} error {error}")
        native_goal = bool(native_env._check_success()) if native_env is not None else bool(goal(data)) if goal else None
        if (goal is not None or native_env is not None) and not native_goal:
            raise ValueError("Original task predicate is false after physics replay")
        return {"passed": True, "control_steps": count,
                "physics_steps": len(f["physics/ctrl"]), "max_state_error": maximum,
                "aligned": True, "replayed_native_success": native_goal,
                "replay_protocol": "operations" if operations is not None else "native/1",
                "planning_hold_samples": planning_count,
                "dynamic_action_samples": dynamic_count,
                "dynamic_action_ratio": dynamic_ratio}
