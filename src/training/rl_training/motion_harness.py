"""Task-independent kinematic screening and bounded controller retiming.

Only scratch MjData is edited here. Semantic goals, contacts and grasp/release
events remain authored by the model; native dynamics is the final authority.
"""
import copy
import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .continuous_execution import compile_trajectory
from .native_task_validation import contact_pair


FREE_STAGES = {'approach', 'transit', 'retreat', 'place_approach'}


def screened_detours(env, program, failure, state, snapshot, cancelled):
    """Offer replacement *free, open-hand* prefixes from this frozen state only.

    Each option uses the waypoint compiler and whole-arm screen of a new
    plan_segment. A hint is not a physical checkpoint or an executable tape.
    """
    if cancelled() or failure.get('error') not in {
            'Whole-robot collision in free-motion IK path',
            'Free-motion IK did not converge within joint limits'}:
        return None
    end = None
    for item in program:
        if item.get('stage') not in FREE_STAGES or item.get('carried_body'):
            break
        if item.get('gripper') != -1:
            return None  # Never replace a gripper event or transport a held object.
        end = item
    opening = state.get('gripper_opening_m', 0.)
    if (end is None or not .02 < opening <= .04 or
            any(b.get('bilateral_grasp') for b in state.get('interacted_bodies', {}).values()) or
            any(b.get('finger_contact') for b in state.get('grasp_observations', {}).values())):
        return None
    start, goal = np.asarray(state['eef_position']), np.asarray(end['position_world'])
    delta = goal - start
    side = np.array([-delta[1], delta[0], 0.])
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > .001 else np.array([1., 0., 0.])
    middle = (start + goal) / 2
    blockers = failure.get('path_diagnostic', {}).get('blocking_contacts', [])
    if blockers and np.dot(side, np.asarray(blockers[0]['point_world']) - middle) > 0:
        side = -side  # Try the side away from the measured contact first.
    offset = np.clip(.4 * np.linalg.norm(delta), .09, .16)
    routes = []
    trials = 0
    requested_rotation = end['rotation_world']
    current_rotation = state['eef_rotation']
    # A self-collision need not be fixed by changing the middle point. Test
    # a translation without wrist rotation as a distinct *staging* move.
    paths = [[(middle + direction * offset, current_rotation), (goal, requested_rotation)]
             for direction in (side, -side, np.array([0., 0., 1.]))]
    if not np.allclose(requested_rotation, current_rotation, atol=1e-6):
        paths.append([(goal, current_rotation)])
    def checked_waypoints(path):
        rows = [dict(position_world=point.tolist(), rotation_world=rotation, gripper=-1,
                     stage='transit', steps=12) for point, rotation in path]
        try:
            commands, _ = compile_trajectory({'waypoints': rows}, state, opening)
        except ValueError:
            return None  # Rejected by the ordinary waypoint/timing limits.
        if screen_free_motion(env, commands, cancelled=cancelled, snapshot=snapshot)['passed']:
            return [{k: v for k, v in row.items() if k != 'rotation_world'} | {
                'orientation': {'reference': 'world', 'rotvec_rad':
                                Rotation.from_matrix(row['rotation_world']).as_rotvec().tolist()}}
                for row in rows]

    for path in paths:
        if cancelled():
            return None
        trials += 1
        opt = checked_waypoints(path)
        if opt:
            routes.append(opt)
            if len(routes) == 2:
                break
    result = {'scope': 'open_hand_free_prefix_kinematic_only', 'trials': trials, 'waypoints_options': routes}
    if not routes:
        # Offer a short lateral reposition only, without implying there is a
        # valid continuation. The model can instead revise the original pose.
        for direction in (side, -side):
            if cancelled():
                return None
            result['trials'] += 1
            opt = checked_waypoints([(start + direction*.09, current_rotation)])
            if opt:
                result['staging_only_waypoints'] = opt
                break
    return result


def retime_program(program, state, factor=1.5, max_steps=1800):
    """Slow the exact Cartesian route, preserving discrete event order."""
    if not program or any('base_velocity' in item for item in program):
        raise ValueError('Retiming requires an arm trajectory')
    count = math.ceil(len(program) * factor)
    if factor <= 1 or count > max_steps:
        raise ValueError('Retimed program exceeds bounded execution budget')
    positions = np.asarray([state['eef_position']] + [p['position_world'] for p in program])
    rotations = Rotation.from_matrix(np.asarray(
        [state['eef_rotation']] + [p['rotation_world'] for p in program]))
    times = np.arange(len(program) + 1, dtype=float)
    samples = np.linspace(0, len(program), count + 1)[1:]
    oriented = Slerp(times, rotations)(samples).as_matrix()
    result = []
    for t, rotation in zip(samples, oriented):
        left = min(int(t), len(program) - 1)
        weight = t - left
        # A discrete grasp/release must not move earlier when resampling.
        item = copy.deepcopy(program[max(0, min(math.floor(t + 1e-9) - 1, len(program) - 1))])
        item['position_world'] = ((1 - weight) * positions[left] + weight * positions[left + 1]).tolist()
        item['rotation_world'] = rotation.tolist()
        if 'opening_m' in item:
            before = program[max(0, left - 1)].get('opening_m', item['opening_m'])
            after = program[left].get('opening_m', before)
            item['opening_m'] = float((1 - weight) * before + weight * after)
        result.append(item)
    return result


def screen_free_motion(env, program, cancelled=lambda: False, snapshot=None):
    """Warm-start IK at bounded path samples; reject unreachable free poses.

    This is not a dynamic contact/manipulation solver. Moving-object phases are
    left to native preflight so their future geometry is never frozen here.
    Screen only the initial free-motion prefix, before any manipulation.
    """
    scope = {'scope': 'initial_free_motion_prefix', 'joint_edge_resolution_rad': .025}
    if snapshot is None and (not program or program[0].get('stage') not in FREE_STAGES or program[0].get('carried_body')):
        # No Cartesian IK prefix (e.g. base motion). Native guarded dynamics still runs.
        return {'passed': True, 'sampled_poses': 0, 'ik_attempts': 0, **scope}
    model = env.sim.model._model
    data = mujoco.MjData(model)
    state_type = mujoco.mjtState.mjSTATE_INTEGRATION
    if snapshot is None:
        source = env.sim.data._data
        snapshot = np.empty(mujoco.mj_stateSize(model, state_type))
        mujoco.mj_getState(model, source, snapshot, state_type)
    else:
        snapshot = np.asarray(snapshot, dtype=np.float64)
        expected = mujoco.mj_stateSize(model, state_type)
        if snapshot.shape != (expected,) or not np.isfinite(snapshot).all():
            raise ValueError('Kinematic screening snapshot does not match the native model')
    mujoco.mj_setState(model, data, snapshot, state_type)
    arm = env.robots[0].composite_controller.part_controllers['right']
    qadr, dadr = np.asarray(arm.qpos_index), np.asarray(arm.qvel_index)
    limits = model.jnt_range[np.asarray(arm.joint_index)]
    site = env.robots[0].eef_site_id['right']
    robot_bodies = {i for i in range(model.nbody)
                    if model.body(i).name.startswith(('robot0_', 'gripper0_', 'mobilebase0_'))}
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_forward(model, data)
    # Baseline support/self contacts are allowed only up to their original
    # penetration. Do not suppress new penetrations between the same pair.
    baseline = {}
    for c in data.contact[:data.ncon]:
        pair = frozenset((int(c.geom1), int(c.geom2)))
        baseline[pair] = min(float(c.dist), baseline.get(pair, 0.))
    def collision():
        for contact in data.contact[:data.ncon]:
            pair = frozenset((int(contact.geom1), int(contact.geom2)))
            if (any(int(model.geom_bodyid[g]) in robot_bodies for g in pair)
                    and float(contact.dist) < min(-.0005, baseline.get(pair, 0.)-.0005)):
                return {**contact_pair(model, (int(contact.geom1), int(contact.geom2))),
                        'point_world': contact.pos.tolist(), 'penetration_m': -float(contact.dist)}
        return None

    def edge_clear(start, end):
        # Check the actual links between samples, not only the EEF endpoint.
        # Bounded discrete validation, NOT continuous collision certification.
        count = max(1, math.ceil(float(np.max(np.abs(end-start)))/.025))
        for fraction in np.linspace(0., 1., count+1)[1:]:
            if cancelled():
                return ['cancelled']
            data.qpos[qadr] = start+(end-start)*fraction
            mujoco.mj_forward(model, data)
            blocked = collision()
            if blocked:
                return {**blocked, 'edge_fraction': float(fraction), 'arm_qpos': data.qpos[qadr].tolist()}
        return None

    sampled = 0
    previous_goal = data.site_xpos[site].copy()
    previous_rotation = Rotation.from_matrix(data.site_xmat[site].reshape(3,3))
    ik_attempts = 0
    for step, item in enumerate(program):
        if item.get('stage') not in FREE_STAGES or item.get('carried_body'):
            break
        if cancelled():
            return {'passed': False, 'error': 'Kinematic screening cancelled'}
        endpoint = (step + 1 == len(program) or program[step + 1].get('stage') != item.get('stage')
                    or program[step + 1].get('segment_index') != item.get('segment_index')
                    or program[step + 1].get('carried_body'))
        goal = np.asarray(item['position_world'])
        goal_rotation = Rotation.from_matrix(item['rotation_world'])
        if (step % 8 and not endpoint and np.linalg.norm(goal-previous_goal) < .01
                and (goal_rotation*previous_rotation.inv()).magnitude() < .06):
            continue
        sampled += 1
        start = data.qpos[qadr].copy()
        blocked = None
        reached = False
        # Native warm start first; two bounded alternate configurations only
        # on failure. Joint limit/collision checks are never relaxed.
        offsets = [np.zeros(len(qadr)), .25*np.sin(np.arange(len(qadr))+1),
                   -.25*np.sin(np.arange(len(qadr))+1)]
        for seed in offsets:
            ik_attempts += 1
            data.qpos[qadr] = np.clip(start+seed, limits[:,0], limits[:,1])
            for _ in range(60):
                if cancelled():
                    return {'passed': False, 'error': 'Kinematic screening cancelled'}
                mujoco.mj_forward(model, data)
                delta = goal - data.site_xpos[site]
                angle = (goal_rotation * Rotation.from_matrix(data.site_xmat[site].reshape(3, 3)).inv()).as_rotvec()
                if np.linalg.norm(delta) < .008 and np.linalg.norm(angle) < .08:
                    break
                mujoco.mj_jacSite(model, data, jacp, jacr, site)
                jac = np.vstack((jacp[:, dadr], .3 * jacr[:, dadr]))
                error = np.concatenate((delta, .3 * angle))
                dq = jac.T @ np.linalg.solve(jac @ jac.T + .0025 * np.eye(6), error)
                dq *= min(1., .10 / max(float(np.max(np.abs(dq))), 1e-12))
                data.qpos[qadr] = np.clip(data.qpos[qadr] + dq, limits[:, 0], limits[:, 1])
            mujoco.mj_forward(model, data)
            position_error = float(np.linalg.norm(goal-data.site_xpos[site]))
            rotation_error = float((goal_rotation*Rotation.from_matrix(data.site_xmat[site].reshape(3,3)).inv()).magnitude())
            if position_error > .015 or rotation_error > .15:
                continue
            reached = True
            end = data.qpos[qadr].copy()
            blocked = edge_clear(start, end)
            if blocked == ['cancelled']:
                return {'passed': False, 'error': 'Kinematic screening cancelled'}
            if not blocked:
                break
        if blocked:
            return {'passed': False, 'error': 'Whole-robot collision in free-motion IK path',
                    'step': step, 'geoms': blocked['geoms'], 'sampled_poses': sampled,
                    'path_diagnostic': {'event': 'whole_arm_sweep_collision', 'step': step,
                        'target_position_world': goal.tolist(),
                        'segment': {'stage': item['stage'], 'index': item.get('segment_index')},
                        'blocking_contacts': [blocked]},
                    'ik_attempts': ik_attempts, 'replan': 'Change arm posture or corridor; links between IK endpoints were checked.'}
        if not reached:
            return {'passed': False, 'error': 'Free-motion IK did not converge within joint limits',
                    'step': step, 'position_error_m': position_error, 'rotation_error_rad': rotation_error,
                    'target_position_world': goal.tolist(), 'sampled_poses': sampled,
                    'path_diagnostic': {'event': 'local_ik_nonconvergence', 'step': step,
                        'target_position_world': goal.tolist(),
                        'segment': {'stage': item['stage'], 'index': item.get('segment_index')}},
                    'replan': 'Revise the free-motion pose or orientation. This bounded local IK failure is not proof of global unreachability.'}
        previous_goal, previous_rotation = goal, goal_rotation
    return {'passed': True, 'sampled_poses': sampled, 'ik_attempts': ik_attempts, **scope}
