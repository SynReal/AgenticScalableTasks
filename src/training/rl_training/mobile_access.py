"""Native, checkpointable access maneuvers. No task names or authored routes."""
import numpy as np

from .grasp_monitor import TransferMonitor


def mobile_control(env):
    robot = env.robots[0]
    cc = robot.composite_controller
    fixed = {'mobile_base_available': False, 'base': 'fixed'}
    if getattr(cc, 'name', None) != 'HYBRID_MOBILE_BASE':
        return fixed
    layout = cc.get_action_info_dict()
    expected = {'Action Dimension': (12,), 'right': (0, 6), 'right_gripper': (6, 7),
                'base': (7, 10), 'torso': (10, 11)}
    if any(tuple(layout.get(k, ())) != v for k, v in expected.items()):
        return fixed
    parts = cc.part_controllers
    if (not {'base', 'torso', 'right'} <= parts.keys() or
            (parts['right'].name, parts['right'].input_type, parts['right'].input_ref_frame) != ('OSC_POSE', 'delta', 'base') or
            not all(robot.enabled(p) for p in ('base', 'torso', 'right', 'right_gripper'))):
        return fixed
    position, rotation = parts['base'].get_base_pose()
    joint, = parts['torso'].joint_index
    m, d = env.sim.model, env.sim.data
    # Check only free bodies actually touching a finger, including at a recovery reset.
    # A bilateral grip on a fixture handle does not make the fixture a payload.
    free, fixture_geoms = set(), set()
    for c in d.contact[:d.ncon]:
        for finger, other in ((int(c.geom1), int(c.geom2)), (int(c.geom2), int(c.geom1))):
            if not m.body(int(m.geom_bodyid[finger])).name.startswith('gripper0_'):
                continue
            body = int(m.geom_bodyid[other])
            if m.body(body).name.startswith(('robot0_', 'gripper0_', 'mobilebase0_')):
                continue
            while body:
                if m.body_jntnum[body] and int(m.jnt_type[m.body_jntadr[body]]) == 0:
                    free.add(body)
                    break
                body = int(m.body_parentid[body])
            else:
                fixture_geoms.add(m.geom(other).name)
    held = [m.body(b).name for b in sorted(free) if env._check_grasp(robot.gripper['right'],
            [m.geom(g).name for g in TransferMonitor.body_geoms(m, b)])]
    return {'mobile_base_available': True, 'base': 'hybrid_mobile', 'held_payloads': held,
            'gripping_fixture': bool(fixture_geoms and env._check_grasp(robot.gripper['right'], list(fixture_geoms))),
            'base_position_world': position.tolist(), 'base_rotation_world': rotation.tolist(),
            'torso': {'position': float(d.qpos[m.jnt_qposadr[joint]]),
                      'axis_world': d.xaxis[joint].tolist(), 'range': m.jnt_range[joint].tolist(),
                      'limited': bool(m.jnt_limited[joint])}}


def reposition_program(arguments, state, previous):
    if not state.get('control', {}).get('mobile_base_available'):
        raise ValueError('No supported native mobile controller at this boundary')
    velocity = np.asarray(arguments['velocity'], dtype=float)
    torso, n = float(arguments['torso']), arguments['steps']
    if (velocity.shape != (3,) or not np.isfinite(velocity).all() or np.any(np.abs(velocity) > [.6, .6, .15])
            or not np.isfinite(torso) or abs(torso) > .85 or type(n) is not int or not 10 <= n <= 80):
        raise ValueError('Use finite native inputs: x/y ±0.6, yaw ±0.15, torso ±0.85; 10..80 steps')
    carried = arguments['carried_body']
    held = state['control']['held_payloads']
    prior = previous.get('carried_body') if previous.get('gripper') == 1 else None
    if prior and not carried:
        carried = prior
    if (state['control'].get('gripping_fixture') or held != ([carried] if carried else [])
            or (prior and carried != prior)):
        raise ValueError('Release any fixture before moving; carrying requires bilateral contact with the exact free body')
    contacts = [carried] if carried else []
    program = []
    for i in range(n):
        ramp = min(1., i / 10., (n - 1 - i) / 10.)
        program.append({'base_velocity': (velocity*ramp).tolist(), 'torso': torso*ramp, 'base_mode': -1 if i == 0 else 1,
                        'gripper': 1 if carried else -1, 'carried_body': carried,
                        'stage': 'reposition', 'segment_index': 0, 'contact_body_names': contacts})
    return program, {'frequency_hz': 20, 'steps': n,
                     'segments': [{'start': 0, 'steps': n, 'stage': 'reposition'}]}, contacts


def mobile_action(env, item):
    cc = env.robots[0].composite_controller
    cc.part_controllers['right'].update(force=True)  # Same cache boundary as Sample.replay.
    # First zero step seeds the achieved arm pose. Otherwise base mode tracks
    # the previous desired pose (possibly stale after reset / a contact push).
    return cc.create_action_vector({'base': item['base_velocity'], 'torso': [item['torso']],
                                    'right_gripper': [item['gripper']], 'base_mode': item['base_mode']})


def lift_observation(gravity, object_delta, eef_delta):
    """Measured segment motion, not a stand-in for grasp or task success."""
    gravity = np.asarray(gravity)
    if not np.linalg.norm(gravity):
        return {}
    up = -gravity / np.linalg.norm(gravity)
    return {'object_rise_m': float(up @ object_delta), 'eef_rise_m': float(up @ eef_delta),
            'relative_displacement_m': float(np.linalg.norm(object_delta-eef_delta))}


def access_recovery(model, result, mobile):
    """Classify only the pair actually rejected, by native joint ancestry."""
    diagnostic = result.get('path_diagnostic') or {}
    for pair in diagnostic.get('blocking_contacts', ()):
        names = pair['bodies']
        robot = [n for n in names if n.startswith(('robot0_', 'gripper0_', 'mobilebase0_'))]
        if len(robot) != 1:
            continue
        obstacle = next(n for n in names if n != robot[0])
        body = model.body(obstacle).id
        while body:
            start = int(model.body_jntadr[body])
            for j in range(start, start + int(model.body_jntnum[body])):
                if int(model.jnt_type[j]) not in (2, 3):
                    continue
                return {'robot_link': robot[0], 'obstacle': obstacle, 'joint': model.joint(j).name,
                        'aperture_clearance': 'unverified',
                        'guidance': 'This contact blocks the tested route, not necessarily the opening. '
                        'From a safe checkpoint withdraw outside the swept volume before moving sideways. '
                        + ('Consider move_base to realign in the aisle. If empty-handed and compare_base_stances '
                           'is offered, compare different commands from the same safe start against your precontact pose. '
                           if mobile else '')
                        + 'Test a front approach, bilateral lift and straight withdrawal before lateral transport. '
                        'Operate the obstructing joint if the predicate or measured clearance requires it.'}
            body = int(model.body_parentid[body])
