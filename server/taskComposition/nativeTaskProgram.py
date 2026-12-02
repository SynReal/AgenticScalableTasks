"""Compile bounded task programs to native RoboCasa environments and monitors.

No model-authored Python, paths, imports or expressions are executed. The exported
Python module is deterministic compiler output; assets still pass source admission.
"""
import hashlib
import json
from pathlib import Path

CAPABILITIES_PATH = Path(__file__).with_name('taskProgramCapabilities.json')
CAPABILITIES = json.loads(CAPABILITIES_PATH.read_text(encoding='utf-8'))
OPS = set(CAPABILITIES['predicates'])
FIXTURES = {name: value['nativeType'] for name, value in CAPABILITIES['fixtures'].items()}


def floor_start_enabled(program):
    return program['schemaVersion'] in CAPABILITIES['programVersions'][CAPABILITIES['sceneStarts']['floor']['since'] - 1:]


def validate_program(program):
    if (program.get('schemaVersion') not in CAPABILITIES['programVersions']
            or not 1 <= len(program['robots']) <= 2 or len(program['objects']) > 8
            or not 1 <= len(program['fixtures']) <= 6
            or len(program['stages']) > 16
            or not 1 <= len(program['final']) <= 32):
        raise ValueError('TASK_PROGRAM_BOUNDS')
    import re
    identifiers = [e['id'] for key in ('robots', 'objects', 'fixtures', 'stages') for e in program[key]]
    if (len(set(identifiers)) != len(identifiers) or floor_start_enabled(program) and 'floor' in identifiers
            or any(not re.fullmatch('[a-z][a-z0-9_]{0,31}', i) for i in identifiers)):
        raise ValueError('TASK_PROGRAM_IDENTIFIERS')
    if any(r['model'] != 'PandaOmron' for r in program['robots']):
        raise ValueError('TASK_PROGRAM_ROBOT_UNAVAILABLE')
    for f in program['fixtures']:
        if (f['type'] not in FIXTURES or f['initialState'] not in CAPABILITIES['fixtures'][f['type']]['initialStates']
                or program['schemaVersion'].endswith('/1') and f['initialState'] in ('on', 'off')):
            raise ValueError('TASK_PROGRAM_FIXTURE_UNAVAILABLE')
    names = {kind: {e['id'] for e in program[kind]} for kind in ('robots', 'objects', 'fixtures')}
    fixtures = {f['id']: f for f in program['fixtures']}
    for obj in program['objects']:
        if (obj['startFixture'] not in names['fixtures'] and not (floor_start_enabled(program) and obj['startFixture'] == 'floor')
                or not re.fullmatch('[a-z][a-z0-9_]{0,63}', obj['category'])):
            raise ValueError('TASK_PROGRAM_OBJECT_UNBOUND')
    for predicates, limit in [(s['all'], 24) for s in program['stages']] + [(program['final'], 32)]:
        if not 1 <= len(predicates) <= limit:
            raise ValueError('TASK_PROGRAM_PREDICATE_BOUNDS')
        for p in predicates:
            definition = CAPABILITIES['predicates'].get(p.get('op'))
            if not definition or set(p) != {'op', *definition['refs']} or definition['since'] > int(program['schemaVersion'].split('/')[-1]):
                raise ValueError('TASK_PROGRAM_PREDICATE_UNAVAILABLE')
            for key in definition['refs']:
                if p[key] not in names[key + 's']:
                    raise ValueError('TASK_PROGRAM_PREDICATE_UNBOUND')
            if 'fixture' in p and fixtures[p['fixture']]['type'] not in definition['fixtures']:
                raise ValueError('TASK_PROGRAM_FIXTURE_OPERATION_INVALID')
            if p['op'] in ('water_on', 'water_off') and fixtures[p['fixture']]['initialState'] not in ('on', 'off'):
                raise ValueError('TASK_PROGRAM_WATER_INITIAL_STATE_REQUIRED')
            if any({**p, 'op': inverse} in predicates for inverse in definition['conflicts']):
                raise ValueError('TASK_PROGRAM_CONTRADICTORY_CONDITIONS')
    version = int(program['schemaVersion'].split('/')[-1])
    all_predicates = [p for stage in program['stages'] for p in stage['all']] + program['final']
    if version < 3 and any(p['op'] in ('opened_by', 'closed_by') for p in all_predicates):
        raise ValueError('TASK_PROGRAM_DOOR_ATTRIBUTION_VERSION_REQUIRED')
    for index, stage in enumerate(program['stages']):
        for predicate in stage['all']:
            if predicate['op'] not in ('opened_by', 'closed_by'):
                continue
            state_op = 'open' if predicate['op'] == 'opened_by' else 'closed'
            start_state = 'closed' if predicate['op'] == 'opened_by' else 'open'
            if not any(p['op'] == state_op and p.get('fixture') == predicate['fixture'] for p in stage['all']):
                raise ValueError('TASK_PROGRAM_DOOR_ATTRIBUTION_STATE_REQUIRED')
            fixture = fixtures[predicate['fixture']]
            if (fixture['initialState'] != start_state
                    and not any(p['op'] == start_state and p.get('fixture') == predicate['fixture']
                                for prior in program['stages'][:index] for p in prior['all'])):
                raise ValueError('TASK_PROGRAM_DOOR_ATTRIBUTION_INITIAL_STATE_REQUIRED')
            if any(p['op'] == predicate['op'] and p.get('fixture') == predicate['fixture']
                   and p.get('robot') == predicate['robot'] for p in program['final']):
                raise ValueError('TASK_PROGRAM_DOOR_EVENT_CANNOT_BE_FINAL')
    if len(program['robots']) > 1:
        for robot in names['robots']:
            if not any(p.get('robot') == robot and p['op'] in ('grasped', 'opened_by', 'closed_by') for p in all_predicates):
                raise ValueError('TASK_PROGRAM_MULTI_ROBOT_PARTICIPATION_UNPROVEN')
    return program


def task_program_digest(program):
    """Match the UTF-8 canonical JSON digest used by contracts.mjs."""
    encoded = json.dumps(program, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


class TaskProgramMonitor:
    """One ordered transition per simulation time; repeated reads cannot advance."""
    def __init__(self, program):
        self.program = validate_program(program)
        self.reset()

    def reset(self):
        self.stage = 0
        self.last_tick = None

    def observe(self, read, tick):
        if self.last_tick is not None and tick < self.last_tick:
            self.reset()
        if tick != self.last_tick and self.stage < len(self.program['stages']):
            if all(read(p) for p in self.program['stages'][self.stage]['all']):
                self.stage += 1
        self.last_tick = tick
        return self.stage == len(self.program['stages']) and all(read(p) for p in self.program['final'])


def fixture_door_joints(fixture):
    # Fridge's generic door list also includes freezer doors. The program's
    # fridge type means the refrigerated compartment, matching its reset region.
    names = getattr(fixture, '_fridge_door_joint_names', None)
    if names is None:
        names = getattr(fixture, 'door_joint_names', [])
    if not names:
        raise ValueError('TASK_PROGRAM_DOOR_BINDING_MISSING: ' + fixture.name)
    return list(names)


def fixture_door_motion(env, fixture, robot_geom_ids, door_geom_ids):
    """Report door-joint motion only when the named robot contacts door geometry."""
    import numpy as np
    contacts = [(int(env.sim.data.contact[index].geom1), int(env.sim.data.contact[index].geom2))
                for index in range(env.sim.data.ncon)]
    contact = robot_contacts_door(robot_geom_ids, door_geom_ids, contacts)
    positions = {}
    for name in fixture_door_joints(fixture):
        address = env.sim.model.get_joint_qpos_addr(name)
        value = float(env.sim.data.qpos[address])
        if not np.isfinite(value):
            raise ValueError('TASK_PROGRAM_DOOR_STATE_INVALID: ' + fixture.name)
        positions[name] = value
    return positions, contact


def fixture_state_snapshot(fixture, env, fixture_type):
    return {op: fixture_state_matches(fixture, env, op, fixture_type) for op in ('open', 'closed')}


def door_motion_event(previous_state, current_state, moved, contacted):
    """A directional event requires physical contact and an observed state transition."""
    if not moved or not contacted:
        return None
    if previous_state.get('closed') and not current_state.get('closed'):
        return 'opened_by'
    if previous_state.get('open') and not current_state.get('open'):
        return 'closed_by'
    return None


def robot_contacts_door(robot_geom_ids, door_geom_ids, contacts):
    """Pure contact-pair check used by runtime and regression tests."""
    return any((a in robot_geom_ids and b in door_geom_ids)
               or (b in robot_geom_ids and a in door_geom_ids) for a, b in contacts)


def exclusive_contact_robot(robot_indices):
    unique = set(robot_indices)
    return next(iter(unique)) if len(unique) == 1 else None


def fixture_door_geom_ids(env, fixture):
    """Resolve only geoms on the articulated bodies controlled by door joints."""
    model = env.sim.model
    roots = {int(model.jnt_bodyid[model.joint_name2id(name)]) for name in fixture_door_joints(fixture)}
    bodies = set(roots)
    parent = model.body_parentid
    changed = True
    while changed:
        descendants = {index for index, owner in enumerate(parent) if int(owner) in bodies}
        changed = not descendants.issubset(bodies)
        bodies.update(descendants)
    return {index for index, body in enumerate(model.geom_bodyid) if int(body) in bodies}


def robot_geom_ids(env, robot):
    return {env.sim.model.geom_name2id(node.get('name'))
            for node in robot.robot_model.root.iter('geom') if node.get('name')}


def fixture_state_matches(fixture, env, op, fixture_type=None):
    import math
    fixture_door_joints(fixture)
    if op not in ('open', 'closed'):
        raise ValueError('TASK_PROGRAM_FIXTURE_OPERATION_INVALID')
    if fixture_type == 'drawer':
        # RoboCasa's safe drawer travel is shorter than its full joint range.
        values = list(fixture.get_door_state(env).values())
        if not values or not all(math.isfinite(v) for v in values):
            raise ValueError('TASK_PROGRAM_DOOR_STATE_INVALID: ' + fixture.name)
        return all(v >= 0.90 for v in values) if op == 'open' else all(v <= 0.005 for v in values)
    values = fixture.get_joint_state(env, fixture_door_joints(fixture)).values()
    if not all(math.isfinite(v) for v in values):
        raise ValueError('TASK_PROGRAM_DOOR_STATE_INVALID: ' + fixture.name)
    return bool(fixture.is_open(env=env) if op == 'open' else fixture.is_closed(env=env))


def set_fixture_state(fixture, env, state, fixture_type):
    fixture_door_joints(fixture)
    if fixture_type == 'drawer':
        value = float(state == 'open')
        fixture.set_door_state(min=value, max=value, env=env)
    elif state == 'open':
        fixture.open_door(env=env, min=1.0, max=1.0)
    elif state == 'closed':
        fixture.close_door(env=env)
    else:
        raise ValueError('TASK_PROGRAM_FIXTURE_STATE_INVALID')


def fixture_water_state(fixture, env):
    import math
    joint = fixture.naming_prefix + 'handle_joint'
    try:
        position = float(env.sim.data.qpos[env.sim.model.get_joint_qpos_addr(joint)])
        state = fixture.get_handle_state(env)
        if not math.isfinite(position) or 'water_on' not in state or state['water_on'] not in (True, False):
            raise ValueError('invalid water state')
        return bool(state['water_on'])
    except (KeyError, ValueError, AttributeError, TypeError) as error:
        raise ValueError('TASK_PROGRAM_WATER_BINDING_INVALID: ' + fixture.name) from error


def boxes_separated(points, object_rotation, center, rotation, size):
    """Separating-axis test: full OBB separation, not merely !contained."""
    import numpy as np
    axes = [*object_rotation.T, *rotation.T]
    axes += [np.cross(a, b) for a in object_rotation.T for b in rotation.T]
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm < 1e-10:
            continue
        axis = axis / norm
        projected = (points - center) @ axis
        radius = np.sum(size * np.abs(rotation.T @ axis))
        if projected.min() > radius + 1e-6 or projected.max() < -radius - 1e-6:
            return True
    return False


def object_inside_fixture(env, object_name, fixture, fixture_type, outside=False):
    """Full bounding-box containment in live region geoms, including drawers.

    Static fixture.get_int_sites() does not follow moving drawers. Region geoms
    are authored RoboCasa volumes; MuJoCo supplies their current world pose.
    """
    import numpy as np
    from robosuite.utils import transform_utils as T
    from robocasa.utils import object_utils as OU
    obj = env.objects[object_name]
    body = env.obj_body_id[object_name]
    points = np.asarray(obj.get_bbox_points(trans=env.sim.data.body_xpos[body],
        rot=T.convert_quat(env.sim.data.body_xquat[body], to='xyzw')))
    object_rotation = T.quat2mat(T.convert_quat(env.sim.data.body_xquat[body], to='xyzw'))
    names = [name for name in (fixture._fridge_reg_names if fixture_type == 'fridge' else
                               ['int'] if fixture_type == 'microwave' else fixture.get_reset_region_names())
             if name in fixture._regions]
    if not names:
        raise ValueError('TASK_PROGRAM_INTERIOR_MISSING: ' + fixture.name)
    for name in names:
        region = fixture._regions[name]
        geom = env.sim.model.geom_name2id(region['elem'].get('name'))
        position = env.sim.data.geom_xpos[geom]
        rotation = env.sim.data.geom_xmat[geom].reshape(3, 3)
        local = (points - position) @ rotation
        size = env.sim.model.geom_size[geom]
        if outside:
            if not boxes_separated(points, object_rotation, position, rotation, size):
                return False
            continue
        # Settled mesh bounds can sit a few mm below the authored floor volume.
        # Permit up to 1 cm ONLY at its floor, with real fixture contact; never
        # relax sides/top or accept just the object center.
        lower = -size.copy() - 1e-6
        if OU.check_obj_fixture_contact(env, object_name, fixture):
            lower[2] -= 0.01
        if np.all(local >= lower) and np.all(local <= size + 1e-6):
            return True
    return bool(outside)


def monitor_cases(program):
    """Truth-table witnesses of control flow, explicitly not physics rollouts."""
    monitor = TaskProgramMonitor(program)
    assert not monitor.observe(lambda p: False, 0)
    assert monitor.stage == 0
    for tick in range(1, len(program['stages']) + 1):
        monitor.observe(lambda p: True, tick)
        before = monitor.stage
        monitor.observe(lambda p: True, tick)
        assert monitor.stage == before, 'same-tick reads advanced ordered stages'
    assert monitor.observe(lambda p: True, len(program['stages']) + 1)
    for blocked in program['final']:
        assert not monitor.observe(lambda p: p != blocked, len(program['stages']) + 2)
    monitor.reset()
    assert monitor.stage == 0 and monitor.last_tick is None
    return {'initialFalse': True, 'orderedProgress': True, 'sameTickIdempotent': True,
            'eachFinalRequired': True, 'resetClearsHistory': True, 'scope': 'boolean-monitor-only'}


def floor_collision_geoms(env):
    from robocasa.models.fixtures.others import Floor
    import mujoco
    model = env.sim.model
    floors = {}
    for fx in env.fixtures.values():
        if not isinstance(fx, Floor) or 'backing' in fx.name.split('_'):
            continue
        for name in fx.contact_geoms:
            gid = model.geom_name2id(name)
            if (model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX
                    and (model.geom_contype[gid] or model.geom_conaffinity[gid])
                    and env.sim.data.geom_xmat[gid][8] > 0.99999):
                floors[gid] = fx.name
    if not floors:
        raise ValueError('TASK_PROGRAM_FLOOR_UNAVAILABLE: no horizontal kitchen floor collision surface')
    return floors


def place_floor_objects(env, names):
    """Replace the native free-space proposals BEFORE Kitchen settles the episode."""
    import mujoco
    import numpy as np
    model, data = env.sim.model, env.sim.data
    floors = floor_collision_geoms(env)
    groups = np.zeros(6, dtype=np.uint8)
    groups[np.unique(model.geom_group[(model.geom_contype != 0) | (model.geom_conaffinity != 0)])] = 1
    top = max(data.geom_xpos[g][2] + model.geom_size[g][2] for g in floors)
    anchor = np.asarray(env.init_robot_base_pos_anchor[:2])
    placed = []
    for name in names:
        _, quat, obj = env.object_placements[name]
        radius = float(obj.horizontal_radius)
        for attempt in range(96):
            if attempt < 64:
                angle = env.rng.uniform(-np.pi, np.pi)
                xy = anchor + env.rng.uniform(.75, 1.45) * np.array([np.cos(angle), np.sin(angle)])
            else:
                gid = env.rng.choice(list(floors))
                xy = data.geom_xpos[gid][:2] + data.geom_xmat[gid].reshape(3, 3)[:2, :2] @ (
                    env.rng.uniform(-1, 1, 2) * model.geom_size[gid][:2])
            if np.linalg.norm(xy - anchor) < .65 + radius or any(
                    np.linalg.norm(xy - prev) < radius + other + .03 for prev, other in placed):
                continue
            # Clear the footprint from above; e.g. the floor below a cabinet is not open floor.
            heights = []
            for dx, dy in ((0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                hit = np.array([-1], dtype=np.int32)
                origin = np.array([xy[0] + radius * dx, xy[1] + radius * dy, top + 1.5])
                distance = mujoco.mj_ray(model._model, data._data, origin, np.array([0., 0., -1.]),
                                         groups, True, -1, hit)
                if distance < 0 or int(hit[0]) not in floors:
                    break
                heights.append(origin[2] - distance)
            if len(heights) == 5 and max(heights) - min(heights) < .001:
                env.object_placements[name] = ((*xy, heights[0] - obj.bottom_offset[2] + .005), quat, obj)
                placed.append((xy, radius))
                break
        else:
            raise ValueError('TASK_PROGRAM_FLOOR_SPACE_UNAVAILABLE: ' + name)


def floor_support(env, name, floors):
    """Read active load-bearing contact after settling; another support invalidates it."""
    import mujoco
    import numpy as np
    model, data = env.sim.model, env.sim.data
    obj = env.objects[name]
    geoms = {model.geom_name2id(n) for n in obj.contact_geoms}
    velocity = np.asarray(data.get_joint_qvel(obj.joints[0]))
    # A free joint stores linear velocity first, followed by angular velocity.
    if (not np.isfinite(velocity).all() or np.linalg.norm(velocity[:3]) > .05
            or np.linalg.norm(velocity[3:]) * obj.horizontal_radius > .05):
        return None
    support = None
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = int(c.geom1), int(c.geom2)
        if (a in geoms) == (b in geoms) or c.efc_address < 0:
            continue
        other, upward = (b, -c.frame[2]) if a in geoms else (a, c.frame[2])
        if other not in floors or c.dist < -.01:
            return None
        force = np.zeros(6)
        mujoco.mj_contactForce(model._model, data._data, i, force)
        if upward > .9 and force[0] > 0 and c.dist <= .001:
            support = dict(instance=floors[other], geom=model.geom_id2name(other), contactPosition=c.pos.tolist())
    return support


def register_program_environment(native, program):
    validate_program(program)
    if native.__name__ != 'PickPlaceCounterToSink':
        raise ValueError('TASK_PROGRAM_BASE_CHANGED')
    from robocasa.environments.kitchen.kitchen import Kitchen
    from robocasa.models.fixtures.fixture import FixtureType
    from robocasa.models.objects.kitchen_objects import OBJ_CATEGORIES
    from robocasa.utils import object_utils as OU
    base = native
    floor_names = [o['id'] for o in program['objects'] if floor_start_enabled(program) and o['startFixture'] == 'floor']
    if len(program['robots']) == 2:
        from nativeTwoRobotHandoff import register_handoff_environment
        # Reuse only the reviewed model naming and two-mobile-base placement.
        base = register_handoff_environment(native, {'type': 'two_robot_handoff_to_sink', 'objectCount': 1})
    for obj in program['objects']:
        if obj['category'] not in OBJ_CATEGORIES:
            raise ValueError('TASK_PROGRAM_CATEGORY_UNAVAILABLE: ' + obj['category'])

    class SynRealAuthoredTask(base):
        def _setup_kitchen_references(self):
            Kitchen._setup_kitchen_references(self)
            self.program_fixtures = {}
            self.program_fixture_specs = {f['id']: f for f in program['fixtures']}
            priority = {'sink': 0, 'counter': 1}
            for spec in sorted(program['fixtures'], key=lambda f: (priority.get(f['type'], 2), f['id'])):
                candidates = self.get_fixture(id=getattr(FixtureType, FIXTURES[spec['type']]), return_all=True) or []
                used = {f.name for f in self.program_fixtures.values()}
                candidates = [f for f in candidates if f.name not in used]
                if not candidates:
                    raise ValueError('TASK_PROGRAM_FIXTURE_UNAVAILABLE: ' + spec['id'] + ' (' + spec['type'] + ')')
                anchor = next((f for key, f in self.program_fixtures.items()
                               if self.program_fixture_specs[key]['type'] in ('sink', 'counter')), None)
                if anchor:
                    distances = [OU.fixture_pairwise_dist(anchor, f) for f in candidates]
                    candidates = [f for f, d in zip(candidates, distances) if d < min(distances) + 0.10]
                chosen = candidates[int(self.rng.integers(len(candidates)))]
                fixture = self.register_fixture_ref('program_' + spec['id'], dict(id=chosen.name))
                self.program_fixtures[spec['id']] = fixture
            first = program['stages'][0]['all'][0] if program['stages'] else program['final'][0]
            start = first.get('fixture') or next((o['startFixture'] for o in program['objects'] if o['id'] == first.get('object')), None)
            self.init_robot_base_ref = self.program_fixtures.get(start) or next(iter(self.program_fixtures.values()), None)
            self.program_monitor = TaskProgramMonitor(program)

        def _get_obj_cfgs(self):
            return [dict(name=obj['id'], obj_groups=obj['category'],
                         graspable=True,
                         washable=OBJ_CATEGORIES[obj['category']].get('washable', False),
                         placement=(dict(ensure_valid_placement=False, ensure_object_boundary_in_range=False)
                                    if obj['id'] in floor_names else dict(fixture=self.program_fixtures[obj['startFixture']],
                                        size=(0.50, 0.40), pos=(0.0, 0.0))))
                    for obj in sorted(program['objects'], key=lambda o: o['id'] in floor_names)]

        def sample_object(self, *args, **kwargs):
            # The program expresses placement, not heating/washing/freezing.
            # create_obj infers these process filters from the container alone.
            # Keep category, graspability, model registry and size admission.
            for key in ('washable', 'microwavable', 'fridgable', 'freezable', 'dishwashable', 'cookable'):
                kwargs[key] = None
            return super().sample_object(*args, **kwargs)

        def _setup_scene(self):
            # Kitchen calls this BEFORE adjusting sliding regions, placing and
            # settling objects. Opening after reset leaves drawer objects behind.
            self._set_program_initial_fixture_states()
            if floor_names and not self.deterministic_reset:
                place_floor_objects(self, floor_names)
            self.program_monitor.reset()
            self._program_door_joint_positions = {}
            self._program_door_states = {}
            self._program_door_events = set()
            self._program_door_geom_ids = {}
            self._program_robot_geom_ids = {}

        def _set_program_initial_fixture_states(self):
            for spec in program['fixtures']:
                if spec['initialState'] != 'default':
                    fixture = self.program_fixtures[spec['id']]
                    try:
                        if spec['type'] == 'sink':
                            fixture.set_handle_state(env=self, rng=self.rng, mode=spec['initialState'])
                            fixture.update_state(env=self)
                        else:
                            set_fixture_state(fixture, self, spec['initialState'], spec['type'])
                    except (NotImplementedError, AttributeError) as error:
                        raise ValueError('TASK_PROGRAM_DOOR_API_UNAVAILABLE: ' + spec['id'] + ' (' + fixture.name + ')') from error
            self.sim.forward()

        def reset(self, *args, **kwargs):
            result = super().reset(*args, **kwargs)
            if floor_names and not self.deterministic_reset:
                self.sim.forward()
                floors = floor_collision_geoms(self)
                for name in floor_names:
                    if not floor_support(self, name, floors):
                        raise ValueError('TASK_PROGRAM_INITIAL_FLOOR_CONTACT_INVALID: ' + name)
            self.program_monitor.reset()
            self._program_door_joint_positions = {}
            self._program_door_states = {}
            self._program_door_events = set()
            self._program_door_geom_ids = {}
            self._program_robot_geom_ids = {}
            self._observe_program_door_interactions()
            return result

        def get_ep_meta(self):
            result = Kitchen.get_ep_meta(self)
            result['lang'] = program['name']
            result['synrealTaskProgram'] = program
            return result

        def _program_predicate(self, p):
            op = p['op']
            if op in ('opened_by', 'closed_by'):
                return (p['fixture'], p['robot'], op) in self._program_door_events
            if op in ('open', 'closed'):
                fixture = self.program_fixtures[p['fixture']]
                return bool(fixture_state_matches(fixture, self, op, self.program_fixture_specs[p['fixture']]['type']))
            if op in ('water_on', 'water_off'):
                return fixture_water_state(self.program_fixtures[p['fixture']], self) == (op == 'water_on')
            if op in ('inside', 'outside'):
                return object_inside_fixture(self, p['object'], self.program_fixtures[p['fixture']],
                                             self.program_fixture_specs[p['fixture']]['type'], outside=op == 'outside')
            if op == 'on':
                return bool(OU.check_obj_fixture_contact(self, p['object'], self.program_fixtures[p['fixture']]))
            index = next(i for i, r in enumerate(program['robots']) if r['id'] == p['robot'])
            robot = self.robots[index]
            held = bool(self._check_grasp(robot.gripper['right'], self.objects[p['object']].contact_geoms))
            if op == 'grasped':
                return held
            return not held

        def _observe_program_door_interactions(self):
            for spec in program['fixtures']:
                if spec['type'] not in ('drawer', 'cabinet', 'fridge', 'microwave'):
                    continue
                fixture_id = spec['id']
                fixture = self.program_fixtures[fixture_id]
                current_state = fixture_state_snapshot(fixture, self, spec['type'])
                current_positions = None
                contacting_robots = []
                for index, robot in enumerate(self.robots):
                    if fixture_id not in self._program_door_geom_ids:
                        self._program_door_geom_ids[fixture_id] = fixture_door_geom_ids(self, fixture)
                    if index not in self._program_robot_geom_ids:
                        self._program_robot_geom_ids[index] = robot_geom_ids(self, robot)
                    positions, contacted = fixture_door_motion(self, fixture,
                        self._program_robot_geom_ids[index], self._program_door_geom_ids[fixture_id])
                    current_positions = positions
                    if contacted:
                        contacting_robots.append(index)
                if current_positions is None:
                    current_positions, _ = fixture_door_motion(self, fixture, set(), self._program_door_geom_ids.get(fixture_id, set()))
                previous_positions = self._program_door_joint_positions.get(fixture_id)
                previous_state = self._program_door_states.get(fixture_id)
                moved = previous_positions is not None and any(
                    abs(current_positions[name] - previous_positions[name]) > 1e-6 for name in current_positions)
                event = door_motion_event(previous_state or {}, current_state, moved, bool(contacting_robots))
                actor = exclusive_contact_robot(contacting_robots)
                if event and actor is not None:
                    self._program_door_events.add((fixture_id, program['robots'][actor]['id'], event))
                self._program_door_joint_positions[fixture_id] = current_positions
                self._program_door_states[fixture_id] = current_state

        def _check_success(self):
            self._observe_program_door_interactions()
            previous_stage = self.program_monitor.stage
            success = self.program_monitor.observe(self._program_predicate, float(self.sim.data.time))
            if self.program_monitor.stage > previous_stage:
                # Door attribution is an event for the current ordered stage,
                # not a permanent fact that can satisfy a later repeated action.
                self._program_door_events.clear()
            return success

    if len(program['robots']) == 1:
        return SynRealAuthoredTask

    from nativeTwoRobotHandoff import install_two_robot_kitchen_compatibility

    class SynRealAuthoredMultiRobotTask(SynRealAuthoredTask):
        def __init__(self, *args, **kwargs):
            self._program_initializing = True
            restore = install_two_robot_kitchen_compatibility()
            try:
                super().__init__(*args, **kwargs)
            finally:
                restore()
                self._program_initializing = False

        def reset(self, *args, **kwargs):
            if getattr(self, '_program_initializing', False):
                return super().reset(*args, **kwargs)
            restore = install_two_robot_kitchen_compatibility()
            try:
                return super().reset(*args, **kwargs)
            finally:
                restore()

    return SynRealAuthoredMultiRobotTask


def compiled_program_source(program):
    encoded = json.dumps(program, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return ('"""Generated by the SynReal task-program compiler; policy execution unverified."""\n'
            'import json\nfrom nativeTaskProgram import register_program_environment\n'
            'PROGRAM = json.loads(' + repr(encoded) + ')\n'
            'def build_task_class(installed_base):\n    return register_program_environment(installed_base, PROGRAM)\n')


def measure_program(env, program, sources):
    validate_program(program)
    if len(env.robots) != len(program['robots']) or set(env.objects) != {o['id'] for o in program['objects']}:
        raise ValueError('TASK_PROGRAM_MEMBERSHIP_CHANGED')
    components = {(c['kind'], c['instance']): c for c in sources['components']}
    files = {f['path']: f for f in sources['files']}
    objects = []
    for spec in program['objects']:
        component = components[('object', spec['id'])]
        if component['category'] != spec['category']:
            raise ValueError('TASK_PROGRAM_CATEGORY_CHANGED')
        extra = {}
        if floor_start_enabled(program) and spec['startFixture'] == 'floor':
            support = floor_support(env, spec['id'], floor_collision_geoms(env))
            if not support or components.get(('fixture', support['instance']), {}).get('nativeClass') != 'robocasa.models.fixtures.others.Floor':
                raise ValueError('TASK_PROGRAM_INITIAL_FLOOR_CONTACT_INVALID: ' + spec['id'])
            extra['floorSupport'] = support
        else:
            fixture_spec = next(f for f in program['fixtures'] if f['id'] == spec['startFixture'])
            op = 'on' if fixture_spec['type'] == 'counter' else 'inside'
            if not env._program_predicate(dict(op=op, object=spec['id'], fixture=spec['startFixture'])):
                raise ValueError('TASK_PROGRAM_INITIAL_PLACEMENT_INVALID: ' + spec['id'] + ' -> ' + spec['startFixture'])
        objects.append(dict(id=spec['id'], category=component['category'], modelPath=component['modelPath'],
                            sourceSha256=files[component['modelPath']]['sha256'],
                            startFixture=spec['startFixture'], initialPlacement=True, **extra))
    fixtures = []
    for spec in program['fixtures']:
        fixture = env.program_fixtures[spec['id']]
        if ('fixture', fixture.name) not in components:
            raise ValueError('TASK_PROGRAM_FIXTURE_SOURCE_MISSING')
        initial_op = 'water_' + spec['initialState'] if spec['type'] == 'sink' else spec['initialState']
        if spec['initialState'] != 'default' and not env._program_predicate(dict(op=initial_op, fixture=spec['id'])):
            raise ValueError('TASK_PROGRAM_INITIAL_DOOR_STATE_INVALID: ' + spec['id'])
        fixtures.append(dict(id=spec['id'], type=spec['type'], instance=fixture.name,
                             initialState=spec['initialState'], initialStateVerified=True))
        if spec['type'] == 'sink' and spec['initialState'] != 'default':
            fixtures[-1].update(waterState=fixture_water_state(fixture, env), waterJoint=fixture.naming_prefix + 'handle_joint')
    # Evaluate EVERY bound predicate to detect unsupported native methods before
    # publication, including future stages that short-circuit at reset.
    predicates = [p for s in program['stages'] for p in s['all']] + program['final']
    observations = [bool(env._program_predicate(p)) for p in predicates]
    initial_success = bool(env._check_success())
    if initial_success or env.program_monitor.stage != 0:
        raise ValueError('TASK_PROGRAM_INITIAL_GOAL_ALREADY_SATISFIED')
    compiled = compiled_program_source(program)
    compile(compiled, 'task-program.py', 'exec')
    artifact_json = json.dumps(program, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return dict(schemaVersion='synreal-task-program-evidence/3', program=program, programDigest=task_program_digest(program),
                capabilities=CAPABILITIES,
                capabilitiesDigest=task_program_digest(CAPABILITIES),
                capabilitiesSha256=hashlib.sha256(CAPABILITIES_PATH.read_bytes()).hexdigest(),
                objects=objects, fixtures=fixtures, initialObservations=observations, initialSuccess=False, initialStage=0,
                runtimeSha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                twoRobotRuntimeSha256=(hashlib.sha256(Path(__file__).with_name('nativeTwoRobotHandoff.py').read_bytes()).hexdigest()
                                       if len(program['robots']) == 2 else None),
                programArtifactSha256=hashlib.sha256(artifact_json.encode('utf-8')).hexdigest(),
                compiledSha256=hashlib.sha256(compiled.encode()).hexdigest(), monitorCases=monitor_cases(program),
                validation=dict(nativeBindings='passed', monitorCases='passed', physicalFeasibility='not_performed'),
                executionValidation='not_performed')
