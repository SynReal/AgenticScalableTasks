"""Runtime extension for a source-verified two-robot counter-to-sink handoff."""
import hashlib
import inspect
from pathlib import Path
import textwrap


def validate_goal(goal):
    if (not isinstance(goal, dict) or set(goal) != {'type', 'objectCount'}
            or goal['type'] != 'two_robot_handoff_to_sink' or type(goal['objectCount']) is not int
            or goal['objectCount'] != 1):
        raise ValueError('TWO_ROBOT_HANDOFF_GOAL_INVALID')
    return goal


def install_two_robot_kitchen_compatibility():
    """Adapt only the verified installed Kitchen constructor and base placement call."""
    from robocasa.environments.kitchen import kitchen
    from robocasa.utils import env_utils
    from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
    import numpy as np
    from robosuite.utils import transform_utils as T

    original_init = kitchen.Kitchen.__init__
    source = inspect.getsource(original_init)
    if source.count('assert len(robots) == 1') != 1 or source.count('super().__init__(') != 1:
        raise ValueError('TWO_ROBOT_KITCHEN_SOURCE_UNREVIEWED')
    adapted = source.replace('assert len(robots) == 1', 'assert len(robots) >= 1')
    adapted = adapted.replace('super().__init__(', 'ManipulationEnv.__init__(self,')
    namespace = dict(original_init.__globals__)
    namespace['ManipulationEnv'] = ManipulationEnv
    exec(compile(textwrap.dedent(adapted), inspect.getsourcefile(original_init), 'exec'), namespace)
    kitchen.Kitchen.__init__ = namespace['__init__']

    original_set_base = env_utils.set_robot_base

    def set_indexed_mobile_base(env, index, global_pos, anchor_ori):
        inverse = T.matrix_inverse(T.euler2mat(anchor_ori))
        local = np.matmul(inverse, global_pos)
        undo = np.matmul(inverse, [-10.0 - index, -10.0, 0.0])
        x_name = f'mobilebase{index}_joint_mobile_forward'
        y_name = f'mobilebase{index}_joint_mobile_side'
        if (env.sim.model.jnt_axis[env.sim.model.joint_name2id(x_name)] == np.array([0, 1, 0])).all():
            x_name, y_name = y_name, x_name
        env.sim.data.qpos[env.sim.model.get_joint_qpos_addr(x_name)] = undo[0] + local[0]
        env.sim.data.qpos[env.sim.model.get_joint_qpos_addr(y_name)] = undo[1] + local[1]

    def set_team_base(env, anchor_pos, anchor_ori, rot_dev, pos_dev_x, pos_dev_y):
        all_robots = env.robots
        env.robots = all_robots[:1]
        try:
            first = original_set_base(env, anchor_pos, anchor_ori, rot_dev, pos_dev_x, pos_dev_y)
        finally:
            env.robots = all_robots

        all_robot_geoms = set()
        for robot in all_robots:
            for node in robot.robot_model.root.iter('geom'):
                if node.get('name'):
                    all_robot_geoms.add(env.sim.model.geom_name2id(node.get('name')))
        second_geoms = {env.sim.model.geom_name2id(node.get('name'))
            for node in all_robots[1].robot_model.root.iter('geom') if node.get('name')}
        yaw_name = 'mobilebase1_joint_mobile_yaw'
        yaw_addr = env.sim.model.get_joint_qpos_addr(yaw_name)
        for radius in (0.9, 1.1, 1.3, 1.5, 1.7):
            for angle in np.linspace(0, 2 * np.pi, 36, endpoint=False):
                candidate = first + np.array([radius * np.cos(angle), radius * np.sin(angle), 0.0])
                set_indexed_mobile_base(env, 1, candidate, anchor_ori)
                env.sim.data.qpos[yaw_addr] = float(np.arctan2(first[1] - candidate[1], first[0] - candidate[0]) - anchor_ori[2])
                env.sim.forward()
                collision = False
                for contact_i in range(env.sim.data.ncon):
                    contact = env.sim.data.contact[contact_i]
                    a, b = contact.geom1, contact.geom2
                    if ((a in second_geoms and b not in all_robot_geoms)
                            or (b in second_geoms and a not in all_robot_geoms)
                            or (a in second_geoms and b in all_robot_geoms - second_geoms)
                            or (b in second_geoms and a in all_robot_geoms - second_geoms)):
                        collision = True
                        break
                if not collision:
                    return first
        raise RuntimeError('TWO_ROBOT_PLACEMENT_COLLISION')

    env_utils.set_robot_base = set_team_base

    def restore():
        kitchen.Kitchen.__init__ = original_init
        env_utils.set_robot_base = original_set_base

    return restore


def register_handoff_environment(native, goal):
    validate_goal(goal)
    if native.__name__ != 'PickPlaceCounterToSink':
        raise ValueError('TWO_ROBOT_HANDOFF_BASE_INVALID')

    from robocasa.environments.kitchen.kitchen import Kitchen
    from robocasa.utils import object_utils as OU
    import numpy as np

    class SynRealTwoRobotHandoffToSink(native):
        def _setup_model(self):
            for robot in self.robots[1:]:
                for body in robot.robot_model.worldbody.iter('body'):
                    if body.get('name') == 'manipulator_mount':
                        body.set('name', f'robot{robot.robot_model.idn}_manipulator_mount')
            super()._setup_model()

        def _load_model(self, *args, **kwargs):
            super()._load_model(*args, **kwargs)
            for index, robot in enumerate(self.robots[1:], start=1):
                robot.robot_model.set_base_xpos([10.0 + index, 10.0, self.init_robot_base_pos_anchor[2]])
                robot.robot_model.set_base_ori(self.init_robot_base_ori_anchor)

        def _get_obj_cfgs(self):
            return [dict(name='obj', obj_groups='cup', graspable=True, washable=True,
                max_size=(0.09, 0.09, 0.12), placement=dict(fixture=self.counter,
                    sample_region_kwargs=dict(ref=self.sink, loc='left_right'),
                    size=(0.40, 0.40), pos=('ref', -1.0)))]

        def _setup_scene(self):
            super()._setup_scene()
            self._synreal_handoff_stage = 0

        def get_ep_meta(self):
            meta = Kitchen.get_ep_meta(self)
            meta['lang'] = 'Robot 1 hands a drinking cup to Robot 2, who places it in the sink.'
            meta['synrealTeamGoal'] = dict(goal)
            return meta

        def _robot_grasps_object(self, robot_index):
            robot = self.robots[robot_index]
            return self._check_grasp(robot.gripper['right'], self.objects['obj'].contact_geoms)

        def _robot_released_object(self, robot_index):
            robot = self.robots[robot_index]
            position = self.sim.data.body_xpos[self.obj_body_id['obj']]
            eef = self.sim.data.site_xpos[robot.eef_site_id['right']]
            return np.linalg.norm(eef - position) > 0.25

        def _check_success(self):
            giver_holds = self._robot_grasps_object(0)
            receiver_holds = self._robot_grasps_object(1)
            if self._synreal_handoff_stage == 0 and giver_holds:
                self._synreal_handoff_stage = 1
            elif self._synreal_handoff_stage == 1 and receiver_holds and not giver_holds:
                self._synreal_handoff_stage = 2
            return bool(self._synreal_handoff_stage == 2
                and OU.obj_inside_of(self, 'obj', self.sink, partial_check=False, th=0.0)
                and self._robot_released_object(0) and self._robot_released_object(1))

    return SynRealTwoRobotHandoffToSink


def measure_handoff_goal(env, goal, sources):
    validate_goal(goal)
    if len(env.robots) != 2 or any(type(r.robot_model).__name__ != 'PandaOmron' for r in env.robots):
        raise ValueError('TWO_ROBOT_HANDOFF_ROBOT_MEMBERSHIP_CHANGED')
    if set(env.objects) != {'obj'} or {c['name'] for c in env.object_cfgs} != {'obj'}:
        raise ValueError('TWO_ROBOT_HANDOFF_OBJECT_MEMBERSHIP_CHANGED')
    components = {(c['kind'], c['instance']): c for c in sources['components']}
    object_component = components.get(('object', 'obj'))
    destination = components.get(('fixture', env.sink.name))
    if not object_component or object_component['category'] not in ('cup', 'glass_cup') or not destination:
        raise ValueError('TWO_ROBOT_HANDOFF_BINDING_MISSING')
    from robocasa.utils import object_utils as OU
    if OU.obj_inside_of(env, 'obj', env.sink, partial_check=True):
        raise ValueError('TWO_ROBOT_HANDOFF_ALREADY_IN_SINK')
    initial_success = bool(env._check_success())
    if initial_success or env._synreal_handoff_stage != 0:
        raise ValueError('TWO_ROBOT_HANDOFF_ALREADY_SUCCESSFUL')
    files = {f['path']: f for f in sources['files']}
    return dict(schemaVersion='robocasa-two-robot-handoff-goal/1', objectCount=1,
        object=dict(category=object_component['category'], modelPath=object_component['modelPath'],
            sourceSha256=files[object_component['modelPath']]['sha256']),
        destination=dict(kind='fixture', instance=env.sink.name),
        robotRoles=dict(giver='robot0', receiver='robot1'),
        stages=['giver_grasps', 'receiver_takes_handoff', 'receiver_places_and_releases'],
        successRule='ordered_handoff_then_full_sink_containment_and_both_robots_released',
        initialStage=env._synreal_handoff_stage, initialSuccess=initial_success,
        runtimeSha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        executionValidation='not_performed')
