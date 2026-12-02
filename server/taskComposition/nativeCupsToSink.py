"""Versioned local extension of RoboCasa's source-verified counter-to-sink task.

The upstream class and installed assets are never edited. Retain this module
with the package so the multi-object goal can be inspected and reconstructed.
"""
import hashlib
from pathlib import Path


def validate_goal(goal):
    if (not isinstance(goal, dict) or set(goal) != {'type', 'objectCount'}
            or goal['type'] != 'cups_to_sink' or type(goal['objectCount']) is not int
            or not 1 <= goal['objectCount'] <= 3):
        raise ValueError('CUPS_TO_SINK_GOAL_INVALID')
    return tuple('cup_' + str(i + 1) for i in range(goal['objectCount']))


def all_cups_in_sink(env, names):
    from robocasa.utils import object_utils as OU
    return bool(names) and all(
        OU.obj_inside_of(env, name, env.sink, partial_check=False, th=0.0)
        and OU.gripper_obj_far(env, name) for name in names)


def register_cups_environment(native, goal):
    names = validate_goal(goal)
    if native.__name__ != 'PickPlaceCounterToSink':
        raise ValueError('CUPS_TO_SINK_BASE_INVALID')
    from robocasa.environments.kitchen.kitchen import Kitchen

    class SynRealCupsToSink(native):
        def _get_obj_cfgs(self):
            # Keep the official sink-adjacent counter placement and its native
            # collision-aware sampler. No extra distractor cups or sink clutter.
            return [dict(name=name, obj_groups='cup', graspable=True, washable=True,
                max_size=(0.09, 0.09, 0.12),
                placement=dict(fixture=self.counter,
                    sample_region_kwargs=dict(ref=self.sink, loc='left_right'),
                    size=(0.40, 0.40), pos=('ref', -1.0))) for name in names]

        def get_ep_meta(self):
            meta = Kitchen.get_ep_meta(self)
            meta['lang'] = f'Place all {len(names)} drinking cups from the counter into the sink and release them.'
            meta['synrealObjectGoal'] = dict(goal)
            return meta

        def _check_success(self):
            return all_cups_in_sink(self, names)

    return SynRealCupsToSink.__name__


def measure_cup_goal(env, goal, sources):
    names = validate_goal(goal)
    if set(env.objects) != set(names) or {c['name'] for c in env.object_cfgs} != set(names):
        raise ValueError('CUPS_TO_SINK_MEMBERSHIP_CHANGED')
    files = {f['path']: f for f in sources['files']}
    def reference(name, kind):
        matches = [c for c in sources['components'] if c['instance'] == name and c['kind'] == kind]
        if len(matches) != 1:
            raise ValueError('CUPS_TO_SINK_SOURCE_UNBOUND')
        c = matches[0]
        return dict(name=name, modelPath=c['modelPath'], sourceSha256=files[c['modelPath']]['sha256'],
                    **({'category': c['category']} if kind == 'object' else {}))
    objects = [reference(name, 'object') for name in names]
    if any(o['category'] not in ('cup', 'glass_cup') for o in objects):
        raise ValueError('CUPS_TO_SINK_CATEGORY_CHANGED')
    from robocasa.utils import object_utils as OU
    if any(OU.obj_inside_of(env, name, env.sink, partial_check=True) for name in names):
        raise ValueError('CUPS_TO_SINK_ALREADY_IN_SINK')
    initial_success = bool(env._check_success())
    if initial_success:
        raise ValueError('CUPS_TO_SINK_ALREADY_SUCCESSFUL')
    return dict(schemaVersion='robocasa-cups-to-sink-goal/1', objectCount=len(names), objects=objects,
                destination=reference(env.sink.name, 'fixture'),
                successRule='all_cups_inside_sink_and_gripper_released', initialSuccess=initial_success,
                runtimeSha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                executionValidation='not_performed')
