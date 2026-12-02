#!/usr/bin/env python3
"""Construct an indexed official task once; no step, success or policy evaluation."""
import argparse
from contextlib import ExitStack
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
import shutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server/taskComposition'))
sys.path.insert(0, str(ROOT / 'server/training/remote'))
from nativeSceneComposition import verify_scene_composition
from nativeSceneSnapshot import model_contract, json_value, digest
from nativeVariantSources import collect_installed_variant_sources
from nativeConstructionTargets import measure_construction_targets
from nativeSceneAdaptation import verify_scene_adaptation
from nativeCupsToSink import register_cups_environment, measure_cup_goal
from nativeTwoRobotHandoff import register_handoff_environment, measure_handoff_goal, install_two_robot_kitchen_compatibility
from nativeTaskProgram import register_program_environment, measure_program, compiled_program_source
from nativeModelIO import save_compressed_model
from probe_task_composition_runtime import xml_overlay
from export_robocasa365_task import simulator_state, materialize_resolved_package
from robocasa_environment_to_glb import write_projection


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False), encoding='utf8')


def construct(request, output):
    started = time.monotonic()
    timings = {}
    def mark(name):
        nonlocal started
        now = time.monotonic()
        timings[name] = round(now - started, 3)
        started = now
    import mujoco
    import numpy as np
    import robocasa
    import robosuite
    from robosuite.controllers import load_composite_controller_config
    from robocasa.environments.kitchen.kitchen import REGISTERED_KITCHEN_ENVS
    from robocasa.models.scenes import scene_registry
    from nativeObjectRegistries import installed_object_registries, selected_object_registries
    mark('runtime_import_seconds')

    c, task = request['construction'], request['template']
    adaptation = request.get('sceneAdaptation')
    object_goal = c.get('objectGoal')
    team_goal = c.get('teamGoal')
    task_program = c.get('taskProgram')
    if adaptation and (object_goal or team_goal or task_program):
        raise ValueError('Object goal cannot be combined with scene adaptation.')
    if sum(bool(v) for v in (object_goal, team_goal, task_program)) > 1:
        raise ValueError('Object and cooperative goals cannot be combined.')
    native = REGISTERED_KITCHEN_ENVS[c['taskClass']]
    if (native.__name__ != task['name'] or native.__module__ != task['module']
            or not native.__module__.startswith('robocasa.environments.kitchen.')
            or hashlib.sha256(Path(inspect.getfile(native)).read_bytes()).hexdigest() != task['fileSha256']
            or c['robot'] != 'PandaOmron' or c['constructionMode'] != 'explicit_layout_style'):
        raise ValueError('Installed official task identity changed.')
    for name, expected in task['methods'].items():
        owner = next((base for base in native.__mro__ if name in base.__dict__), None)
        if (owner is None or owner.__module__ + '.' + owner.__name__ != expected['owner']
                or hashlib.sha256(inspect.getsource(owner.__dict__[name]).encode()).hexdigest() != expected['sha256']):
            raise ValueError('Installed official task method changed: ' + name)
    verify_scene_composition(request['scene'], c)
    output = Path(output)
    output.mkdir(exist_ok=False)
    constructor = dict(env_name=c['taskClass'], robots=c['robot'],
        controller_configs=load_composite_controller_config(robot=c['robot']), seed=c['seed'],
        layout_and_style_ids=[[c['layoutId'], c['styleId']]], obj_instance_split='pretrain',
        obj_registries=installed_object_registries(), has_renderer=False, has_offscreen_renderer=False,
        use_camera_obs=False, use_object_obs=True, control_freq=20, horizon=100, ignore_done=False)
    if task_program:
        if c['taskClass'] != 'PickPlaceCounterToSink' or c.get('robotCount') != len(task_program['robots']):
            raise ValueError('TASK_PROGRAM_CONSTRUCTION_INVALID')
        constructor.pop('env_name')
        constructor['robots'] = ['PandaOmron'] * c['robotCount']
        team_task_class = register_program_environment(native, task_program)
    elif object_goal:
        constructor['env_name'] = register_cups_environment(native, object_goal)
    elif team_goal:
        if c['taskClass'] != 'PickPlaceCounterToSink' or c.get('robotCount') != 2:
            raise ValueError('TWO_ROBOT_HANDOFF_CONSTRUCTION_INVALID')
        constructor.pop('env_name')
        constructor['robots'] = ['PandaOmron', 'PandaOmron']
        team_task_class = register_handoff_environment(native, team_goal)
    if adaptation:
        replacement = adaptation.get('replacement') or {}
        source_path = replacement.get('sourcePath', '')
        prefix = 'robocasa/models/assets/objects/'
        if not source_path.startswith(prefix) or any(part in ('', '.', '..') for part in source_path.split('/')):
            raise ValueError('ADAPTATION_REPLACEMENT_PATH_INVALID')
        asset_root = Path(robocasa.models.assets_root).resolve(strict=True)
        object_path = (asset_root / source_path.removeprefix('robocasa/models/assets/')).resolve(strict=True)
        if not object_path.is_relative_to(asset_root / 'objects') or object_path.name != 'model.xml':
            raise ValueError('ADAPTATION_REPLACEMENT_OUTSIDE_ASSETS')
        registry_path = replacement.get('registryPath', '')
        if (not registry_path or Path(registry_path).resolve(strict=True) != object_path
                or replacement.get('registry') not in selected_object_registries([object_path])):
            raise ValueError('ADAPTATION_REPLACEMENT_REGISTRY_MISMATCH')
        # RoboCasa's exact-model sampler compares this value to registry strings,
        # so preserve the registered path spelling while separately verifying its
        # canonical target and catalog digest above.
        constructor.update(obj_groups=registry_path, obj_registries=selected_object_registries([object_path]))
    with ExitStack() as stack:
        if team_goal:
            stack.callback(install_two_robot_kitchen_compatibility())
        stack.enter_context(xml_overlay(Path(robocasa.models.assets_root).resolve()))
        env = team_task_class(**constructor) if team_goal or task_program else robosuite.make(**constructor)
        try:
            env.reset()
            env.sim.forward()
            adaptation = verify_scene_adaptation(env, request.get('sceneAdaptation'))
            if adaptation:
                write_json(output / 'scene-adaptation.json', json_value(adaptation))
            if (env.layout_id, env.style_id) != (c['layoutId'], c['styleId']):
                raise ValueError('Official constructor did not retain the selected layout/style.')
            mark('environment_reset_seconds')
            state = simulator_state(env)
            if not all(np.isfinite(np.asarray(state[k])).all() for k in state):
                raise ValueError('Initial simulator state is not finite.')
            # Some official goals need no movable objects. Empty official object
            # selections are valid here; legacy pinned consumers stay unchanged.
            snapshot = {'schemaVersion': 'task-composition-native-source/1', 'construction': c,
                'website': request['scene'], 'episode': json_value(env.get_ep_meta()), 'modelContract': model_contract(env),
                'fixturePlacements': {name: {'position': json_value(pos), 'quaternionWxyz': json_value(quat)}
                    for name, (pos, quat, fixture) in env.fxtr_placements.items()}, 'correspondence': None}
            snapshot['episode'].setdefault('object_cfgs', [])
            sources = collect_installed_variant_sources(env, snapshot, native)
            registry = Path(scene_registry.__file__)
            sources['files'].append({'path': 'robocasa/models/scenes/scene_registry.py',
                'sha256': hashlib.sha256(registry.read_bytes()).hexdigest(), 'byteSize': registry.stat().st_size})
            sources['files'].sort(key=lambda row: row['path'])
            sources['filesDigest'] = digest(sources['files'])
            targets = (dict(schemaVersion='robocasa-construction-targets/1', taskClass=c['taskClass'],
                            methodScope='synreal-task-program/1', targets=[]) if task_program
                       else measure_construction_targets(env, native, sources))
            if task_program:
                goal_evidence = measure_program(env, task_program, sources)
                write_json(output / 'task-goal.json', goal_evidence)
                shutil.copyfile(ROOT / 'server/taskComposition/nativeTaskProgram.py', output / 'task-goal-runtime.py')
                shutil.copyfile(ROOT / 'server/taskComposition/nativeTaskProgram.py', output / 'nativeTaskProgram.py')
                shutil.copyfile(ROOT / 'server/taskComposition/taskProgramCapabilities.json', output / 'taskProgramCapabilities.json')
                if c['robotCount'] == 2:
                    shutil.copyfile(ROOT / 'server/taskComposition/nativeTwoRobotHandoff.py', output / 'nativeTwoRobotHandoff.py')
                (output / 'task-program.py').write_bytes(compiled_program_source(task_program).encode())
                write_json(output / 'task-program.json', task_program)
            elif object_goal:
                goal_evidence = measure_cup_goal(env, object_goal, sources)
                write_json(output / 'task-goal.json', goal_evidence)
                shutil.copyfile(ROOT / 'server/taskComposition/nativeCupsToSink.py', output / 'task-goal-runtime.py')
                targets['methodScope'] = 'synreal-cups-to-sink-goal/1'
                targets['targets'] = [dict(kind='object', category=o['category'], instance=o['name'],
                    modelPath=o['modelPath'], sourceSha256=o['sourceSha256'],
                    bindings=[dict(kind='success_object_name', name=o['name'])]) for o in goal_evidence['objects']]
            elif team_goal:
                goal_evidence = measure_handoff_goal(env, team_goal, sources)
                write_json(output / 'task-goal.json', goal_evidence)
                shutil.copyfile(ROOT / 'server/taskComposition/nativeTwoRobotHandoff.py', output / 'task-goal-runtime.py')
                targets['methodScope'] = 'synreal-two-robot-handoff/1'
                targets['targets'] = [dict(kind='object', category=goal_evidence['object']['category'], instance='obj',
                    modelPath=goal_evidence['object']['modelPath'], sourceSha256=goal_evidence['object']['sourceSha256'],
                    bindings=[dict(kind='success_object_name', name='obj'), dict(kind='team_role', name='giver'),
                              dict(kind='team_role', name='receiver')])]
            write_json(output / 'targets.json', targets)
            materialize_resolved_package(env.sim.model.get_xml(), output)
            mark('source_and_package_seconds')
            model_storage = save_compressed_model(env.sim.model._model, output, mujoco, np, compresslevel=3, prefer_fast=True)
            model_storage.setdefault('compressionLevel', 3)
            mark('model_save_and_compression_seconds')
            write_json(output / 'initial-state.json', state)
            write_json(output / 'configuration.json', {**request, 'constructor': json_value(constructor)})
            write_json(output / 'source-snapshot.json', snapshot)
            write_json(output / 'sources.json', sources)
            preview_encoding = {}
            write_projection(env.sim.model._model, env.sim.data._data, output / 'resolved_package/model.xml',
                {'selection': {'mode': 'task-reset'}}, {}, digest(c),
                str(output / 'preview.glb'), str(output / 'preview.json'),
                shared_cache=True, cache_stats=preview_encoding)
            mark('preview_and_metadata_seconds')
            result = {'schemaVersion': 'robocasa-task-construction/1', 'status': 'constructed',
                'executionValidation': 'not_performed', 'policyExecuted': False, 'stepCount': 0,
                'runtime': {'mujocoVersion': mujoco.__version__, 'robocasaVersion': robocasa.__version__, 'robosuiteVersion': robosuite.__version__},
                'configuration': c, 'stateDigest': digest(state), 'modelContractDigest': sources['modelContractDigest'],
                'timings': timings, 'modelStorage': model_storage, 'previewEncoding': preview_encoding}
            write_json(output / 'construction.json', result)
            return result
        finally:
            env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print('OFFICIAL_TASK_CONSTRUCTED ' + json.dumps(construct(json.loads(Path(args.request).read_text()), args.output)), flush=True)
