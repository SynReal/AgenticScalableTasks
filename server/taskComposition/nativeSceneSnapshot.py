"""Pinned internal source episode and native model contract for composition.

The snapshot is worker-owned. Model/browser requests may select a catalog version
but may not supply snapshot paths or certify their own scene correspondence.
"""
import copy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def json_value(value):
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def model_contract(env):
    """Independent compiled-body physics and geometry (no transient qpos)."""
    model = env.sim.model
    def names(count, lookup, kind):
        original = [lookup(i) for i in range(count)]
        used = {name for name in original if name}
        result = []
        for i, name in enumerate(original):
            if not name:
                name = f'unnamed:{kind}:{i}'
                while name in used:
                    name = '_' + name
                used.add(name)
            result.append(name)
        return result
    body_names = names(model.nbody, model.body_id2name, 'body')
    joint_names = names(model.njnt, model.joint_id2name, 'joint')
    bodies = {}
    for index in range(model.nbody):
        name = body_names[index]
        bodies[name] = {field: json_value(getattr(model, 'body_' + field)[index])
            for field in ('pos', 'quat', 'mass', 'ipos', 'iquat', 'inertia')}
        parent = int(model.body_parentid[index])
        bodies[name]['parent'] = body_names[parent] if index else None
    joints = {}
    for index in range(model.njnt):
        name = joint_names[index]
        joints[name] = {field: json_value(getattr(model, 'jnt_' + field)[index])
            for field in ('type', 'pos', 'axis', 'limited', 'range', 'stiffness')}
        joints[name]['body'] = body_names[int(model.jnt_bodyid[index])]
    geoms = {}
    for index in range(model.ngeom):
        name = model.geom_id2name(index)
        if not name:
            name = f'unnamed:{model.body_id2name(int(model.geom_bodyid[index]))}:{index}'
        geoms[name] = {field: json_value(getattr(model, 'geom_' + field)[index])
            for field in ('type', 'size', 'pos', 'quat', 'contype', 'conaffinity', 'friction', 'solref', 'solimp', 'group', 'rgba')}
        geoms[name]['body'] = body_names[int(model.geom_bodyid[index])]
    # Resolve actual bytes; raw get_xml() file paths are host-dependent.
    files = []
    xml = ET.fromstring(model.get_xml())
    for element in xml.iter():
        if element.get('file'):
            path = Path(element.get('file')).resolve(strict=True)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            files.append({'name': element.get('name'), 'type': element.tag, 'sha256': sha})
    return {'bodies': bodies, 'joints': joints, 'geoms': geoms,
            'files': sorted(files, key=lambda item: (item['type'], item['name'] or ''))}


def capture_scene_snapshot(env, construction, website):
    episode = json_value(env.get_ep_meta())
    if not episode.get('object_cfgs') or not episode.get('fixture_refs'):
        raise ValueError('Source episode lacks native object or fixture selections.')
    return {'schemaVersion': 'task-composition-native-source/1', 'construction': copy.deepcopy(construction),
        'website': copy.deepcopy(website), 'episode': episode, 'modelContract': model_contract(env),
        'fixturePlacements': {name: {'position': json_value(pos), 'quaternionWxyz': json_value(quat)}
            for name, (pos, quat, fixture) in env.fxtr_placements.items()},
        'correspondence': None}


def load_scene_snapshot(path, sha256, config):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError('Source scene snapshot digest differs.')
    snapshot = json.loads(raw)
    if snapshot.get('schemaVersion') != 'task-composition-native-source/1':
        raise ValueError('Unsupported source scene snapshot.')
    proof = snapshot.get('correspondence') or {}
    if (proof.get('status') != 'passed' or proof.get('scope') != 'whole-scene-display-and-mechanical-correspondence'
            or proof.get('originalSha256') != snapshot['website']['renderSha256']):
        raise ValueError('Source scene correspondence has not been verified.')
    robot_proof = snapshot.get('robotCorrespondence') or {}
    if (robot_proof.get('status') != 'passed' or robot_proof.get('scope') != 'robot-local-geometry-material-and-recorded-joints'
            or robot_proof.get('robotRenderSha256') != snapshot.get('websiteRobot', {}).get('renderSha256')
            or robot_proof.get('sceneRenderSha256') != snapshot['website']['renderSha256']):
        raise ValueError('Selected robot correspondence has not been verified.')
    source = snapshot['construction']
    for key in ('layoutId', 'styleId', 'robot'):
        if source.get(key) != config[key]:
            raise ValueError('Source scene differs from selected ' + key)
    allowed = {('CloseDrawer', 'OpenDrawer'), ('OpenDrawer', 'CloseDrawer')}
    if source['taskClass'] != config['taskClass'] and (source['taskClass'], config['taskClass']) not in allowed:
        raise ValueError('Source scene task structure is unsupported.')
    if snapshot['episode']['fixture_refs'] != config['fixtureRefs']:
        raise ValueError('Pinned source fixture role differs.')
    return snapshot


def verify_static_model(env, snapshot, replaced_prefix=None):
    actual, expected = model_contract(env), snapshot['modelContract']
    excluded_bodies = {name for name in expected['bodies'] if replaced_prefix and name.startswith(replaced_prefix)}
    excluded_bodies.update(name for name in actual['bodies'] if replaced_prefix and name.startswith(replaced_prefix))
    counts = {}
    for kind in ('bodies', 'joints', 'geoms'):
        def included(name, value):
            return name not in excluded_bodies if kind == 'bodies' else value['body'] not in excluded_bodies
        old = {k: v for k, v in expected[kind].items() if included(k, v)}
        new = {k: v for k, v in actual[kind].items() if included(k, v)}
        if old.keys() != new.keys():
            raise ValueError('Native source ' + kind + ' membership differs.')
        for name, value in old.items():
            for field, want in value.items():
                got = new[name][field]
                if isinstance(want, (str, type(None))):
                    matches = want == got
                else:
                    matches = np.shape(want) == np.shape(got) and np.allclose(want, got, atol=1e-9, rtol=0)
                if not matches:
                    raise ValueError(f'Native source {kind}/{name}/{field} differs.')
        counts[kind] = len(old)
    def retained(files):
        return [item for item in files if not replaced_prefix or not (item['name'] or '').startswith(replaced_prefix)]
    if retained(actual['files']) != retained(expected['files']):
        raise ValueError('Native source dependency bytes differ.')
    return {'status': 'passed', 'verified': counts, 'replacedNativePrefix': replaced_prefix,
            'modelContractDigest': digest(actual)}
