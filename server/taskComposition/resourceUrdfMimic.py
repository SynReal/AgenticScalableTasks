"""Retain source URDF scalar mimic relations as explicit native joint equalities."""
import hashlib
import math

PROFILE = {'id': 'urdf-mimic-equality/1', 'relation': 'follower = multiplier * source + offset',
           'solver': 'MuJoCo soft joint equality; original joint types and limits remain unchanged.',
           'solref': [0.002, 1.0], 'solimp': [0.9999, 0.9999, 0.001, 0.5, 2.0],
           'kinematicTolerance': 1e-9, 'dynamicTolerance': 1e-4,
           'dynamicStepsPerState': 25, 'kinematicFractions': [0.0, 0.25, 0.5, 0.75, 1.0],
           'dynamicFractions': [0.2, 0.5, 0.8], 'unboundedProbeRange': [-0.5, 0.5]}


def describe(document):
    if document.tag != 'robot':
        raise ValueError('Mimic adapter requires an original URDF.')
    nodes = document.findall('joint')
    joints = {node.get('name'): node for node in nodes}
    if len(nodes) > 2048 or len(joints) != len(nodes) or None in joints or '' in joints:
        raise ValueError('Mimic source joint identities are invalid or excessive.')
    relations, limits = {}, {}
    for name, joint in joints.items():
        kind = joint.get('type')
        if kind in ('revolute', 'prismatic'):
            limit = joint.find('limit')
            try:
                lower, upper = float(limit.get('lower')), float(limit.get('upper'))
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError('Mimic source requires explicit finite joint limits.') from error
            if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
                raise ValueError('Mimic source joint limits are invalid.')
            limits[name] = [lower, upper]
        elif kind == 'continuous':
            limits[name] = [None, None]
        mimics = joint.findall('mimic')
        if not mimics:
            continue
        if len(mimics) != 1 or set(mimics[0].attrib) - {'joint', 'multiplier', 'offset'} or len(mimics[0]):
            raise ValueError('Mimic declaration is ambiguous or has unreviewed attributes.')
        mimic = mimics[0]
        target = mimic.get('joint')
        if target not in joints or target == name:
            raise ValueError('Mimic source joint is missing or self-referencing.')
        source_type = joints[target].get('type')
        if (kind not in ('continuous', 'revolute', 'prismatic')
                or source_type not in ('continuous', 'revolute', 'prismatic')
                or (kind == 'prismatic') != (source_type == 'prismatic')):
            raise ValueError('Mimic requires scalar joints with matching length or angle units.')
        multiplier, offset = float(mimic.get('multiplier', '1')), float(mimic.get('offset', '0'))
        if not math.isfinite(multiplier) or not math.isfinite(offset):
            raise ValueError('Mimic coefficients must be finite.')
        relations[name] = {'follower': name, 'source': target, 'multiplier': multiplier, 'offset': offset,
                           'followerType': kind, 'sourceType': source_type,
                           'equalityName': 'mimic_' + hashlib.sha256(name.encode()).hexdigest()[:20]}
    if not relations or len(document.findall('.//mimic')) != len(relations):
        raise ValueError('Mimic declarations must belong to unique top-level joints.')
    flattened = {}

    def expand(name, visiting):
        if name in visiting:
            raise ValueError('Mimic relation graph contains a cycle.')
        if name in flattened:
            return flattened[name]
        if name not in relations:
            result = {'root': name, 'multiplier': 1.0, 'offset': 0.0}
        else:
            relation = relations[name]
            parent = expand(relation['source'], visiting | {name})
            result = {'root': parent['root'], 'multiplier': relation['multiplier'] * parent['multiplier'],
                      'offset': relation['multiplier'] * parent['offset'] + relation['offset']}
        if not math.isfinite(result['multiplier']) or not math.isfinite(result['offset']):
            raise ValueError('Mimic chain overflows finite scalar arithmetic.')
        flattened[name] = result
        return result

    for name in relations:
        expand(name, set())
    domains = {item['root']: [-math.inf, math.inf] for item in flattened.values()}
    for name, relation in flattened.items():
        lower, upper = limits[name]
        if lower is None:
            continue
        multiplier, offset = relation['multiplier'], relation['offset']
        if multiplier == 0:
            if not lower <= offset <= upper:
                raise ValueError('Constant mimic position conflicts with the authored limit.')
            continue
        a, b = sorted(((lower - offset) / multiplier, (upper - offset) / multiplier))
        domain = domains[relation['root']]
        domain[:] = [max(a, domain[0]), min(b, domain[1])]
        if domain[0] > domain[1]:
            raise ValueError('Mimic graph has no position satisfying all authored limits.')
    return {'profile': PROFILE, 'relations': [relations[name] for name in sorted(relations)],
            'flattened': {name: flattened[name] for name in sorted(flattened)},
            'jointLimits': {name: limits[name] for name in sorted(flattened)},
            'jointTypes': {name: joints[name].get('type') for name in sorted(flattened)},
            'rootDomains': {name: [value if math.isfinite(value) else None for value in domains[name]] for name in sorted(domains)}}


def positions(motion, fraction):
    roots = {}
    for name, (lower, upper) in motion['rootDomains'].items():
        if lower is None and upper is None:
            lower, upper = PROFILE['unboundedProbeRange']
        elif lower is None:
            lower = upper - 1.0
        elif upper is None:
            upper = lower + 1.0
        roots[name] = lower + fraction * (upper - lower)
    return {name: item['multiplier'] * roots[item['root']] + item['offset'] for name, item in motion['flattened'].items()}


def add_equalities(tree, model, motion):
    import mujoco
    import xml.etree.ElementTree as ET
    if tree.find('equality') is not None:
        raise ValueError('Mimic compilation must not overwrite existing equality declarations.')
    equality = ET.SubElement(tree, 'equality')
    for relation in motion['relations']:
        follower = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, relation['follower'])
        source = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, relation['source'])
        if min(follower, source) < 0:
            raise ValueError('Mimic source joint was lost in native compilation.')
        offset = relation['offset'] + relation['multiplier'] * model.qpos0[model.jnt_qposadr[source]] - model.qpos0[model.jnt_qposadr[follower]]
        ET.SubElement(equality, 'joint', name=relation['equalityName'], joint1=relation['follower'], joint2=relation['source'],
                      polycoef=' '.join(format(value, '.17g') for value in [offset, relation['multiplier'], 0.0, 0.0, 0.0]),
                      solref=' '.join(str(value) for value in PROFILE['solref']),
                      solimp=' '.join(str(value) for value in PROFILE['solimp']))


def verify_model(model, motion, prefix=''):
    import mujoco
    import numpy as np
    owned = [index for index in range(model.neq) if not prefix
             or (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, index) or '').startswith(prefix)]
    if motion.get('profile') != PROFILE or len(owned) != len(motion['relations']):
        raise ValueError('Native mimic profile or equality count differs.')
    for name, kind in motion['jointTypes'].items():
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + name)
        expected = mujoco.mjtJoint.mjJNT_SLIDE if kind == 'prismatic' else mujoco.mjtJoint.mjJNT_HINGE
        if (index < 0 or model.jnt_type[index] != expected or bool(model.jnt_limited[index]) != (kind != 'continuous')
                or kind != 'continuous' and not np.allclose(model.jnt_range[index], motion['jointLimits'][name], rtol=0, atol=1e-12)):
            raise ValueError('Native mimic joint type or authored limits differ.')
    for relation in motion['relations']:
        eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, prefix + relation['equalityName'])
        first = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + relation['follower'])
        second = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + relation['source'])
        if min(eq, first, second) < 0:
            raise ValueError('Native mimic equality or joint identity differs.')
        offset = relation['offset'] + relation['multiplier'] * model.qpos0[model.jnt_qposadr[second]] - model.qpos0[model.jnt_qposadr[first]]
        expected = [offset, relation['multiplier'], 0, 0, 0]
        if (model.eq_type[eq] != mujoco.mjtEq.mjEQ_JOINT or model.eq_obj1id[eq] != first or model.eq_obj2id[eq] != second
                or not model.eq_active0[eq] or not np.allclose(model.eq_data[eq, :5], expected, rtol=0, atol=1e-14)
                or not np.allclose(model.eq_solref[eq], PROFILE['solref'], rtol=0, atol=1e-14)
                or not np.allclose(model.eq_solimp[eq], PROFILE['solimp'], rtol=0, atol=1e-14)):
            raise ValueError('Native mimic relation, activation or solver parameters differ.')


def position_error(data, motion, addresses):
    return max(abs(data.qpos[addresses[item['follower']]] - item['multiplier'] * data.qpos[addresses[item['source']]] - item['offset'])
               for item in motion['relations'])


def verify_runtime(model, motion, warnings):
    import mujoco
    import numpy as np
    verify_model(model, motion)
    indices = {name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in motion['flattened']}
    addresses = {name: int(model.jnt_qposadr[index]) for name, index in indices.items()}
    maximum, steps = 0.0, 0
    states = [(fraction, False) for fraction in PROFILE['kinematicFractions']]
    states += [(fraction, True) for fraction in PROFILE['dynamicFractions']]
    for fraction, dynamic in states:
        data = mujoco.MjData(model)
        for name, value in positions(motion, fraction).items():
            data.qpos[addresses[name]] = value
        mujoco.mj_forward(model, data)
        if position_error(data, motion, addresses) > PROFILE['kinematicTolerance']:
            raise ValueError('Native mimic initialization differs from source equations.')
        if not dynamic:
            continue
        for _ in range(PROFILE['dynamicStepsPerState']):
            mujoco.mj_step(model, data)
            steps += 1
            maximum = max(maximum, float(position_error(data, motion, addresses)))
            if (warnings or not all(np.isfinite(value).all() for value in (data.qpos, data.qvel, data.qacc, data.xpos))
                    or np.any(data.warning.number) or maximum > PROFILE['dynamicTolerance']):
                raise ValueError('Native mimic finite-step relation failed its fixed tolerance: ' + format(maximum, '.9g'))
    return {'status': 'bounded-motion-verified', 'relations': len(motion['relations']), 'kinematicStates': 5,
            'finiteSteps': steps, 'maximumDynamicResidual': maximum, 'nativeWarningCallbackChecked': True,
            'scope': 'Source equations and bounded native motion only; no task or arbitrary-force guarantee.'}
