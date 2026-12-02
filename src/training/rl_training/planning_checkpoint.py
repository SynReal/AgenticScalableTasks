"""Lane-local speculative checkpoints. Never restore one into the live env."""
import copy
from collections import OrderedDict
import uuid

import mujoco
import numpy as np

from .predicate_feedback import final_placement_body


def portable_fields(obj):
    def portable(x):
        if x is None or isinstance(x, (str, bool, int, float, np.generic)):
            return True
        if isinstance(x, np.ndarray):
            return x.dtype.kind in 'biufSU'
        if isinstance(x, (list, tuple, set)):
            return all(portable(v) for v in x)
        if isinstance(x, dict):
            return all(portable(k) and portable(v) for k, v in x.items())
        return False
    return {k: copy.deepcopy(v) for k, v in vars(obj).items() if portable(v)}


def state_owners(env):
    native = getattr(env, 'native', env)
    owners = [('task', native)]
    owners.extend((f'fixture:{k}', v) for k, v in getattr(native, 'fixtures', {}).items())
    for i, robot in enumerate(env.robots):
        owners.append((f'robot:{i}', robot))
        controller = robot.composite_controller
        owners.append((f'composite:{i}', controller))
        for name, part in controller.part_controllers.items():
            owners.append((f'controller:{i}:{name}', part))
            for key in ('interpolator_pos', 'interpolator_ori', 'interpolator'):
                value = getattr(part, key, None)
                if value is not None:
                    owners.append((f'interpolator:{i}:{name}:{key}', value))
        owners.extend((f'gripper:{i}:{name}', g) for name, g in robot.gripper.items())
    return owners


def controller_snapshot(env):
    return {key: portable_fields(obj) for key, obj in state_owners(env)
            if key != 'task' and not key.startswith('fixture:')}


def restore_controllers(env, saved):
    for key, obj in state_owners(env):
        if key in saved:
            for name, value in saved[key].items():
                setattr(obj, name, copy.deepcopy(value))


def capture_checkpoint(env):
    model, data = env.sim.model._model, env.sim.data._data
    integration = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(model, data, integration, mujoco.mjtState.mjSTATE_INTEGRATION)
    saved_data = copy.copy(data)
    native = getattr(env, 'native', env)
    rng = getattr(native, 'rng', None)
    return {'integration': integration, 'data': saved_data,
            'owners': {key: portable_fields(obj) for key, obj in state_owners(env)},
            'rng': copy.deepcopy(rng.bit_generator.state) if rng is not None else None,
            # Native fixture switches can change appearance without changing qpos.
            'geom_rgba': model.geom_rgba.copy()}


def restore_checkpoint(env, saved):
    model, data = env.sim.model._model, env.sim.data._data
    mujoco.mj_setState(model, data, saved['integration'], mujoco.mjtState.mjSTATE_INTEGRATION)
    model.geom_rgba[:] = saved['geom_rgba']
    mujoco.mj_forward(model, data)
    # Forward reconstructs kinematics but overwrites warm-start integration
    # fields. Restore these after forward, before the next real control step.
    mujoco.mj_setState(model, data, saved['integration'], mujoco.mjtState.mjSTATE_INTEGRATION)
    for key, obj in state_owners(env):
        fields = saved['owners'][key]
        for removed in portable_fields(obj).keys() - fields.keys():
            delattr(obj, removed)
        for name, value in fields.items():
            setattr(obj, name, copy.deepcopy(value))
    rng = getattr(getattr(env, 'native', env), 'rng', None)
    if rng is not None and saved['rng'] is not None:
        rng.bit_generator.state = copy.deepcopy(saved['rng'])
    # Do not reset controllers: goal/integrator state is part of the checkpoint.


def tested_payload(state, name):
    body = state.get('interacted_bodies', {}).get(name, {})
    motion = body.get('stage_motion', {})
    rise = min(motion.get('object_rise_m', 0), motion.get('eef_rise_m', 0))
    return (name in state.get('control', {}).get('held_payloads', ()) and body.get('bilateral_grasp')
            and rise >= .01 and motion.get('relative_displacement_m', float('inf')) <= rise * .5)


def repair_anchor(points, start, *, require_test_lift=False):
    """Prefer an observed advance on this suffix, not a long path or a stage label."""
    initial = start.get('predicate_feedback', {})
    unmet = set(initial.get('unmet', ()))
    already_true = set(initial.get('satisfied', ()))
    initial_payloads = start.get('control', {}).get('held_payloads')
    best, rank = None, (0, 0)
    for cp in points:  # chronological, and already filtered for resumability
        state = cp['state']
        facts = state.get('predicate_feedback', {})
        if require_test_lift:
            # First seen true is not a gain, even if a later maneuver breaks
            # and then restores the same condition during this rehearsal.
            already_true.update(set(facts.get('satisfied', ())) - unmet)
        gained = (unmet - already_true).intersection(facts.get('satisfied', ()))
        unmet.update(facts.get('unmet', ()))  # short-circuited/unknown is not false
        payloads = state.get('control', {}).get('held_payloads')
        if initial_payloads is None:  # no observation does not mean an empty gripper
            initial_payloads = payloads
        acquired = set(payloads or ()) - set(initial_payloads or ())
        held = sorted(n for n in acquired if state.get('interacted_bodies', {}).get(n, {}).get('bilateral_grasp'))
        if require_test_lift:
            # A momentary finger contact is enough to try repairing a suffix,
            # not enough to spend extra HTTP requests. Require observed co-motion.
            held = [n for n in held if tested_payload(state, n)]
        if not (gained or held) or already_true.intersection(facts.get('unmet', ())):
            continue
        score = (len(gained), cp['steps'])  # retain the latest equally useful safe prefix
        if score > rank:
            best, rank = (cp, {'gained_predicates': sorted(gained), 'newly_held': held}), score
    return best


class CheckpointBank:
    def __init__(self, limit=8):
        self.limit = limit
        self.entries = OrderedDict()
        self.last_guard_hit = None

    def contact_retry(self, key, context, checked):
        """Compare successive real rehearsals in this lane, never cached results or live contacts."""
        previous, self.last_guard_hit = self.last_guard_hit, None
        start = self.entries.get(key)
        diag = checked.get('path_diagnostic') or {}
        blockers = diag.get('blocking_contacts') or []
        step = checked.get('step')
        if (not start or start['context'] != context or checked.get('passed') is not False
                or diag.get('event') != 'native_contact_guard' or len(blockers) != 1
                or type(step) is not int or step < 0):
            return None
        contact = blockers[0]
        names = contact.get('geoms') or ()
        if len(names) != 2 or not all(names):  # unnamed geometry is not a unique collision identity
            return None
        pair = tuple(sorted(names))
        identity = (key, context, pair, contact['declared_finger_contact'])
        sample = {'step': step, **{k: contact[k] for k in ('penetration_m', 'force_n') if k in contact}}
        self.last_guard_hit = (identity, sample)
        if not previous or identity != previous[0] or abs(step - previous[1]['step']) > 2:
            return None

        state = start['state']
        held = state.get('control', {}).get('held_payloads', ())
        payload = next((b for b in contact['bodies'] if b in held), None) if contact['declared_finger_contact'] else None
        satisfied = set(state.get('predicate_feedback', {}).get('satisfied', ()))
        tape = start['tape']
        best, rank = None, (-1, 0)
        for ancestor, cp in self.entries.items():
            n = len(cp['tape'])
            if (cp['context'] != context or not 0 < n < len(tape) or n != len(cp['program'])
                    or len(tape) != len(start['program']) or cp['tape'][-1] is not tape[n-1]
                    or not satisfied.issubset(cp['state'].get('predicate_feedback', {}).get('satisfied', ()))):
                continue
            # Samples have unique identities per native step; siblings can share
            # a prefix, but only that prefix's own checkpoint is an ancestor.
            loads = cp['state'].get('control', {}).get('held_payloads')
            before_grasp = bool(payload and loads is not None and payload not in loads)
            if (before_grasp, n) > rank:
                best, rank = ancestor, (before_grasp, n)
        return {'from_checkpoint': key, 'geoms': list(pair), 'samples': [previous[1], sample],
                'earlier_checkpoint': best,
                'guidance': ('Choose a different grasp or approach before closing.' if best and rank[0] else
                             'Change stance, wrist posture or approach corridor; do not just retime the same suffix.')}

    def add(self, *, physical, program, state, stage, context, tape=()):
        key = uuid.uuid4().hex[:16]
        body = final_placement_body(state)
        finishing = body if body and tested_payload(state, body) else None
        if (body and not finishing and tape and len(tape) == len(program)
                and body in state.get('control', {}).get('held_payloads', ())
                and state.get('interacted_bodies', {}).get(body, {}).get('bilateral_grasp')):
            # A horizontal carry has no new lift. Inherit a verified lift only
            # along these exact native samples, with the transfer guard active
            # on every intervening step. A release/regrasp needs a new test.
            for parent in reversed(self.entries.values()):
                n = len(parent['tape'])
                if (parent['context'] == context and parent['finishing_payload'] == body
                        and 0 < n < len(tape) and tape[n-1] is parent['tape'][-1]
                        and all(p.get('carried_body') == body and p.get('gripper') == 1
                                and p.get('stage') not in {'contact','grasp','release'} for p in program[n:])):
                    finishing = body
                    break
        self.entries[key] = dict(physical=physical, program=copy.deepcopy(program),
            state=copy.deepcopy(state), stage=stage, context=context, tape=tape, finishing_payload=finishing)
        while len(self.entries) > self.limit:
            self.entries.popitem(last=False)
        return key

    def get(self, key, context):
        value = self.entries.get(key)
        if value is None or value['context'] != context:
            raise ValueError('Checkpoint expired or belongs to another planning state/lane')
        return value

    def describe(self, key):
        item = self.entries[key]
        return {'id': key, 'steps': len(item['program']), 'stage': item['stage'],
                'state': copy.deepcopy(item['state']), 'scope': 'speculative_only'}
