"""Measured unloading of a model-selected moving link. Never grants contact permission."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def mark_releases(program, previous, joints):
    """Carry observation targets, never the guard whitelist, across an open-hand retreat."""
    last = previous or {}
    spec = None
    for i, item in enumerate(program):
        stage = item.get('stage')
        if item.get('gripper') == -1 and (stage in ('release', 'retreat', 'settle') or
                last.get('gripper') == 1 and stage != 'approach'):
            names = (item.get('contact_body_names') or last.get('contact_body_names') or
                     last.get('release_watch', {}).get('bodies') or [])
            if spec is None and names:
                spec = {'bodies': list(names)}
                item['begin_release_watch'] = True
                # Relative to the episode reference, not an inferred desired direction.
                spec['reference'] = {j['name']: j['position'] for j in joints if
                                     j.get('body_name') in names and 'position' in j}
            if spec:
                item['release_watch'] = spec
                if stage == 'retreat' and (i+1 == len(program) or program[i+1].get('stage') != stage):
                    item['verify_withdrawal'] = True
        else:
            spec = None
        last = item


def bounded(vector, limit):
    return vector * min(1., limit / max(np.linalg.norm(vector), 1e-12))


class LoadedRelease:
    def __init__(self, env, spec):
        self.m, self.d = env.sim.model._model, env.sim.data._data
        self.site = env.robots[0].eef_site_id['right']
        self.hand = {int(self.m.geom(n).id) for n in env.robots[0].gripper['right'].contact_geoms}
        self.targets = {int(self.m.body(n).id) for n in spec['bodies']}
        self.link = None
        self.clear_ticks = self.yield_ticks = 0
        self.peak = self.peak_back = 0.
        contacts = list(self.contacts())
        if not contacts:
            return  # An open command or a nearby joint is not evidence of a loaded grasp.
        self.link = max(contacts, key=lambda x: x[1])[0]
        self.jid = int(self.m.body_jntadr[self.link])
        self.scalar = self.m.jnt_type[self.jid] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        self.start_q = self.q()
        self.ref = spec['reference'].get(self.m.joint(self.jid).name) if self.scalar else None
        self.start_hand = self.d.site_xpos[self.site].copy()
        self.local = self.d.xmat[self.link].reshape(3, 3).T @ (self.start_hand - self.d.xpos[self.link])
        self.last_anchor = self.start_hand.copy()
        self.mode = 'open_under_load'
        self.prior_q = self.start_q
        self.touch, self.start_force, self.normal = self.sense()
        self.force = self.peak = self.start_force

    def contacts(self):
        for i, c in enumerate(self.d.contact[:self.d.ncon]):
            a, b = int(c.geom1), int(c.geom2)
            if (a in self.hand) == (b in self.hand) or c.dist > .0001:
                continue
            hand_first = a in self.hand
            body = int(self.m.geom_bodyid[b if hand_first else a])
            link = int(self.m.body_weldid[body])
            if self.m.body_jntnum[link] != 1 or (self.link is not None and link != self.link):
                continue
            if self.link is None:
                ancestor = body
                while ancestor and ancestor not in self.targets:
                    ancestor = int(self.m.body_parentid[ancestor])
                if not ancestor and link not in {self.m.body_weldid[t] for t in self.targets}:
                    continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(self.m, self.d, i, wrench)
            yield link, float(np.linalg.norm(wrench[:3])), c.frame[:3] * (-1 if hand_first else 1) * wrench[0]

    def q(self):
        return float(self.d.qpos[self.m.jnt_qposadr[self.jid]]) if self.scalar else None

    def sense(self):
        rows = list(self.contacts())
        normal = sum((r[2] for r in rows), np.zeros(3))
        # Opposing pads do not give a reliable escape direction; do not amplify noise.
        normal /= max(1e-9, sum(np.linalg.norm(r[2]) for r in rows))
        return bool(rows), max((r[1] for r in rows), default=0.), normal

    def anchor(self):
        return self.d.xpos[self.link] + self.d.xmat[self.link].reshape(3, 3) @ self.local

    def govern(self, item):
        hand = self.d.site_xpos[self.site]
        delta = np.asarray(item['position_world']) - hand
        anchor = self.anchor()
        travel = anchor - self.last_anchor
        self.last_anchor = anchor.copy()
        returning = False
        if self.ref is not None:
            returned = (self.prior_q-self.q()) * np.sign(self.start_q-self.ref)
            returning = returned > (.0005 if self.m.jnt_type[self.jid]==mujoco.mjtJoint.mjJNT_SLIDE else .005)
            self.prior_q = self.q()
        rotation = Rotation.from_matrix(self.d.site_xmat[self.site].reshape(3, 3))
        angular = (Rotation.from_matrix(item['rotation_world']) * rotation.inv()).as_rotvec()
        if self.touch:
            # Under load, follow a returning contact patch rather than lever the part with the wrist.
            yielding = self.force >= 15. or returning or np.linalg.norm(travel) >= .001
            self.mode = 'yield_to_load_or_part_motion' if yielding else 'ease_out'
            self.yield_ticks += int(yielding)
            delta = bounded(delta, .0005 if yielding else .002)
            if yielding:
                n = self.normal
                if np.linalg.norm(n) > .25:
                    u = n / np.linalg.norm(n)
                    delta -= min(0., float(delta @ u)) * u
                delta += .0008*n + bounded(travel, .001)
            angular = bounded(angular, .003 if yielding else .012)
        else:
            self.mode = 'withdraw_along_requested_route'
            delta, angular = bounded(delta, .006), bounded(angular, .035)
        return {**item, 'position_world': (hand + delta).tolist(),
                'rotation_world': (Rotation.from_rotvec(angular)*rotation).as_matrix().tolist()}

    def sample(self, *, completed=True):
        self.touch, self.force, self.normal = self.sense()
        self.peak = max(self.peak, self.force)
        if self.ref is not None:
            self.peak_back = max(self.peak_back, (self.start_q-self.q()) * np.sign(self.start_q-self.ref))
        if completed:
            self.clear_ticks = 0 if self.touch else self.clear_ticks+1

    def receipt(self):
        hand = self.d.site_xpos[self.site]
        cleared = self.clear_ticks >= 3 and not self.touch
        hand_travel = float(np.linalg.norm(hand-self.start_hand))
        relative = float(np.linalg.norm(hand-self.anchor()))
        row = dict(link=self.m.body(self.link).name, start_force_n=self.start_force, last_force_n=self.force,
                   sampled_peak_force_n=self.peak, touching=self.touch, clear_control_steps=self.clear_ticks,
                   pad_relief_direction_world=self.normal.round(4).tolist() if self.touch else None,
                   yield_steps=self.yield_ticks, last_mode=self.mode, hand_travel_m=hand_travel,
                   relative_hand_travel_m=relative, part_contact_point_travel_m=float(np.linalg.norm(self.anchor()-self.start_hand)),
                   observed_withdrawal=bool(cleared and min(hand_travel, relative)>=.005))
        if self.scalar:
            row.update(joint=self.m.joint(self.jid).name, unit='m' if self.m.jnt_type[self.jid]==mujoco.mjtJoint.mjJNT_SLIDE else 'rad',
                       start_position=self.start_q, end_position=self.q(), signed_part_travel=self.q()-self.start_q,
                       peak_return_toward_episode_reference=float(self.peak_back) if self.ref is not None else None)
        return row
