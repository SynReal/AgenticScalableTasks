"""A bounded physical pilot stroke for a model-selected hinge/slide; observations only read native state."""
import mujoco
import numpy as np


class JointProbe:
    def __init__(self, env, spec, q):
        self.model, self.data = env.sim.model._model, env.sim.data._data
        self.start = q
        self.goal = spec['target_position']
        self.sign = float(np.sign(self.goal - q))
        slide = spec['type'] == 'slide'
        self.tolerance = .003 if slide else .015
        if slide:
            pilot_stroke = .012
        else:
            point = np.asarray(spec.get('probe_contact_point_world', spec.get('contact_point', [])), dtype=float)
            axis = np.asarray(spec.get('axis_world', []), dtype=float)
            anchor = np.asarray(spec.get('anchor_world', []), dtype=float)
            if point.shape == axis.shape == anchor.shape == (3,) and np.isfinite(point).all():
                axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
                lever_arm = float(np.linalg.norm((point-anchor)-axis*np.dot(point-anchor, axis)))
            else:
                lever_arm = 0.
            # Bound the pilot by surface travel while retaining enough angular
            # movement to distinguish contact from joint motion.
            pilot_stroke = float(np.clip(.012/max(lever_arm, 1e-12), .015, .075))
        self.stroke = min(abs(self.goal-q), pilot_stroke)
        self.unit = 'm' if slide else 'rad'
        # Fixed children on the selected moving link count; the frame and other moving links do not.
        body = self.model.geom(spec['probe_geom']).bodyid[0]
        self.link = int(self.model.body_weldid[body])
        gripper = env.robots[0].gripper['right']
        self.hand = {int(self.model.geom(g).id) for g in gripper.contact_geoms}
        self.peak_force = self.contact_travel = 0.
        self.touch_steps = 0
        self.last_q = q

    def command(self, fraction):
        return self.start + self.sign*self.stroke*fraction

    def sample(self, q):
        touching = False
        for i,c in enumerate(self.data.contact[:self.data.ncon]):
            a, b = int(c.geom1), int(c.geom2)
            if a not in self.hand:
                a, b = b, a
            if (a not in self.hand or b in self.hand or c.dist > 1e-4 or
                    self.model.body_weldid[self.model.geom_bodyid[b]] != self.link):
                continue
            f = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, f)
            self.peak_force = max(self.peak_force, float(np.linalg.norm(f[:3])))
            touching = True
        if touching:
            self.touch_steps += 1
            self.contact_travel += self.sign*(q-self.last_q)
        self.last_q = q

    def verdict(self, spec):
        q = self.last_q
        progress = self.sign*(q-self.start)
        minimum = min(self.tolerance, .25*self.stroke)
        if abs(self.goal-self.start) <= self.tolerance:
            result = 'already_at_target' if abs(self.goal-q) <= self.tolerance else 'left_target_band'
        elif not self.touch_steps:
            result = 'no_target_contact'
        elif progress < -minimum:
            result = 'wrong_direction'
        elif self.touch_steps < 2 or min(progress, self.contact_travel) < minimum:
            result = 'insufficient_coupling'
        else:
            result = 'engaged'
        return dict(result=result, joint_name=spec['joint_name'], geom_name=spec['probe_geom'], unit=self.unit,
                    initial_position=self.start, position=q, progress=q-self.start, target_position=self.goal,
                    probe_target=self.command(1), target_contact_steps=self.touch_steps,
                    contact_progress_toward_goal=self.contact_travel, target_peak_force_n=self.peak_force)
