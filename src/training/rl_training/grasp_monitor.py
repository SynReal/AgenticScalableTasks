"""Measured transfer continuity, never inferred from a closed command."""
import numpy as np


class TransferLostError(RuntimeError):
    """The measured grasp disappeared during a carried-object segment."""

    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


class TransferMonitor:
    def __init__(self, env):
        self.env = env
        self.body = None
        self.reference = None
        self.missing = 0
        self.geoms = set()

    @staticmethod
    def body_geoms(model, body):
        descendants = {body}
        for i in range(body+1, model.nbody):
            if int(model.body_parentid[i]) in descendants:
                descendants.add(i)
        return {i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in descendants}

    def check(self, item):
        name = item.get('carried_body')
        if not name or item.get('stage') in {'contact', 'grasp', 'release'}:
            self.body = None
            self.reference = None
            self.missing = 0
            return
        env = self.env
        model, data = env.sim.model._model, env.sim.data
        body = int(model.body(name).id)
        robot = env.robots[0]
        if name != self.body:
            self.geoms = self.body_geoms(model, body)
            self.body, self.reference, self.missing = name, None, 0
        held = env._check_grasp(robot.gripper['right'], [model.geom(g).name for g in self.geoms])
        self.missing = 0 if held else self.missing+1
        if self.missing >= 3:
            site = robot.eef_site_id['right']
            contacts = []
            for contact in data.contact[:data.ncon]:
                contacts.append({
                    'geoms': [model.geom(int(contact.geom1)).name,
                              model.geom(int(contact.geom2)).name],
                    'distance': float(contact.dist),
                })
            gripper_indices = getattr(robot, '_ref_gripper_joint_pos_indexes', {}).get('right', [])
            opening = (float(np.mean(np.abs(data.qpos[gripper_indices])))
                       if len(gripper_indices) else None)
            raise TransferLostError('Transfer lost bilateral grasp on intended object', {
                'carried_body': name,
                'missing_samples': self.missing,
                'gripper_opening_m': opening,
                'eef_position': np.asarray(data.site_xpos[site]).tolist(),
                'object_position': np.asarray(data.xpos[body]).tolist(),
                'contacts': contacts[-12:],
                'replan': 'Pause at the measured state, reacquire bilateral contact, verify the lift, then resume transport.',
            })
        site = robot.eef_site_id['right']
        relative = data.site_xmat[site].reshape(3,3).T @ (data.xpos[body]-data.site_xpos[site])
        if self.reference is None and held:
            self.reference = relative.copy()
        slip = float(np.linalg.norm(relative-self.reference)) if self.reference is not None else 0.
        if self.reference is not None and slip > .04:
            site = robot.eef_site_id['right']
            contacts = [{'geoms': [model.geom(int(contact.geom1)).name,
                                  model.geom(int(contact.geom2)).name],
                         'distance': float(contact.dist)}
                        for contact in data.contact[:data.ncon]]
            raise TransferLostError('Carried object slipped more than 0.04 m relative to gripper', {
                'failure_kind': 'relative_object_slip',
                'carried_body': name,
                'bilateral_grasp_measured': bool(held),
                'relative_slip_m': slip,
                'slip_threshold_m': .04,
                'reference_eef_relative_position_m': self.reference.tolist(),
                'current_eef_relative_position_m': relative.tolist(),
                'eef_position': np.asarray(data.site_xpos[site]).tolist(),
                'object_position': np.asarray(data.xpos[body]).tolist(),
                'contacts': contacts[-12:],
                'replan': ('Pause at the measured state. Reinspect the object and both finger contacts; '
                           'if it remains held, reacquire a stable grasp and verify a short lift before transport.'),
            })
        if item.get('stage') == 'place':
            return
        for c in data.contact[:data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if (a in self.geoms) == (b in self.geoms):
                continue
            other = b if a in self.geoms else a
            other_name = model.body(int(model.geom_bodyid[other])).name
            if not other_name.startswith(('robot0_', 'gripper0_', 'mobilebase0_')) and float(c.dist) < -.003:
                raise RuntimeError('Carried object penetration during transfer: '+model.geom(other).name)
