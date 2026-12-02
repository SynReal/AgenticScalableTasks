"""Task-independent measured contact/progress policy at the native action boundary.

This is a conservative target governor, not a torque/force controller or a safety
certificate. NativePhysicsGuard still checks every integration substep.
"""
import copy
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from .articulated_motion import joint_contact_pose
from .joint_probe import JointProbe
from .loaded_release import LoadedRelease

# Original native preflight Cartesian tracking bound. Clearance is a separate measurement.
NATIVE_PREFLIGHT_TRACKING_M = .07


class ContactFeedbackError(RuntimeError):
    def __init__(self, evidence):
        self.evidence = evidence
        super().__init__(evidence['error'])


class ContactFeedback:
    def __init__(self, env):
        self.env = env
        self.model, self.data = env.sim.model._model, env.sim.data._data
        self.robot_bodies = {i for i in range(self.model.nbody)
            if self.model.body(i).name.startswith(('robot', 'gripper', 'mobilebase'))}
        self.site = env.robots[0].eef_site_id['right']
        self.stable_steps = 0
        self.wait_key = None
        self.peak_force = 0.
        self.feedback_steps = 0
        self.probe = self.probe_receipt = None
        self.release = self.last_release = None

    def contact_force(self):
        magnitude = 0.
        touching = False
        for i, contact in enumerate(self.data.contact[:self.data.ncon]):
            a,b = int(contact.geom1),int(contact.geom2)
            robot = [int(self.model.geom_bodyid[g]) in self.robot_bodies for g in (a,b)]
            # Closing finger pads and robot self contacts are NOT external load.
            # NativePhysicsGuard independently retains all self-collision checks.
            if sum(robot) != 1: continue
            # Floor support is not tool contact and should not prevent waiting.
            if all('wheel' in self.model.geom(g).name or 'floor' in self.model.geom(g).name for g in (a,b)):
                continue
            if float(contact.dist) <= 1e-4: touching = True
            force = np.zeros(6)
            mujoco.mj_contactForce(self.model,self.data,i,force)
            magnitude = max(magnitude, float(np.linalg.norm(force[:3])))
        self.peak_force = max(self.peak_force, magnitude)
        return magnitude, touching

    def before(self, item):
        if item.get('begin_release_watch'):
            self.release = LoadedRelease(self.env, item['release_watch'])
            self.last_release = None
        elif 'release_watch' not in item:
            self.release = None
        if self.release is not None and self.release.link is not None:
            governed = self.release.govern(item)
            if 'soft_contact_limit_n' in item:
                # Retain the tool's existing soft stop for external loads as well.
                force, _ = self.contact_force()
                if force >= item['soft_contact_limit_n']:
                    self.release.mode = 'existing_soft_force_stop'
                    governed.update(position_world=self.data.site_xpos[self.site].tolist(),
                                    rotation_world=self.data.site_xmat[self.site].reshape(3, 3).tolist())
            return governed
        spec = item.get('joint_feedback')
        if spec is None:
            if 'soft_contact_limit_n' not in item: return item
            item=copy.deepcopy(item)
            force,_=self.contact_force()
            measured=self.data.site_xpos[self.site]
            offset=np.asarray(item['position_world'])-measured
            offset*=min(1.,.003/max(float(np.linalg.norm(offset)),1e-12))
            item['position_world']=(measured if force>=item['soft_contact_limit_n'] else measured+offset).tolist()
            return item
        self.feedback_steps += 1
        item = copy.deepcopy(item)
        joint = self.model.joint(spec['joint_name'])
        q = float(self.data.qpos[int(self.model.jnt_qposadr[joint.id])])
        kind = spec['type']
        direction = np.sign(spec['target_position']-q)
        # A small lead over measured fixture motion prevents the entire ideal
        # arc from advancing while the actual mechanism has remained still.
        lead = .025 if kind=='hinge' else .003
        desired = q+direction*min(abs(spec['target_position']-q),lead)
        desired = float(np.clip(desired, min(spec['initial_position'],spec['target_position']),
                                max(spec['initial_position'],spec['target_position'])))
        if 'probe_tick' in item:
            if item['probe_tick'] == 1:
                self.probe = JointProbe(self.env, spec, q)
                self.probe_receipt = None
            # Ramp only a short stroke from actual contact-time q, not from the reset pose.
            desired = self.probe.command(item['probe_tick']/item['probe_ticks'])
        goal,goal_rotation=joint_contact_pose(spec,desired)
        measured = self.data.site_xpos[self.site]
        measured_rotation = Rotation.from_matrix(self.data.site_xmat[self.site].reshape(3,3))
        force,_ = self.contact_force()
        if force >= spec['force_limit_n']:
            # Yield to measured pose instead of integrating additional error
            # into a blocked target. Hard force/contact guards remain unchanged.
            goal, goal_rotation = measured.copy(), measured_rotation.as_matrix()
        offset = goal-measured
        offset *= min(1., .003/max(float(np.linalg.norm(offset)),1e-12))
        angular = (Rotation.from_matrix(goal_rotation)*measured_rotation.inv()).as_rotvec()
        angular *= min(1., .025/max(float(np.linalg.norm(angular)),1e-12))
        item['position_world'] = (measured+offset).tolist()
        item['rotation_world'] = (Rotation.from_rotvec(angular)*measured_rotation).as_matrix().tolist()
        return item

    def release_result(self, *, rejected=False):
        if rejected and self.release is not None and self.release.link is not None:
            # A hard substep guard can abort before after(); never count it as a clear control tick.
            self.release.sample(completed=False)
            return {'release_feedback': {**(self.last_release or {}), **self.release.receipt(), 'scope': 'rejected_probe'}}
        return {'release_feedback': self.last_release} if self.last_release else {}

    def after(self, item):
        if self.release is not None and self.release.link is not None:
            self.release.sample()
            row = self.last_release = self.release.receipt()
            if item.get('verify_withdrawal'):
                row['requested_endpoint_error_m'] = float(np.linalg.norm(np.asarray(item['position_world'])-self.data.site_xpos[self.site]))
                row['endpoint_tracked'] = row['requested_endpoint_error_m'] <= NATIVE_PREFLIGHT_TRACKING_M
                if not row['observed_withdrawal'] or not row['endpoint_tracked']:
                    raise ContactFeedbackError({'error': ('Loaded withdrawal not verified: target not cleared' if not row['observed_withdrawal']
                        else 'Loaded withdrawal cleared contact but did not reach the requested endpoint'),
                        'replan': 'Use the last safe checkpoint. Inspect release_feedback. If still loaded, change the '
                                  'open-hand exit direction; if clear but short of the endpoint, plan a reachable continuation.'})
        spec = item.get('joint_feedback')
        if 'probe_tick' in item:
            joint = self.model.joint(spec['joint_name'])
            self.probe.sample(float(self.data.qpos[self.model.jnt_qposadr[joint.id]]))
            if item['probe_tick'] == item['probe_ticks']:
                receipt = self.probe_receipt = self.probe.verdict(spec)
                if receipt['result'] not in ('engaged', 'already_at_target'):
                    raise ContactFeedbackError({**receipt, 'error':'Short joint stroke: '+receipt['result'],
                        'replan': 'No full stroke attempted. Inspect the selected moving link and pads; change '
                                  'contact side, offset, wrist or stance before retrying. Force alone is not traction.'})
        if spec is not None and item.get('verify_joint_progress'):
            j = self.model.joint(spec['joint_name'])
            q = float(self.data.qpos[int(self.model.jnt_qposadr[j.id])])
            v = float(self.data.qvel[int(self.model.jnt_dofadr[j.id])])
            tolerance = .015 if spec['type']=='hinge' else .003
            if abs(q-spec['target_position']) > tolerance:
                raise ContactFeedbackError({'error':'Joint target not reached by measured mechanism',
                    'joint_name':spec['joint_name'],'position':q,'velocity':v,
                    'target_position':spec['target_position'],'initial_position':spec['initial_position'],
                    'progress':q-spec['initial_position'], 'peak_force_n':self.peak_force,
                    'remaining':spec['target_position']-q,'contact_mode':spec['contact_mode'],
                    'force_limit_n':spec['force_limit_n'],
                    'replan':'Inspect the latest valid checkpoint. Change contact leverage/side or target increment; tool motion alone is not joint progress.'})
        wait = item.get('settle_feedback')
        if wait is None:
            self.wait_key = None
            self.stable_steps = 0
            return
        key = tuple(wait['joint_names'])
        if key != self.wait_key: self.stable_steps, self.wait_key = 0,key
        _,touching = self.contact_force()
        velocities = [abs(float(self.data.qvel[int(self.model.jnt_dofadr[self.model.joint(n).id])])) for n in key]
        stable = not touching and all(v<=wait['velocity_tolerance'] for v in velocities)
        self.stable_steps = self.stable_steps+1 if stable else 0
        if item.get('verify_settled') and self.stable_steps < wait['stable_steps']:
            raise ContactFeedbackError({'error':'Mechanism is not detached and stable after wait',
                'robot_contact':touching,'joint_names':list(key),'joint_speeds':velocities,
                'stable_steps':self.stable_steps,'required_stable_steps':wait['stable_steps'],
                'replan':'Choose a clear retreat if contact remains; otherwise extend physical settling time or revise manipulation.'})


def validation_dwell(item):
    """Repeat the last target without re-running an end-of-stage assertion."""
    item = copy.deepcopy(item)
    item.pop('verify_joint_progress',None)
    item.pop('verify_settled',None)
    item.pop('probe_tick',None)
    item.pop('probe_ticks',None)
    item.pop('begin_release_watch',None)
    item.pop('verify_withdrawal',None)
    return item
