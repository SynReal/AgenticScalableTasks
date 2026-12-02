"""Read-only observations on the private native rehearsal, never robot commands."""
from collections import deque

import mujoco
import numpy as np

from .grasp_monitor import TransferMonitor
from .mobile_access import lift_observation


def visible_view(model, data, focus, geom_ids, angles):
    """Return RGB only if the same camera sees enough pixels of the requested geometry."""
    az, el, dist = map(float, angles)
    near = max(.2, min(.6, dist * .65))
    cameras = [(az, el, dist), (az+90, el, dist), (az-90, el, dist), (az+180, el, dist),
               (az, el, near), (az+90, -55., near), (az-90, -55., near), (az+180, -55., near)]
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = focus
    option = mujoco.MjvOption()
    if np.any(model.geom_group == 1):  # RoboCasa's RGB pass hides group 0 collision proxies.
        option.geomgroup[0] = 0
    targets = list(geom_ids)
    attempts = []
    invalid_views = 0
    with mujoco.Renderer(model, height=288, width=384) as renderer:
        renderer.enable_segmentation_rendering()
        for a, e, d in dict.fromkeys(cameras):
            camera.azimuth, camera.elevation, camera.distance = a, e, d
            renderer.update_scene(data, camera=camera, scene_option=option)
            # Some native scenes produce segmentation IDs outside MuJoCo's lookup table.
            # Its renderer doesn't restore the scene flags on that exception. Never use
            # an unverified RGB image as evidence; a different camera may still work.
            flags = renderer.scene.flags.copy()
            try:
                seg = renderer.render()
            except IndexError:
                renderer.scene.flags[:] = flags
                invalid_views += 1
                continue
            mask = (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:, :, 0], targets)
            y, x = np.nonzero(mask)
            attempts.append(int(x.size))
            # Ignore a sliver along an occluder; object identity, not RGB variance, is the test.
            if x.size >= 64 and np.ptp(x) >= 7 and np.ptp(y) >= 7:
                renderer.disable_segmentation_rendering()
                return renderer.render().copy(), dict(visible=True, visible_pixels=int(x.size),
                    attempted_pixels=attempts, invalid_segmentation_views=invalid_views, switched_view=len(attempts)+invalid_views > 1,
                    camera=dict(azimuth_deg=a, elevation_deg=e, distance_m=d))
    return None, dict(visible=False, visible_pixels=max(attempts, default=0), attempted_pixels=attempts,
        switched_view=False, camera=None, invalid_segmentation_views=invalid_views,
        reason=('Visibility unverified: segmentation failed in sampled views; use measured geometry or a different view.' if invalid_views
                else 'No sufficiently visible target in sampled views; inspect entity geometry or try a different angle.'))


class GraspObservations:
    """Signed stage-relative object/hand motion. Failed states are diagnostic, not resumable."""
    def __init__(self, env):
        self.env = env
        self.rows = deque(maxlen=4)
        self.origin = None

    def begin(self, item):
        self.origin = None
        names = item.get('contact_body_names', ())
        name = item.get('carried_body') or (names[0] if len(names) == 1 and item.get('gripper') == 1 else None)
        if name:
            env = self.env
            model, data = env.sim.model._model, env.sim.data
            body = int(model.body(name).id)
            site = env.robots[0].eef_site_id['right']
            self.origin = (name, body, site, data.xpos[body].copy(), data.site_xpos[site].copy())

    def sample(self, stage, step, *, rejected=False):
        if self.origin is None:
            return
        env = self.env
        model, data = env.sim.model._model, env.sim.data
        name, body, site, obj0, eef0 = self.origin
        geoms = [model.geom(g).name for g in TransferMonitor.body_geoms(model, body)]
        bilateral = bool(env._check_grasp(env.robots[0].gripper['right'], geoms))
        motion = lift_observation(model.opt.gravity, data.xpos[body]-obj0, data.site_xpos[site]-eef0)
        row = dict(body=name, stage=stage, step=step, scope='rejected_probe' if rejected else 'stage_endpoint',
                   bilateral_contact=bilateral, object_rise_m=motion.get('object_rise_m'),
                   eef_rise_m=motion.get('eef_rise_m'), relative_displacement_m=motion.get('relative_displacement_m'))
        if self.rows and self.rows[-1]['step'] == step:
            self.rows.pop()
        self.rows.append(row)

    def feedback(self):
        return {'grasp_feedback': list(self.rows)} if self.rows else {}
