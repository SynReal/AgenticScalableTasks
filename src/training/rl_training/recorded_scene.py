"""Immutable recording-time scene; state restoration never steps physics."""
import hashlib
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np
from .robocasa_recording_appearance import recording_option

CAMERAS = {'agentview': 'robot0_agentview_left', 'wrist': 'robot0_eye_in_hand',
           'rightview': 'robot0_agentview_right'}
VISUAL_FIELDS = ('geom_rgba', 'mat_rgba', 'light_active', 'light_diffuse', 'light_ambient', 'light_specular')


def save_scene(directory, model, identity, camera):
    directory = Path(directory)
    path = directory / 'scene.mjb'
    if path.exists():
        raise ValueError('Recording scene already exists')
    mujoco.mj_saveModel(model, str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    value = {'schema': 'synreal-recorded-scene/1', 'modelFile': path.name,
             'modelDigest': digest, 'mujocoVersion': mujoco.__version__,
             'sceneIdentity': {**identity, 'modelDigest': digest}, 'initialCamera': camera,
             'cameras': {k: v for k,v in CAMERAS.items() if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, v) >= 0}}
    (directory/'scene.json').write_text(json.dumps(value, allow_nan=False))
    return value


def validate_camera(camera, width, height):
    if not isinstance(camera, dict): raise ValueError('Camera is required')
    target = np.asarray(camera.get('target'), dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all(): raise ValueError('Invalid camera target')
    result = {k: float(camera[k]) for k in ('yaw','pitch','distance','fov')}
    if not all(np.isfinite(v) for v in result.values()) or not .01 <= result['distance'] <= 100000 or not 1 <= result['fov'] <= 179:
        raise ValueError('Invalid camera projection')
    if not -np.pi/2 <= result['pitch'] <= np.pi/2: raise ValueError('Invalid camera pitch')
    if type(width) is not int or type(height) is not int or not 64 <= width <= 1920 or not 64 <= height <= 1080:
        raise ValueError('Viewport must be 64..1920 by 64..1080 pixels')
    return {**result, 'target': target.tolist()}, width, height


class RecordedScene:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory/'scene.json').read_text())
        if self.metadata.get('schema') != 'synreal-recorded-scene/1': raise ValueError('Unsupported scene snapshot')
        if self.metadata['mujocoVersion'] != mujoco.__version__:
            raise ValueError('Scene requires MuJoCo '+self.metadata['mujocoVersion'])
        path = self.directory/'scene.mjb'
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != self.metadata['modelDigest']:
            raise ValueError('Recorded scene digest mismatch')
        self.model = mujoco.MjModel.from_binary_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.renderer = None
        self.shape = None
        self.source = h5py.File(self.directory/'episode.h5', 'r')
        if self.source.attrs.get('scene_digest') != self.metadata['modelDigest']:
            self.source.close(); raise ValueError('Trajectory belongs to another scene')
        self.count = min(len(d) for d in self.source['observations'].values())
        if not self.count: self.source.close();raise ValueError('Recording has no synchronized frames')
        self.sequence = 0

    def restore(self, index):
        if type(index) is not int or not 0 <= index < self.count: raise ValueError('Frame out of range')
        state = self.source['observations/integration_state'][index]
        mujoco.mj_setState(self.model, self.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        for field in VISUAL_FIELDS:
            if 'observations/'+field in self.source:
                getattr(self.model, field)[:] = self.source['observations/'+field][index]
        mujoco.mj_forward(self.model,self.data)
        return self.data

    def render(self, index, camera, width, height, camera_id='main'):
        camera,width,height = validate_camera(camera,width,height)
        self.restore(index)
        if self.shape != (width,height):
            if self.renderer: self.renderer.close()
            self.model.vis.global_.offwidth = max(width, self.model.vis.global_.offwidth)
            self.model.vis.global_.offheight = max(height, self.model.vis.global_.offheight)
            self.renderer = mujoco.Renderer(self.model,height=height,width=width)
            self.shape = (width,height)
        option = recording_option()
        if camera_id == 'main':
            view=mujoco.MjvCamera();view.type=mujoco.mjtCamera.mjCAMERA_FREE
            view.lookat[:]=camera['target'];view.distance=camera['distance']
            view.azimuth=np.degrees(camera['yaw'])+90;view.elevation=-np.degrees(camera['pitch'])
            self.model.vis.global_.fovy=camera['fov']
        else:
            if camera_id not in self.metadata['cameras']: raise ValueError('Camera not recorded in this scene')
            view=self.metadata['cameras'][camera_id]
        self.renderer.update_scene(self.data,camera=view,scene_option=option)
        return self.renderer.render().copy()

    def close(self):
        if self.renderer: self.renderer.close()
        self.source.close()
