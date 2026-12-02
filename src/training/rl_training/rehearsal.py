"""Private native control samples. Never serialize these into planner context."""
from typing import NamedTuple

import mujoco
import numpy as np


DRIFT_LIMIT = 0.005  # metres for translation, radians for rotation, for all bodies


class Sample(NamedTuple):
    action: np.ndarray
    qpos: np.ndarray  # measured *after* this control step, all bodies

    @classmethod
    def step(cls, executor, action):
        # Some wrappers reuse or mutate the input buffer in step().
        frozen = action.copy()
        executor.step(action)
        return cls(frozen, executor.env.sim.data.qpos.copy())

    def replay(self, env):
        # Match the cache refresh in _native_action, not its OSC inversion.
        env.robots[0].composite_controller.part_controllers['right'].update(force=True)
        return self.action.copy()

    def check(self, env, step):
        model = env.sim.model._model
        delta = np.empty(model.nv)
        # Tangent space compares rotations correctly even at a quaternion sign flip.
        mujoco.mj_differentiatePos(model, delta, 1., self.qpos, env.sim.data.qpos)
        if not np.isfinite(delta).all():
            raise RuntimeError(f'Rehearsal replay diverged at control step {step}: '
                               'non-finite joint displacement')
        magnitude = np.abs(delta)
        if magnitude.max(initial=0.) <= DRIFT_LIMIT:
            return
        # delta indexes velocities, not qpos (quaternions have only three DOFs).
        dof = int(magnitude.argmax())
        joint = int(model.dof_jntid[dof])
        body = int(model.jnt_bodyid[joint])
        kind = model.jnt_type[joint]
        component = int(dof - model.jnt_dofadr[joint])
        unit = 'm' if (kind == mujoco.mjtJoint.mjJNT_SLIDE or
                       kind == mujoco.mjtJoint.mjJNT_FREE and component < 3) else 'rad'
        raise RuntimeError(f'Rehearsal replay diverged at control step {step}: '
                           f'joint {model.joint(joint).name or joint} on body {model.body(body).name or body} '
                           f'component {component} displaced {magnitude[dof]:.6g} {unit} '
                           f'(limit {DRIFT_LIMIT:g} {unit})')


def verify_start(env, expected):
    state = np.empty_like(expected)
    mujoco.mj_getState(env.sim.model._model, env.sim.data._data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    if not np.array_equal(state, expected):
        raise RuntimeError('Rehearsal initial state no longer matches the frozen live instance')
