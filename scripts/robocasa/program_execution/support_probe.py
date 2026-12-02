"""Release-pose hints from isolated gravity probes. Never step or write the robot's data."""
import copy
import time
import numpy as np


def settled_hints(env, program):
    import mujoco
    from scipy.spatial.transform import Rotation
    from robosuite.utils import transform_utils as T

    model, live = env.sim.model._model, env.sim.data._data
    pairs = {(p["object"], p["fixture"]) for p in
             [*program["final"], *(p for s in program["stages"] for p in s["all"])] if p["op"] == "inside"}
    hints = []
    deadline = time.monotonic() + 12
    for obj_id, fixture_id in sorted(pairs)[:8]:
        f = env.program_fixtures[fixture_id]
        typ = env.program_fixture_specs[fixture_id]["type"]
        if typ not in ("sink", "fridge", "drawer", "microwave", "cabinet"):
            continue
        if typ != "sink" and not env._program_predicate({"op": "open", "fixture": fixture_id}):
            continue
        obj = env.objects[obj_id]
        obj_geoms = {env.sim.model.geom_name2id(n) for n in obj.contact_geoms}
        fixture_geoms = {env.sim.model.geom_name2id(n) for n in f.contact_geoms}
        b = env.obj_body_id[obj_id]
        j = model.body_jntadr[b]
        if j < 0 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        q, v = model.jnt_qposadr[j], model.jnt_dofadr[j]
        names = f._fridge_reg_names if typ == "fridge" else ["int"] if typ == "microwave" else f.get_reset_region_names()
        poses = []
        for name in list(names)[:4]:
            if name not in f._regions:
                continue
            g = env.sim.model.geom_name2id(f._regions[name]["elem"].get("name"))
            center, rot, size = live.geom_xpos[g], live.geom_xmat[g].reshape(3, 3), model.geom_size[g]
            for tilt in [(0, 0, 0), (90, 0, 0), (0, 90, 0), (0, -90, 0), (180, 0, 0),
                         *((x, y, 0) for x in range(-180, 180, 30) for y in range(-90, 91, 30))]:
                if time.monotonic() > deadline:
                    break
                scratch = copy.copy(live)
                quat = (Rotation.from_euler("xyz", tilt, degrees=True) *
                        Rotation.from_quat(T.convert_quat(live.xquat[b], to="xyzw"))).as_quat()
                box = np.asarray(obj.get_bbox_points(trans=np.zeros(3), rot=quat)) @ rot
                if np.any(np.ptp(box, axis=0) + .012 > 2 * size):
                    continue
                start = center + rot @ np.array([0., 0., -size[2] - box[:, 2].min() + .02])
                scratch.qpos[q:q+7] = [*start, *T.convert_quat(quat, to="wxyz")]
                scratch.qvel[v:v+6] = 0
                mujoco.mj_forward(model, scratch)
                mujoco.mj_step(model, scratch, nstep=int(np.ceil(1.5 / model.opt.timestep)))
                mujoco.mj_forward(model, scratch)
                local = (np.asarray(obj.get_bbox_points(trans=scratch.xpos[b],
                         rot=T.convert_quat(scratch.xquat[b], to="xyzw"))) - scratch.geom_xpos[g]) @ scratch.geom_xmat[g].reshape(3, 3)
                contact = any((c.geom1 in obj_geoms and c.geom2 in fixture_geoms) or
                              (c.geom2 in obj_geoms and c.geom1 in fixture_geoms) for c in scratch.contact)
                if (not contact or np.linalg.norm(scratch.qvel[v:v+6]) > .07 or
                        np.any(local.min(axis=0) < -size - [1e-6, 1e-6, .010001]) or np.any(local.max(axis=0) > size+1e-6)):
                    continue
                poses.append({"region": name, "release_object_origin_world": start.round(5).tolist(),
                              "release_object_quat_xyzw": np.asarray(quat).round(6).tolist(),
                              "settled_object_origin_world": scratch.xpos[b].round(5).tolist()})
                break
        hints.append({"object": obj_id, "fixture": fixture_id, "poses": poses})
    return hints
