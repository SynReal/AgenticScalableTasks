from draft import restore

def bind_monitor_state(native):
    # The release snapshots scalar native task fields at rehearsal checkpoints.
    # Expose the original monitor's two mutable fields there as well: rewinding
    # physics must also rewind the ordered conditions. Keep its original logic.
    monitor = native.program_monitor
    native._saved_program_stage = monitor.stage
    native._saved_program_tick = monitor.last_tick

    class BoundMonitor(type(monitor)):
        stage = property(lambda _: native._saved_program_stage,
                         lambda _, value: setattr(native, "_saved_program_stage", value))
        last_tick = property(lambda _: native._saved_program_tick,
                             lambda _, value: setattr(native, "_saved_program_tick", value))

    obj = object.__new__(BoundMonitor)
    obj.program = monitor.program
    native.program_monitor = obj


def environment_factory(draft, closed):
    from rl_training.native_robocasa_env import NativeRoboCasaEnv
    from support_probe import settled_hints
    support = {}

    class SavedEnvironment(NativeRoboCasaEnv):
        def __init__(self, directory, *, images=False):
            self.context = restore(draft)

        def reset(self):
            native, verified = self.context.__enter__()
            self.native = native
            # Construction uses a short preview horizon. A model rehearsal
            # can span many segments; the execution owner enforces its own
            # action, planning and wall-time limits. No task state is reset.
            native.ignore_done = True
            if hasattr(native, "program_monitor"):
                bind_monitor_state(native)
            attached = NativeRoboCasaEnv.attach(native)
            self.__dict__.update(attached.__dict__)
            self.xml = native.sim.model.get_xml()
            self.conversion = {"environment": {"description": native.get_ep_meta()["lang"]}}
            self.verified = verified
            if "poses" not in support and hasattr(native, "program_monitor"):
                try:
                    support["poses"] = settled_hints(native, native.program_monitor.program)
                except (AttributeError, KeyError, ValueError, IndexError, TypeError):
                    # A mesh or fixture may lack optional sampling geometry.
                    # The native predicate and the Agent remain authoritative.
                    support["poses"] = []

        def get_ep_meta(self):
            result = super().get_ep_meta()
            result["release_pose_hints"] = {
                "scope": "Placement only, sampled on separate physics data at reset. Not a robot trajectory. "
                         "These are OBJECT poses, not wrist poses. Account for the measured gripper-to-object transform. "
                         "Check the original inside predicate after settling, and recheck after closing the door. "
                         "An empty list does not prove infeasibility.",
                "placements": support.get("poses", [])}
            return result

        def task_state_summary(self):
            state = super().task_state_summary()
            if not hasattr(self.native, "program_monitor"):
                return state
            e, m = self.native, self.native.program_monitor
            p = m.program
            current = p["stages"][m.stage]["all"] if m.stage < len(p["stages"]) else []
            def observed(predicates):
                return [{**item, "met": bool(e._program_predicate(item))} for item in predicates]
            # Expose authored placement volumes (not the bounding box of the
            # whole appliance) and actual door joints to the unchanged planner.
            interiors = {}
            from nativeTaskProgram import fixture_door_joints
            from scipy.spatial.transform import Rotation
            doors = {}
            for f in p["fixtures"]:
                fixture = e.program_fixtures[f["id"]]
                if f["type"] in ("drawer", "cabinet", "fridge", "microwave"):
                    raw, data = e.sim.model._model, e.sim.data._data
                    joints = []
                    for name in fixture_door_joints(fixture):
                        joint = raw.joint(name).id
                        body = raw.jnt_bodyid[joint]
                        ids = [g for g in range(raw.body_geomadr[body], raw.body_geomadr[body]+raw.body_geomnum[body])
                               if raw.geom_contype[g] or raw.geom_conaffinity[g]]
                        # A fixture root or a shelf is not the moving door.
                        # Report exact moving collision shapes, favoring handles.
                        ids.sort(key=lambda g: (0 if "handle_main" in raw.geom(g).name else
                                                1 if "handle" in raw.geom(g).name else
                                                2 if raw.geom(g).name.endswith("_main") else 3))
                        joints.append({"joint": name, "body": raw.body(body).name,
                                       "q": float(data.qpos[raw.jnt_qposadr[joint]]),
                                       "contacts": [{"geom": raw.geom(g).name, "center": data.geom_xpos[g].round(4).tolist()}
                                                    for g in ids[:4]]})
                    doors[f["id"]] = joints
                if not any(x.get("fixture") == f["id"] and x["op"] in ("inside", "outside")
                           for x in [*p["final"], *(x for s in p["stages"] for x in s["all"])]):
                    continue
                names = (fixture._fridge_reg_names if f["type"] == "fridge" else
                         ["int"] if f["type"] == "microwave" else fixture.get_reset_region_names())
                for name in names:
                    if name not in fixture._regions:
                        continue
                    g = e.sim.model.geom_name2id(fixture._regions[name]["elem"].get("name"))
                    interiors.setdefault(f["id"], []).append({
                        "region": name, "center_world": e.sim.data.geom_xpos[g].tolist(),
                        "half_size_local": e.sim.model.geom_size[g].tolist(),
                        "rotation_world": e.sim.data.geom_xmat[g].reshape(3, 3).tolist()})
            state["saved_program"] = {"completed_stages": m.stage, "stage_count": len(p["stages"]),
                                      "current": observed(current), "final": observed(p["final"]),
                                      "placement_regions": interiors, "door_joints": doors}
            # A desired object pose cannot be sent directly to a wrist. Express
            # the sampled object release poses in the *measured current grasp*.
            wrist = e.robots[0].eef_site_id["right"]
            hand = Rotation.from_matrix(e.sim.data.site_xmat[wrist].reshape(3, 3))
            targets = []
            for item in support.get("poses", []):
                obj = item["object"]
                if not e._program_predicate({"op": "grasped", "robot": p["robots"][0]["id"], "object": obj}):
                    continue
                body = e.obj_body_id[obj]
                objrot = Rotation.from_matrix(e.sim.data.body_xmat[body].reshape(3, 3))
                rel = objrot.inv().apply(e.sim.data.site_xpos[wrist] - e.sim.data.body_xpos[body])
                for pose in item["poses"]:
                    rotation = Rotation.from_quat(pose["release_object_quat_xyzw"])
                    targets.append({"object": obj, "fixture": item["fixture"], "region": pose["region"],
                                    "wrist_position_world": (rotation.apply(rel) + pose["release_object_origin_world"]).round(5).tolist(),
                                    "wrist_rotation_world": (rotation * objrot.inv() * hand).as_matrix().round(6).tolist()})
            state["saved_program"]["candidate_release_wrist_poses"] = targets
            return state

        def close(self):
            try:
                if not hasattr(self.native, "program_monitor"):
                    return
                p = self.native.program_monitor
                final = [bool(self.native._program_predicate(x)) for x in p.program["final"]]
                closed.append({"stage": p.stage, "total": len(p.program["stages"]), "final": final})
            finally:
                self.context.__exit__(None, None, None)

    return SavedEnvironment
