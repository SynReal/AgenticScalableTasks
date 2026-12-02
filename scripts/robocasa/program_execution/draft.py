"""Restore the exact episode from a locally verified saved package."""

import copy
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def restore(draft):
    code = draft.code
    sys.path[:0] = [
        str(code / n)
        for n in ("server/taskComposition", "server/training/remote", "scripts")
    ]
    import mujoco
    import robocasa
    from constructed_task import bind_saved_model_xml, bind_fixture_placements
    from nativeModelIO import restored_model_path
    from nativeSceneSnapshot import verify_static_model
    from probe_task_composition_runtime import xml_overlay
    from robocasa.environments.kitchen.kitchen import REGISTERED_KITCHEN_ENVS
    from robosuite.utils.binding_utils import MjSim

    cfg, snapshot = (draft.load(n) for n in ("configuration", "source-snapshot"))
    construction = cfg["construction"]
    require(construction == snapshot["construction"], "Snapshot belongs to another construction")
    import inspect
    task = cfg['template']
    native_class = REGISTERED_KITCHEN_ENVS[construction['taskClass']]
    require(native_class.__module__ == task['module'] and
            digest(Path(inspect.getfile(native_class)).read_bytes()) == task['fileSha256'], 'Native class changed since construction')
    for name, expected in task['methods'].items():
        owner=next(base for base in native_class.__mro__ if name in base.__dict__)
        require(owner.__module__+'.'+owner.__name__ == expected['owner'] and
                digest(inspect.getsource(owner.__dict__[name]).encode()) == expected['sha256'], 'Native method changed: '+name)
    program = construction.get("taskProgram")
    if program:
        cls = authored_class(draft, cfg, snapshot, draft.load("task-goal"), draft.load("task-program"))
    else:
        require(getattr(draft, "local_package", False), "Expected a saved authored program")
        native_class = REGISTERED_KITCHEN_ENVS[construction["taskClass"]]
        if construction.get("teamGoal"):
            from nativeTwoRobotHandoff import register_handoff_environment
            cls = register_handoff_environment(native_class, construction["teamGoal"])
        else:
            import robosuite
            if construction.get("objectGoal"):
                from nativeCupsToSink import register_cups_environment
                require(register_cups_environment(native_class, construction["objectGoal"]) == cfg["constructor"]["env_name"],
                        "Restored another cup task")
            cls = robosuite.make
    with xml_overlay(Path(robocasa.models.assets_root).resolve()):
        env = cls(**cfg["constructor"])
        try:
            env.reset()
            env.sim.forward()
            meta = env.get_ep_meta()

            def objects(episode):
                return {
                    (x["name"], x["info"]["mjcf_path"]) for x in episode.get("object_cfgs", [])
                }

            # A second environment in the same process can see a different
            # upstream sampler/cache sequence. Rebind the recorded episode via
            # RoboCasa's native replay API, then run the same identity checks.
            if (meta["fixture_refs"] != snapshot["episode"]["fixture_refs"]
                    or objects(meta) != objects(snapshot["episode"])):
                bind_fixture_placements(env,snapshot)
                env.set_ep_meta(copy.deepcopy(snapshot["episode"]))
                env.reset()
                env.sim.forward()
                meta=env.get_ep_meta()
            require(
                meta["fixture_refs"] == snapshot["episode"]["fixture_refs"]
                and objects(meta) == objects(snapshot["episode"]),
                "Sampled semantic bindings differ from the original episode",
            )
            require(
                set(env.fxtr_placements) == set(snapshot["fixturePlacements"]),
                "Fixture membership differs",
            )
            for name, (pos, quat, _) in env.fxtr_placements.items():
                ref = snapshot["fixturePlacements"][name]
                require(
                    np.allclose(pos, ref["position"], atol=1e-7, rtol=0)
                    and np.allclose(quat, ref["quaternionWxyz"], atol=1e-7, rtol=0),
                    "Fixture pose differs",
                )
            native_xml = env.model.get_xml()
            env.close()
            with restored_model_path(draft.root) as (binary, _):
                env.sim = MjSim(mujoco.MjModel.from_binary_path(str(binary)))
            bind_saved_model_xml(
                env.sim.model,
                (draft.root / "resolved_package/model.xml").read_text(),
                native_xml, draft.root / "resolved_package" if getattr(draft, "local_package", False) else None,
            )
            # Randomized textures may resolve to the same name but different bytes.
            tree = ET.fromstring(env.sim.model.get_xml())
            files = {
                (x["type"], x["name"]): x["sha256"]
                for x in snapshot["modelContract"]["files"]
            }
            for node in tree.iter():
                if node.get("file"):
                    path = Path(node.get("file"))
                    sha = files[node.tag, node.get("name")]
                    if digest(path.read_bytes()) != sha:
                        require(not getattr(draft, "local_package", False), "Candidate asset checksum mismatch")
                        saved = draft.root / (sha + path.suffix)
                        draft.download(draft.assets[sha], saved)
                        node.set("file", str(saved))
            xml = ET.tostring(tree, encoding="unicode")
            env.sim.model.get_xml = lambda: xml
            env.initialize_time(env.control_freq)
            env.deterministic_reset = True
            try:
                env.reset()
            finally:
                env.deterministic_reset = False
            verified = verify_static_model(env, snapshot)
            state = draft.load("initial-state")
            fields = {
                "qpos": "qpos",
                "qvel": "qvel",
                "act": "act",
                "ctrl": "ctrl",
                "userdata": "userdata",
                "mocap_pos": "mocapPos",
                "mocap_quat": "mocapQuat",
            }
            for key, name in fields.items():
                target = getattr(env.sim.data, key)
                target[:] = np.asarray(state[name]).reshape(target.shape)
            env.sim.data.time = state["time"]
            env.sim.forward()
            for robot in env.robots:
                robot.composite_controller.update_state()
                robot.composite_controller.reset()
            env._reset_observables()
            for key, name in fields.items():
                require(
                    np.array_equal(
                        getattr(env.sim.data, key).flatten(),
                        np.asarray(state[name]).flatten(),
                    ),
                    "Initial state changed",
                )
            if program:
                env.program_monitor.reset()
                env._program_door_events.clear()
                env._program_door_states.clear()
                env._program_door_joint_positions.clear()
            require(not env._check_success() and (not program or env.program_monitor.stage == 0),
                    "Initial task is already satisfied")
        except BaseException:
            env.close()
            raise
    # Native constructors temporarily redirect XML writes. Do not leave a
    # process-wide builtins.open hook installed while the planner runs probes.
    try:
        yield env, verified
    finally:
        env.close()


def authored_class(draft, cfg, snapshot, goal, program):
    from nativeTaskProgram import register_program_environment
    from robocasa.environments.kitchen.kitchen import REGISTERED_KITCHEN_ENVS
    code = draft.code
    for file, field in [
        ("nativeTaskProgram.py", "runtimeSha256"),
        ("nativeTwoRobotHandoff.py", "twoRobotRuntimeSha256"),
        ("taskProgramCapabilities.json", "capabilitiesSha256"),
    ]:
        if field == "twoRobotRuntimeSha256" and len(program["robots"]) == 1:
            continue  # Single-arm programs never import the handoff runtime.
        require(
            digest((code / "server/taskComposition" / file).read_bytes())
            == goal[field],
            "Authored runtime changed",
        )
    require(
        program
        == cfg["construction"]["taskProgram"]
        == goal["program"]
        == snapshot["construction"]["taskProgram"],
        "Authored goal changed",
    )
    return register_program_environment(
        REGISTERED_KITCHEN_ENVS[cfg["construction"]["taskClass"]], program
    )
