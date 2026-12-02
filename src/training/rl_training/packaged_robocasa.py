"""Run a downloaded, pinned scene with robosuite's native robot controller.

The package already contains the final MJCF and initial state. Rebuilding the
random kitchen would require the entire asset library and could choose a
different episode. Bind the original RoboCasa predicates to serialized fixture
regions instead. This adapter contains no motion policy.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.environments.robot_env import RobotEnv
from robocasa.models.fixtures import Sink, Drawer
from robocasa.models.objects.objects import MJCFObject
from robocasa.environments.kitchen.atomic.kitchen_drawer import ManipulateDrawer
from robocasa.environments.kitchen.atomic.kitchen_pick_place import PickPlaceCounterToSink


class SerializedSink(Sink):
    @property
    def pos(self):
        return self._position

    @property
    def rot(self):
        return self._yaw


class SerializedDrawer(Drawer):
    @property
    def size(self):
        return self._size


class _PredicateAdapter:
    """Bind one serialized RoboCasa task contract to the native predicate.

    The execution agent and harness remain task-agnostic.  A downloaded task
    package supplies the predicate identity and the adapter owns only the
    measured binding needed to evaluate that predicate.  New atomic tasks can
    register another adapter without adding a motion rule to the runtime.
    """

    contract_id = None

    def bind(self, env):
        raise NotImplementedError

    def check(self, env):
        raise NotImplementedError


class _CloseDrawerPredicate(_PredicateAdapter):
    contract_id = "robocasa.atomic.ManipulateDrawer"

    def bind(self, env):
        model, data = env.sim.model, env.sim.data
        opened = [
            i for i in range(model.njnt)
            if model.joint(i).name.endswith("_slidejoint")
            and data.qpos[model.jnt_qposadr[i]] < -.03
        ]
        if len(opened) != 1:
            raise ValueError("The saved drawer episode must identify exactly one open drawer")
        joint = opened[0]
        name = model.joint(joint).name.removesuffix("_slidejoint")
        # The serialized scene does not carry RoboCasa's task-constructor
        # fields.  Populate the minimal predicate context expected by the
        # native checker; this is metadata binding, not a motion policy.
        env.behavior = "close"
        env.drawer = SerializedDrawer.__new__(SerializedDrawer)
        env.drawer._name = name
        env.drawer._size = [0., -float(model.jnt_range[joint, 0]), 0.]
        env.predicate_bindings = {
            "adapter": self.contract_id,
            "predicate": "ManipulateDrawer._check_success",
            "drawer": name, "joint": model.joint(joint).name,
            "depth_m": env.drawer.size[1],
        }

    def check(self, env):
        return bool(ManipulateDrawer._check_success(env))


class _PickPlaceCounterToSinkPredicate(_PredicateAdapter):
    contract_id = "robocasa.atomic.PickPlaceCounterToSink"

    def bind(self, env):
        model, data = env.sim.model, env.sim.data
        regions = [
            i for i in range(model.ngeom)
            if "_reg_basin" in model.geom(i).name
            and model.geom(i).name.startswith("sink_")
        ]
        prefixes = {model.geom(i).name.split("_reg_")[0] for i in regions}
        if len(prefixes) != 1:
            raise ValueError("The saved task must identify one sink with authored basin regions")
        name = prefixes.pop()
        env.sink = SerializedSink.__new__(SerializedSink)
        env.sink._name = name
        env.sink._position = np.zeros(3)
        env.sink._yaw = 0.
        env.sink._regions = {}
        for i in regions:
            half = model.geom_size[i]
            center = data.geom_xpos[i]
            rotation = data.geom_xmat[i].reshape(3, 3)
            points = [center + rotation @ (half * signs) for signs in
                      ([-1,-1,-1], [1,-1,-1], [-1,1,-1], [-1,-1,1])]
            env.sink._regions[model.geom(i).name.split("_reg_")[1]] = dict(zip(
                ("p0", "px", "py", "pz"), points))
        obj = MJCFObject.__new__(MJCFObject)
        obj._name = "obj"
        env.objects = {"obj": obj}
        env.obj_body_id = {"obj": model.body_name2id("obj_main")}
        env.predicate_bindings = {
            "adapter": self.contract_id,
            "predicate": "PickPlaceCounterToSink._check_success",
            "object": "obj_main", "sink": name,
            "regions": {key: {p: v.tolist() for p, v in region.items()}
                        for key, region in env.sink._regions.items()},
        }

    def check(self, env):
        return bool(PickPlaceCounterToSink._check_success(env))


PREDICATE_ADAPTERS = {
    adapter.contract_id: adapter
    for adapter in (
        _CloseDrawerPredicate(),
        _PickPlaceCounterToSinkPredicate(),
    )
}


class PackagedRoboCasaEnv(RobotEnv):
    """Same 12D env.step boundary as the official PandaOmron environment."""

    # Use the same native fingerpad groups/contact test as a full kitchen,
    # including for measured post-release checkpoint observations.
    _check_grasp = ManipulationEnv._check_grasp

    def __init__(self, directory, *, images=True, shared_model=None):
        self.directory = Path(directory).resolve()
        self.shared_model = shared_model
        self.resource = json.loads((self.directory / "task.json").read_text())
        self.record = self.resource["currentVersion"]["metadata"]["legacyRecord"]
        self.conversion = json.loads((self.directory / "conversion.json").read_text())
        self.initial = json.loads((self.directory / "simulation/initial-state.json").read_text())
        manifest = json.loads((self.directory / "simulation/manifest.json").read_text())
        self.data_quality = {
            "visualTextures": manifest.get("visualTextures", "unverified"),
            "trainingVisualsVerified": False,
        }
        # This downloaded package is a physics export. Its manifest explicitly
        # says textures were removed for the GLB viewer; native RGB is diagnostic
        # until the original textured rendering has been restored and checked.
        if self.data_quality["visualTextures"] == "omitted-physics-identical":
            self.data_quality["reason"] = "Physics package omits original visual textures"
        environment = self.conversion.get("environment", {})
        self.task_name = environment.get("taskName")
        # New packages should carry this explicit contract.  The task-name
        # fallback keeps the two already downloaded fixtures compatible while
        # making the registry, rather than the runtime, the extension point.
        self.predicate_contract = (
            environment.get("predicateContract")
            or {
                "CloseDrawer": "robocasa.atomic.ManipulateDrawer",
                "PickPlaceCounterToSink": "robocasa.atomic.PickPlaceCounterToSink",
            }.get(self.task_name)
        )
        self.predicate_adapter = PREDICATE_ADAPTERS.get(self.predicate_contract)
        if self.predicate_adapter is None:
            raise ValueError(
                "Downloaded task lacks a registered native predicate contract: "
                f"{self.predicate_contract or self.task_name or 'unknown'}"
            )
        self.layout_id = self.conversion["environment"]["layoutId"]
        self.style_id = self.conversion["environment"]["styleId"]
        model_path = self.directory / "simulation/model.xml"
        visual_receipt = self.directory / "visuals/receipt.json"
        if visual_receipt.is_file():
            receipt = json.loads(visual_receipt.read_text())
            derived = self.directory / "visuals/model.xml"
            digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
            if (receipt["sourcePhysicsDigest"] != digest(model_path)
                    or receipt["modelDigest"] != digest(derived)
                    or any(digest(self.directory / "visuals" / name) != value
                           for name, value in receipt["images"].items())):
                raise ValueError("Recovered visual resources differ from their receipt; restore textures again")
            model_path = derived
            self.data_quality = {
                "visualTextures": receipt["visualTextures"],
                "trainingVisualsVerified": receipt["trainingVisualsVerified"],
                "missingMaterials": receipt["missingMaterials"],
                "sceneVersion": receipt["sceneVersion"],
                "artifactDigest": receipt["artifactDigest"],
            }
        tree = ET.parse(model_path)
        for element in tree.iter():
            if element.get("file"):
                element.set("file", str(self.directory / "simulation" / element.get("file")))
        self.xml = ET.tostring(tree.getroot(), encoding="unicode")
        self.predicate_bindings = {}
        super().__init__(
            robots="PandaOmron",
            controller_configs=load_composite_controller_config(robot="PandaOmron"),
            initialization_noise=None, control_freq=20, horizon=3000,
            ignore_done=True, hard_reset=False, load_model_on_init=False,
            has_renderer=False, has_offscreen_renderer=images, use_camera_obs=images,
            camera_names=["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"],
            camera_widths=320, camera_heights=240, renderer="mujoco",
            seed=0,
        )

    def _check_robot_configuration(self, robots):
        if robots != "PandaOmron":
            raise ValueError("The saved scene requires PandaOmron")

    @property
    def _visualizations(self):
        return super()._visualizations | {"grippers"}

    def _load_model(self):
        self._load_robots()
        # ID maps are only used for segmentation. RGB and native robot
        # references use the actual compiled model's names.
        self.model = SimpleNamespace(
            get_xml=lambda: self.xml, mujoco_objects=[],
            generate_id_mappings=lambda **kwargs: None,
        )

    def _initialize_sim(self, xml_string=None):
        if self.shared_model is None:
            return super()._initialize_sim(xml_string)
        from robosuite.utils.binding_utils import MjSim
        self.sim = MjSim(self.shared_model)
        self.sim.forward()
        self.initialize_time(self.control_freq)

    def _restore_state(self):
        data = self.sim.data._data
        for key, attr in (("qpos", "qpos"), ("qvel", "qvel"), ("ctrl", "ctrl"),
                          ("act", "act"), ("mocapPos", "mocap_pos"),
                          ("mocapQuat", "mocap_quat"), ("userdata", "userdata")):
            target = getattr(data, attr)
            values = np.asarray(self.initial.get(key, []), dtype=float)
            if target.size != values.size:
                raise ValueError(f"Packaged state dimension differs: {key}")
            target[:] = values.reshape(target.shape)
        data.time = self.initial.get("time", 0.)
        self.sim.forward()

    def _reset_internal(self):
        super()._reset_internal()
        # Robot.reset initializes controller/buffers and writes default joints.
        # Restore the authored episode afterwards and refresh every controller.
        self._restore_state()
        robot = self.robots[0]
        robot.composite_controller.update_state()
        for part, controller in robot.composite_controller.part_controllers.items():
            controller.update(force=True)
            if part in robot.arms:
                controller.update_initial_joints(self.sim.data.qpos[controller.qpos_index].copy())
        robot.composite_controller.reset()
        self._bind_predicate()

    def _bind_predicate(self):
        self.predicate_adapter.bind(self)

    def get_fixture(self, fixture):
        return fixture

    def get_ep_meta(self):
        return {"lang": self.conversion["environment"]["description"],
                "layout_id": self.layout_id, "style_id": self.style_id,
                "task": self.task_name, "predicate_bindings": self.predicate_bindings}

    def _check_success(self):
        if not self.predicate_bindings or self.predicate_adapter is None:
            return False
        return bool(self.predicate_adapter.check(self))

    def reward(self, action=None):
        return float(self._check_success())

    def replay_goal(self, data):
        """Check the original predicate on replayed state, after execution ends."""
        import mujoco
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.sim.model._model, spec))
        mujoco.mj_getState(self.sim.model._model, data, state, spec)
        mujoco.mj_setState(self.sim.model._model, self.sim.data._data, state, spec)
        self.sim.forward()
        return self._check_success()
