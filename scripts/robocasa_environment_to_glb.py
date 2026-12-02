#!/usr/bin/env python3
"""Convert a deterministic RoboCasa reset state into a display GLB."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import mujoco
try:
    from preview_texture_encoding import cached_texture_encoding
except ModuleNotFoundError:
    from scripts.preview_texture_encoding import cached_texture_encoding


SCRIPT_ROOT = Path(__file__).resolve().parent
CORE_PATH = SCRIPT_ROOT / "robocasa_mjcf_to_glb.py"
SPEC = importlib.util.spec_from_file_location("synreal_robocasa_mjcf_to_glb", CORE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Unable to load RoboCasa GLB converter: {CORE_PATH}")
CORE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CORE)

CONVERTER_VERSION = f"environment-display-1.4.0+core-{CORE.CONVERTER_VERSION}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--initial-state", required=True)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--entity-map", required=True)
    parser.add_argument("--source-key", required=True)
    parser.add_argument("--output-glb", required=True)
    parser.add_argument("--output-manifest", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = Path(args.model).resolve(strict=True)
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    CORE.apply_simulator_state(model, data, CORE.read_json(Path(args.initial_state)))
    CORE.clamp_limited_joint_positions(model, data)
    mujoco.mj_forward(model, data)

    return write_projection(model, data, model_path, CORE.read_json(Path(args.environment)),
        CORE.read_json(Path(args.entity_map)), args.source_key, args.output_glb, args.output_manifest)


def write_projection(model, data, model_path, environment, entity_map, source_key, output_glb, output_manifest,
                     *, shared_cache=False, cache_stats=None):
    """Project the caller's already-restored model/state without changing it."""
    entities = CORE.entity_manifest(model, {}, entity_map)
    robot_body_ids = {
        int(body_id)
        for entity in entities
        if entity["kind"] == "robot"
        for body_id in entity["bodyIds"]
    }
    robot_embedded = environment.get("selection", {}).get("mode") == "task-reset"
    allowed_body_ids = set(range(int(model.nbody)))
    if not robot_embedded:
        allowed_body_ids -= robot_body_ids
    texture_cache = {}
    scene, body_nodes, conversion = CORE.build_scene(
        model,
        data,
        allowed_body_ids,
        model_root=model_path.parent if model_path is not None else None,
        texture_cache=texture_cache,
    )
    if not body_nodes:
        raise RuntimeError("The RoboCasa environment did not contain visible non-robot geometry.")

    extras = CORE.gltf_extras(model, data, allowed_body_ids)
    shared = None
    if shared_cache:
        try:
            from shared_preview_cache import generator_texture_cache
        except ModuleNotFoundError:
            from scripts.shared_preview_cache import generator_texture_cache
        shared = generator_texture_cache()
    try:
        with cached_texture_encoding(texture_cache.values(), shared_cache=shared) as encoding:
            glb = CORE.inject_gltf_extras(
                scene.export(file_type="glb"),
                extras,
            )
        if cache_stats is not None:
            cache_stats.update(encoding)
    finally:
        if shared is not None:
            shared.close()
    render_stats = CORE.glb_render_stats(glb)
    CORE.validate_glb_materials(render_stats, conversion, "display environment")
    articulation = environment_articulation(model, data, allowed_body_ids, extras)
    robot_reset_poses = [
        {
            "rootBody": entity["rootBody"],
            "position": CORE.finite_list(data.xpos[int(entity["rootBodyId"])]),
            "quaternion": [
                float(data.xquat[int(entity["rootBodyId"])][1]),
                float(data.xquat[int(entity["rootBodyId"])][2]),
                float(data.xquat[int(entity["rootBodyId"])][3]),
                float(data.xquat[int(entity["rootBodyId"])][0]),
            ],
            "quaternionOrder": "xyzw",
            "space": "mujoco-world",
            "modelSpace": "root-body-local",
        }
        for entity in entities
        if entity["kind"] == "robot"
    ]
    manifest = {
        "schemaVersion": 1,
        "kind": "robocasa-environment-display-projection",
        "sourceKey": source_key,
        "sourceDigest": environment.get("sourceDigest", ""),
        "converter": {"name": "synreal-robocasa-environment-glb", "version": CONVERTER_VERSION},
        "environment": environment.get("environment", {}),
        "selection": environment.get("selection", {}),
        "robots": robot_reset_poses,
        "entities": {
            "cameras": CORE.camera_manifest(model, data),
        },
        "render": {
            "format": "glb",
            "nodeCount": sum(len(nodes) for nodes in body_nodes.values()),
            "includedBodyCount": len(body_nodes),
            "excludedRobotBodyCount": 0 if robot_embedded else len(robot_body_ids),
            "robotEmbedded": robot_embedded,
            **conversion,
            **render_stats,
        },
        "articulation": {**articulation, "renderDigest": hashlib.sha256(glb).hexdigest()},
        "output": {"glbSha256": hashlib.sha256(glb).hexdigest(), "glbByteSize": len(glb)},
    }
    write_atomic(Path(output_glb).resolve(), glb)
    write_atomic(
        Path(output_manifest).resolve(),
        (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"),
    )
    print(json.dumps({
        "status": "passed",
        "bytes": len(glb),
        "nodes": manifest["render"]["nodeCount"],
        "joints": len(articulation["joints"]),
        "converterVersion": CONVERTER_VERSION,
    }, sort_keys=True), flush=True)
    return 0


def environment_articulation(model, data, allowed_body_ids, extras=None):
    """Keep the sidecar and GLB bound to the caller's same native state."""
    extras = extras or CORE.gltf_extras(model, data, allowed_body_ids)
    native_joints = {joint["name"]: joint for joint in CORE.joint_manifest(model, data)}
    return {
        "schemaVersion": 1,
        "joints": [{**joint, "initialValue": native_joints[joint["name"]]["initialValue"]}
                   for joint in extras["synrealPhysicsJoints"]],
        "bodies": [body for body in CORE.body_transforms(model, data) if body["id"] in allowed_body_ids],
    }


def write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


if __name__ == "__main__":
    raise SystemExit(main())
