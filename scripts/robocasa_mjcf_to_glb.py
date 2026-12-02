#!/usr/bin/env python3
"""Build a browser projection and replay manifest from a resolved RoboCasa MJCF."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals


SCHEMA_VERSION = 1
CONVERTER_VERSION = "1.11.0"
VISUAL_GEOM_GROUP = 1
OFFSTAGE_GEOM_Z_METERS = 5.0
RGB_TEXTURE_ROLE = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
RGBA_TEXTURE_ROLE = int(mujoco.mjtTextureRole.mjTEXROLE_RGBA)
ENTITY_PREVIEW_CAMERA = {
    "viewDirection": [0.72, -0.86, 0.62],
    "up": [0.0, 0.0, 1.0],
    "fov": 42.0,
    "padding": 1.22,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--initial-state", required=True)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--entity-map", required=True)
    parser.add_argument("--output-glb", required=True)
    parser.add_argument("--output-scene-glb", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--output-entities-dir", default="")
    parser.add_argument("--source-digest", required=True)
    parser.add_argument("--dataset-version", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = Path(args.model).resolve()
    output_glb = Path(args.output_glb).resolve()
    output_manifest = Path(args.output_manifest).resolve()
    initial_state = read_json(Path(args.initial_state))
    trace = read_json(Path(args.trace))
    entity_map = read_json(Path(args.entity_map))

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    apply_simulator_state(model, data, initial_state)
    mujoco.mj_forward(model, data)

    texture_cache: dict[int, Image.Image] = {}
    scene, body_nodes, conversion = build_scene(model, data, model_root=model_path.parent, texture_cache=texture_cache)
    if not body_nodes:
        raise RuntimeError("The resolved RoboCasa model did not contain visible geometry.")

    output_glb.parent.mkdir(parents=True, exist_ok=True)
    glb = inject_gltf_extras(scene.export(file_type="glb"), gltf_extras(model, data))
    render_stats = glb_render_stats(glb)
    validate_glb_materials(render_stats, conversion, "full scene")
    output_glb.write_bytes(glb)

    entities = entity_manifest(model, body_nodes, entity_map)
    robot_body_ids = {
        int(body_id)
        for entity in entities
        if entity["kind"] == "robot"
        for body_id in entity["bodyIds"]
    }
    scene_body_ids = set(range(int(model.nbody))) - robot_body_ids
    scene_only, scene_body_nodes, scene_conversion = build_scene(
        model,
        data,
        scene_body_ids,
        model_root=model_path.parent,
        texture_cache=texture_cache,
    )
    scene_glb = inject_gltf_extras(
        scene_only.export(file_type="glb"),
        gltf_extras(model, data, scene_body_ids),
    )
    scene_render_stats = glb_render_stats(scene_glb)
    validate_glb_materials(scene_render_stats, scene_conversion, "scene without robot")
    output_scene_glb = Path(args.output_scene_glb).resolve()
    output_scene_glb.parent.mkdir(parents=True, exist_ok=True)
    output_scene_glb.write_bytes(scene_glb)

    entity_artifacts = []
    if args.output_entities_dir:
        entity_root = Path(args.output_entities_dir).resolve()
        entity_root.mkdir(parents=True, exist_ok=True)
        for entity in entities:
            root_body_id = int(entity["rootBodyId"])
            world_to_entity = np.linalg.inv(body_pose_matrix(data, root_body_id))
            entity_scene, _nodes, _conversion = build_scene(
                model,
                data,
                set(entity["bodyIds"]),
                world_to_scene=world_to_entity,
                base_frame=f"robocasa-entity::{entity['rootBody']}",
                model_root=model_path.parent,
                texture_cache=texture_cache,
            )
            entity_glb = inject_gltf_extras(
                entity_scene.export(file_type="glb"),
                gltf_extras(model, data, set(entity["bodyIds"]), world_to_scene=world_to_entity),
            )
            entity_render_stats = glb_render_stats(entity_glb)
            validate_glb_materials(entity_render_stats, _conversion, entity["id"])
            entity_path = entity_root / f"{entity['id']}.glb"
            entity_path.write_bytes(entity_glb)
            entity_artifacts.append({
                "id": entity["id"],
                "path": entity_path.name,
                "sha256": sha256_bytes(entity_glb),
                "byteSize": len(entity_glb),
                "render": entity_render_stats,
            })

    initial_bodies = body_transforms(model, data)
    joints = joint_manifest(model, data)
    initial_cameras = camera_manifest(model, data)
    replay_steps = replay_manifest(model, data, trace)
    target = resolve_target(entity_map, joints)
    manifest = {
        "schemaVersion": SCHEMA_VERSION,
        "kind": "robocasa-materialized-viewer-projection",
        "datasetVersionId": args.dataset_version,
        "sourceDigest": args.source_digest,
        "converter": {
            "name": "synreal-robocasa-mjcf-glb",
            "version": CONVERTER_VERSION,
            "mujocoVersion": mujoco.__version__,
            "trimeshVersion": trimesh.__version__,
        },
        "coordinateSystem": {
            "source": "mujoco-world",
            "units": "meters",
            "upAxis": "Z",
            "handedness": "right",
        },
        "fidelity": {
            "label": "materialized",
            "claims": ["visual", "articulation", "semantic"],
            "authoritativePhysics": False,
            "approximated": conversion["approximated"],
            "unsupported": conversion["unsupported"],
        },
        "model": {
            "bodyCount": int(model.nbody),
            "jointCount": int(model.njnt),
            "geomCount": int(model.ngeom),
            "cameraCount": int(model.ncam),
            "qposCount": int(model.nq),
        },
        "visualProfile": visual_profile(model),
        "render": {
            "format": "glb",
            "nodeCount": sum(len(nodes) for nodes in body_nodes.values()),
            "bodyNodes": body_nodes,
            "includedGeomCount": conversion["includedGeomCount"],
            "skippedGeomCount": conversion["skippedGeomCount"],
            "skippedOffstageGeomCount": conversion["skippedOffstageGeomCount"],
            "texturedGeomCount": conversion["texturedGeomCount"],
            "sourceTextureCount": conversion["sourceTextureCount"],
            **render_stats,
        },
        "sceneRender": {
            "format": "glb",
            "nodeCount": sum(len(nodes) for nodes in scene_body_nodes.values()),
            "bodyNodes": scene_body_nodes,
            "excludedEntityKinds": ["robot"],
            **scene_conversion,
            **scene_render_stats,
        },
        "entities": {
            "bodies": initial_bodies,
            "joints": joints,
            "cameras": initial_cameras,
            "targetDrawer": target,
            "catalog": entities,
        },
        "replay": {
            "schemaVersion": 1,
            "mode": "recorded-visual-articulation",
            "steps": replay_steps,
        },
    }
    manifest["output"] = {
        "glbSha256": sha256_bytes(glb),
        "glbByteSize": len(glb),
        "sceneGlbSha256": sha256_bytes(scene_glb),
        "sceneGlbByteSize": len(scene_glb),
        "entityArtifacts": entity_artifacts,
    }
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    print(canonical_json({
        "status": "passed",
        "glb": str(output_glb),
        "manifest": str(output_manifest),
        "nodes": manifest["render"]["nodeCount"],
        "sceneNodes": manifest["sceneRender"]["nodeCount"],
        "bodies": len(body_nodes),
    }), flush=True)
    return 0


def build_scene(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    allowed_body_ids: set[int] | None = None,
    world_to_scene: np.ndarray | None = None,
    base_frame: str = "robocasa-world",
    model_root: Path | None = None,
    texture_cache: dict[int, Image.Image] | None = None,
) -> tuple[trimesh.Scene, dict[str, list[str]], dict[str, Any]]:
    # Preserve the established RoboCasa display policy around the shared core.
    try:
        from mjcf_scene_projection import project_mjcf_scene
    except ModuleNotFoundError:
        from scripts.mjcf_scene_projection import project_mjcf_scene
    return project_mjcf_scene(
        model=model, data=data, geometry_api=globals(), allowed_body_ids=allowed_body_ids,
        world_to_scene=world_to_scene, base_frame=base_frame, model_root=model_root,
        texture_cache=texture_cache, visual_groups=(VISUAL_GEOM_GROUP,),
        offstage_z=OFFSTAGE_GEOM_Z_METERS,
    )


def entity_manifest(model: mujoco.MjModel, body_nodes: dict[str, list[str]], entity_map: dict[str, Any]) -> list[dict[str, Any]]:
    """Classify semantic top-level bodies without publishing anonymous geometry rows."""
    children: dict[int, list[int]] = {}
    for body_id in range(int(model.nbody)):
        children.setdefault(int(model.body_parentid[body_id]), []).append(body_id)
    roots = [body_id for body_id in children.get(0, []) if body_id != 0]
    root_names = {body_id: object_name(model, mujoco.mjtObj.mjOBJ_BODY, body_id, f"body-{body_id}") for body_id in roots}
    joint_by_body: dict[int, list[int]] = {}
    for joint_id in range(int(model.njnt)):
        joint_by_body.setdefault(int(model.jnt_bodyid[joint_id]), []).append(joint_id)
    target_name = str((entity_map.get("targetDrawer") or {}).get("fixtureName") or "")
    entities = []
    for root_id in roots:
        root_name = root_names[root_id]
        if root_name in {"left_eef_target", "right_eef_target"}:
            continue
        body_ids = descendants(model, root_id, children)
        body_names = [object_name(model, mujoco.mjtObj.mjOBJ_BODY, body_id, f"body-{body_id}") for body_id in body_ids]
        root_joints = joint_by_body.get(root_id, [])
        has_free_joint = any(int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE) for joint_id in root_joints)
        is_robot = root_name == "robot0_base" or root_name.startswith(("robot0_", "mobilebase0_", "gripper0_"))
        kind = "robot" if is_robot else "object" if has_free_joint or root_name.startswith(("drawer_obj", "distr_")) else "fixture"
        entity_id = f"robocasa-{kind}-{slug(root_name)}"
        joints = [joint_manifest_item(model, joint_id) for joint_id in range(int(model.njnt)) if int(model.jnt_bodyid[joint_id]) in body_ids]
        node_names = [node for name in body_names for node in body_nodes.get(name, [])]
        entities.append({
            "id": entity_id,
            "name": root_name,
            "label": display_name(root_name),
            "kind": kind,
            "rootBodyId": root_id,
            "rootBody": root_name,
            "coordinateFrame": {
                "space": "root-body-local",
                "rootBody": root_name,
                "sourceSpace": "mujoco-world",
            },
            "previewCamera": dict(ENTITY_PREVIEW_CAMERA),
            "bodyIds": body_ids,
            "bodyNames": body_names,
            "jointNames": [joint["name"] for joint in joints],
            "joints": joints,
            "nodeNames": node_names,
            "target": bool(target_name and (root_name == target_name or target_name.startswith(root_name) or root_name.startswith(target_name))),
        })
    return entities


def descendants(model: mujoco.MjModel, root_id: int, children: dict[int, list[int]]) -> list[int]:
    result = []
    pending = [root_id]
    while pending:
        body_id = pending.pop(0)
        result.append(body_id)
        pending[0:0] = children.get(body_id, [])
    return result


def joint_manifest_item(model: mujoco.MjModel, joint_id: int) -> dict[str, Any]:
    body_id = int(model.jnt_bodyid[joint_id])
    parent_id = int(model.body_parentid[body_id])
    joint_type = joint_type_name(int(model.jnt_type[joint_id]))
    item = {
        "name": object_name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id, f"joint-{joint_id}"),
        "type": joint_type,
        "limited": bool(model.jnt_limited[joint_id]),
        "body0": f"/robocasa/{object_name(model, mujoco.mjtObj.mjOBJ_BODY, parent_id, f'body-{parent_id}')}",
        "body1": f"/robocasa/{object_name(model, mujoco.mjtObj.mjOBJ_BODY, body_id, f'body-{body_id}')}",
        "axis": finite_list(model.jnt_axis[joint_id]),
        "lowerLimit": float(model.jnt_range[joint_id][0]) if bool(model.jnt_limited[joint_id]) else None,
        "upperLimit": float(model.jnt_range[joint_id][1]) if bool(model.jnt_limited[joint_id]) else None,
        "localPos0": finite_list(model.jnt_pos[joint_id]),
        "localRot0": [1, 0, 0, 0],
        "localPos1": [0, 0, 0],
        "localRot1": [1, 0, 0, 0],
        "coordinateFrame": "mujoco-child-body",
        "enabled": True,
    }
    if joint_type == "hinge":
        item["angleUnit"] = "radian"
    return item


def gltf_extras(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    allowed_body_ids: set[int] | None = None,
    world_to_scene: np.ndarray | None = None,
) -> dict[str, Any]:
    scene_transform = np.eye(4, dtype=np.float64) if world_to_scene is None else np.asarray(world_to_scene, dtype=np.float64)
    bodies = []
    for body_id in range(int(model.nbody)):
        if allowed_body_ids is not None and body_id not in allowed_body_ids:
            continue
        name = object_name(model, mujoco.mjtObj.mjOBJ_BODY, body_id, f"body-{body_id}")
        parent_id = int(model.body_parentid[body_id]) if body_id else None
        parent_in_scope = parent_id is not None and (allowed_body_ids is None or parent_id in allowed_body_ids)
        parent_name = object_name(model, mujoco.mjtObj.mjOBJ_BODY, parent_id, f"body-{parent_id}") if parent_in_scope else None
        body_transform = scene_transform @ body_pose_matrix(data, body_id)
        bodies.append({
            "id": body_id,
            "path": f"/robocasa/{name}",
            "name": name,
            "parentId": parent_id if parent_in_scope else None,
            "parentPath": f"/robocasa/{parent_name}" if parent_name else None,
            "worldPosition": finite_list(body_transform[:3, 3]),
            "worldRotation": matrix_to_wxyz(body_transform),
            "colliders": [],
        })
    joints = []
    for joint_id in range(int(model.njnt)):
        item = joint_manifest_item(model, joint_id)
        if allowed_body_ids is not None and int(model.jnt_bodyid[joint_id]) not in allowed_body_ids:
            continue
        parent_id = int(model.body_parentid[int(model.jnt_bodyid[joint_id])])
        if allowed_body_ids is not None and parent_id not in allowed_body_ids:
            continue
        item.update({"path": f"/robocasa/joint/{item['name']}", "usdType": "PhysicsPrismaticJoint" if item["type"] == "slide" else "PhysicsRevoluteJoint"})
        item["type"] = "prismatic" if item["type"] == "slide" else "revolute" if item["type"] == "hinge" else item["type"]
        if item["type"] in {"prismatic", "revolute"}:
            # The exported meshes already include this qpos. Viewer motion is
            # relative to the exported pose, not relative to qpos=0.
            item["position"] = float(data.qpos[int(model.jnt_qposadr[joint_id])])
        joints.append(item)
    return {
        "synrealRigidBodies": bodies,
        "synrealPhysicsJoints": joints,
        "robocasaMaterialSemantics": visual_profile(model)["materials"],
    }


def inject_gltf_extras(glb: bytes, extras: dict[str, Any]) -> bytes:
    """Add top-level extras to a GLB emitted by trimesh without a second GLTF dependency."""
    if not extras or len(glb) < 20 or glb[:4] != b"glTF":
        return glb
    version, total_length = struct.unpack_from("<II", glb, 4)
    offset = 12
    chunks = []
    while offset + 8 <= len(glb):
        length, kind = struct.unpack_from("<II", glb, offset)
        chunks.append((kind, glb[offset + 8:offset + 8 + length]))
        offset += 8 + length
    if not chunks or chunks[0][0] != 0x4E4F534A:
        return glb
    document = json.loads(chunks[0][1].rstrip(b" \t\r\n\0"))
    document["extras"] = {**document.get("extras", {}), **extras}
    semantics_by_name = {
        item.get("name"): item
        for item in extras.get("robocasaMaterialSemantics", [])
        if item.get("name")
    }
    uses_specular_extension = False
    for material in document.get("materials", []):
        semantics = semantics_by_name.get(material.get("name"))
        if not semantics:
            continue
        specular = float((semantics.get("specular") or [0.0])[0])
        reflectance = float(semantics.get("reflectance") or 0.0)
        material["extras"] = {**material.get("extras", {}), "mujoco": semantics}
        if specular <= 0.0 and reflectance <= 0.0:
            continue
        material.setdefault("extensions", {})["KHR_materials_specular"] = {
            "specularFactor": float(np.clip(max(specular, reflectance), 0.0, 1.0)),
            "specularColorFactor": [1.0, 1.0, 1.0],
        }
        uses_specular_extension = True
    if uses_specular_extension:
        document["extensionsUsed"] = sorted(set(document.get("extensionsUsed", [])) | {"KHR_materials_specular"})
    # MuJoCo repeats texture coordinates by default.  glTF also specifies
    # repeat wrapping as its default, but writing it explicitly prevents
    # renderer-specific sampler substitution for texrepeat coordinates.
    samplers = document.setdefault("samplers", [])
    repeat_sampler = next(
        (index for index, sampler in enumerate(samplers)
         if sampler.get("wrapS", 10497) == 10497 and sampler.get("wrapT", 10497) == 10497),
        None,
    )
    if repeat_sampler is None:
        repeat_sampler = len(samplers)
        samplers.append({"wrapS": 10497, "wrapT": 10497})
    for texture in document.get("textures", []):
        texture["sampler"] = repeat_sampler
    deduplicate_gltf_texture_resources(document)
    json_bytes = json.dumps(document, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
    rebuilt = bytearray(b"glTF" + struct.pack("<II", version, 0))
    for index, (kind, chunk) in enumerate(chunks):
        payload = json_bytes if index == 0 else chunk
        rebuilt += struct.pack("<II", len(payload), kind) + payload
    struct.pack_into("<I", rebuilt, 8, len(rebuilt))
    return bytes(rebuilt)


def deduplicate_gltf_texture_resources(document: dict[str, Any]) -> None:
    """Collapse aliases emitted by trimesh before browsers allocate GPU textures."""
    images = document.get("images", [])
    image_remap, unique_images = deduplicate_indexed_resources(
        images,
        lambda image: canonical_json({
            "bufferView": image.get("bufferView"),
            "mimeType": image.get("mimeType"),
            "uri": image.get("uri"),
        }),
    )
    if images:
        document["images"] = unique_images

    textures = document.get("textures", [])
    for texture in textures:
        source = texture.get("source")
        if isinstance(source, int) and source in image_remap:
            texture["source"] = image_remap[source]
    texture_remap, unique_textures = deduplicate_indexed_resources(
        textures,
        lambda texture: canonical_json({key: value for key, value in texture.items() if key != "name"}),
    )
    if textures:
        document["textures"] = unique_textures
    for material in document.get("materials", []):
        remap_material_texture_indices(material, texture_remap)


def deduplicate_indexed_resources(resources: list[dict[str, Any]], key_for) -> tuple[dict[int, int], list[dict[str, Any]]]:
    remap: dict[int, int] = {}
    unique: list[dict[str, Any]] = []
    index_by_key: dict[str, int] = {}
    for old_index, resource in enumerate(resources):
        key = key_for(resource)
        new_index = index_by_key.get(key)
        if new_index is None:
            new_index = len(unique)
            index_by_key[key] = new_index
            unique.append(resource)
        remap[old_index] = new_index
    return remap, unique


def remap_material_texture_indices(value: Any, texture_remap: dict[int, int], parent_key: str = "") -> None:
    if isinstance(value, list):
        for item in value:
            remap_material_texture_indices(item, texture_remap, parent_key)
        return
    if not isinstance(value, dict):
        return
    if "texture" in parent_key.lower() and isinstance(value.get("index"), int):
        value["index"] = texture_remap.get(value["index"], value["index"])
    for key, child in value.items():
        remap_material_texture_indices(child, texture_remap, key)


def glb_render_stats(glb: bytes) -> dict[str, int]:
    if len(glb) < 20 or glb[:4] != b"glTF":
        raise RuntimeError("The projection exporter did not return a GLB.")
    json_length, json_kind = struct.unpack_from("<II", glb, 12)
    if json_kind != 0x4E4F534A:
        raise RuntimeError("The projection GLB does not start with a JSON chunk.")
    document = json.loads(glb[20:20 + json_length].rstrip(b" \t\r\n\0"))
    primitives = [primitive for mesh in document.get("meshes", []) for primitive in mesh.get("primitives", [])]
    return {
        "materialCount": len(document.get("materials", [])),
        "textureCount": len(document.get("textures", [])),
        "imageCount": len(document.get("images", [])),
        "uvPrimitiveCount": sum("TEXCOORD_0" in primitive.get("attributes", {}) for primitive in primitives),
        "vertexColorPrimitiveCount": sum("COLOR_0" in primitive.get("attributes", {}) for primitive in primitives),
    }


def validate_glb_materials(stats: dict[str, int], conversion: dict[str, Any], label: str) -> None:
    if conversion["includedGeomCount"] > 0 and stats["materialCount"] <= 0:
        raise RuntimeError(f"The {label} GLB lost all source material colors.")
    if conversion["texturedGeomCount"] <= 0:
        return
    if stats["textureCount"] <= 0 or stats["imageCount"] <= 0 or stats["uvPrimitiveCount"] <= 0:
        raise RuntimeError(f"The {label} GLB lost source textures or texture coordinates.")


def wxyz_to_wxyz(value: Any) -> list[float]:
    return finite_list(value)


def slug(value: str) -> str:
    return "-".join("".join(char.lower() if char.isalnum() else "-" for char in value).split("-"))


def display_name(value: str) -> str:
    return value.replace("_", " ").replace("-", " ").strip().title()


def create_geometry(
    model: mujoco.MjModel,
    geom_id: int,
    rgba: np.ndarray,
    *,
    model_root: Path | None = None,
    texture_cache: dict[int, Image.Image] | None = None,
) -> trimesh.Trimesh | None:
    geom_type = int(model.geom_type[geom_id])
    size = np.asarray(model.geom_size[geom_id], dtype=np.float64)
    mesh_id = -1
    if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh_id = int(model.geom_dataid[geom_id])
        if mesh_id < 0:
            return None
        vertex_start = int(model.mesh_vertadr[mesh_id])
        vertex_count = int(model.mesh_vertnum[mesh_id])
        face_start = int(model.mesh_faceadr[mesh_id])
        face_count = int(model.mesh_facenum[mesh_id])
        vertices = np.asarray(model.mesh_vert[vertex_start:vertex_start + vertex_count], dtype=np.float64).copy()
        faces = np.asarray(model.mesh_face[face_start:face_start + face_count], dtype=np.int64).copy()
        geometry = trimesh.Trimesh(vertices=vertices, faces=faces, process=False, validate=False)
    elif geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        geometry = trimesh.creation.box(extents=np.maximum(size[:3] * 2.0, 1e-6))
    elif geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        geometry = trimesh.creation.icosphere(subdivisions=2, radius=max(float(size[0]), 1e-6))
    elif geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        geometry = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        geometry.apply_scale(np.maximum(size[:3], 1e-6))
    elif geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        geometry = trimesh.creation.cylinder(radius=max(float(size[0]), 1e-6), height=max(float(size[1]) * 2.0, 1e-6), sections=32)
    elif geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        geometry = trimesh.creation.capsule(radius=max(float(size[0]), 1e-6), height=max(float(size[1]) * 2.0, 1e-6), count=[16, 16])
    elif geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE):
        half_x = max(float(size[0]), 10.0) if math.isfinite(float(size[0])) else 10.0
        half_y = max(float(size[1]), 10.0) if math.isfinite(float(size[1])) else 10.0
        geometry = trimesh.creation.box(extents=[half_x * 2.0, half_y * 2.0, 0.002])
    else:
        return None

    material_id = int(model.geom_matid[geom_id])
    texture_id = material_texture_id(model, material_id)
    material = create_pbr_material(
        model,
        material_id,
        rgba,
        texture_id,
        model_root=model_root,
        texture_cache=texture_cache if texture_cache is not None else {},
    )
    uv = None
    if texture_id >= 0:
        # MuJoCo cube textures are sampled from the face normal/direction,
        # not from authored mesh UVs.  Use the same deterministic projection
        # for both primitive and mesh geoms.
        is_cube_texture = texture_is_cube(model, texture_id)
        texuniform = material_is_texuniform(model, material_id)
        if mesh_id >= 0 and not is_cube_texture:
            geometry, uv = mesh_with_texture_coordinates(model, mesh_id, geometry, material_id)
        if uv is None:
            geometry, uv = geometry_with_generated_uv(
                geometry,
                geom_type,
                material_repeat(model, material_id),
                cube_texture=is_cube_texture,
                texuniform=texuniform,
            )
    geometry.visual = TextureVisuals(uv=uv, material=material)
    return geometry


def material_texture_id(model: mujoco.MjModel, material_id: int) -> int:
    if material_id < 0:
        return -1
    rgba_id = int(model.mat_texid[material_id, RGBA_TEXTURE_ROLE])
    return rgba_id if rgba_id >= 0 else int(model.mat_texid[material_id, RGB_TEXTURE_ROLE])


def create_pbr_material(
    model: mujoco.MjModel,
    material_id: int,
    rgba: np.ndarray,
    texture_id: int,
    *,
    model_root: Path | None,
    texture_cache: dict[int, Image.Image],
) -> PBRMaterial:
    name = object_name(model, mujoco.mjtObj.mjOBJ_MATERIAL, material_id, f"material-{material_id}") if material_id >= 0 else None
    color = np.clip(np.round(np.asarray(rgba, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
    metallic = 0.0
    roughness = 1.0
    emissive = None
    if material_id >= 0:
        compiled_metallic = float(getattr(model, "mat_metallic", np.zeros(int(model.nmat)))[material_id])
        compiled_roughness = float(getattr(model, "mat_roughness", np.full(int(model.nmat), -1.0))[material_id])
        compiled_shininess = float(getattr(model, "mat_shininess", np.zeros(int(model.nmat)))[material_id])
        metallic = float(np.clip(compiled_metallic, 0.0, 1.0)) if compiled_metallic >= 0.0 else 0.0
        roughness = material_roughness(compiled_roughness, compiled_shininess)
        emission = float(getattr(model, "mat_emission", np.zeros(int(model.nmat)))[material_id])
        if emission > 0.0:
            emissive = np.clip(np.asarray(rgba[:3], dtype=np.float64) * emission, 0.0, 1.0).tolist()
    image = texture_image(model, texture_id, model_root, texture_cache) if texture_id >= 0 else None
    return PBRMaterial(
        name=name,
        baseColorFactor=color,
        baseColorTexture=image,
        metallicFactor=metallic,
        roughnessFactor=roughness,
        emissiveFactor=emissive,
        alphaMode="BLEND" if int(color[3]) < 255 else "OPAQUE",
        doubleSided=True,
    )


def material_roughness(compiled_roughness: float, compiled_shininess: float) -> float:
    if math.isfinite(compiled_roughness) and compiled_roughness >= 0.0:
        return float(np.clip(compiled_roughness, 0.04, 1.0))
    # MuJoCo stores shininess in [0, 1] and scales it to a legacy
    # Blinn-Phong exponent. Some imported RoboCasa materials retain a negative
    # sentinel here, so normalize before mapping to perceptual GGX roughness.
    shininess = float(np.clip(compiled_shininess, 0.0, 1.0)) if math.isfinite(compiled_shininess) else 0.0
    return float(np.clip(math.sqrt(2.0 / (shininess * 128.0 + 2.0)), 0.04, 1.0))


def texture_image(
    model: mujoco.MjModel,
    texture_id: int,
    model_root: Path | None,
    cache: dict[int, Image.Image],
) -> Image.Image:
    cached = cache.get(texture_id)
    if cached is not None:
        return cached
    path_address = int(model.tex_pathadr[texture_id])
    if model_root is not None and path_address >= 0:
        relative_path = bytes(model.paths[path_address:]).split(b"\0", 1)[0].decode("utf-8", errors="surrogateescape")
        source_path = (model_root / relative_path).resolve()
        if source_path.is_file():
            image = Image.open(source_path)
            cache[texture_id] = image
            return image

    width = int(model.tex_width[texture_id])
    height = int(model.tex_height[texture_id])
    channels = int(model.tex_nchannel[texture_id])
    address = int(model.tex_adr[texture_id])
    length = width * height * channels
    pixels = np.asarray(model.tex_data[address:address + length], dtype=np.uint8).reshape(height, width, channels)
    mode = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}.get(channels)
    if mode is None:
        raise RuntimeError(f"Unsupported MuJoCo texture channel count: {channels}")
    image = Image.fromarray(pixels, mode=mode)
    cache[texture_id] = image
    return image


def material_repeat(model: mujoco.MjModel, material_id: int) -> np.ndarray:
    if material_id < 0:
        return np.ones(2, dtype=np.float64)
    return np.maximum(np.asarray(model.mat_texrepeat[material_id], dtype=np.float64), 1e-6)


def material_is_texuniform(model: mujoco.MjModel, material_id: int) -> bool:
    values = getattr(model, "mat_texuniform", None)
    return bool(material_id >= 0 and values is not None and int(values[material_id]))


def material_reflectance(model: mujoco.MjModel, material_id: int) -> float:
    values = getattr(model, "mat_reflectance", None)
    return float(values[material_id]) if material_id >= 0 and values is not None else 0.0


def texture_is_cube(model: mujoco.MjModel, texture_id: int) -> bool:
    if texture_id < 0:
        return False
    texture_type = getattr(model, "tex_type", None)
    if texture_type is None:
        return False
    try:
        return int(texture_type[texture_id]) == int(mujoco.mjtTexture.mjTEXTURE_CUBE)
    except (AttributeError, ValueError):
        return False


def mesh_with_texture_coordinates(
    model: mujoco.MjModel,
    mesh_id: int,
    geometry: trimesh.Trimesh,
    material_id: int,
) -> tuple[trimesh.Trimesh, np.ndarray | None]:
    texcoord_address = int(model.mesh_texcoordadr[mesh_id])
    texcoord_count = int(model.mesh_texcoordnum[mesh_id])
    if texcoord_address < 0 or texcoord_count <= 0:
        return geometry, None
    face_address = int(model.mesh_faceadr[mesh_id])
    face_count = int(model.mesh_facenum[mesh_id])
    face_texcoords = np.asarray(model.mesh_facetexcoord[face_address:face_address + face_count], dtype=np.int64)
    if face_texcoords.shape != geometry.faces.shape or np.any(face_texcoords < 0) or np.any(face_texcoords >= texcoord_count):
        return geometry, None
    coordinates = np.asarray(
        model.mesh_texcoord[texcoord_address:texcoord_address + texcoord_count],
        dtype=np.float64,
    )
    corner_vertices = np.asarray(geometry.vertices[geometry.faces.reshape(-1)], dtype=np.float64)
    corner_uv = coordinates[face_texcoords.reshape(-1)].copy()
    # MuJoCo compiles authored OBJ UVs to its renderer's V convention. The
    # original atlas is embedded unchanged in the GLB, so restore the authored
    # V coordinate before applying texrepeat for portable glTF consumers.
    corner_uv[:, 1] = 1.0 - corner_uv[:, 1]
    corner_uv *= material_repeat(model, material_id)
    faces = np.arange(len(corner_vertices), dtype=np.int64).reshape((-1, 3))
    expanded = trimesh.Trimesh(vertices=corner_vertices, faces=faces, process=False, validate=False)
    return expanded, corner_uv


def geometry_with_generated_uv(
    geometry: trimesh.Trimesh,
    geom_type: int,
    repeat: np.ndarray,
    *,
    cube_texture: bool = False,
    texuniform: bool = False,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    corner_vertices = np.asarray(geometry.vertices[geometry.faces.reshape(-1)], dtype=np.float64)
    faces = np.arange(len(corner_vertices), dtype=np.int64).reshape((-1, 3))
    expanded = trimesh.Trimesh(vertices=corner_vertices, faces=faces, process=False, validate=False)
    minimum = corner_vertices.min(axis=0)
    extent = np.maximum(corner_vertices.max(axis=0) - minimum, 1e-9)

    if cube_texture:
        uv = cube_texture_coordinates(corner_vertices, minimum, extent)
    elif geom_type in {int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)}:
        normalized = corner_vertices / np.maximum(np.linalg.norm(corner_vertices, axis=1, keepdims=True), 1e-9)
        uv = np.column_stack((
            np.arctan2(normalized[:, 1], normalized[:, 0]) / (2.0 * math.pi) + 0.5,
            np.arcsin(np.clip(normalized[:, 2], -1.0, 1.0)) / math.pi + 0.5,
        ))
        unwrap_uv_seams(uv)
    elif geom_type in {int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)}:
        uv = np.column_stack((
            np.arctan2(corner_vertices[:, 1], corner_vertices[:, 0]) / (2.0 * math.pi) + 0.5,
            corner_vertices[:, 2] if texuniform else (corner_vertices[:, 2] - minimum[2]) / extent[2],
        ))
        unwrap_uv_seams(uv)
    else:
        uv = np.zeros((len(corner_vertices), 2), dtype=np.float64)
        triangles = corner_vertices.reshape((-1, 3, 3))
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        axes = np.argmax(np.abs(normals), axis=1)
        projections = ((1, 2), (0, 2), (0, 1))
        for face_index, axis in enumerate(axes):
            first, second = projections[int(axis)]
            face_slice = slice(face_index * 3, face_index * 3 + 3)
            if texuniform:
                uv[face_slice, 0] = corner_vertices[face_slice, first]
                uv[face_slice, 1] = corner_vertices[face_slice, second]
            else:
                uv[face_slice, 0] = (corner_vertices[face_slice, first] - minimum[first]) / extent[first]
                uv[face_slice, 1] = (corner_vertices[face_slice, second] - minimum[second]) / extent[second]
    return expanded, uv * np.asarray(repeat, dtype=np.float64)


def cube_texture_coordinates(corner_vertices: np.ndarray, minimum: np.ndarray, extent: np.ndarray) -> np.ndarray:
    """Project MuJoCo/OpenGL cube-map faces into a portable 2D UV set.

    RoboCasa's square cube textures are copied to all six cube faces by
    MuJoCo.  The sign-dependent orientation is still significant; a simple
    dominant-axis projection mirrors half the cabinet faces.
    """
    centered = (corner_vertices - (minimum + extent * 0.5)) / np.maximum(extent * 0.5, 1e-9)
    uv = np.zeros((len(corner_vertices), 2), dtype=np.float64)
    triangles = centered.reshape((-1, 3, 3))
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    for face_index, normal in enumerate(normals):
        axis = int(np.argmax(np.abs(normal)))
        positive = normal[axis] >= 0.0
        face_slice = slice(face_index * 3, face_index * 3 + 3)
        values = centered[face_slice]
        major = np.maximum(np.abs(values[:, axis]), 1e-9)
        if axis == 0:  # +/- X
            sc = -values[:, 2] if positive else values[:, 2]
            tc = -values[:, 1]
        elif axis == 1:  # +/- Y
            sc = values[:, 0]
            tc = values[:, 2] if positive else -values[:, 2]
        else:  # +/- Z
            sc = values[:, 0] if positive else -values[:, 0]
            tc = -values[:, 1]
        uv[face_slice, 0] = (sc / major + 1.0) * 0.5
        uv[face_slice, 1] = (tc / major + 1.0) * 0.5
    return np.clip(uv, 0.0, 1.0)


def unwrap_uv_seams(uv: np.ndarray) -> None:
    for start in range(0, len(uv), 3):
        face_u = uv[start:start + 3, 0]
        if float(face_u.max() - face_u.min()) > 0.5:
            face_u[face_u < 0.5] += 1.0


def effective_rgba(model: mujoco.MjModel, geom_id: int) -> np.ndarray:
    material_id = int(model.geom_matid[geom_id])
    if material_id >= 0:
        return np.asarray(model.mat_rgba[material_id], dtype=np.float64)
    return np.asarray(model.geom_rgba[geom_id], dtype=np.float64)


def visual_profile(model: mujoco.MjModel) -> dict[str, Any]:
    """Serialize MuJoCo's scene-level lighting/material conventions.

    The browser projection remains a GLB, but the viewer can now reproduce
    the authoritative MuJoCo light rig instead of adding an unrelated studio
    environment.  Fields are guarded because MuJoCo versions expose slightly
    different optional visual arrays.
    """
    lights = []
    for light_id in range(int(getattr(model, "nlight", 0))):
        light_types = getattr(model, "light_type", None)
        if light_types is not None:
            light_type = mujoco_light_type_name(int(light_types[light_id]))
        else:
            directional = bool(int(getattr(model, "light_directional", np.zeros(int(model.nlight), dtype=np.uint8))[light_id]))
            light_type = "directional" if directional else "point"
        diffuse = finite_list(getattr(model, "light_diffuse", np.ones((int(model.nlight), 3)))[light_id])
        ambient = finite_list(getattr(model, "light_ambient", np.zeros((int(model.nlight), 3)))[light_id])
        specular = finite_list(getattr(model, "light_specular", np.zeros((int(model.nlight), 3)))[light_id])
        position = finite_list(getattr(model, "light_pos", np.zeros((int(model.nlight), 3)))[light_id])
        direction = finite_list(getattr(model, "light_dir", np.asarray([[0.0, 0.0, -1.0]] * int(model.nlight)))[light_id])
        lights.append({
            "id": f"mujoco-light-{light_id}",
            "type": light_type,
            "position": position,
            "direction": direction,
            "target": (np.asarray(position) + np.asarray(direction)).tolist(),
            "color": diffuse,
            "intensity": 1.0,
            "ambient": ambient,
            "specular": specular,
            "metadata": {"castShadow": bool(getattr(model, "light_castshadow", np.ones(int(model.nlight), dtype=np.uint8))[light_id])},
        })
    headlight = getattr(getattr(model, "vis", None), "headlight", None)
    headlight_profile = None
    if headlight is not None:
        headlight_profile = {
            "ambient": finite_list(getattr(headlight, "ambient", [0.0, 0.0, 0.0])),
            "diffuse": finite_list(getattr(headlight, "diffuse", [0.0, 0.0, 0.0])),
            "specular": finite_list(getattr(headlight, "specular", [0.0, 0.0, 0.0])),
        }
    material_semantics = []
    for material_id in range(int(getattr(model, "nmat", 0))):
        material_semantics.append({
            "id": material_id,
            "name": object_name(model, mujoco.mjtObj.mjOBJ_MATERIAL, material_id, f"material-{material_id}"),
            "specular": finite_list(getattr(model, "mat_specular", np.zeros(int(model.nmat)))[material_id]),
            "reflectance": float(getattr(model, "mat_reflectance", np.zeros(int(model.nmat)))[material_id]),
            "texuniform": bool(int(getattr(model, "mat_texuniform", np.zeros(int(model.nmat), dtype=np.uint8))[material_id])),
            "texrepeat": finite_list(getattr(model, "mat_texrepeat", np.ones((int(model.nmat), 2)))[material_id]),
            "textureType": texture_type_name(model, material_texture_id(model, material_id)),
        })
    return {
        "authority": "mujoco",
        "lights": lights,
        "headlight": headlight_profile,
        "materials": material_semantics,
        "textureSemantics": texture_semantics(model),
    }


def mujoco_light_type_name(value: int) -> str:
    light_enum = getattr(mujoco, "mjtLightType", None)
    if light_enum is None:
        return "directional" if value == 1 else "point"
    mapping = {
        int(light_enum.mjLIGHT_DIRECTIONAL): "directional",
        int(light_enum.mjLIGHT_POINT): "point",
        int(light_enum.mjLIGHT_SPOT): "spot",
    }
    return mapping.get(value, "point")


def texture_type_name(model: mujoco.MjModel, texture_id: int) -> str:
    if texture_id < 0:
        return "none"
    try:
        return "cube" if texture_is_cube(model, texture_id) else "2d"
    except Exception:
        return "unknown"


def texture_semantics(model: mujoco.MjModel) -> dict[str, int]:
    counts = {"2d": 0, "cube": 0, "skybox": 0, "unknown": 0}
    for texture_id in range(int(getattr(model, "ntex", 0))):
        try:
            texture_enum = mujoco.mjtTexture(int(model.tex_type[texture_id])).name.lower()
        except (AttributeError, ValueError):
            texture_enum = "unknown"
        if "skybox" in texture_enum:
            key = "skybox"
        elif "cube" in texture_enum:
            key = "cube"
        elif "2d" in texture_enum:
            key = "2d"
        else:
            key = "unknown"
        counts[key] += 1
    return counts


def geometry_cache_key(model: mujoco.MjModel, geom_id: int, rgba: np.ndarray) -> str:
    geom_type = int(model.geom_type[geom_id])
    data_id = int(model.geom_dataid[geom_id])
    material_id = int(model.geom_matid[geom_id])
    payload = [geom_type, data_id, material_id, *np.asarray(model.geom_size[geom_id]).round(12).tolist(), *rgba.round(6).tolist()]
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def body_transforms(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict[str, Any]]:
    result = []
    joints_by_body: dict[int, list[str]] = {}
    for joint_id in range(int(model.njnt)):
        body_id = int(model.jnt_bodyid[joint_id])
        joints_by_body.setdefault(body_id, []).append(object_name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id, f"joint-{joint_id}"))
    for body_id in range(int(model.nbody)):
        result.append({
            "id": body_id,
            "name": object_name(model, mujoco.mjtObj.mjOBJ_BODY, body_id, f"body-{body_id}"),
            "parentId": int(model.body_parentid[body_id]) if body_id else None,
            "position": finite_list(data.xpos[body_id]),
            "quaternion": wxyz_to_xyzw(data.xquat[body_id]),
            "joints": joints_by_body.get(body_id, []),
        })
    return result


def joint_manifest(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict[str, Any]]:
    joints = []
    for joint_id in range(int(model.njnt)):
        joint_type = int(model.jnt_type[joint_id])
        body_id = int(model.jnt_bodyid[joint_id])
        qpos_address = int(model.jnt_qposadr[joint_id])
        qpos_width = joint_qpos_width(joint_type)
        joints.append({
            "id": joint_id,
            "name": object_name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id, f"joint-{joint_id}"),
            "type": joint_type_name(joint_type),
            "bodyId": body_id,
            "bodyName": object_name(model, mujoco.mjtObj.mjOBJ_BODY, body_id, f"body-{body_id}"),
            "axis": finite_list(model.jnt_axis[joint_id]),
            "position": finite_list(model.jnt_pos[joint_id]),
            "range": finite_list(model.jnt_range[joint_id]),
            "qposAddress": qpos_address,
            "qposWidth": qpos_width,
            "initialValue": finite_list(data.qpos[qpos_address:qpos_address + qpos_width]),
        })
    return joints


def replay_manifest(model: mujoco.MjModel, data: mujoco.MjData, trace: dict[str, Any]) -> list[dict[str, Any]]:
    steps = []
    for index, step in enumerate(trace.get("steps") or []):
        state = step.get("simulatorState") or step.get("state") or {}
        apply_simulator_state(model, data, state)
        mujoco.mj_forward(model, data)
        steps.append({
            "index": int(step.get("index", index)),
            "event": str(step.get("event") or f"step-{index}"),
            "success": bool(step.get("success", False)),
            "drawerState": step.get("drawerState") or {},
            "time": float(data.time),
            "bodyTransforms": [
                {
                    "name": object_name(model, mujoco.mjtObj.mjOBJ_BODY, body_id, f"body-{body_id}"),
                    "position": finite_list(data.xpos[body_id]),
                    "quaternion": wxyz_to_xyzw(data.xquat[body_id]),
                }
                for body_id in range(int(model.nbody))
            ],
            "jointValues": {
                object_name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id, f"joint-{joint_id}"): finite_list(
                    data.qpos[int(model.jnt_qposadr[joint_id]):int(model.jnt_qposadr[joint_id]) + joint_qpos_width(int(model.jnt_type[joint_id]))]
                )
                for joint_id in range(int(model.njnt))
            },
        })
    return steps


def camera_manifest(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict[str, Any]]:
    return [
        {
            "id": camera_id,
            "name": object_name(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_id, f"camera-{camera_id}"),
            "bodyId": int(model.cam_bodyid[camera_id]),
            "bodyName": object_name(
                model,
                mujoco.mjtObj.mjOBJ_BODY,
                int(model.cam_bodyid[camera_id]),
                f"body-{int(model.cam_bodyid[camera_id])}",
            ),
            "position": finite_list(data.cam_xpos[camera_id]),
            "rotationMatrix": finite_list(data.cam_xmat[camera_id]),
            "localPosition": finite_list(model.cam_pos[camera_id]),
            "localQuaternion": wxyz_to_xyzw(model.cam_quat[camera_id]),
            "fovyDegrees": float(model.cam_fovy[camera_id]),
        }
        for camera_id in range(int(model.ncam))
    ]


def resolve_target(entity_map: dict[str, Any], joints: list[dict[str, Any]]) -> dict[str, Any]:
    target = dict(entity_map.get("targetDrawer") or {})
    joint_name = str(target.get("jointName") or "")
    joint = next((item for item in joints if item["name"] == joint_name), None)
    if joint:
        target.update({"bodyName": joint["bodyName"], "joint": joint})
    return target


def apply_simulator_state(model: mujoco.MjModel, data: mujoco.MjData, state: dict[str, Any]) -> None:
    copy_vector(data.qpos, state.get("qpos"))
    clamp_limited_joint_positions(model, data)
    copy_vector(data.qvel, state.get("qvel"))
    copy_vector(data.act, state.get("act"))
    copy_vector(data.ctrl, state.get("ctrl"))
    copy_vector(data.userdata, state.get("userdata"))
    copy_matrix(data.mocap_pos, state.get("mocapPos"))
    copy_matrix(data.mocap_quat, state.get("mocapQuat"))
    if state.get("time") is not None:
        data.time = float(state["time"])


def clamp_limited_joint_positions(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    scalar_joint_types = {
        int(mujoco.mjtJoint.mjJNT_HINGE),
        int(mujoco.mjtJoint.mjJNT_SLIDE),
    }
    for joint_id in range(int(model.njnt)):
        if not bool(model.jnt_limited[joint_id]) or int(model.jnt_type[joint_id]) not in scalar_joint_types:
            continue
        qpos_address = int(model.jnt_qposadr[joint_id])
        lower, upper = (float(value) for value in model.jnt_range[joint_id])
        data.qpos[qpos_address] = np.clip(data.qpos[qpos_address], min(lower, upper), max(lower, upper))


def copy_vector(target: np.ndarray, source: Any) -> None:
    if source is None:
        return
    values = np.asarray(source, dtype=np.float64).reshape(-1)
    if len(values) != len(target):
        raise ValueError(f"Simulator state vector length {len(values)} does not match expected {len(target)}.")
    target[:] = values


def copy_matrix(target: np.ndarray, source: Any) -> None:
    if source is None:
        return
    values = np.asarray(source, dtype=np.float64)
    # JSON serializes a zero-row mocap matrix as [], losing its column count.
    if target.size == 0 and values.shape == (0,):
        return
    if values.shape != target.shape:
        raise ValueError(f"Simulator state matrix shape {values.shape} does not match expected {target.shape}.")
    target[:] = values


def pose_matrix(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    matrix[:3, 3] = np.asarray(position, dtype=np.float64)
    return matrix


def body_pose_matrix(data: mujoco.MjData, body_id: int) -> np.ndarray:
    return pose_matrix(data.xpos[body_id], data.xmat[body_id])


def matrix_to_wxyz(matrix: np.ndarray) -> list[float]:
    quaternion = trimesh.transformations.quaternion_from_matrix(np.asarray(matrix, dtype=np.float64))
    if quaternion[0] < 0:
        quaternion = -quaternion
    return finite_list(quaternion)


def joint_qpos_width(joint_type: int) -> int:
    if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
        return 7
    if joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
        return 4
    return 1


def joint_type_name(joint_type: int) -> str:
    return {
        int(mujoco.mjtJoint.mjJNT_FREE): "free",
        int(mujoco.mjtJoint.mjJNT_BALL): "ball",
        int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
        int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
    }.get(joint_type, f"unknown-{joint_type}")


def geom_type_name(geom_type: int) -> str:
    try:
        return mujoco.mjtGeom(geom_type).name
    except ValueError:
        return f"unknown-{geom_type}"


def unique_node_name(body_name: str, geom_name: str, geom_id: int) -> str:
    return f"robocasa-body::{body_name}::geom::{geom_name}::{geom_id}"


def object_name(model: mujoco.MjModel, object_type: Any, object_id: int, fallback: str) -> str:
    return str(mujoco.mj_id2name(model, object_type, object_id) or fallback)


def finite_list(value: Any) -> list[float]:
    values = np.asarray(value, dtype=np.float64).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("Projection metadata contains non-finite numeric values.")
    return values.tolist()


def wxyz_to_xyzw(value: Any) -> list[float]:
    quaternion = finite_list(value)
    return [quaternion[1], quaternion[2], quaternion[3], quaternion[0]]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
