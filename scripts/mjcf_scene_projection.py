"""Shared rigid MJCF display projection, with caller-owned visibility policy."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import mujoco
import numpy as np
import trimesh
from PIL import Image


def project_mjcf_scene(
    model: mujoco.MjModel,
    geometry_api: dict,
    data: mujoco.MjData,
    allowed_body_ids: set[int] | None = None,
    world_to_scene: np.ndarray | None = None,
    base_frame: str = "robocasa-world",
    model_root: Path | None = None,
    texture_cache: dict[int, Image.Image] | None = None,
    visual_groups: tuple[int, ...] = (0, 1, 2),
    offstage_z: float | None = None,
) -> tuple[trimesh.Scene, dict[str, list[str]], dict[str, Any]]:
    scene = trimesh.Scene(base_frame=base_frame)
    scene_transform = np.eye(4, dtype=np.float64) if world_to_scene is None else np.asarray(world_to_scene, dtype=np.float64)
    body_nodes: dict[str, list[str]] = {}
    geometry_cache: dict[str, tuple[str, trimesh.Trimesh]] = {}
    unsupported: set[str] = set()
    approximated: set[str] = set()
    images = texture_cache if texture_cache is not None else {}
    included = 0
    skipped = 0
    skipped_offstage = 0
    textured = 0
    texture_ids: set[int] = set()

    for geom_id in range(int(model.ngeom)):
        rgba = geometry_api["effective_rgba"](model, geom_id)
        geom_type = int(model.geom_type[geom_id])
        if int(model.geom_group[geom_id]) not in visual_groups or rgba[3] <= 0.01:
            skipped += 1
            continue
        if offstage_z is not None and abs(float(data.geom_xpos[geom_id][2])) > offstage_z:
            skipped += 1
            skipped_offstage += 1
            continue
        body_id = int(model.geom_bodyid[geom_id])
        if allowed_body_ids is not None and body_id not in allowed_body_ids:
            skipped += 1
            continue
        texture_id = geometry_api["material_texture_id"](model, int(model.geom_matid[geom_id]))
        material_id = int(model.geom_matid[geom_id])
        if texture_id >= 0:
            textured += 1
            texture_ids.add(texture_id)
            if geometry_api["texture_is_cube"](model, texture_id):
                approximated.add("cube-texture-face-projection")
        if material_id >= 0:
            if geometry_api["material_is_texuniform"](model, material_id):
                approximated.add("texuniform-local-coordinate-projection")
            if geometry_api["material_reflectance"](model, material_id) > 0.0:
                approximated.add("reflectance-khr-materials-specular")
        geometry_key = geometry_api["geometry_cache_key"](model, geom_id, rgba)
        cached = geometry_cache.get(geometry_key)
        if cached is None:
            geometry = geometry_api["create_geometry"](model, geom_id, rgba, model_root=model_root, texture_cache=images)
            if geometry is None:
                unsupported.add(geometry_api["geom_type_name"](geom_type))
                skipped += 1
                continue
            geometry_name = f"geometry-{len(geometry_cache):04d}-{geometry_key[:12]}"
            geometry_cache[geometry_key] = (geometry_name, geometry)
            scene.geometry[geometry_name] = geometry
        else:
            geometry_name, _geometry = cached

        body_name = geometry_api["object_name"](model, mujoco.mjtObj.mjOBJ_BODY, body_id, f"body-{body_id}")
        geom_name = geometry_api["object_name"](model, mujoco.mjtObj.mjOBJ_GEOM, geom_id, f"geom-{geom_id}")
        node_name = geometry_api["unique_node_name"](body_name, geom_name, geom_id)
        scene.graph.update(
            frame_from=scene.graph.base_frame,
            frame_to=node_name,
            matrix=scene_transform @ geometry_api["pose_matrix"](data.geom_xpos[geom_id], data.geom_xmat[geom_id]),
            geometry=geometry_name,
        )
        body_nodes.setdefault(body_name, []).append(node_name)
        included += 1

    return scene, body_nodes, {
        "includedGeomCount": included,
        "skippedGeomCount": skipped,
        "skippedOffstageGeomCount": skipped_offstage,
        "texturedGeomCount": textured,
        "sourceTextureCount": len(texture_ids),
        "approximated": sorted(approximated),
        "unsupported": sorted(unsupported),
    }
