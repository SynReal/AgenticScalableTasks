"""Measure a replacement against the exact retained website task's target."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET


def verify_scene_adaptation(env, adaptation):
    if not adaptation:
        return None
    base = adaptation['baseTask']
    replacement = adaptation.get('replacement') or {}
    if env.layout_id == base['layoutId'] or env.style_id != base['styleId']:
        raise ValueError('ADAPTATION_LAYOUT_MISMATCH')
    source_path = replacement.get('sourcePath', '')
    prefix = 'robocasa/models/assets/objects/'
    if (not source_path.startswith(prefix) or any(part in ('', '.', '..') for part in source_path.split('/'))
            or not replacement.get('sourceSha256') or not replacement.get('reference')):
        raise ValueError('ADAPTATION_REPLACEMENT_INVALID')
    import robocasa
    asset_root = Path(robocasa.models.assets_root).resolve(strict=True)
    expected_model = (asset_root / source_path.removeprefix('robocasa/models/assets/')).resolve(strict=True)
    if not expected_model.is_relative_to(asset_root / 'objects') or expected_model.name != 'model.xml':
        raise ValueError('ADAPTATION_REPLACEMENT_OUTSIDE_ASSETS')
    targets = [item for item in env.object_cfgs if item.get('name') == 'obj']
    if (len(targets) != 1 or Path(targets[0]['info']['mjcf_path']).resolve(strict=True) != expected_model
            or targets[0]['info'].get('cat') != replacement.get('category')):
        raise ValueError('ADAPTATION_REPLACEMENT_MODEL_MISMATCH')
    model_hash = hashlib.sha256(expected_model.read_bytes()).hexdigest()
    if model_hash != replacement['sourceSha256']:
        raise ValueError('ADAPTATION_REPLACEMENT_SOURCE_MISMATCH')
    model = env.sim.model
    index = model.geom_name2id('obj_reg_bbox')
    dimensions = [2 * float(v) for v in model.geom_size[index]]
    expected = base['target']['dimensionsMetres']
    ratios = [a / b for a, b in zip(sorted(dimensions), sorted(expected))]
    tolerance = adaptation['maxRelativeSizeDifference']
    if len(ratios) != 3 or not all(1 - tolerance <= r <= 1 + tolerance for r in ratios):
        raise ValueError('ADAPTATION_TARGET_SIZE_MISMATCH: ' + str(dimensions))
    selected_dimensions = sorted(float(value) for value in replacement.get('dimensionsMetres', []))
    selected_ratios = [a / b for a, b in zip(sorted(dimensions), selected_dimensions)] if len(selected_dimensions) == 3 else []
    if len(selected_ratios) != 3 or not all(0.999 <= ratio <= 1.001 for ratio in selected_ratios):
        raise ValueError('ADAPTATION_SELECTED_SIZE_MISMATCH')
    tree = ET.fromstring(env.model.get_xml())
    visual = tree.find(".//body[@name='obj_main']/geom[@contype='0'][@conaffinity='0'][@type='mesh']")
    if visual is None:
        raise ValueError('ADAPTATION_TARGET_UNKNOWN')
    mesh = tree.find(f"./asset/mesh[@name='{visual.get('mesh')}']")
    path = Path(mesh.get('file')).resolve(strict=True)
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError('ADAPTATION_TARGET_TOO_LARGE')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest == base['target']['visualMeshSha256'] or digest != replacement.get('visualMeshSha256'):
        raise ValueError('ADAPTATION_TARGET_NOT_CHANGED')
    return {'schemaVersion': 'task-scene-adaptation-measurement/1', 'status': 'verified',
            'baseTask': base, 'layoutId': int(env.layout_id), 'styleId': int(env.style_id),
            'target': {'dimensionsMetres': [float(value) for value in dimensions], 'visualMeshSha256': digest,
                'category': replacement['category'], 'objectModelPath': source_path,
                'sourceModelSha256': model_hash, 'reference': replacement['reference']},
            'sortedAxisRatios': [float(value) for value in ratios], 'maxRelativeSizeDifference': float(tolerance),
            'executionValidation': 'not_performed'}
