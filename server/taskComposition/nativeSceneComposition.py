"""Verify each selected official scene component before native construction."""
import hashlib
import json
from pathlib import Path


def verify_scene_composition(scene, construction):
    import robocasa
    from robocasa.models.scenes import scene_registry
    if (not isinstance(scene, dict) or scene.keys() != {'schemaVersion', 'inventoryDigest', 'runtime', 'layout', 'style', 'digest'}
            or scene['schemaVersion'] != 'robocasa-composed-scene/1'):
        raise ValueError('Expected a pinned composed scene.')
    body = {key: value for key, value in scene.items() if key != 'digest'}
    actual = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    if scene['digest'] != actual:
        raise ValueError('Composed scene digest differs.')
    assets = Path(robocasa.models.assets_root).resolve(strict=True)
    for key, resolver in [('layout', scene_registry.get_layout_path), ('style', scene_registry.get_style_path)]:
        item = scene[key]
        if item['id'] != construction[key + 'Id']:
            raise ValueError('Composed scene selection differs from construction.')
        path = Path(resolver(item['id'])).resolve(strict=True)
        if (not path.is_relative_to(assets) or item['path'] != 'robocasa/models/assets/' + path.relative_to(assets).as_posix()
                or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']):
            raise ValueError('Installed scene component differs from frozen source.')
    registry = scene['runtime']['registry']
    if (registry['path'] != 'robocasa/models/scenes/scene_registry.py'
            or hashlib.sha256(Path(scene_registry.__file__).read_bytes()).hexdigest() != registry['sha256']):
        raise ValueError('Installed scene registry differs from frozen source.')
