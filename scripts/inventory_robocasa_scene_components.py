#!/usr/bin/env python3
"""Freeze the installed official scene registry; never constructs an environment."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def inventory(registry, package_root, source_commit, assets_root=None):
    root = Path(package_root).resolve(strict=True)
    assets = Path(assets_root or root / 'models/assets').resolve(strict=True)

    def source(path, authority_root=root, prefix='robocasa/'):
        path = Path(path).resolve(strict=True)
        if not path.is_relative_to(authority_root) or not path.is_file():
            raise ValueError('Scene registry source escapes the installed RoboCasa package.')
        return {'path': prefix + path.relative_to(authority_root).as_posix(),
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

    def entries(enum, resolver, group):
        rows = []
        for entry in sorted((x for x in enum if int(x) > 0), key=int):
            item = source(resolver(int(entry)), assets, 'robocasa/models/assets/')
            prefix = 'robocasa/models/assets/scenes/' + group + '/'
            if not item['path'].startswith(prefix) or not item['path'].endswith('.yaml'):
                raise ValueError('Official registry did not resolve a scene YAML in its installed group.')
            split = item['path'][len(prefix):].split('/')[0]
            if split not in ('train', 'test'):
                raise ValueError('Unknown installed scene split.')
            rows.append({'id': int(entry), 'split': split, **item})
        if not rows:
            raise ValueError('Installed scene group is empty.')
        return rows

    body = {'schemaVersion': 'robocasa-installed-scene-components/1',
            'runtime': {'sourceCommit': source_commit, 'registry': source(inspect.getfile(registry))},
            'layouts': entries(registry.LayoutType, registry.get_layout_path, 'kitchen_layouts'),
            'styles': entries(registry.StyleType, registry.get_style_path, 'kitchen_styles')}
    return {**body, 'digest': digest(body)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    import robocasa
    from robocasa.models.scenes import scene_registry
    root = Path(robocasa.__file__).resolve().parent
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    manifest = inventory(scene_registry, root, commit, robocasa.models.assets_root)
    with Path(args.output).open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'digest': manifest['digest'], 'layouts': len(manifest['layouts']),
                      'styles': len(manifest['styles']), 'nativeValidated': False}))


if __name__ == '__main__':
    main()
