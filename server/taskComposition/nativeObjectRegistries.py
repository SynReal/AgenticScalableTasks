"""Resolve exact selected models against the installed RoboCasa registry.

This only selects an official constructor option. Catalog access, source bytes
and the complete generated dependency closure still need their usual checks.
"""
import inspect
from pathlib import Path


def resolve_object_registries(paths, *, categories, asset_root, defaults):
    root = Path(asset_root).resolve(strict=True)
    selected = set()
    for value in paths:
        path = Path(value).resolve(strict=True)
        if not path.is_relative_to(root / 'objects') or path.name != 'model.xml':
            raise ValueError('Selected object is outside the installed RoboCasa object scope.')
        selected.add(path)
    memberships = {path: set() for path in selected}
    for registries in categories.values():
        for registry, category in registries.items():
            for path in getattr(category, 'mjcf_paths', ()):
                resolved = Path(path).resolve()
                if resolved in memberships:
                    memberships[resolved].add(registry)
    if any(not names for names in memberships.values()):
        raise ValueError('Selected object has no installed RoboCasa registry membership.')
    required = set().union(*memberships.values()) if memberships else set()
    # Preserve the installed defaults and their order for unchanged selections.
    return tuple(defaults) + tuple(sorted(required.difference(defaults)))


def selected_object_registries(paths):
    import robocasa
    from robocasa.environments.kitchen.kitchen import Kitchen
    from robocasa.models.objects.kitchen_objects import OBJ_CATEGORIES

    defaults = inspect.signature(Kitchen.__init__).parameters['obj_registries'].default
    return resolve_object_registries(paths, categories=OBJ_CATEGORIES,
        asset_root=robocasa.models.assets_root, defaults=defaults)


def available_object_registries(*, categories, asset_root, defaults):
    """Official unpinned tasks may sample every installed official registry.

    A folder name alone does not establish membership. The sampled objects
    still undergo exact catalog, digest, dependency and access admission.
    """
    root = Path(asset_root).resolve(strict=True) / 'objects'
    available = set()
    for registries in categories.values():
        for name, category in registries.items():
            for member in getattr(category, 'mjcf_paths', ()):
                path = Path(member).resolve()
                if path.is_relative_to(root) and path.name == 'model.xml' and path.is_file():
                    available.add(name)
                    break
    return tuple(name for name in defaults if name in available) + tuple(sorted(available.difference(defaults)))


def installed_object_registries():
    import robocasa
    from robocasa.environments.kitchen.kitchen import Kitchen
    from robocasa.models.objects.kitchen_objects import OBJ_CATEGORIES

    defaults = inspect.signature(Kitchen.__init__).parameters['obj_registries'].default
    return available_object_registries(categories=OBJ_CATEGORIES,
        asset_root=robocasa.models.assets_root, defaults=defaults)
