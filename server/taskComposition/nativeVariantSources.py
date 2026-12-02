"""Measure the actual source dependencies of an already constructed variant.

Scene-owned procedural fixtures do not need synthetic object catalog records.
Movable objects still require separate catalog admission by the Node consumer.
This read-only receipt is not a task publication or a permission grant.
"""
import inspect
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

from resourceDescriptionProbe import stream_member, source_files
from nativeSceneSnapshot import digest, verify_static_model


class SourceCollector:
    def __init__(self, package_root, asset_root, robot_root):
        self.package_root = Path(package_root).resolve(strict=True)
        self.asset_root = Path(asset_root).resolve(strict=True)
        self.robot_root = Path(robot_root).resolve(strict=True)
        self.files = {}
        self.paths = {}
        self.runtime_textures = {}

    def add(self, path, *, robot=False, object_texture=False):
        path = Path(path).resolve(strict=True)
        if path.is_relative_to(self.asset_root):
            name = 'robocasa/models/assets/' + path.relative_to(self.asset_root).as_posix()
        elif path.is_relative_to(self.package_root):
            name = 'robocasa/' + path.relative_to(self.package_root).as_posix()
        elif (robot or object_texture and path == (self.robot_root / 'models/assets/textures/ceramic.png').resolve()) and path.is_relative_to(self.robot_root):
            name = 'robosuite/' + path.relative_to(self.robot_root).as_posix()
        else:
            raise ValueError('Native source is outside its declared package scope.')
        if name not in self.files:
            if len(self.files) >= 8192:
                raise ValueError('Variant source file budget exceeded.')
            sha, size = stream_member(path, 512 * 1024**2, 1024 * 1024)
            if sum(item['byteSize'] for item in self.files.values()) + size > 2 * 1024**3:
                raise ValueError('Variant source byte budget exceeded.')
            self.files[name] = {'path': name, 'sha256': sha, 'byteSize': size}
            self.paths[name] = path
        return name

    def model(self, path, kind):
        path = Path(path).resolve(strict=True)
        relative = path.relative_to(self.asset_root).as_posix()
        prefix = ('objects/',) if kind == 'object' else ('fixtures/', 'objects/')
        if not relative.startswith(prefix) or path.suffix != '.xml':
            raise ValueError('Native component is outside its declared RoboCasa model scope: ' + kind + '/' + relative)
        key = self.add(path)
        if kind == 'fixture':
            # Fixture XMLs are generator templates: style application replaces
            # placeholder textures, some of which intentionally do not exist.
            # Retain the template/include bytes here; actual dependency files
            # are exhaustively checked from the constructed model below.
            members, visiting = set(), set()
            def template(source, depth=0):
                if depth > 64 or source in visiting:
                    raise ValueError('Fixture template include cycle/depth exceeded.')
                if not any(source.is_relative_to(self.asset_root / folder) for folder in ('fixtures', 'objects')):
                    raise ValueError('Fixture template include leaves its source scope.')
                visiting.add(source)
                member = self.add(source)
                members.add(member)
                if self.files[member]['byteSize'] > 16 * 1024**2:
                    raise ValueError('Fixture template exceeds XML budget.')
                raw = source.read_bytes()
                if b'<!DOCTYPE' in raw or b'<!ENTITY' in raw:
                    raise ValueError('Unsupported fixture XML declaration.')
                tree = ET.fromstring(raw)
                for node in tree.iter('include'):
                    template((source.parent / node.attrib['file']).resolve(strict=True), depth + 1)
                visiting.remove(source)
            template(path)
            return key, sorted(members)
        def resolve_texture(source, declared):
            # RoboCasa MJCFObject.postprocess_model_xml relocates robosuite
            # paths. Admit this reviewed built-in material only, not arbitrary
            # files sharing a basename or an external object/mesh registry.
            parts = declared.split('/')
            marker = max((i for i, part in enumerate(parts) if part == 'robosuite'), default=-1)
            if ('\\' in declared or ':' in declared or '..' in parts or 'robosuite' not in parts
                    or '/'.join(parts[marker + 1:]) != 'models/assets/textures/ceramic.png'):
                raise ValueError('External object texture is not a reviewed RoboCasa runtime dependency.')
            target = (self.robot_root / 'models/assets/textures/ceramic.png').resolve(strict=True)
            if not target.is_relative_to(self.robot_root):
                raise ValueError('Runtime object texture escapes its installed package.')
            label = self.add(target, object_texture=True)
            source_key = self.add(source)
            dependency = {'sourceModelPath': source_key, 'path': label,
                'declarationSha256': hashlib.sha256(declared.encode()).hexdigest(),
                'resolverSourcePath': 'robocasa/models/objects/objects.py'}
            self.runtime_textures[(source_key, label)] = dependency
            self.add(self.package_root / 'models/objects/objects.py')
            return target, label
        _, closure = source_files(self.asset_root, relative, self.files[key]['sha256'], external_texture_resolver=resolve_texture)
        members = sorted(self.add(member, object_texture=member.is_relative_to(self.robot_root)) for member in closure)
        return key, members

    def seal(self):
        # A source tree can change during reset/import. Never seal a mixed read.
        for name, item in self.files.items():
            sha, size = stream_member(self.paths[name], item['byteSize'], 1024 * 1024)
            if (sha, size) != (item['sha256'], item['byteSize']):
                raise ValueError('Native source changed during variant inspection.')
        return [self.files[name] for name in sorted(self.files)]


def asset_declarations(root):
    declarations = []
    for node in root.iter():
        if node.tag in ('include', 'plugin', 'extension', 'attach', 'model'):
            raise ValueError('Unresolved native include or extension in constructed variant.')
        for key, value in node.attrib.items():
            if key == 'file' or key in ('fileleft', 'fileright', 'fileup', 'filedown', 'filefront', 'fileback'):
                if node.tag not in ('mesh', 'texture', 'hfield', 'skin'):
                    raise ValueError('Unsupported native file declaration.')
                path = Path(value)
                if not path.is_absolute():
                    raise ValueError('Constructed native asset path is unresolved.')
                declarations.append((node.tag, node.get('name'), key, str(path.resolve(strict=True))))
    return declarations


def runtime_texture_owner(declaration, dependencies, source_paths):
    tag, name, attribute, path = declaration
    return next((d for d in dependencies if tag == 'texture' and attribute == 'file'
        and isinstance(name, str) and name.startswith(d['component'] + '_')
        and source_paths[d['path']] == Path(path)), None)


def registered_object_owner(path, category, registry):
    """Resolve official auxiliary parts and the sampler's exact upright variant."""
    declared = Path(path).absolute()
    path = declared.resolve(strict=True)
    if declared.name == 'model_upright.xml':
        canonical = declared.with_name('model.xml').resolve(strict=True)
        if path.name != 'model_upright.xml' or path.parent != canonical.parent:
            raise ValueError('Upright variant escapes its registered model directory.')
        matches = [entry for entry in registry.get(category, {}).values()
                   if not entry.is_auxiliary_obj and any(Path(member).resolve() == canonical for member in entry.mjcf_paths)]
        if len(matches) != 1:
            raise ValueError('Upright object does not uniquely match its official category registration.')
        return canonical
    matches = [entry for entry in registry.get(category, {}).values()
               if any(Path(member).resolve() == path for member in entry.mjcf_paths)]
    if len(matches) != 1:
        raise ValueError('Object does not uniquely match its official category registration.')
    if not matches[0].is_auxiliary_obj:
        return None
    parent = path.parent.parent / 'model.xml'
    owners = [entry for categories in registry.values() for entry in categories.values()
              if not entry.is_auxiliary_obj and any(Path(member).resolve() == parent for member in entry.mjcf_paths)]
    if not owners or not parent.is_file():
        raise ValueError('Official auxiliary object has no registered parent model.')
    return parent


def collect_variant_sources(env, snapshot, *, native, package_root, asset_root, robot_root,
                            layout_path, style_path, object_categories, object_registry_sources):
    expected_robot_count = snapshot['construction'].get('robotCount', 1)
    if (native.__name__ != snapshot['construction']['taskClass']
            or not native.__module__.startswith('robocasa.environments.kitchen.')
            or snapshot['construction']['robot'] != 'PandaOmron'
            or expected_robot_count not in (1, 2) or len(env.robots) != expected_robot_count
            or any(type(robot.robot_model).__name__ != 'PandaOmron' for robot in env.robots)
            or (env.layout_id, env.style_id) != (snapshot['construction']['layoutId'], snapshot['construction']['styleId'])):
        raise ValueError('Variant source construction differs from the declared task/scene/robot.')
    verified = verify_static_model(env, snapshot)
    collector = SourceCollector(package_root, asset_root, robot_root)
    configuration = {'layoutId': int(env.layout_id), 'styleId': int(env.style_id),
                     'layoutPath': collector.add(layout_path), 'stylePath': collector.add(style_path)}
    if not all(configuration[key].startswith('robocasa/models/assets/scenes/')
               and configuration[key].endswith(('.yaml', '.yml')) for key in ('layoutPath', 'stylePath')):
        raise ValueError('Variant configuration is not an installed RoboCasa scene definition.')
    task_path = collector.add(inspect.getfile(native))
    object_registry = sorted(collector.add(path) for path in object_registry_sources)
    components = []
    for name, fixture in sorted(env.fixtures.items()):
        cls = type(fixture)
        if not cls.__module__.startswith('robocasa.models.fixtures.'):
            raise ValueError('Foreign fixture generator is not admitted.')
        generator = collector.add(inspect.getfile(cls))
        item = {'kind': 'fixture', 'instance': name, 'nativeClass': cls.__module__ + '.' + cls.__name__,
                'generatorPath': generator, 'ownership': 'scene-embedded'}
        if getattr(fixture, 'file', None):
            item['modelPath'], item['sourceFiles'] = collector.model(fixture.file, 'fixture')
        else:
            item['sourceFiles'] = [generator]
        components.append(item)
    objects = {item['name']: item for item in env.object_cfgs}
    expected = {item['name']: item for item in snapshot['episode']['object_cfgs']}
    if objects.keys() != env.objects.keys() or objects.keys() != expected.keys():
        raise ValueError('Variant object membership differs.')
    for name, item in sorted(objects.items()):
        info, want = item['info'], expected[name]['info']
        # env.objects[name].file is temporary generated XML, not its source.
        if (Path(info['mjcf_path']).resolve() != Path(want['mjcf_path']).resolve()
                or info['cat'] != want['cat']):
            raise ValueError('Variant object selection differs.')
        model, members = collector.model(info['mjcf_path'], 'object')
        component = {'kind': 'object', 'instance': name, 'category': info['cat'],
                     'modelPath': model, 'sourceFiles': members, 'ownership': 'catalog-object'}
        parent = registered_object_owner(info['mjcf_path'], info['cat'], object_categories)
        if parent is not None:
            owner, owner_members = collector.model(parent, 'object')
            upright = Path(info['mjcf_path']).name == 'model_upright.xml'
            component.update(catalogOwnerPath=owner, ownership='catalog-object-upright' if upright else 'catalog-object-part',
                             sourceFiles=sorted(set(members + owner_members)))
        components.append(component)
    # Only declarations actually owned by the declared robot model may use
    # robosuite support. A robot-like asset name alone is not a permission.
    robot_sources = []
    robot_assets = set()
    for index, robot in enumerate(env.robots):
        declared = asset_declarations(robot.robot_model.asset)
        robot_assets.update(declared)
        source_path = collector.add(inspect.getfile(type(robot.robot_model)), robot=True)
        asset_paths = sorted({collector.add(declaration[3], robot=True) for declaration in declared})
        robot_sources.append({'index': index, 'name': 'PandaOmron', 'sourcePath': source_path,
                              'assetPaths': asset_paths})
    uses = []
    runtime_texture_dependencies = []
    for component in components:
        if component['kind'] == 'object':
            runtime_texture_dependencies.extend({**dependency, 'component': component['instance']}
                for dependency in collector.runtime_textures.values() if dependency['sourceModelPath'] in component['sourceFiles'])
    for declaration in asset_declarations(env.model.root):
        tag, name, attribute, path = declaration
        support = runtime_texture_owner(declaration, runtime_texture_dependencies, collector.paths)
        key = collector.add(path, robot=declaration in robot_assets, object_texture=support is not None)
        uses.append({'type': tag, 'name': name, 'attribute': attribute, 'path': key,
                     'owner': 'declared-robot' if declaration in robot_assets else 'robocasa-object-runtime' if support else 'scene',
                     **({'component': support['component']} if support else {})})
    files = collector.seal()
    return {'schemaVersion': 'robocasa-native-variant-sources/1',
            'construction': dict(snapshot['construction']), 'configuration': configuration,
            'modelContractDigest': verified['modelContractDigest'],
            'task': {'name': native.__name__, 'module': native.__module__, 'sourcePath': task_path,
                     'fileSha256': collector.files[task_path]['sha256']},
            **({'robotSources': robot_sources} if expected_robot_count == 2 else {}),
            'objectRegistrySources': object_registry,
            **({'runtimeTextureDependencies': runtime_texture_dependencies} if runtime_texture_dependencies else {}),
            'components': components, 'assetUses': uses, 'files': files,
            'filesDigest': digest(files), 'catalogAdmissionVerified': False}


def collect_installed_variant_sources(env, snapshot, native):
    import robocasa
    import robosuite
    from robocasa.models.objects import kitchen_objects, kitchen_object_utils
    from robocasa.models.scenes.scene_registry import get_layout_path, get_style_path
    return collect_variant_sources(env, snapshot, native=native,
        package_root=Path(robocasa.__file__).parent, asset_root=robocasa.models.assets_root,
        robot_root=Path(robosuite.__file__).parent,
        layout_path=get_layout_path(env.layout_id), style_path=get_style_path(env.style_id),
        object_categories=kitchen_object_utils.OBJ_CATEGORIES,
        object_registry_sources=[kitchen_objects.__file__, kitchen_object_utils.__file__])
