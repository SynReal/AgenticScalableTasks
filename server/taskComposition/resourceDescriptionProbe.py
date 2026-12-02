"""Read an exact native source without changing assets or running a policy."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import tempfile
import xml.etree.ElementTree as ET

BUDGET_PROFILES = json.loads(Path(__file__).with_name('resourceDescriptionBudgets.json').read_text(encoding='utf-8'))
MAX_FILES = BUDGET_PROFILES['standard/1']['maxFiles']
MAX_BYTES = BUDGET_PROFILES['standard/1']['maxBytes']
MAX_FILE_BYTES = BUDGET_PROFILES['standard/1']['maxFileBytes']
MAX_XML_BYTES = BUDGET_PROFILES['standard/1']['maxXmlBytes']


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def confined(root, name):
    if not isinstance(name, str) or not name or '\\' in name or ':' in name or Path(name).is_absolute():
        raise ValueError('Unsupported native source path.')
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Native dependency is missing or leaves the configured source root: ' + name)
    return path


def bounded_bytes(path, limit):
    size = path.stat().st_size
    if size > limit:
        raise ValueError('Native dependency budget exceeded.')
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('Native dependency budget exceeded.')
    if len(data) != size:
        raise ValueError('Native source changed during read.')
    return data


def closure_budget(profile):
    if not isinstance(profile, str) or profile not in BUDGET_PROFILES:
        raise ValueError('Unknown resource description closure profile.')
    return {'profile': profile, **BUDGET_PROFILES[profile]}


def stream_member(path, limit, chunk_bytes, target=None):
    size = path.stat().st_size
    if size > limit:
        raise ValueError('Native dependency budget exceeded.')
    digest, length = hashlib.sha256(), 0
    with path.open('rb') as source:
        while True:
            chunk = source.read(chunk_bytes)
            if not chunk:
                break
            length += len(chunk)
            if length > size:
                raise ValueError('Native source changed during read.')
            digest.update(chunk)
            if target is not None:
                target.write(chunk)
    if length != size or path.stat().st_size != size:
        raise ValueError('Native source changed during read.')
    return digest.hexdigest(), length


def source_files(root, entry, expected, profile='standard/1', urdf_adapter=None, *, external_texture_resolver=None):
    budget = closure_budget(profile)
    entry_path = confined(root, entry)
    files, documents, visiting = {}, {}, set()
    main_directory = entry_path.parent

    def read(path, xml=False, external_name=None):
        if path in files:
            return documents.get(path)
        size = path.stat().st_size
        if len(files) >= budget['maxFiles'] or sum(f['byteSize'] for f in files.values()) + size > budget['maxBytes']:
            raise ValueError('Native dependency budget exceeded.')
        data = bounded_bytes(path, budget['maxXmlBytes']) if xml else None
        sha256, length = (digest_bytes(data), len(data)) if xml else stream_member(path, budget['maxFileBytes'], budget['chunkBytes'])
        if path == entry_path and sha256 != expected:
            raise ValueError('Native entry does not match the resource version digest.')
        files[path] = {'path': external_name if external_name is not None else path.relative_to(root).as_posix(),
                       'sha256': sha256, 'byteSize': length}
        if xml:
            if b'<!DOCTYPE' in data or b'<!ENTITY' in data:
                raise ValueError('Unsupported XML declaration or XML budget.')
            documents[path] = ET.fromstring(data)
        return documents.get(path)

    def expand(path, depth=0):
        if depth > 64 or path in visiting:
            raise ValueError('Native include depth/cycle exceeded.')
        visiting.add(path)
        document = read(path, xml=True)
        for node in document.iter('include'):
            target = confined(root, (path.parent / node.attrib['file']).relative_to(root).as_posix())
            expand(target, depth + 1)
        visiting.remove(path)

    expand(entry_path)
    if files[entry_path]['sha256'] != expected:
        raise ValueError('Native entry changed while its declarations were read.')
    if documents[entry_path].tag == 'robot':
        document = documents[entry_path]
        if urdf_adapter not in (None, 'urdf-mimic-equality/1'):
            raise ValueError('Unknown reviewed URDF adapter.')
        if (len(documents) != 1 or document.findall('.//mujoco')
                or document.findall('.//mimic') and urdf_adapter is None):
            raise ValueError('URDF includes, mimic constraints and compiler extensions require a reviewed adapter.')
        if urdf_adapter is not None:
            from resourceUrdfMimic import describe
            describe(document)
        for node in document.iter():
            for key, name in node.attrib.items():
                if key not in ('filename', 'file'):
                    continue
                if node.tag not in ('mesh', 'texture') or key != 'filename':
                    raise ValueError('Unsupported URDF file dependency.')
                if Path(name).is_absolute() or ':' in name or '\\' in name:
                    raise ValueError('External URDF path is not admitted.')
                target = confined(root, (entry_path.parent / name).relative_to(root).as_posix())
                read(target)
        return entry_path, files
    if documents[entry_path].tag != 'mujoco':
        raise ValueError('Native runtime probe accepts MJCF or URDF only.')
    compiler = {}
    for document in documents.values():
        for node in document.findall('compiler'):
            compiler.update(node.attrib)
    for path, document in list(documents.items()):
        for node in document.iter():
            if node.tag in ('plugin', 'extension', 'attach', 'model'):
                raise ValueError('External native plugins/attachments are not admitted.')
            for key, name in node.attrib.items():
                if not (key == 'file' or key in ('fileleft', 'fileright', 'fileup', 'filedown', 'filefront', 'fileback')) or node.tag == 'include':
                    continue
                if node.tag not in ('mesh', 'texture', 'hfield', 'skin'):
                    raise ValueError('Unsupported native file dependency.')
                if name.startswith('/') or Path(name).is_absolute() or ':' in name or '\\' in name:
                    # Only the generated RoboCasa source collector supplies
                    # this capability. Generic description probes remain closed.
                    if external_texture_resolver is not None and node.tag == 'texture' and key == 'file':
                        target, label = external_texture_resolver(path, name)
                        read(target, external_name=label)
                        continue
                    raise ValueError('External native path is not admitted.')
                asset_directory = compiler.get('texturedir' if node.tag == 'texture' else 'meshdir', compiler.get('assetdir', ''))
                if Path(asset_directory).is_absolute() or ':' in asset_directory:
                    raise ValueError('External native compiler directory is not admitted.')
                effective = Path(name).name if compiler.get('strippath') == 'true' else name
                candidates = [main_directory / asset_directory / effective, path.parent / effective]
                target = next((p.resolve() for p in candidates if p.resolve().is_relative_to(root) and p.is_file()), None)
                if target is None:
                    raise ValueError('Native dependency is missing: ' + name)
                read(target)
    return entry_path, files
