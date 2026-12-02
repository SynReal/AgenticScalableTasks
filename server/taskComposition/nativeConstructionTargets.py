"""Read targets referenced by official success code without evaluating success."""
import ast
import inspect
import textwrap


def success_references(native):
    attributes, strings, visited = set(), set(), set()

    def visit(name):
        if name in visited or len(visited) >= 24:
            return
        visited.add(name)
        method = getattr(native, name, None)
        if not callable(method):
            return
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
        except (TypeError, OSError, SyntaxError):
            return
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                strings.add(node.value)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'self':
                attributes.add(node.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                receiver = node.func.value
                if isinstance(receiver, ast.Name) and receiver.id == 'self':
                    visit(node.func.attr)
    visit('_check_success')
    return attributes, strings


def measure_construction_targets(env, native, sources):
    attributes, strings = success_references(native)
    files = {row['path']: row for row in sources['files']}
    records = []
    for component in sources['components']:
        path = component.get('modelPath')
        if not path or path not in files:
            continue
        name, kind = component['instance'], component['kind']
        if kind == 'fixture':
            fixture = env.fixtures.get(name)
            bindings = [{'kind': 'success_fixture_attribute', 'name': attr} for attr in sorted(attributes)
                        if fixture is not None and getattr(env, attr, None) is fixture]
            category = path.split('/')[4]
        else:
            bindings = [{'kind': 'success_object_name', 'name': name}] if name in strings else []
            category = component.get('category')
        if not bindings:
            continue
        records.append({'kind': kind, 'category': category, 'instance': name, 'modelPath': path,
                        'sourceSha256': files[path]['sha256'], 'bindings': bindings})
    return {'schemaVersion': 'robocasa-construction-targets/1', 'taskClass': native.__name__,
            'methodScope': 'official-success-code-references', 'targets': records}
