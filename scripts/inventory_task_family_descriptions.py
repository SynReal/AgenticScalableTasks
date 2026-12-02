#!/usr/bin/env python3
"""Read-only identities of installed native classes, independent of catalog labels."""
import argparse
import hashlib
import inspect
import json
import subprocess
from pathlib import Path

import robocasa
import robosuite
from robocasa.environments.kitchen.kitchen import REGISTERED_KITCHEN_ENVS


def method(cls, name):
    owner = next((base for base in cls.__mro__ if name in base.__dict__), None)
    if owner is None:
        return None
    try:
        source = inspect.getsource(owner.__dict__[name])
    except (TypeError, OSError):
        return None
    return {"owner": owner.__module__ + "." + owner.__name__,
            "sha256": hashlib.sha256(source.encode()).hexdigest(), "source": source}


def inventory():
    rows = []
    for name, cls in sorted(REGISTERED_KITCHEN_ENVS.items()):
        file = Path(inspect.getfile(cls)).resolve()
        rows.append({"name": name, "module": cls.__module__,
            "description": inspect.cleandoc(cls.__dict__.get('__doc__') or '')[:4000],
            "bases": [base.__name__ for base in cls.__mro__], "file": str(file),
            "fileSha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "methods": {name: method(cls, name) for name in (
                "__init__", "_setup_kitchen_references", "_get_obj_cfgs", "_reset_internal",
                "_check_success", "reward", "get_ep_meta")}})
    package_root = Path(robocasa.__file__).resolve().parent
    source_commit = subprocess.check_output(
        ['git', '-C', str(package_root), 'rev-parse', 'HEAD'], text=True).strip()
    return {"schemaVersion": "installed-task-registry/1", "robocasaPath": robocasa.__file__,
            "sourceCommit": source_commit, "robocasaVersion": robocasa.__version__,
            "robosuiteVersion": robosuite.__version__, "tasks": rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    Path(args.output).write_text(json.dumps(inventory(), indent=2) + '\n', encoding='utf-8')
