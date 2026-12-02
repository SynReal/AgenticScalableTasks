import hashlib,shutil
from pathlib import Path
from typing import Any
import numpy as np
import xml.etree.ElementTree as ET
def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()

def json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value

def simulator_state(env: Any) -> dict[str, Any]:
    data = env.sim.data
    return {
        "time": float(data.time),
        "qpos": json_value(data.qpos.copy()),
        "qvel": json_value(data.qvel.copy()),
        "ctrl": json_value(data.ctrl.copy()),
        "act": json_value(data.act.copy()) if data.act is not None else [],
        "mocapPos": json_value(data.mocap_pos.copy()),
        "mocapQuat": json_value(data.mocap_quat.copy()),
        "userdata": json_value(data.userdata.copy()),
    }

def materialize_resolved_package(xml: str, output: Path) -> tuple[str, list[dict[str, Any]]]:
    root = ET.fromstring(xml)
    for compiler in root.findall("compiler"):
        compiler.attrib.pop("meshdir", None)
        compiler.attrib.pop("texturedir", None)
        compiler.attrib.pop("assetdir", None)
    package_root = output / "resolved_package"
    members: list[dict[str, Any]] = []
    source_to_logical: dict[str, str] = {}
    for element in root.iter():
        source_value = element.get("file")
        if not source_value:
            continue
        source = Path(source_value).resolve()
        if not source.is_file():
            raise RuntimeError(f"Resolved MJCF dependency is unavailable: {source}")
        source_key = str(source)
        logical = source_to_logical.get(source_key)
        if logical is None:
            digest = sha256_bytes(source.read_bytes())
            logical = f"assets/{digest[:16]}-{source.name}"
            destination = package_root / logical
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            source_to_logical[source_key] = logical
            members.append({
                "logicalPath": f"resolved_package/{logical}",
                "byteSize": destination.stat().st_size,
                "sha256": digest,
                "sourceClassification": "resolved-runtime-dependency",
            })
        element.set("file", logical)
    rewritten_xml = ET.tostring(root, encoding="unicode")
    model_path = package_root / "model.xml"
    model_path.write_text(rewritten_xml, encoding="utf-8")
    members.insert(0, {
        "logicalPath": "resolved_package/model.xml",
        "byteSize": model_path.stat().st_size,
        "sha256": sha256_bytes(model_path.read_bytes()),
        "sourceClassification": "authoritative-resolved-mjcf",
    })
    return rewritten_xml, members
