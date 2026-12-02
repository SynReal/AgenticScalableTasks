import builtins, contextlib, os, tempfile
from pathlib import Path
@contextlib.contextmanager
def xml_overlay(asset_root):
    """Redirect upstream temporary object XML writes away from shared assets."""
    original = builtins.open
    redirects = {}
    with tempfile.TemporaryDirectory(prefix="synreal-atc01-xml-") as temporary:
        def open_overlay(file, mode="r", *args, **kwargs):
            if isinstance(file, (str, os.PathLike)):
                path = str(Path(file).resolve())
                under_assets = path.startswith(str(asset_root) + os.sep)
                native_xml = path.endswith(".xml") and f"{os.sep}robocasa{os.sep}" in path
                if under_assets or native_xml:
                    if any(flag in mode for flag in ("w", "a", "x")):
                        redirects.setdefault(path, str(Path(temporary) / f"{len(redirects):06d}-{Path(path).name}"))
                        return original(redirects[path], mode, *args, **kwargs)
                    if path in redirects:
                        return original(redirects[path], mode, *args, **kwargs)
            return original(file, mode, *args, **kwargs)
        builtins.open = open_overlay
        try:
            yield redirects
        finally:
            builtins.open = original
