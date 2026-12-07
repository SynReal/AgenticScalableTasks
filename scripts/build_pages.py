"""Prepare the static Pages artifact. Keep the editable site usable without a build."""
import hashlib
import re
import shutil
import sys
from pathlib import Path

source = Path(__file__).resolve().parents[1] / "site"
output = Path(sys.argv[1])
shutil.copytree(source, output)
page = output / "index.html"
html = page.read_text(encoding="utf-8")

# The homepage stylesheets live beside index.html, so their relative URLs keep
# the same base when inlined. Other pages continue to share the original files.
def inline_css(match):
    css = (source / match[1]).read_text(encoding="utf-8")
    return "<style>\n" + css + "\n</style>"

html = re.sub(r'<link rel="stylesheet" href="([\w.-]+\.css)(?:\?[^"]*)?">', inline_css, html)

# Group consecutive local deferred scripts; keep their original order and
# defer semantics. The digest changes only when the contents change.
deferred = r'<script defer src="((?:js|data)/[\w.-]+\.js)(?:\?[^"]*)?"></script>'

def bundle_scripts(match):
    files = re.findall(deferred, match[0])
    data = "\n;\n".join((source / name).read_text(encoding="utf-8") for name in files).encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    path = f"js/home-{digest}.js"
    (output / path).write_bytes(data)
    return f'<script defer src="{path}"></script>\n'

html = re.sub(f"(?:{deferred}\\s*)+", bundle_scripts, html)
page.write_text(html, encoding="utf-8")
