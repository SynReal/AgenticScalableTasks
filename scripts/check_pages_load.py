"""Smoke-test cold navigation on the built Pages artifact; never use the public network."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("site", type=Path)
parser.add_argument("--browser", help="Chromium executable (defaults to Playwright Chromium)")
parser.add_argument("--channel", help="Browser channel for local runs, e.g. msedge")
args = parser.parse_args()
root = args.site.resolve()

class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

# Exercise the same URL prefix as GitHub Pages, on a cold browser context each time.
prefix = "/AgenticScalableTasks/"
class ProjectHandler(Handler):
    def translate_path(self, path):
        if path.startswith(prefix):
            return super().translate_path("/" + path[len(prefix):])
        return str(root / "__not_a_project_url__")

server = ThreadingHTTPServer(("127.0.0.1", 0), partial(ProjectHandler, directory=root))
Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_port}{prefix}"
try:
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.browser, channel=args.channel)
        for fragment, width, scale in [("hero", 1440, 1), ("", 1440, 1), ("hero", 390, 2)]:
            context = browser.new_context(viewport={"width": width, "height": 850}, device_scale_factor=scale)
            page = context.new_page()
            paths, errors = [], []
            page.on("request", lambda r: paths.append(urlsplit(r.url).path.removeprefix(prefix)))
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("response", lambda res: errors.append(f"{res.status} {res.url}") if res.status >= 400 else None)
            page.goto(url + ("#" + fragment if fragment else ""), wait_until="networkidle")
            target = page.locator("#" + (fragment or "overview"))
            assert target.evaluate("e => e.getBoundingClientRect().top < innerHeight && e.getBoundingClientRect().bottom > 0"), "Wrong landing section"
            assert page.locator("#conference").evaluate("e=>e.preload==='none' && !!e.poster && !!e.src")
            assert not any(p.startswith("lab/") or p.endswith((".mp4", ".joints.json")) for p in paths), paths
            assert not any(p.endswith(".css") for p in paths), "Render-blocking CSS request"
            assert len([p for p in paths if p.endswith(".js")]) == 1, paths
            size = sum((root / (p or "index.html")).stat().st_size for p in paths)
            image_budget = 45_000 if scale == 1 else 150_000
            previews = [p for p in paths if any(name in p for name in ("enclosed", "lshape", "peninsula"))]
            assert sum((root / p).stat().st_size for p in previews) <= image_budget
            assert len(paths) <= 14 and size <= (380_000 if scale == 1 else 460_000), (paths, size)
            assert not errors, errors
            print(f"{fragment or 'overview'}, {width}px @{scale}x: {len(paths)} requests, {size:,} uncompressed bytes", flush=True)
            if not fragment:
                page.locator("#top a[href='#lab']").click()
                lab = page.frame_locator("iframe.lab-frame")
                lab.locator("#pick-word-wheel").wait_for()
                assert lab.locator("#shuffle").is_enabled()
                assert page.locator("iframe.lab-frame").count() == 1
                page.locator("#recordings").scroll_into_view_if_needed()
                page.locator("#trace-body").wait_for(state="visible")
                assert page.get_by_role("tab", selected=True).count() == 1
                assert not errors, errors
            context.close()
        browser.close()
finally:
    server.shutdown()
    server.server_close()
