"""Record occasional native MuJoCo frames from a fixed third-person view."""

from contextlib import contextmanager
from pathlib import Path
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

# Renderer ownership stays with the saved-card worker; the separately pinned
# decision release may already own the rl_training package in this process.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src/training/rl_training"))
from robocasa_recording_appearance import recording_option


@contextmanager
def record(env, directory=None, *, video=None, progress=None):
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=False)
    model = env.sim.model._model
    cam = mujoco.MjvCamera()
    # Look across the work aisle, with the fridge and both mobile bases in view.
    a, b = (
        env.sim.data.body_xpos[
            env.sim.model.body_name2id(env.program_fixtures[n].root_body)
        ]
        for n in ("fridge1", "sink1")
    )
    cam.lookat[:] = (a + b) / 2 + [0, -0.12, -0.02]
    cam.azimuth = 105
    cam.elevation = -35
    cam.distance = 2.4
    span = np.linalg.norm((a - b)[:2])
    wide_aisle = span > 2.0
    if wide_aisle:
        cam.distance = max(cam.distance, 1.35 * span)
        cam.elevation = -49
    appearance = recording_option()
    renderer = mujoco.Renderer(model, height=360, width=480)
    count = 0
    encoder = None

    def capture(pilot, force=False):
        nonlocal count
        if progress and (force or pilot.i % 20 == 0):
            progress(pilot.i)
        if not force and pilot.i % 8:
            return
        if not wide_aisle and pilot.i and pilot.e.program_monitor.stage >= 3:
            cam.lookat[:] = (a + b) / 2 + [0.44, -0.05, -0.03]
            cam.azimuth = 75
            cam.elevation = -38
        renderer.update_scene(env.sim.data._data, camera=cam, scene_option=appearance)
        im = Image.fromarray(renderer.render())
        ImageDraw.Draw(im).text(
            (10, 10),
            f"MuJoCo | step {pilot.i} | native stages {env.program_monitor.stage}/4",
            fill="white",
            stroke_width=1,
            stroke_fill="black",
        )
        if directory is not None:
            im.save(directory / f"{count:05}.jpg", quality=84)
        if encoder is not None:
            encoder.send(np.asarray(im))
        count += 1

    try:
        if video is not None:
            import imageio_ffmpeg
            encoder = imageio_ffmpeg.write_frames(str(video.with_suffix(".partial.mp4")), (480, 360),
                fps=env.control_freq / 8, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=2,
                ffmpeg_log_level="error", output_params=["-movflags", "+faststart"])
            encoder.send(None)
        yield capture
    finally:
        renderer.close()
        if encoder is not None:
            encoder.close()
            partial = video.with_suffix(".partial.mp4")
            if count and partial.is_file() and partial.stat().st_size:
                partial.replace(video)
