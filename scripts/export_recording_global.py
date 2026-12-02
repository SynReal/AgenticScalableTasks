#!/usr/bin/env python3
"""Derive video from the frozen recording scene; never reset a task."""
import argparse
import json
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/training'))
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
from rl_training.recorded_scene import RecordedScene, validate_camera


def export_video(run, output, camera, width, height, camera_id='main'):
    import imageio_ffmpeg
    import numpy as np
    camera,width,height=validate_camera(camera,width,height)
    scene=RecordedScene(run)
    partial=output.with_suffix('.partial.mp4')
    encoder=None
    try:
        ew,eh=width+width%2,height+height%2
        encoder=imageio_ffmpeg.write_frames(str(partial),(ew,eh),fps=20,codec='libx264',
            pix_fmt_out='yuv420p',macro_block_size=1,ffmpeg_log_level='error',
            output_params=['-movflags','+faststart','-preset','veryfast'])
        encoder.send(None)
        for index in range(scene.count):
            pixels=scene.render(index,camera,width,height,camera_id)
            if (ew,eh)!=(width,height): pixels=np.pad(pixels,((0,eh-height),(0,ew-width),(0,0)),mode='edge')
            encoder.send(np.ascontiguousarray(pixels))
        encoder.close();encoder=None
        os.replace(partial,output)
        metadata={'cameraId':camera_id,'camera':camera,'viewport':{'width':width,'height':height},
                  'encodedSize':[ew,eh],'frames':scene.count,'fps':20,'modelDigest':scene.metadata['modelDigest']}
        output.with_suffix('.json').write_text(json.dumps(metadata,allow_nan=False))
        return metadata
    finally:
        if encoder:encoder.close()
        scene.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--camera',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--width',type=int,required=True);p.add_argument('--height',type=int,required=True)
    p.add_argument('--camera-id',default='main')
    a=p.parse_args()
    print(json.dumps(export_video(a.run,a.output,json.loads(a.camera),a.width,a.height,a.camera_id)))
