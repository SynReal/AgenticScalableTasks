"""Durable local recordings. Video export never runs or changes simulation."""
import json
import os
from pathlib import Path
import re
import time
import tempfile
import uuid
import zipfile

from .recording_summary_index import RecordingSummaryIndex

import h5py
import numpy as np

CAMERAS = ('main', 'agentview', 'wrist', 'rightview')
LOG_FILES = ('execution.jsonl','result.json','progress.json','console.log','batch-result.json','failure-report.json','run-status.json','validation.json','validation-context.json')
RUN_ID_PATTERN = r'(?:local-[a-f0-9]{32}|official-eval-[0-9]+-[a-z0-9]+)'
RUN_ID = re.compile(RUN_ID_PATTERN)


def save_manifest(directory, value):
    path = Path(directory) / 'recording.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    os.replace(temporary, path)


def export_recording(directory, task_status, *, accepted=False, reason=None):
    """Called after HDF5 close for success, failure and cancellation alike."""
    directory = Path(directory)
    manifest_path = directory / 'recording.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        'schemaVersion': 1, 'id': directory.name}
    manifest.update(taskStatus=task_status, accepted=bool(accepted), reason=reason,
                    status='exporting', stoppedAtUnix=manifest.get('stoppedAtUnix', time.time()),
                    videos={}, exportError=None)
    save_manifest(directory, manifest)
    try:
        import imageio_ffmpeg
        with h5py.File(directory / 'episode.h5', 'r') as source:
            if source.attrs.get('schema') in ('synreal-local-native/3', 'synreal-formal-native/1','synreal-formal-native/2'):
                scene = json.loads((directory/'scene.json').read_text())
                count = min(len(ds) for ds in source['observations'].values())
                if not count: raise ValueError('No synchronized recorded states')
                manifest.update(status='complete',recordingMode='state',frameCount=count,fps=20,
                    durationSeconds=(count-1)/20,dataFile='episode.h5',cameras=['main',*scene['cameras']],
                    sceneFile='scene.mjb',jointSchema=json.loads(source.attrs['joint_schema']),
                    complete=bool(source.attrs.get('complete',False)),
                    interactiveReplay={'schemaVersion':2,'available':True,'sceneIdentity':scene['sceneIdentity'],
                        'modelDigest':scene['modelDigest'],'initialCamera':scene['initialCamera'],
                        'mujocoVersion':scene['mujocoVersion'],'stateSource':'episode.h5'})
                save_manifest(directory,manifest)
                return manifest
            timestamps = source.get('observations/time')
            if timestamps is None or not len(timestamps):
                raise ValueError('No captured observations')
            cameras = [c for c in CAMERAS if 'observations/' + c + '_rgb' in source]
            count = min([len(timestamps), len(source['observations/qpos']),
                         len(source['observations/qvel'])] +
                        [len(source['observations/' + c + '_rgb']) for c in cameras])
            if not cameras or count < 1:
                raise ValueError('No captured camera frames')
            # Failed episodes can contain a partial final control. Replay only
            # the synchronized observation prefix; preserve raw HDF5 unchanged.
            manifest.update(frameCount=count, fps=20, durationSeconds=(count - 1) / 20,
                            taskId=str(source.attrs.get('task', manifest.get('taskId', ''))),
                            cameras=cameras, dataFile='episode.h5',
                            complete=bool(source.attrs.get('complete', False)),
                            jointSchema=json.loads(source.attrs.get('joint_schema', '[]')))
            replay_schema = source.attrs.get('interactive_replay_schema', '')
            body_schema = source.attrs.get('body_schema', '[]')
            scene_identity = source.attrs.get('scene_identity', '{}')
            if isinstance(replay_schema, bytes): replay_schema = replay_schema.decode('utf8', 'replace')
            if isinstance(body_schema, bytes): body_schema = body_schema.decode('utf8', 'replace')
            if isinstance(scene_identity, bytes): scene_identity = scene_identity.decode('utf8', 'replace')
            manifest['interactiveReplay'] = {
                'schemaVersion': 1,
                'available': (directory/'scene.mjb').is_file() and replay_schema == 'synreal-interactive-replay/1'
                    and 'observations/body_xpos' in source
                    and 'observations/body_xquat' in source,
                'stateSource': 'episode.h5',
                'bodySchema': json.loads(body_schema),
                'sceneIdentity': json.loads(scene_identity),
                'stateFields': ['body_xpos', 'body_xquat', 'qpos', 'qvel', 'ctrl', 'native_success'],
                'cameraField': 'main_camera',
            }
            for camera in cameras:
                frames = source['observations/' + camera + '_rgb']
                height, width = frames.shape[1:3]
                target = directory / (camera + '.mp4')
                temporary = directory / (camera + '.partial.mp4')
                encoder = imageio_ffmpeg.write_frames(str(temporary), (width, height), fps=20,
                    codec='libx264', pix_fmt_out='yuv420p', macro_block_size=2,
                    ffmpeg_log_level='error', output_params=['-movflags', '+faststart', '-preset', 'veryfast'])
                encoder.send(None)
                try:
                    for index in range(count):
                        encoder.send(np.ascontiguousarray(frames[index]))
                finally:
                    encoder.close()
                os.replace(temporary, target)
                manifest['videos'][camera] = target.name
        manifest['status'] = 'complete'
    except Exception as error:
        manifest.update(status='error', exportError=f'{type(error).__name__}: {error}')
    manifest['exportedAtUnix'] = time.time()
    save_manifest(directory, manifest)
    return manifest


class RecordingStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self._summary_index = RecordingSummaryIndex()

    def directory(self, run_id):
        if not RUN_ID.fullmatch(run_id):
            raise ValueError('Invalid recording ID')
        directory = self.root / run_id
        if directory.is_symlink() or directory.resolve().parent != self.root:
            raise ValueError('Recording must be inside the configured directory')
        return directory

    def recover_interrupted(self):
        """On server startup, never leave a dead capture labelled as active."""
        for item in self.list():
            active_task = item.get('taskStatus') in ('starting', 'running', 'validating', 'pending')
            if item.get('status') not in ('recording', 'captured', 'exporting') and not active_task:
                continue
            item = self.manifest(item['id'])  # Never persist a projected list row.
            item.update(status='error', exportError='Previous recording process exited before finalization.')
            if active_task:
                item.update(taskStatus='interrupted', accepted=False,
                            reason='Recording process interrupted before task result was finalized.')
            save_manifest(self.directory(item['id']), item)
            status_path=self.directory(item['id'])/'run-status.json'
            if active_task and status_path.is_file() and not status_path.is_symlink():
                status=json.loads(status_path.read_text())
                status.update(taskStatus='interrupted',accepted=False,
                              reason='Recording process interrupted before task result was finalized.')
                temporary=status_path.with_suffix('.json.tmp')
                temporary.write_text(json.dumps(status,ensure_ascii=False,allow_nan=False))
                os.replace(temporary,status_path)

    def manifest(self, run_id):
        path = self.directory(run_id) / 'recording.json'
        if path.is_symlink():
            raise ValueError('Invalid recording manifest')
        value = json.loads(path.read_text())
        if value.get('id') != run_id:
            raise ValueError('Recording identity differs from directory')
        status_path = self.directory(run_id) / 'run-status.json'
        if status_path.is_file() and not status_path.is_symlink():
            status = json.loads(status_path.read_text())
            if status.get('id') != run_id or status.get('taskId') != value.get('taskId'):
                raise ValueError('Run status identity differs from recording')
            value.update(status)
            if value.get('taskStatus') in ('error','cancelled','interrupted') and value.get('status') in ('recording','captured','exporting'):
                value['status'] = 'error'
                value['exportError'] = 'Run stopped before capture finalization; retained partial data requires inspection.'
        # Paths in portable metadata may refer to a different host. Serving
        # always resolves under this store, never a manifest-supplied path.
        value['outputDirectory'] = str(self.directory(run_id))
        return value

    def _record_metadata(self, run_id):
        value = self.manifest(run_id)
        progress_path=self.directory(run_id)/'progress.json'
        if progress_path.is_file() and not progress_path.is_symlink():
            try:
                progress=json.loads(progress_path.read_text())
                if progress.get('id')==run_id:
                    terminal=value.get('taskStatus') in ('succeeded','failed','cancelled','interrupted','error')
                    if not run_id.startswith('official-eval-') and (not terminal or progress.get('taskStatus') in ('succeeded','failed','cancelled')):
                        for key in ('taskStatus','phase','createdAtUnix','runStartedAtUnix','updatedAtUnix',
                                    'taskName','robotName','category','batchId','model','source','modelCalls','planningSeconds',
                                    'executionSeconds','modelCallSeconds','steps','reason','nativeSuccess','validation'):
                            if progress.get(key) is not None:value[key]=progress[key]
                        value['progress']=progress
                        if progress.get('batchId') and progress.get('taskStatus') in ('starting','running','validating'):
                            value['batchOutcome']='running'
            except (OSError,ValueError):pass
        receipt_path = self.directory(run_id) / 'result.json'
        receipt = {}
        if receipt_path.is_file() and not receipt_path.is_symlink():
            try:
                receipt = json.loads(receipt_path.read_text())
            except (OSError, ValueError):
                pass
        value.setdefault('model', receipt.get('model'))
        value.setdefault('source', receipt.get('controlModel') or 'unknown')
        value.setdefault('planningSeconds', receipt.get('planningWaitSeconds'))
        value.setdefault('executionSeconds', receipt.get('performance', {}).get('executionWallSeconds'))
        value.setdefault('nativeSuccess', receipt.get('nativeSuccess'))
        value.setdefault('taskName', value.get('taskId', 'Unknown task'))
        value.setdefault('robotName', 'Unknown robot')
        if not value.get('createdAtUnix'):
            value['createdAtUnix']=(value.get('startedAtUnix') or
                (self.directory(run_id) / 'recording.json').stat().st_mtime)
        elif not value.get('createdAtUnix'):
            value['createdAtUnix'] = value['startedAtUnix']
        value.setdefault('modelCallSeconds', receipt.get('performance', {}).get('modelCallSeconds'))
        value.setdefault('modelCalls', receipt.get('modelCalls'))
        value['failureDetail']=receipt.get('failureDetail')
        value['failureAnalysis']=receipt.get('failureAnalysis') or value.get('failureAnalysis')
        report_path=self.directory(run_id)/'failure-report.json'
        if not value['failureAnalysis'] and report_path.is_file() and not report_path.is_symlink():
            try:value['failureAnalysis']=json.loads(report_path.read_text())
            except (OSError,ValueError):pass
        return value

    def describe(self, run_id):
        value = self._record_metadata(run_id)
        value['logs']={name:f'/api/recordings/{run_id}/files/{name}' for name in LOG_FILES
                       if (self.directory(run_id)/name).is_file() and not (self.directory(run_id)/name).is_symlink()}
        value['exports'] = []
        for sidecar in sorted(self.directory(run_id).glob('export-*.json')):
            if not re.fullmatch(r'export-[a-f0-9]{32}\.json', sidecar.name) or sidecar.is_symlink():
                continue
            video = sidecar.with_suffix('.mp4')
            if not video.is_file() or video.is_symlink():
                continue
            try:
                metadata = json.loads(sidecar.read_text())
                value['exports'].append({**metadata,'url':f'/api/recordings/{run_id}/files/{video.name}',
                    'file':video.name,'createdAtUnix':sidecar.stat().st_mtime})
            except (OSError,ValueError):
                continue
        return value

    def list(self, task_id=''):
        records = self._summary_index.snapshot(self.root, RUN_ID.fullmatch, self._record_metadata)
        if task_id:
            records = [r for r in records if str(r.get('taskId', '')).removeprefix('tasks:') == task_id.removeprefix('tasks:')]
        return sorted(records, key=lambda r: r.get('startedAtUnix') or 0, reverse=True)

    def page(self, options):
        """One lightweight directory index; no HDF5 or video read for browsing."""
        from datetime import datetime, timezone
        records = self.list()
        def stamp(record):
            return record.get('runStartedAtUnix') or record.get('createdAtUnix') or record.get('startedAtUnix') or 0
        def date_bound(key):
            value = options.get(key, '')
            if not value:
                return None
            return datetime.strptime(value, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp()
        after, before = date_bound('after'), date_bound('before')
        selected = []
        for r in records:
            if options.get('taskId') and str(r.get('taskId', '')).removeprefix('tasks:') != options['taskId'].removeprefix('tasks:'):
                continue
            if any(options.get(k) and str(r.get(k, '')) != options[k] for k in ('taskStatus', 'status', 'model', 'robotName', 'batchId', 'category', 'batchOutcome')):
                continue
            if options.get('accepted') in ('true', 'false') and bool(r.get('accepted')) != (options['accepted'] == 'true'):
                continue
            if after is not None and stamp(r) < after or before is not None and stamp(r) >= before + 86400:
                continue
            query = options.get('q', '').strip().lower()
            if query and query not in ' '.join(str(r.get(k) or '') for k in
                    ('id', 'taskId', 'taskName', 'robotName', 'model', 'reason')).lower():
                continue
            selected.append(r)
        selected.sort(key=stamp, reverse=options.get('sort') != 'oldest')
        if options.get('sort') != 'oldest':
            # Must happen BEFORE pagination. Sorting one page in React cannot
            # bring a live run from the last API page to the first one.
            selected.sort(key=lambda r: not (r.get('taskStatus') in ('running','validating','starting')
                and r.get('progress',{}).get('runStartedAtUnix')
                and time.time()-r.get('progress',{}).get('updatedAtUnix',0)<30))
        total = len(selected)
        page_size = min(100, max(1, int(options.get('pageSize') or 20)))
        pages = max(1, (total + page_size - 1) // page_size)
        page = min(pages, max(1, int(options.get('page') or 1)))
        def mean(key):
            values = [float(r[key]) for r in selected if isinstance(r.get(key), (int, float))]
            return sum(values) / len(values) if values else None
        success = sum(r.get('taskStatus') == 'succeeded' for r in selected)
        failure = sum(r.get('taskStatus') == 'failed' for r in selected)
        batch_counts = {outcome:sum(r.get('batchOutcome')==outcome for r in selected) for outcome in
                        ('queued','running','success','failed','error','timeout','cancelled')}
        return {'recordings': selected[(page - 1) * page_size:page * page_size],
            'total': total, 'page': page, 'pageSize': page_size, 'pageCount': pages,
            'outputDirectory': str(self.root),
            'summary': {'total': total, 'succeeded': success, 'failed': failure,
                'batchCounts': batch_counts,
                'cancelled': sum(r.get('taskStatus') in ('cancelled', 'interrupted') for r in selected),
                'accepted': sum(bool(r.get('accepted')) for r in selected),
                'successRate': success / (success + failure) if success + failure else None,
                'evaluated': success + failure,
                'meanPlanningSeconds': mean('planningSeconds'), 'meanExecutionSeconds': mean('executionSeconds')},
            'facets': {'tasks': sorted({str(r.get('taskId') or ''): str(r.get('taskName') or r.get('taskId') or '') for r in reversed(records)}.items()),
                       'models': sorted({r['model'] for r in records if r.get('model')}),
                       'robots': sorted({r['robotName'] for r in records if r.get('robotName')}),
                       'batches': sorted({r['batchId'] for r in records if r.get('batchId')})}}

    def _finalized(self, ids):
        if (not isinstance(ids, list) or not 1 <= len(ids) <= 50 or
                any(not isinstance(item, str) for item in ids) or len(set(ids)) != len(ids)):
            raise ValueError('Select 1..50 distinct recordings')
        records = [(run_id, self.describe(run_id)) for run_id in ids]
        if any(m.get('status') in ('recording', 'captured', 'exporting') or
               m.get('taskStatus') in ('running', 'validating', 'starting', 'ready') for _, m in records):
            raise ValueError('Active recordings cannot be downloaded or moved')
        return records

    def trash(self, ids):
        records = self._finalized(ids)
        token = uuid.uuid4().hex
        trash_root = self.root / '.trash'
        if trash_root.is_symlink():
            raise ValueError('Invalid trash directory')
        destination = trash_root / token
        destination.mkdir(parents=True)
        moved = []
        try:
            for run_id, _ in records:
                os.replace(self.directory(run_id), destination / run_id)
                moved.append(run_id)
        except Exception:
            for run_id in reversed(moved):
                os.replace(destination / run_id, self.directory(run_id))
            raise
        (destination / 'trash.json').write_text(json.dumps({'ids': moved, 'trashedAtUnix': time.time()}))
        return {'ids': moved, 'restoreToken': token, 'recoverable': True}

    def restore(self, token):
        if not isinstance(token, str) or not re.fullmatch(r'[a-f0-9]{32}', token):
            raise ValueError('Invalid restore token')
        destination = self.root / '.trash' / token
        if (self.root / '.trash').is_symlink() or destination.is_symlink():
            raise ValueError('Invalid trash directory')
        ids = json.loads((destination / 'trash.json').read_text())['ids']
        for run_id in ids:
            target = self.directory(run_id)
            source = destination / run_id
            if target.exists() or target.is_symlink() or source.is_symlink() or not source.is_dir():
                raise ValueError('Recording identity conflicts with a restored or existing recording')
        moved = []
        try:
            for run_id in ids:
                os.replace(destination / run_id, self.directory(run_id))
                moved.append(run_id)
        except Exception:
            for run_id in reversed(moved):
                os.replace(self.directory(run_id), destination / run_id)
            raise
        return {'ids': moved, 'restored': True}

    def archive(self, ids):
        records = self._finalized(ids)
        fd, name = tempfile.mkstemp(suffix='.zip', prefix='synreal-recordings-')
        os.close(fd)
        try:
            # MP4/HDF5 are already compressed. ZIP_STORED saves CPU and memory.
            with zipfile.ZipFile(name, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
                for run_id, _ in records:
                    for filename in ('recording.json', 'episode.h5', 'scene.mjb','scene.json','scene.glb',*LOG_FILES,
                                     'global-replay.mp4', *(c + '.mp4' for c in CAMERAS),
                                     *(p.name for p in self.directory(run_id).glob('export-*.mp4')),
                                     *(p.name for p in self.directory(run_id).glob('export-*.json'))):
                        path = self.directory(run_id) / filename
                        if path.is_file() and not path.is_symlink():
                            archive.write(path, f'{run_id}/{filename}')
            return Path(name)
        except Exception:
            Path(name).unlink(missing_ok=True)
            raise

    def artifact(self, run_id, filename):
        if filename not in {'episode.h5', 'recording.json','scene.mjb','scene.json','scene.glb','global-replay.mp4', *LOG_FILES, *(c + '.mp4' for c in CAMERAS)} and not re.fullmatch(r'export-[a-f0-9]{32}\.(mp4|json)',filename):
            raise ValueError('Unknown recording artifact')
        manifest = self.manifest(run_id)
        if filename not in LOG_FILES and manifest.get('status') in ('recording', 'captured', 'exporting'):
            raise ValueError('Recording is still being finalized')
        path = self.directory(run_id) / filename
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(filename)
        return path

    def telemetry(self, run_id, start=0, count=200):
        path = self.artifact(run_id, 'episode.h5')
        manifest = self.manifest(run_id)
        if start < 0 or count < 1 or count > 500:
            raise ValueError('Telemetry window must be 1..500 frames with nonnegative start')
        with h5py.File(path, 'r') as source:
            end = min(start + count, manifest['frameCount'])
            body_schema = json.loads(source.attrs.get('body_schema', '[]'))
            scene_identity = json.loads(source.attrs.get('scene_identity', '{}'))
            # One bounded slice per dataset, not thousands of HDF5 reads for
            # every (frame, body) pair. Recorded values and wire schema stay exact.
            keys = ('time', 'qpos', 'qvel', 'ctrl', 'qfrc_actuator', 'actuator_force',
                    'native_success', 'body_xpos', 'body_xquat', 'main_camera')
            arrays = {key: source['observations/'+key][start:end]
                      for key in keys if 'observations/'+key in source}
            action_start = max(0, start-1)
            actions = source['actions/native'][action_start:max(0,end-1)] if 'actions/native' in source else None
            frames = []
            for index in range(start, end):
                local = index-start
                row = {'frame': index, 'time': index / 20,
                       'simulationTime': float(arrays['time'][local])}
                for key in ('qpos', 'qvel', 'ctrl', 'qfrc_actuator', 'actuator_force', 'native_success'):
                    ds = arrays.get(key)
                    if ds is not None and local < len(ds):
                        row[key] = np.asarray(ds[local]).tolist()
                body_xpos, body_xquat = arrays.get('body_xpos'), arrays.get('body_xquat')
                if body_xpos is not None and body_xquat is not None:
                    row['bodyTransforms'] = [
                        {'name': body_schema[i].get('name', f'body_{i}'),
                         'position': body_xpos[local, i].tolist(),
                         'quaternion': body_xquat[local, i, [1,2,3,0]].tolist()}
                        for i in range(min(len(body_schema), body_xpos.shape[1]))
                    ]
                camera = arrays.get('main_camera')
                if camera is not None and local < len(camera):
                    values = np.asarray(camera[local], dtype=float).tolist()
                    row['camera'] = {'target': values[:3], 'distance': values[3],
                        'yaw': np.deg2rad(values[4] - 90), 'pitch': -np.deg2rad(values[5]),
                        'fov': values[6], 'revision': index + 1}
                row['sceneIdentity'] = scene_identity
                if actions is not None and index > 0 and index - 1 - action_start < len(actions):
                    row['action'] = actions[index - 1 - action_start].tolist()
                frames.append(row)
        return {'start': start, 'total': manifest['frameCount'], 'frames': frames}
