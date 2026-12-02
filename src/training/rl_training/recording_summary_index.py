"""Rebuildable per-process list projection. Never write to the capture directory."""
from threading import Lock


SOURCES = ('recording.json', 'run-status.json', 'progress.json', 'result.json', 'failure-report.json')
ROW_FIELDS = ('id', 'taskId', 'taskName', 'taskStatus', 'status', 'phase', 'accepted', 'nativeSuccess',
              'model', 'robotName', 'source', 'category', 'batchId', 'batchOutcome', 'reason', 'exportError',
              'createdAtUnix', 'startedAtUnix', 'runStartedAtUnix', 'updatedAtUnix', 'modelCalls',
              'modelCallSeconds', 'planningSeconds', 'executionSeconds', 'durationSeconds', 'frameCount',
              'cameras', 'videos', 'steps')


def project(value):
    row = {k: value[k] for k in ROW_FIELDS if k in value}
    for field, keys in (
            ('failureAnalysis', ('category', 'certainty', 'summary')),
            ('validation', ('status', 'durationSeconds', 'reason')),
            ('progress', ('id', 'taskStatus', 'phase', 'runStartedAtUnix', 'updatedAtUnix', 'model',
                          'reasoningEffort', 'modelCalls', 'apiRequests', 'steps', 'planningSeconds',
                          'executionSeconds', 'preflightCount', 'recordingPaused', 'recordingState',
                          'nativeSuccess', 'accepted', 'reason'))):
        data = value.get(field)
        if isinstance(data, dict):
            row[field] = {k: data[k] for k in keys if k in data}
    if 'progress' in row:
        row['progress']['operations'] = [{k: op[k] for k in ('name', 'startedAtUnix') if k in op}
            for op in value['progress'].get('operations') or [] if isinstance(op, dict)]
    return row


def fingerprint(path):
    try:
        st = path.lstat()
        return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_mode
    except FileNotFoundError:
        return None


class RecordingSummaryIndex:
    def __init__(self):
        self._entries = {}
        self._lock = Lock()

    def snapshot(self, root, valid_id, load):
        # Captures also change outside this process. Check the small metadata
        # files, including atomic replacements, before reusing a summary.
        with self._lock:
            current = {}
            for path in root.iterdir() if root.is_dir() else ():
                if not valid_id(path.name) or path.is_symlink() or not path.is_dir():
                    continue
                try:
                    stamp = tuple(fingerprint(path / name) for name in SOURCES)
                    previous = self._entries.get(path.name)
                    current[path.name] = (previous if previous and previous[0] == stamp
                                          else (stamp, project(load(path.name))))
                except (OSError, ValueError):
                    continue
            self._entries = current
            return [row for _, row in current.values()]
