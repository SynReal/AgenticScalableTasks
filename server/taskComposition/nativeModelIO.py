"""Bounded, opportunistic model serialization; disk remains the fallback."""
from contextlib import contextmanager
import gzip
import os
from pathlib import Path
import shutil
import tempfile
import sys
import stat

MODEL_LIMIT = 1024 ** 3
BUFFER_LIMIT = int(os.environ.get('AST_MODEL_BUFFER_MIB', '512')) * 1024 ** 2
BUFFER_SLOTS = int(os.environ.get('AST_MODEL_BUFFER_SLOTS', '1'))
if not 0 < BUFFER_LIMIT <= MODEL_LIMIT or not 1 <= BUFFER_SLOTS <= 4:
    raise ValueError('Model buffer requires 1–1024 MiB per slot and 1–4 slots.')
RESERVE = 256 * 1024 ** 2


def memory_headroom():
    """Include ancestor cgroup limits; uncertainty disables the optimization."""
    try:
        values = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        available = int(values['MemAvailable'].split()[0]) * 1024 - 2 * 1024 ** 3
        group = next(line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
        root = Path('/sys/fs/cgroup')
        directory = root / group.lstrip('/')
        while directory != root:
            current = int((directory / 'memory.current').read_text())
            for name in ('memory.high', 'memory.max'):
                limit = (directory / name).read_text().strip()
                if limit != 'max':
                    available = min(available, int(limit) - current)
            directory = directory.parent
        return max(0, available - RESERVE)
    except (OSError, ValueError, KeyError, StopIteration):
        return 0


@contextmanager
def buffer_slot(size):
    # Serialize admission, not buffer use. Reserve a full MODEL_LIMIT for
    # each occupied slot before it has actually allocated memory. Subtracting
    # these reservations from observed headroom is deliberately conservative.
    # The shared legacy lock excludes old single-buffer workers during upgrades.
    held = []
    acquired = False
    try:
        if 0 < size <= BUFFER_LIMIT and os.name == 'posix':
            import fcntl
            prefix = Path(tempfile.gettempdir()) / f'synreal-model-buffer-{os.getuid()}'
            def lock(suffix, operation):
                fd = os.open(str(prefix) + suffix, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                try:
                    info = os.fstat(fd)
                    if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode):
                        raise OSError('Unexpected buffer lock owner or type')
                    fcntl.flock(fd, operation | fcntl.LOCK_NB)
                    return fd
                except BaseException:
                    os.close(fd)
                    raise
            try:
                held.append(lock('.lock', fcntl.LOCK_SH))
                admission = lock('-admission.lock', fcntl.LOCK_EX)
                available = []
                try:
                    busy = 0
                    # Always inspect all four slots, even with a smaller local
                    # cap, so mixed configurations account for each other.
                    for index in range(4):
                        try:
                            available.append((index, lock(f'-slot-{index}.lock', fcntl.LOCK_EX)))
                        except BlockingIOError:
                            busy += 1
                    candidates = [(i, fd) for i, fd in available if i < BUFFER_SLOTS]
                    if busy < BUFFER_SLOTS and candidates and memory_headroom() >= busy * MODEL_LIMIT + BUFFER_LIMIT:
                        chosen = candidates[0]
                        available.remove(chosen)
                        held.append(chosen[1])
                        acquired = True
                finally:
                    for _, fd in available:
                        os.close(fd)
                    os.close(admission)
            except OSError:
                acquired = False
        if not acquired:
            for fd in held:
                os.close(fd)
            held.clear()
        yield acquired
    finally:
        for fd in held:
            os.close(fd)


def save_compressed_model(model, output, mujoco, np, *, compresslevel=6, prefer_fast=False):
    if type(compresslevel) is not int or not 1 <= compresslevel <= 9:
        raise ValueError('Model compression level must be an integer from 1 to 9.')
    size = int(mujoco.mj_sizeModel(model))
    if size <= 0 or size > MODEL_LIMIT:
        raise ValueError('Compiled model exceeds the 1 GiB construction budget.')
    output = Path(output)
    raw = output / 'model.mjb'
    target = output / 'model.mjb.gz'
    with buffer_slot(size) as admitted:
        buffer = None
        if admitted:
            try:
                buffer = np.empty(size, dtype=np.uint8)
            except MemoryError:
                pass
        if buffer is not None:
            mujoco.mj_saveModel(model, None, buffer)
            with target.open('wb') as destination:
                if prefer_fast:
                    from nativeGzip import try_fast_gzip
                    encoded = try_fast_gzip(buffer, destination, BUFFER_LIMIT)
                    if encoded is not None:
                        return {'mode': 'bounded_buffer', 'rawBytes': size, **encoded}
                with gzip.GzipFile(filename='', mode='wb', fileobj=destination, compresslevel=compresslevel, mtime=0) as compressed:
                    view = memoryview(buffer)
                    for offset in range(0, size, 1024 ** 2):
                        compressed.write(view[offset:offset + 1024 ** 2])
            return {'mode': 'bounded_buffer', 'rawBytes': size}
        try:
            mujoco.mj_saveModel(model, str(raw), None)
            if raw.stat().st_size != size:
                raise ValueError('Serialized model size changed.')
            with raw.open('rb') as source, target.open('wb') as destination:
                with gzip.GzipFile(filename='', mode='wb', fileobj=destination, compresslevel=compresslevel, mtime=0) as compressed:
                    shutil.copyfileobj(source, compressed, length=1024 ** 2)
            return {'mode': 'disk_fallback', 'rawBytes': size}
        finally:
            raw.unlink(missing_ok=True)


def _expand_model(source_path, output, limit):
    count = 0
    with gzip.open(source_path, 'rb') as source:
        while True:
            chunk = source.read(min(1024 ** 2, limit - count + 1))
            if not chunk:
                return count
            count += len(chunk)
            if count > limit:
                return None
            view = memoryview(chunk)
            while view:
                written = output.write(view)
                if not written:
                    raise OSError('Incomplete model write')
                view = view[written:]


def _create_memfd():
    if hasattr(os, 'memfd_create'):
        return os.memfd_create('synreal-restore', os.MFD_CLOEXEC)
    # Some Linux Python builds omit the os wrapper despite libc support.
    import ctypes
    import errno
    libc = ctypes.CDLL(None, use_errno=True)
    create = getattr(libc, 'memfd_create', None)
    if create is None:
        raise OSError(errno.ENOSYS, 'memfd unavailable')
    create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    create.restype = ctypes.c_int
    fd = create(b'synreal-restore', 1)  # MFD_CLOEXEC
    if fd < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return fd


@contextmanager
def restored_model_path(root):
    """Keep at most BUFFER_LIMIT in an anonymous Linux file; otherwise use disk.

    Serialization and restoration share the same bounded slot pool.
    Read gzip to EOF (including its CRC), never trust its advertised size.
    Keep the reservation until the caller has loaded the model.
    """
    root = Path(root)
    source = root / 'model.mjb.gz'
    # ISIZE is only a routing hint, never an integrity or expansion check.
    # Avoid decompressing models exceeding the buffer budget twice. Concatenated or
    # misleading trailers are still bounded by _expand_model's byte counter.
    with source.open('rb') as compressed:
        compressed.seek(0, os.SEEK_END)
        advertised_size = 0
        if compressed.tell() >= 4:
            compressed.seek(-4, os.SEEK_END)
            advertised_size = int.from_bytes(compressed.read(4), 'little')
    if advertised_size <= BUFFER_LIMIT and sys.platform == 'linux' and Path('/proc/self/fd').is_dir():
        with buffer_slot(BUFFER_LIMIT) as admitted:
            if admitted:
                raw = None
                try:
                    fd = _create_memfd()
                    try:
                        raw = os.fdopen(fd, 'w+b', buffering=0)
                    except BaseException:
                        os.close(fd)
                        raise
                except OSError:
                    pass
                if raw is not None:
                    with raw:
                        try:
                            size = _expand_model(source, raw, BUFFER_LIMIT)
                        except OSError as error:
                            # Only resource exhaustion falls back. Corrupt gzip,
                            # missing input and other integrity failures propagate.
                            import errno
                            if error.errno not in (errno.ENOSPC, errno.ENOMEM):
                                raise
                            size = None
                        if size is not None:
                            yield Path(f'/proc/self/fd/{raw.fileno()}'), {'mode': 'bounded_memfd', 'rawBytes': size}
                            return
    with tempfile.TemporaryDirectory(dir=root) as directory:
        path = Path(directory) / 'model.mjb'
        with path.open('wb') as output:
            size = _expand_model(source, output, MODEL_LIMIT)
        if size is None:
            raise ValueError('Compiled model exceeds the 1 GiB construction budget.')
        yield path, {'mode': 'disk_fallback', 'rawBytes': size}
