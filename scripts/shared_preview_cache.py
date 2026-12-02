"""Optional bounded PNG cache; identity includes pixels and encoding metadata."""
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import sys
import zlib

from PIL import __version__ as pillow_version
from PIL.PngImagePlugin import iTXt

HEADER = struct.Struct('!8s32s32s')
MAGIC = b'SRPNG001'


def _metadata(value):
    if value is None or type(value) in (str, int, float, bool):
        return [type(value).__name__, value]
    if type(value) is iTXt:
        return ['iTXt', str(value), _metadata(value.lang), _metadata(value.tkey)]
    if type(value) is bytes:
        return ['bytes', value.hex()]
    if type(value) in (tuple, list):
        return [type(value).__name__, [_metadata(item) for item in value]]
    if type(value) is dict and all(type(key) is str for key in value):
        return ['dict', {key: _metadata(item) for key, item in value.items()}]
    raise TypeError('Unsupported image metadata')


def image_key(image):
    """Unknown metadata and unusually large images use the ordinary encoder."""
    try:
        if image.width * image.height * len(image.getbands()) > 64 * 1024 ** 2:
            return None
        pixels = image.tobytes()
        palette = image.palette
        body = {'schema': 2, 'pillow': pillow_version, 'zlib': zlib.ZLIB_RUNTIME_VERSION,
                'byteorder': sys.byteorder, 'mode': image.mode, 'size': image.size,
                'info': _metadata(image.info),
                'paletteMode': palette.mode if palette else None,
                'palette': palette.tobytes().hex() if palette else None}
        digest = hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False,
                                          separators=(',', ':')).encode())
        digest.update(pixels)
        return digest.digest()
    except (TypeError, ValueError, OSError, MemoryError):
        return None


class SharedPngCache:
    def __init__(self, root, max_bytes=256 * 1024 ** 2, entry_limit=16 * 1024 ** 2):
        import fcntl
        self.fcntl = fcntl
        self.root = Path(root)
        self.max_bytes = max_bytes
        self.entry_limit = entry_limit
        self.root.mkdir(mode=0o700, exist_ok=True)
        info = self.root.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise OSError('PNG cache must be private and owned by this user')
        self.fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        self.lock = None
        try:
            self.lock = os.open('.lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=self.fd)
            info = os.fstat(self.lock)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise OSError('Invalid PNG cache lock')
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.lock is not None:
            os.close(self.lock)
            self.lock = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def get(self, key):
        if key is None:
            return None
        try:
            fd = os.open(key.hex(), os.O_RDONLY | os.O_NOFOLLOW, dir_fd=self.fd)
            with os.fdopen(fd, 'rb') as source:
                info = os.fstat(source.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                        or info.st_mode & 0o077 or info.st_size > self.entry_limit + HEADER.size):
                    return None
                header = source.read(HEADER.size)
                if len(header) != HEADER.size:
                    return None
                magic, stored_key, digest = HEADER.unpack(header)
                payload = source.read(self.entry_limit + 1)
            if magic == MAGIC and key == stored_key and hashlib.sha256(payload).digest() == digest:
                return payload
        except OSError:
            pass
        return None

    def put(self, key, payload):
        if key is None or len(payload) > self.entry_limit:
            return False
        name = key.hex()
        temporary = '.' + name + '.' + str(os.getpid()) + '.partial'
        acquired = False
        try:
            self.fcntl.flock(self.lock, self.fcntl.LOCK_EX | self.fcntl.LOCK_NB)
            acquired = True
            size = ((len(payload) + HEADER.size + 4095) // 4096) * 4096
            free = os.fstatvfs(self.fd)
            if size > self.max_bytes or free.f_bavail * free.f_frsize < size + 64 * 1024 ** 2:
                return False
            entries = []
            for member in os.listdir(self.fd):
                if member == '.lock':
                    continue
                info = os.stat(member, dir_fd=self.fd, follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
                    return False
                entries.append((info.st_mtime_ns, member, info.st_blocks * 512))
            allocated = sum(row[2] for row in entries)
            for _, member, blocks in sorted(entries):
                if allocated + size <= self.max_bytes:
                    break
                os.unlink(member, dir_fd=self.fd)
                allocated -= blocks
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=self.fd)
            with os.fdopen(fd, 'wb') as destination:
                destination.write(HEADER.pack(MAGIC, key, hashlib.sha256(payload).digest()))
                destination.write(payload)
            os.replace(temporary, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
            return True
        except OSError:
            return False
        finally:
            if acquired:
                try:
                    os.unlink(temporary, dir_fd=self.fd)
                except OSError:
                    pass
                self.fcntl.flock(self.lock, self.fcntl.LOCK_UN)


def generator_texture_cache():
    """Private tmpfs cache; unavailable storage simply disables reuse."""
    try:
        if sys.platform != 'linux':
            return None
        namespace = hashlib.sha256(str(Path(__file__).resolve()).encode()).hexdigest()[:16]
        return SharedPngCache(Path('/dev/shm') / f'synreal-preview-{os.getuid()}-{namespace}',
                              entry_limit=32 * 1024 ** 2)
    except OSError:
        return None
