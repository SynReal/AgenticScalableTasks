"""Optional installed gzip encoder; bounded output shares the admitted slot."""
import ctypes
import ctypes.util
from functools import lru_cache
import mmap
import sys

OUTPUT_LIMIT = 256 * 1024 ** 2


@lru_cache(maxsize=1)
def _library():
    if sys.platform != 'linux':
        return None
    try:
        name = ctypes.util.find_library('deflate')
        if not name:
            return None
        library = ctypes.CDLL(name)
        library.libdeflate_alloc_compressor.argtypes = [ctypes.c_int]
        library.libdeflate_alloc_compressor.restype = ctypes.c_void_p
        library.libdeflate_gzip_compress.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        library.libdeflate_gzip_compress.restype = ctypes.c_size_t
        library.libdeflate_free_compressor.argtypes = [ctypes.c_void_p]
        library.libdeflate_free_compressor.restype = None
        return library
    except (OSError, AttributeError):
        return None


def try_fast_gzip(buffer, destination, buffer_limit):
    """Return metadata on success, None before writing if ineligible/unavailable.

    Raw bytes plus encoded output never exceed the caller's existing slot budget.
    Disk fallback and larger models retain the streaming gzip encoder.
    """
    with memoryview(buffer) as source:
        if (source.readonly or not source.c_contiguous or source.nbytes <= 0
                or source.nbytes >= buffer_limit):
            return None
        output_limit = min(OUTPUT_LIMIT, buffer_limit - source.nbytes)
        library = _library()
        if library is None:
            return None
        compressor = library.libdeflate_alloc_compressor(3)
        if not compressor:
            return None
        try:
            try:
                encoded = mmap.mmap(-1, output_limit)
            except (OSError, MemoryError):
                return None
            with encoded:
                size = library.libdeflate_gzip_compress(compressor,
                    ctypes.addressof(ctypes.c_char.from_buffer(source)), source.nbytes,
                    ctypes.addressof(ctypes.c_char.from_buffer(encoded)), output_limit)
                if not 0 < size <= output_limit:
                    return None
                with memoryview(encoded) as payload:
                    offset = 0
                    while offset < size:
                        written = destination.write(payload[offset:size])
                        if not written:
                            raise OSError('Incomplete compressed model write')
                        offset += written
                return {'compressionBackend': 'libdeflate', 'compressionLevel': 3}
        finally:
            library.libdeflate_free_compressor(compressor)
