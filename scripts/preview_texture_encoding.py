"""Bounded, per-export reuse of identical PIL PNG encodings.

Only images owned by this export are wrapped. Original methods are restored even
on failure; shared reuse is opt-in and never changes global PIL/trimesh state.
"""
from contextlib import contextmanager
from collections import OrderedDict
from io import BytesIO
from PIL import Image


@contextmanager
def cached_texture_encoding(images, max_bytes=64 * 1024 * 1024, shared_cache=None):
    cache = OrderedDict()
    restored = []
    used = 0
    stats = {'encodes': 0, 'hits': 0, 'cachedBytes': 0, 'sharedHits': 0, 'evictions': 0}
    try:
        for image in {id(value): value for value in images}.values():
            original = image.save
            had_override = 'save' in image.__dict__
            override = image.__dict__.get('save')
            def save(fp, format=None, _image=image, _original=original,
                     _allow_shared=not had_override and type(image).save is Image.Image.save, **params):
                nonlocal used
                # Match the exporter invocation exactly; preserve every other path.
                if str(format).lower() != 'png' or params or not isinstance(fp, BytesIO):
                    return _original(fp, format=format, **params)
                key = id(_image)
                payload = cache.pop(key, None)
                if payload is None:
                    shared_key = None
                    if shared_cache is not None and _allow_shared:
                        try:
                            from shared_preview_cache import image_key
                        except ModuleNotFoundError:
                            from scripts.shared_preview_cache import image_key
                        shared_key = image_key(_image)
                        payload = shared_cache.get(shared_key)
                    result = None
                    if payload is None:
                        buffer = BytesIO()
                        result = _original(buffer, format=format)
                        payload = buffer.getvalue()
                        stats['encodes'] += 1
                        if shared_cache is not None and shared_key is not None:
                            shared_cache.put(shared_key, payload)
                    else:
                        stats['sharedHits'] += 1
                    if len(payload) <= max_bytes:
                        while cache and used + len(payload) > max_bytes:
                            _, expired = cache.popitem(last=False)
                            used -= len(expired)
                            stats['evictions'] += 1
                        cache[key] = payload
                        used += len(payload)
                        stats['cachedBytes'] = used
                    fp.write(payload)
                    return result
                stats['hits'] += 1
                cache[key] = payload
                fp.write(payload)
                return None
            image.save = save
            restored.append((image, had_override, override))
        yield stats
    finally:
        for image, had_override, override in reversed(restored):
            if had_override:
                image.save = override
            else:
                del image.save
        cache.clear()
