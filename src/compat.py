"""Compatibility utilities for legacy TensorFlow and h5py.

Older TensorFlow versions may expect HDF5 attributes to be bytes, while h5py 3.0 and later may return strings, causing a decode error in load_weights(). The patch is generally unnecessary with compatible recent versions.

For legacy environments, apply the patch before loading weights:
    from src.compat import patch_h5py_for_legacy_tf
    patch_h5py_for_legacy_tf()
    model.load_weights(...)
"""
import numpy as np


def patch_h5py_for_legacy_tf():
    """Patch h5py.AttributeManager to restore legacy bytes-based attribute access.

    The patch is process-local, does not modify the installed package, and is idempotent.
    """
    import h5py

    if getattr(h5py.AttributeManager, '_dcdsm_patched', False):
        return

    orig_getitem = h5py.AttributeManager.__getitem__

    def _encode_strs(value):
        if isinstance(value, str):
            return value.encode('utf8')
        if isinstance(value, bytes):
            return value
        if isinstance(value, np.ndarray):
            if value.dtype.kind in ('U', 'O', 'S'):
                return np.array([_encode_strs(v) for v in value.tolist()], dtype=object)
            return value
        if isinstance(value, (list, tuple)):
            return type(value)(_encode_strs(v) for v in value)
        return value

    def patched_getitem(self, name):
        return _encode_strs(orig_getitem(self, name))

    h5py.AttributeManager.__getitem__ = patched_getitem
    h5py.AttributeManager._dcdsm_patched = True
    print('[Compatibility] Patched h5py.AttributeManager to fix legacy TensorFlow decode errors with newer h5py.')


from pathlib import Path

def check_weights(path):
    """Validate checkpoint path; architecture compatibility is checked by load_weights."""
    path = Path(path)
    if not path.name.endswith(".weights.h5"):
        raise ValueError("Use a new FT-Transformer .weights.h5 checkpoint.")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
