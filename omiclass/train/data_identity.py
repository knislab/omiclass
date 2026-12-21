"""Owned numeric snapshots for inexpensive, mutation-safe fitting identities.

Caller-owned mutable frames are *never* identity-memoized. Internal snapshots
own immutable bytes and carry per-row (or raw-count per-column) fingerprints. Pandas operations
other than the explicitly supported row takes/slices return ordinary frames.
An altered manager or block invalidates the optimization; axis labels and attrs
are still hashed at every use. Serialized snapshots lose their trusted token.
"""
import hashlib
import numpy as np
import pandas as pd


class SnapshotFrame(pd.DataFrame):
    _metadata = ['_snapshot']

    @property
    def _constructor(self):
        return pd.DataFrame

    def __getstate__(self):
        state = super().__getstate__()
        state['_snapshot'] = None
        return state

    def take(self, indices, axis=0, **kwargs):
        result = super().take(indices, axis=axis, **kwargs)
        if trusted(self):
            positions = np.arange(self.shape[axis])[indices]
            return _derive(self, result, positions, axis)
        return result

    def _slice(self, slobj, axis=0):
        result = super()._slice(slobj, axis=axis)
        if trusted(self):
            return _derive(self, result, np.arange(self.shape[axis])[slobj], axis)
        return result


def _guard(frame):
    return (id(frame._mgr), tuple((id(b.values), b.values.shape, b.values.strides,
                                 b.values.dtype.str, b.values.flags.writeable)
                                for b in frame._mgr.blocks))


def trusted(frame):
    state = getattr(frame, '_snapshot', None)
    return isinstance(frame, SnapshotFrame) and state is not None and state[2] == _guard(frame)


def _own(frame, axis, fingerprints=None):
    # Preserve dtype and memory order. Immutable bytes
    # prevent callers from simply re-enabling NumPy's writeable flag.
    values = frame.to_numpy(copy=False)
    order = 'F' if values.flags.f_contiguous else 'C'
    owned = np.frombuffer(values.tobytes(order=order), dtype=values.dtype).reshape(values.shape, order=order)
    result = SnapshotFrame(owned, index=frame.index.copy(deep=True), columns=frame.columns.copy(deep=True), copy=False)
    result.attrs = frame.attrs.copy()
    if fingerprints is None:
        vectors = owned if axis == 0 else owned.T
        fingerprints = tuple(hashlib.sha256(vector.tobytes()).hexdigest() for vector in vectors)
    result._snapshot = (axis, fingerprints, _guard(result))
    return result


def snapshot(frame, axis=0):
    if trusted(frame):
        return frame
    # Object/extension dtypes may contain mutable references. Keep full content
    # hashing rather than making an unsafe immutability claim about them.
    if not isinstance(frame, pd.DataFrame) or any(
            not isinstance(b.values, np.ndarray) or b.values.dtype.hasobject
            for b in frame._mgr.blocks) or len(set(frame.dtypes)) != 1:
        return frame
    from omiclass.train.measurements import measured
    with measured('matrix_snapshot'):
        return _own(frame, axis)


def _derive(parent, result, positions, axis):
    fingerprint_axis, fingerprints, _ = parent._snapshot
    selected = tuple(fingerprints[i] for i in positions) if axis == fingerprint_axis else None
    return _own(result, fingerprint_axis, selected)


def identity(frame, columns=None):
    if not trusted(frame):
        return frame.loc[:, columns] if columns is not None else frame
    axis, fingerprints, _ = frame._snapshot
    labels = frame.columns
    shape = frame.shape
    if columns is not None:
        selected = labels.get_indexer(columns)
        if (selected < 0).any():
            # Retain pandas' original missing-label error.
            return frame.loc[:, columns]
        if axis != 1:
            # A row fingerprint includes all columns; it cannot stand in for
            # a different schema. Hash that permitted submatrix in full.
            return frame.loc[:, columns]
        fingerprints = tuple(fingerprints[i] for i in selected)
        labels = labels[selected]
        shape = (len(frame), len(selected))
    return ('owned-matrix-v2', axis, fingerprints, shape, frame.dtypes.iloc[0].str,
            frame.index, labels, frame.attrs)


def identities(value):
    if isinstance(value, pd.DataFrame):
        return identity(value)
    if type(value) is dict:
        return {k: identities(v) for k, v in value.items()}
    if type(value) is tuple:
        return tuple(identities(v) for v in value)
    if type(value) is list:
        return [identities(v) for v in value]
    return value
