"""Experimental: device-resident neighbour-list adapter (optional capability).

This adapts matscipy-neighbours' native DLPack device cell list to ASE's
*experimental* device neighbour-list protocols
(:mod:`ase._4.plugins.neighborlist_device`): :class:`DeviceNeighborList` and
:class:`DeviceNeighborResult`.  A device-resident calculator discovers it via
``isinstance(backend, DeviceNeighborList)`` and exchanges edge data **on-device
via DLPack**, with no host round-trip per step.

GPU-only (CUDA/HIP).  The Verlet-skin **update check** (:meth:`needs_rebuild`
and the build-time reference snapshot) is native and needs no CuPy.  CuPy is
used only by :meth:`build_device`, to hold and pad the edge arrays.  The
host-resident path is unchanged and lives in
``matscipy_neighbours._ase_plugin.neighbor_list``; routing a GPU model through
that host path costs a host round-trip every rebuild -- residency requires
*this* device capability.

``differentiable`` is ``False``: the kernel emits ``D`` numerically, not inside
an autograd graph.  Autograd consumers should request only ``i, j, S`` and
recompute ``D`` themselves.

Implementation notes
--------------------
* With ``max_capacity`` the edge arrays are the tight ones, copied into arrays
  of exactly ``max_capacity`` rows, so their shape is stable across rebuilds.
  Too many edges set ``did_overflow`` instead of raising, so that a compiled
  consumer can reallocate.  Padding rows are zero and masked.
* The build checks its input itself: a non-finite position or a degenerate cell
  raises ``ValueError``, so ``invalid_input`` is always ``False``, as the
  protocol allows.
* The dense layout (a row of neighbours per atom) is not part of the protocol;
  see :func:`matscipy_neighbours.neighbour_matrix` and
  :mod:`matscipy_neighbours.xla`.
"""
from __future__ import annotations

import numpy as np

from .neighbours import (
    _DLPACK_CPU, _DLPACK_CUDA, DLPackTensor, _dlpack_device, _ext,
    neighbour_list,
)

_DLPACK_CUDA_MANAGED = 13


def _cupy():
    import cupy as cp  # imported lazily; this adapter is GPU-only
    return cp


def _to_host(x):
    """Bring a small (cell-sized) array to host as a contiguous float ndarray.

    Cells are 3x3, so this is negligible and not the residency concern (which is
    the O(n_atoms) positions / O(n_edges) edges).  Accepts host arrays, CuPy
    arrays, or any DLPack object.
    """
    if x is None:
        return None
    dev = getattr(x, '__dlpack_device__', None)
    if dev is not None and dev()[0] != _DLPACK_CPU:
        cp = _cupy()
        return np.ascontiguousarray(cp.asnumpy(cp.from_dlpack(x)), dtype=float)
    return np.ascontiguousarray(np.asarray(x), dtype=float)


class MatscipyDeviceResult:
    """On-device neighbour data; satisfies ``DeviceNeighborResult``.

    Arrays are CuPy device arrays (DLPack-exporting).  Treat them as valid only
    until the next ``build_device``, as the protocol says.
    """

    invalid_input = False  # the build raises instead

    def __init__(self, arrays, *, n_edges, did_overflow=False, mask=None):
        self._arrays = arrays          # name -> device array (DLPack-exporting)
        self._n_edges = n_edges
        self._did_overflow = did_overflow
        self._mask = mask

    @property
    def n_edges(self):
        return self._n_edges

    @property
    def did_overflow(self):
        return self._did_overflow

    @property
    def padded(self):
        return self._mask is not None

    def get(self, quantity):
        """Return one quantity as a DLPack-exporting device array (keyed by
        NAME): ``"i"``, ``"j"``, ``"S"``, ``"D"`` or ``"d"``, if requested."""
        try:
            return self._arrays[quantity]
        except KeyError:
            available = ', '.join(sorted(self._arrays))
            raise KeyError(
                f'quantity {quantity!r} was not among the requested '
                f'quantities; have {available}.') from None

    def mask(self):
        """Boolean ``(max_capacity,)`` array marking edges, or None if tight."""
        return self._mask


class MatscipyDeviceNeighborList:
    """matscipy-neighbours device backend; satisfies ``DeviceNeighborList``."""

    differentiable = False

    def __init__(self, device_id=0):
        if not getattr(_ext, '_has_gpu', 0):
            raise RuntimeError(
                'matscipy-neighbours was built without a GPU backend '
                '(-DENABLE_CUDA=ON / -DENABLE_HIP=ON); the device capability '
                'is unavailable.')
        self._device = (int(getattr(_ext, '_device_type', _DLPACK_CUDA)),
                        int(device_id))
        self._ref = None  # cached build-time positions (device), for needs_rebuild

    @property
    def device(self):
        return self._device

    def _check_device(self, positions):
        found = _dlpack_device(positions)
        if found is not None and found[0] == _DLPACK_CUDA_MANAGED:
            found = (_DLPACK_CUDA, found[1])
        if found != self._device:
            raise ValueError(
                f'positions are on DLPack device {found}, but this backend '
                f'operates on {self._device}.')

    def build_device(self, positions, cell, pbc, cutoff, quantities='ijS', *,
                     numbers=None, self_interaction=False, max_capacity=None, stream=None):
        """Build the list on the device (see ``DeviceNeighborList``).

        ``numbers`` are the atomic numbers, on the host. They are needed for a
        cutoff per pair of elements: a dict, or a matrix as in
        :func:`matscipy_neighbours.neighbour_list`.

        Raises ``ValueError`` if the input is invalid.  ``needs_rebuild`` then
        has no reference, and neither has it after an overflow.
        """
        self._ref = None
        if self_interaction:
            raise NotImplementedError(
                'the matscipy-neighbours backend does not support '
                'self_interaction=True')
        if ((isinstance(cutoff, dict) or np.ndim(cutoff) == 2)
                and numbers is None):
            raise ValueError(
                'a cutoff per pair of elements needs the atomic numbers.')
        if not quantities or set(quantities) - set('ijdDS'):
            raise ValueError(
                f'quantities must be a non-empty subset of "ijdDS"; '
                f'got {quantities!r}.')
        if max_capacity is not None and max_capacity < 0:
            raise ValueError('max_capacity must not be negative.')
        self._check_device(positions)
        cp = _cupy()
        # A zero-copy view. The capsule of a one-shot producer can be consumed
        # only once, so everything below uses this view.
        pos = cp.from_dlpack(positions)

        outs = neighbour_list(quantities, positions=pos, cell=_to_host(cell),
                              pbc=tuple(bool(b) for b in pbc), cutoff=cutoff,
                              numbers=numbers, array_namespace=cp)
        if len(quantities) == 1:
            outs = (outs,)
        # Keyed by NAME regardless of the order neighbour_list returned them.
        result = self._result(dict(zip(quantities, outs)), max_capacity, cp)
        if not result.did_overflow:
            # Snapshot the positions in a reusable, opaque handle: the consumer
            # may overwrite its positions in place each step.
            self._ref = _ext.clone_device(pos)
        return result

    @staticmethod
    def _result(arrays, max_capacity, cp):
        n = int(next(iter(arrays.values())).shape[0])
        if max_capacity is None:
            return MatscipyDeviceResult(arrays, n_edges=n)
        capacity = int(max_capacity)
        kept = min(n, capacity)
        padded = {}
        for name, array in arrays.items():
            padded[name] = cp.zeros((capacity, *array.shape[1:]), array.dtype)
            padded[name][:kept] = array[:kept]
        return MatscipyDeviceResult(padded, n_edges=kept,
                                    did_overflow=n > capacity,
                                    mask=cp.arange(capacity) < kept)

    def needs_rebuild(self, positions, *, skin, stream=None):
        """On-device flag: 1 iff an atom moved by more than ``skin`` since the
        last build, or its displacement is not finite.

        Returns a 1-element uint8 device DLPack tensor.  No value is read back
        to the host -- residency is preserved.  An eager consumer syncs this
        scalar at a single documented point (``NeighborListBuilder.update_device``
        -> ``bool(...)``, served by :meth:`DLPackTensor.__bool__`); a compiled
        consumer adopts it with ``from_dlpack`` and branches in-graph.
        """
        if self._ref is None:
            raise RuntimeError(
                'needs_rebuild(...) needs a successful build_device(...) first')
        self._check_device(positions)
        cap = _ext.needs_rebuild(positions, self._ref, float(skin))
        return DLPackTensor(cap, self._device)
