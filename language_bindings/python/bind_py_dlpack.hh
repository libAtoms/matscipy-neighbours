/*
 * matscipy-neighbours — Neighbour list for particle simulations
 * https://github.com/libAtoms/matscipy-neighbours
 *
 * SPDX-License-Identifier: MIT
 * Copyright (2014-2026) James Kermode, University of Warwick
 *                       Lars Pastewka, University of Freiburg
 *                       and others (see toplevel AUTHORS file)
 */

#ifndef BIND_PY_DLPACK_HH
#define BIND_PY_DLPACK_HH

#include <Python.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compute a neighbour list and return each requested quantity as a DLPack
   "dltensor" PyCapsule (zero-copy). The CPU backend yields host (kDLCPU)
   capsules for numpy.from_dlpack; the GPU backend yields device (kDLCUDA)
   capsules for cupy.from_dlpack, with results left on the device. */
PyObject *py_neighbour_list_dlpack(PyObject *self, PyObject *args);

/* Per-atom neighbour counts (coordination) as a single DLPack capsule, computed
   on the GPU without materialising the pair arrays. */
PyObject *py_coordination_dlpack(PyObject *self, PyObject *args);

/* Dense fixed-capacity (n x K) neighbour list as DLPack capsules
   (idx, dist, count) plus an overflow flag, for static-shape consumers. */
PyObject *py_neighbour_matrix_dlpack(PyObject *self, PyObject *args);

/* Verlet-skin "update check" (formerly done in CuPy):
   clone_device   -- snapshot (n,3) device positions into a reusable, opaque
                     device-reference capsule (the skin reference).
   needs_rebuild  -- on-device rebuild test against a reference capsule; returns
                     a 1-element uint8 device DLPack capsule (no host sync).
   dlpack_item    -- read a 1-element DLPack scalar (host or device) to a Python
                     number, for the eager device-flag -> bool sync point. */
PyObject *py_clone_device(PyObject *self, PyObject *args);
PyObject *py_needs_rebuild(PyObject *self, PyObject *args);
PyObject *py_dlpack_item(PyObject *self, PyObject *args);

/* Row-start array of a sorted device index array (first_neighbours), computed
   on its GPU and returned as a DLPack capsule. */
PyObject *py_first_neighbours_dlpack(PyObject *self, PyObject *args);

/* Per-segment sums (and optionally the total) of a host or device array over
   row starts from first_neighbours, as DLPack capsules. */
PyObject *py_segment_sum_dlpack(PyObject *self, PyObject *args);

/* Return GPU memory cached by the library's allocator to the driver. */
PyObject *py_empty_gpu_cache(PyObject *self, PyObject *args);

#ifdef __cplusplus
}
#endif

#endif
