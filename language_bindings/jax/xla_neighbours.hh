/*
 * matscipy-neighbours — Neighbour list for particle simulations
 * https://github.com/libAtoms/matscipy-neighbours
 *
 * SPDX-License-Identifier: MIT
 *
 * Helpers shared by the XLA FFI handlers (xla_neighbours.cc, the CPU handler;
 * xla_neighbours_cuda.cu, the CUDA handlers).
 */
#ifndef MATSCIPY_XLA_NEIGHBOURS_HH
#define MATSCIPY_XLA_NEIGHBOURS_HH

#include <cstdint>
#include <vector>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace xla_neighbours {

/* inv(cell^T), the inverse cell as the core takes it. */
void inverse_transpose3(const double *cell, double *inv);

/* The core's last error (per thread) as an ffi::Error. */
ffi::Error core_error();

/* Shapes and dtypes of the inputs; ncutoffs = the per-type matrix's side, 0 if none. */
ffi::Error check_inputs(const ffi::AnyBuffer &pos, const ffi::AnyBuffer &cell,
                        const ffi::Buffer<ffi::S32> &types, const ffi::AnyBuffer &cutoffs,
                        int64_t n, int64_t K, int64_t &ncutoffs);

/* The batched build's inputs: positions [B, N, 3], cell [B, 3, 3], n_atoms [B]
   and pbc [B] int32, per-type types [B, N] and cutoffs [m, m] or both empty;
   B, N from the outputs (count [B, N]). */
ffi::Error check_batched_inputs(const ffi::AnyBuffer &pos, const ffi::AnyBuffer &cell,
                                const ffi::Buffer<ffi::S32> &n_atoms, const ffi::Buffer<ffi::S32> &pbc,
                                const ffi::Buffer<ffi::S32> &types, const ffi::AnyBuffer &cutoffs,
                                int64_t B, int64_t N, int64_t K, int64_t &ncutoffs);

/* Square the per-type cutoffs [m, m], as the core takes them. An error if one is above `cutoff`,
   which would silently cut it short. */
ffi::Error square_cutoffs(std::vector<double> &cutoffs, double cutoff);

/* The error for an atom whose cell shift would not fit in the int32 output. */
ffi::Error too_far_error();

/* A host float32 or float64 buffer as doubles. */
void to_double(const ffi::AnyBuffer &b, std::vector<double> &out);

}  // namespace xla_neighbours

#endif
