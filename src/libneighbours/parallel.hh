/*
 * matscipy-neighbours — Neighbour list for particle simulations
 * https://github.com/libAtoms/matscipy-neighbours
 *
 * SPDX-License-Identifier: MIT
 * Copyright (2014-2026) James Kermode, University of Warwick
 *                       Lars Pastewka, University of Freiburg
 *                       and others (see toplevel AUTHORS file)
 *
 * When the host loops may run in an OpenMP team.
 *
 * Every host `#pragma omp parallel for` carries `if(use_parallel(n))`, so a
 * loop runs serially when
 *   - it has fewer than `min_parallel_size()` items: a team costs more than it
 *     saves there, and several processes each starting a team for a small
 *     system oversubscribe the cores (e.g. data-loader workers, test runners);
 *   - the process was forked after this library had run a parallel region.
 *     GNU libgomp keeps its thread pool across fork(), but the threads are not
 *     copied, so the child's first parallel region waits for them forever.
 *     multiprocessing's default "fork" start method and PyTorch's DataLoader
 *     workers on Linux do exactly this.
 */

#ifndef MATSCIPY_PARALLEL_HH
#define MATSCIPY_PARALLEL_HH

#include "types.hh"

namespace matscipy {

/* Whether a host loop over n items may run in parallel. Records that a parallel
   region is about to run when it returns true. */
bool use_parallel(index_t n);

/* Loops shorter than this run serially. MATSCIPY_NEIGHBOURS_MIN_PARALLEL in the
   environment, read once, overrides the default. */
index_t min_parallel_size();

/* Whether this process was forked from one that had run a parallel region, so
   that its loops all run serially. */
bool forked_after_parallel();

}  // namespace matscipy

#endif  // MATSCIPY_PARALLEL_HH
