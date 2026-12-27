/*
 * matscipy-neighbours — Neighbour list for particle simulations
 * https://github.com/libAtoms/matscipy-neighbours
 *
 * SPDX-License-Identifier: MIT
 * Copyright (2014-2026) James Kermode, University of Warwick
 *                       Lars Pastewka, University of Freiburg
 *                       and others (see toplevel AUTHORS file)
 *
 * See parallel.hh.
 */

#include "parallel.hh"

#include <atomic>
#include <cstdlib>

#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace matscipy {

namespace {

/* Big enough that a team pays for itself on a few cores: 4 threads are no
   faster below a few hundred atoms and about 1.7x faster at 500. */
constexpr index_t default_min_parallel = 512;

std::atomic<bool> ran_parallel{false};
std::atomic<bool> forked_child{false};

#if !defined(_WIN32)
void after_fork_in_child() {
    if (ran_parallel.load(std::memory_order_relaxed)) {
        forked_child.store(true, std::memory_order_relaxed);
    }
}
#endif

/* Registered on the first call, which comes before any parallel region. */
bool register_fork_handler() {
#if !defined(_WIN32)
    pthread_atfork(nullptr, nullptr, after_fork_in_child);
#endif
    return true;
}

index_t read_min_parallel() {
    const char *env = std::getenv("MATSCIPY_NEIGHBOURS_MIN_PARALLEL");
    if (env && *env) {
        char *end = nullptr;
        const long long value = std::strtoll(env, &end, 10);
        if (end && *end == '\0' && value >= 0) {
            return static_cast<index_t>(value);
        }
    }
    return default_min_parallel;
}

}  // namespace

index_t min_parallel_size() {
    static const index_t value = read_min_parallel();
    return value;
}

bool forked_after_parallel() {
    return forked_child.load(std::memory_order_relaxed);
}

bool use_parallel(index_t n) {
    static const bool registered = register_fork_handler();
    (void)registered;
    if (n < min_parallel_size() || forked_after_parallel()) {
        return false;
    }
    ran_parallel.store(true, std::memory_order_relaxed);
    return true;
}

}  // namespace matscipy
