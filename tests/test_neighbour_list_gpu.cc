/*
 * matscipy-neighbours — Neighbour list for particle simulations
 * https://github.com/libAtoms/matscipy-neighbours
 *
 * SPDX-License-Identifier: MIT
 *
 * Validation that the GPU neighbour list agrees with the CPU result
 * pair-for-pair. Within-row order differs (GPU scatter is unordered), so pairs
 * are compared as sorted (i, j, shift) multisets plus the distance multiset.
 * Built only with a GPU backend (CUDA or HIP); skips if no device is present.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <random>
#include <tuple>
#include <vector>

#include "device_primitives.hh"
#include "error.hh"
#include "first_neighbours.hh"
#include "memory_space.hh"
#include "neighbour_list.hh"
#include "neighbour_list_gpu.hh"
#include "segment_sum.hh"

#if defined(MATSCIPY_ENABLE_CUDA)
#include <cuda_runtime.h>
#elif defined(MATSCIPY_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

using namespace matscipy;

namespace {

bool gpu_device_present() {
    int n = 0;
#if defined(MATSCIPY_ENABLE_CUDA)
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
#elif defined(MATSCIPY_ENABLE_HIP)
    return hipGetDeviceCount(&n) == hipSuccess && n > 0;
#else
    return false;
#endif
}

/* Copy a device buffer to a host vector of the same size. */
template <typename T>
std::vector<T> to_host(const Array<T, DeviceSpace> &d) {
    Array<T> h(d.size());
    deep_copy(h, d);
    return std::vector<T>(h.data(), h.data() + h.size());
}

/* Canonicalise a result into a sorted list of (i, j, sx, sy, sz) tuples so two
   runs are comparable regardless of within-row ordering. */
std::vector<std::array<index_t, 5>> canonical(const NeighbourList &nl) {
    std::vector<std::array<index_t, 5>> v(nl.npairs);
    for (index_t p = 0; p < nl.npairs; p++) {
        v[p] = {nl.first[p], nl.secnd[p], nl.shift[3 * p], nl.shift[3 * p + 1],
                nl.shift[3 * p + 2]};
    }
    std::sort(v.begin(), v.end());
    return v;
}

void compare(int N, double L, double cutoff, unsigned seed,
             CellOrder order = CellOrder::Linear, double fill = -1.0) {
    const real_t cell[9] = {(real_t)L, 0, 0, 0, (real_t)L, 0, 0, 0, (real_t)L};
    const real_t inv[9] = {(real_t)(1 / L), 0, 0, 0, (real_t)(1 / L), 0,
                           0, 0, (real_t)(1 / L)};
    const real_t origin[3] = {0, 0, 0};
    const bool pbc[3] = {true, true, true};

    /* fill < 0 => spread atoms over the whole box; otherwise cluster them in
       [0, fill)^3, leaving the rest of an L-box as vacuum (sparse-grid path). */
    std::mt19937 rng(seed);
    std::uniform_real_distribution<real_t> U(0.0, fill < 0 ? L : fill);
    std::vector<real_t> r(3 * N);
    for (int k = 0; k < 3 * N; k++) r[k] = U(rng);

    const int flags = QUANTITY_FIRST | QUANTITY_SECOND | QUANTITY_DISTVEC |
                      QUANTITY_ABSDIST | QUANTITY_SHIFT;
    NeighbourList cpu, gpu;
    ASSERT_EQ(neighbour_list(flags, origin, cell, inv, pbc, N, r.data(), cutoff,
                             nullptr, nullptr, 0, nullptr, cpu),
              NL_SUCCESS);
    ASSERT_EQ(neighbour_list_gpu(flags, origin, cell, inv, pbc, N, r.data(),
                                 cutoff, nullptr, nullptr, 0, nullptr, gpu, order),
              NL_SUCCESS);

    ASSERT_EQ(gpu.npairs, cpu.npairs);
    EXPECT_EQ(canonical(gpu), canonical(cpu));

    /* Distance multisets must match too (catches a wrong D with right i,j). */
    std::vector<real_t> dc(cpu.absdist), dg(gpu.absdist);
    std::sort(dc.begin(), dc.end());
    std::sort(dg.begin(), dg.end());
    ASSERT_EQ(dc.size(), dg.size());
    for (size_t k = 0; k < dc.size(); k++) EXPECT_NEAR(dc[k], dg[k], 1e-12);
}

}  // namespace

TEST(NeighbourListGpu, MatchesCpuDense) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    compare(/*N=*/2000, /*L=*/12.0, /*cutoff=*/1.0, /*seed=*/1);
}

TEST(NeighbourListGpu, MatchesCpuFewLargeCells) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    /* Small box: only a few cells per side, so the periodic wrap and multiple
       images per neighbour cell are exercised. */
    compare(/*N=*/500, /*L=*/3.5, /*cutoff=*/1.0, /*seed=*/2);
}

TEST(NeighbourListGpu, MatchesCpuLargerCutoff) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    compare(/*N=*/3000, /*L=*/15.0, /*cutoff=*/2.0, /*seed=*/3);
}

TEST(NeighbourListGpu, MatchesCpuMortonOrder) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    compare(/*N=*/2000, /*L=*/12.0, /*cutoff=*/1.0, /*seed=*/1,
            CellOrder::Morton);
    compare(/*N=*/3000, /*L=*/15.0, /*cutoff=*/2.0, /*seed=*/3,
            CellOrder::Morton);
}

TEST(NeighbourListGpu, MatchesCpuSparseVacuum) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    /* A cluster of atoms in a box 40x larger per side: the grid has ~6e7 cells
       (>> 2^20 and >> 8*nat), so the GPU takes the hashed compact backend. */
    const double Lc = std::cbrt(4000 / 12.0);
    compare(/*N=*/4000, /*L=*/Lc * 40.0, /*cutoff=*/1.0, /*seed=*/11,
            CellOrder::Linear, /*fill=*/Lc);
}

/* --- dense fixed-capacity matrix -------------------------------------------- */

TEST(NeighbourListGpu, MatrixMatchesCpu) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    const int N = 3000;
    const double L = 14.0, cutoff = 1.4;
    const real_t cell[9] = {(real_t)L, 0, 0, 0, (real_t)L, 0, 0, 0, (real_t)L};
    const real_t inv[9] = {(real_t)(1 / L), 0, 0, 0, (real_t)(1 / L), 0,
                           0, 0, (real_t)(1 / L)};
    const real_t origin[3] = {0, 0, 0};
    const bool pbc[3] = {true, true, true};
    std::mt19937 rng(4);
    std::uniform_real_distribution<real_t> U(0.0, L);
    std::vector<real_t> r(3 * N);
    for (int k = 0; k < 3 * N; k++) r[k] = U(rng);

    const index_t K = 80;
    NeighbourMatrix cpu;
    ASSERT_EQ(neighbour_matrix(origin, cell, inv, pbc, N, r.data(), cutoff,
                               nullptr, nullptr, 0, nullptr, K, cpu),
              NL_SUCCESS);
    ASSERT_FALSE(cpu.overflow);

    NeighbourListRequest req;
    req.cell_origin = origin;
    req.cell = cell;
    req.inv_cell = inv;
    req.pbc = pbc;
    req.nat = N;
    req.positions = r.data();
    req.cutoff = cutoff;
    NeighbourMatrixDevice dev;
    ASSERT_EQ(neighbour_matrix_gpu_device(req, K, dev), NL_SUCCESS);
    ASSERT_FALSE(dev.overflow);
    ASSERT_EQ(dev.max_neighbours, K);

    ASSERT_EQ(dev.idx.size(), (size_t)N * K);
    ASSERT_EQ(dev.count.size(), (size_t)N);
    ASSERT_EQ(dev.dist.size(), (size_t)N * K * 3);
    const std::vector<index_t> gidx = to_host(dev.idx), gcount = to_host(dev.count);
    const std::vector<real_t> gdist = to_host(dev.dist);

    /* Per-atom: same count, and the same set of (j -> distance vector). */
    for (int i = 0; i < N; i++) {
        ASSERT_EQ(gcount[i], cpu.count[i]) << "atom " << i;
        std::map<index_t, std::array<real_t, 3>> ref;
        for (index_t s = 0; s < cpu.count[i]; s++) {
            index_t j = cpu.idx[(size_t)i * K + s];
            ref[j] = {cpu.dist[((size_t)i * K + s) * 3],
                      cpu.dist[((size_t)i * K + s) * 3 + 1],
                      cpu.dist[((size_t)i * K + s) * 3 + 2]};
        }
        for (index_t s = 0; s < gcount[i]; s++) {
            index_t j = gidx[(size_t)i * K + s];
            auto it = ref.find(j);
            ASSERT_NE(it, ref.end()) << "atom " << i << " missing j " << j;
            for (int k = 0; k < 3; k++)
                EXPECT_NEAR(gdist[((size_t)i * K + s) * 3 + k], it->second[k],
                            1e-12);
        }
    }
}

/* The per-slot extras are selectable: shifts only, or neither. Rows must hold
   the same set of (j, S) as the CPU matrix built with the same quantities. */
static void check_matrix_quantities(int quantities) {
    const int N = 2000;
    const double L = 9.0, cutoff = 1.6;  /* ~47 neighbours; pairs across the boundary */
    const real_t cell[9] = {(real_t)L, 0, 0, 0, (real_t)L, 0, 0, 0, (real_t)L};
    const real_t inv[9] = {(real_t)(1 / L), 0, 0, 0, (real_t)(1 / L), 0,
                           0, 0, (real_t)(1 / L)};
    const real_t origin[3] = {0, 0, 0};
    const bool pbc[3] = {true, true, true};
    std::mt19937 rng(7);
    std::uniform_real_distribution<real_t> U(0.0, L);
    std::vector<real_t> r(3 * N);
    for (int k = 0; k < 3 * N; k++) r[k] = U(rng);

    const index_t K = 96;
    NeighbourMatrix cpu;
    ASSERT_EQ(neighbour_matrix(origin, cell, inv, pbc, N, r.data(), cutoff,
                               nullptr, nullptr, 0, nullptr, K, cpu,
                               CellOrder::Linear, quantities),
              NL_SUCCESS);
    ASSERT_FALSE(cpu.overflow);

    NeighbourListRequest req;
    req.cell_origin = origin;
    req.cell = cell;
    req.inv_cell = inv;
    req.pbc = pbc;
    req.nat = N;
    req.positions = r.data();
    req.cutoff = cutoff;
    NeighbourMatrixDevice dev;
    ASSERT_EQ(neighbour_matrix_gpu_device(req, K, dev, quantities), NL_SUCCESS);
    ASSERT_FALSE(dev.overflow);
    const bool wS = quantities & QUANTITY_SHIFT;
    EXPECT_EQ(dev.dist.size(), 0u);
    EXPECT_EQ(dev.shift.size(), wS ? (size_t)N * K * 3 : 0u);
    EXPECT_EQ(cpu.shift.size(), wS ? (size_t)N * K * 3 : 0u);

    ASSERT_EQ(dev.idx.size(), (size_t)N * K);
    ASSERT_EQ(dev.count.size(), (size_t)N);
    const std::vector<index_t> gidx = to_host(dev.idx), gcount = to_host(dev.count),
                               gshift = to_host(dev.shift);
    using Key = std::tuple<index_t, index_t, index_t, index_t>;
    auto key = [&](const std::vector<index_t> &idx, const std::vector<index_t> &sh,
                   int i, index_t s) {
        const size_t slot = (size_t)i * K + s;
        return wS ? Key{idx[slot], sh[3 * slot], sh[3 * slot + 1], sh[3 * slot + 2]}
                  : Key{idx[slot], 0, 0, 0};
    };
    for (int i = 0; i < N; i++) {
        ASSERT_EQ(gcount[i], cpu.count[i]) << "atom " << i;
        std::vector<Key> a, b;
        for (index_t s = 0; s < cpu.count[i]; s++) {
            a.push_back(key(cpu.idx, cpu.shift, i, s));
            b.push_back(key(gidx, gshift, i, s));
        }
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        ASSERT_EQ(a, b) << "atom " << i;
    }
}

TEST(NeighbourListGpu, MatrixShiftsOnlyMatchesCpu) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    check_matrix_quantities(QUANTITY_SHIFT);
}

TEST(NeighbourListGpu, MatrixIndicesOnlyMatchesCpu) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    check_matrix_quantities(0);
}

/* Running out of GPU memory is an error code, not an abort, and leaves the
   allocator usable (the next, sensible request succeeds). */
TEST(NeighbourListGpu, OutOfMemoryIsAnError) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    const int N = 1000;
    const real_t cell[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    const real_t inv[9] = {0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1};
    const real_t origin[3] = {0, 0, 0};
    const bool pbc[3] = {true, true, true};
    std::mt19937 rng(8);
    std::uniform_real_distribution<real_t> U(0.0, 10.0);
    std::vector<real_t> r(3 * N);
    for (int k = 0; k < 3 * N; k++) r[k] = U(rng);
    NeighbourListRequest req;
    req.cell_origin = origin;
    req.cell = cell;
    req.inv_cell = inv;
    req.pbc = pbc;
    req.nat = N;
    req.positions = r.data();
    req.cutoff = 1.5;

    NeighbourMatrixDevice huge;  /* 1000 x 2^36 int64 slots: far beyond any GPU */
    EXPECT_EQ(neighbour_matrix_gpu_device(req, index_t(1) << 36, huge),
              NL_OUT_OF_MEMORY);
    EXPECT_TRUE(has_error);

    NeighbourMatrixDevice ok;
    ASSERT_EQ(neighbour_matrix_gpu_device(req, 64, ok), NL_SUCCESS);
    EXPECT_FALSE(ok.overflow);
}

/* Freed blocks are cached and reused; returning them to the driver in between
   must not disturb later builds. */
TEST(NeighbourListGpu, RepeatedBuildsAndEmptyCache) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    const int N = 4000;
    const double L = 16.0;
    const real_t cell[9] = {(real_t)L, 0, 0, 0, (real_t)L, 0, 0, 0, (real_t)L};
    const real_t inv[9] = {(real_t)(1 / L), 0, 0, 0, (real_t)(1 / L), 0,
                           0, 0, (real_t)(1 / L)};
    const real_t origin[3] = {0, 0, 0};
    const bool pbc[3] = {true, true, true};
    std::mt19937 rng(9);
    std::uniform_real_distribution<real_t> U(0.0, L);
    std::vector<real_t> r(3 * N);
    for (int k = 0; k < 3 * N; k++) r[k] = U(rng);
    NeighbourListRequest req;
    req.quantities = QUANTITY_FIRST | QUANTITY_SECOND;
    req.cell_origin = origin;
    req.cell = cell;
    req.inv_cell = inv;
    req.pbc = pbc;
    req.nat = N;
    req.positions = r.data();
    req.cutoff = 1.5;

    index_t npairs = -1;
    for (int rep = 0; rep < 4; rep++) {
        if (rep == 2) empty_gpu_cache();
        NeighbourListDevice dev;
        ASSERT_EQ(neighbour_list_gpu_device(req, dev), NL_SUCCESS);
        if (npairs < 0) npairs = dev.npairs;
        EXPECT_EQ(dev.npairs, npairs) << "repetition " << rep;
    }
}

/* --- coordination (count without materialising pairs) --------------------- */

TEST(NeighbourListGpu, CoordinationMatchesCpu) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    const int N = 3000;
    const double L = 14.0, cutoff = 1.2;
    const real_t cell[9] = {(real_t)L, 0, 0, 0, (real_t)L, 0, 0, 0, (real_t)L};
    const real_t inv[9] = {(real_t)(1 / L), 0, 0, 0, (real_t)(1 / L), 0,
                           0, 0, (real_t)(1 / L)};
    const real_t origin[3] = {0, 0, 0};
    const bool pbc[3] = {true, true, true};
    std::mt19937 rng(7);
    std::uniform_real_distribution<real_t> U(0.0, L);
    std::vector<real_t> r(3 * N);
    for (int k = 0; k < 3 * N; k++) r[k] = U(rng);

    /* CPU reference: count occurrences of each i in the pair list. */
    NeighbourList cpu;
    ASSERT_EQ(neighbour_list(QUANTITY_FIRST, origin, cell, inv, pbc, N, r.data(),
                             cutoff, nullptr, nullptr, 0, nullptr, cpu),
              NL_SUCCESS);
    std::vector<index_t> want(N, 0);
    for (index_t p = 0; p < cpu.npairs; p++) want[cpu.first[p]]++;

    /* GPU count-only path. */
    NeighbourListRequest req;
    req.cell_origin = origin;
    req.cell = cell;
    req.inv_cell = inv;
    req.pbc = pbc;
    req.nat = N;
    req.positions = r.data();
    req.cutoff = cutoff;
    NeighbourListDevice dev;
    ASSERT_EQ(neighbour_count_gpu_device(req, dev), NL_SUCCESS);
    ASSERT_EQ(dev.counts.size(), (size_t)N);
    const std::vector<index_t> got = to_host(dev.counts);
    EXPECT_EQ(got, want);
}

/* --- first_neighbours ------------------------------------------------------ */

TEST(FirstNeighboursGpu, MatchesHost) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    /* Leading, inner and trailing atoms without pairs; long runs and gaps. */
    std::mt19937 rng(7);
    std::vector<index_t> i_n;
    const index_t n = 5000;
    for (index_t a = 3; a < n - 10; a++) {
        if (rng() % 5 == 0) continue;
        const index_t deg = rng() % 40;
        i_n.insert(i_n.end(), deg, a);
    }
    const index_t nn = static_cast<index_t>(i_n.size());
    std::vector<index_t> want(n + 1);
    ASSERT_EQ(first_neighbours(n, nn, i_n.data(), want.data()), NL_SUCCESS);

    Array<index_t> h_i(nn);
    std::copy(i_n.begin(), i_n.end(), h_i.data());
    Array<index_t, DeviceSpace> d_i(nn), d_seed;
    deep_copy(d_i, h_i);
    ASSERT_EQ(first_neighbours_gpu_device(n, nn, d_i.data(), d_seed), NL_SUCCESS);
    EXPECT_EQ(to_host(d_seed), want);

    /* Empty list: every row starts at 0. */
    ASSERT_EQ(first_neighbours_gpu_device(4, 0, nullptr, d_seed), NL_SUCCESS);
    EXPECT_EQ(to_host(d_seed), std::vector<index_t>(5, 0));
}

TEST(FirstNeighboursGpu, RejectsUnsortedAndOutOfRange) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    for (const std::vector<index_t> &bad : {std::vector<index_t>{0, 2, 1},
                                            std::vector<index_t>{0, 3}}) {
        Array<index_t> h_i(bad.size());
        std::copy(bad.begin(), bad.end(), h_i.data());
        Array<index_t, DeviceSpace> d_i(bad.size()), d_seed;
        deep_copy(d_i, h_i);
        EXPECT_EQ(first_neighbours_gpu_device(3, static_cast<index_t>(bad.size()),
                                              d_i.data(), d_seed),
                  NL_INVALID_ARGUMENT);
        EXPECT_EQ(d_seed.size(), 0u);  /* untouched */
    }
}

/* --- segment_sum ----------------------------------------------------------- */

namespace {

/* Random sorted first indices over n atoms with empty atoms at both ends and
   inside, as a seed array, plus values; the device result of every kernel
   variant must equal the host result. */
template <typename T>
void check_segment_sum_device(index_t d, T scale) {
    std::mt19937 rng(11);
    const index_t n = 3000;
    std::vector<index_t> i_n;
    for (index_t a = 5; a < n - 7; a++) {
        if (rng() % 6 == 0) continue;
        i_n.insert(i_n.end(), rng() % 90, a);
    }
    const index_t nn = static_cast<index_t>(i_n.size());
    std::vector<index_t> seed(n + 1);
    ASSERT_EQ(first_neighbours(n, nn, i_n.data(), seed.data()), NL_SUCCESS);
    std::vector<T> v(nn * d);
    for (auto &x : v) x = static_cast<T>(static_cast<int>(rng() % 2001) - 1000) * scale;
    std::vector<T> want(n * d), want_total(d);
    ASSERT_EQ(segment_sum(n, seed.data(), nn, d, v.data(), want.data(),
                          want_total.data()),
              NL_SUCCESS);

    Array<index_t> h_seed(n + 1);
    std::copy(seed.begin(), seed.end(), h_seed.data());
    Array<T> h_v(nn * d);
    std::copy(v.begin(), v.end(), h_v.data());
    Array<index_t, DeviceSpace> d_seed(n + 1);
    Array<T, DeviceSpace> d_v(nn * d), d_out, d_total;
    deep_copy(d_seed, h_seed);
    deep_copy(d_v, h_v);
    struct Variant { SegmentSumKernel k; int g; };
    for (Variant var : {Variant{SegmentSumKernel::Auto, 0},
                        Variant{SegmentSumKernel::ThreadPerRow, 0},
                        Variant{SegmentSumKernel::Group, 2},
                        Variant{SegmentSumKernel::Group, 8},
                        Variant{SegmentSumKernel::Group, 32}}) {
        ASSERT_EQ(segment_sum_gpu_device(n, d_seed.data(), nn, d, d_v.data(),
                                         d_out, &d_total, -1, var.k, var.g),
                  NL_SUCCESS);
        const std::vector<T> got = to_host(d_out), got_total = to_host(d_total);
        ASSERT_EQ(got.size(), want.size());
        for (std::size_t k = 0; k < got.size(); k++)
            ASSERT_NEAR(static_cast<double>(got[k]), static_cast<double>(want[k]),
                        1e-9 * (1 + std::abs(static_cast<double>(want[k]))))
                << "kernel " << static_cast<int>(var.k) << " group " << var.g
                << " at " << k;
        for (index_t c = 0; c < d; c++)
            ASSERT_NEAR(static_cast<double>(got_total[c]),
                        static_cast<double>(want_total[c]),
                        1e-9 * (1 + std::abs(static_cast<double>(want_total[c]))));
    }
}

}  // namespace

TEST(SegmentSumGpu, MatchesHostDouble) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    check_segment_sum_device<double>(3, 0.001);
    check_segment_sum_device<double>(1, 0.001);
    check_segment_sum_device<double>(9, 0.001);
}

TEST(SegmentSumGpu, MatchesHostIntegerExactly) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    check_segment_sum_device<std::int64_t>(3, 1);
    check_segment_sum_device<std::int32_t>(2, 1);
}

TEST(SegmentSumGpu, RejectsBadRowStarts) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    const std::vector<index_t> bad = {0, 3, 2};
    Array<index_t> h(bad.size());
    std::copy(bad.begin(), bad.end(), h.data());
    Array<index_t, DeviceSpace> d_seed(bad.size());
    deep_copy(d_seed, h);
    Array<double, DeviceSpace> d_v(4), d_out;
    EXPECT_EQ(segment_sum_gpu_device(2, d_seed.data(), 4, 1, d_v.data(), d_out),
              NL_INVALID_ARGUMENT);
}

/* --- device primitives ----------------------------------------------------- */

TEST(DevicePrimitives, ExclusiveScan) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    const index_t n = 1000;
    Array<index_t> h_in(n), h_out(n);
    for (index_t i = 0; i < n; i++) h_in.data()[i] = i % 7;
    Array<index_t, DeviceSpace> d_in(n), d_out(n);
    deep_copy(d_in, h_in);

    index_t total = device_exclusive_scan(d_in.data(), d_out.data(), n);
    deep_copy(h_out, d_out);

    index_t acc = 0;
    for (index_t i = 0; i < n; i++) {
        ASSERT_EQ(h_out.data()[i], acc) << "at " << i;
        acc += h_in.data()[i];
    }
    EXPECT_EQ(total, acc);
}

TEST(DevicePrimitives, RadixSortPairs) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    const index_t n = 4096;
    Array<std::uint64_t> h_keys(n);
    Array<index_t> h_vals(n);
    /* Reverse-sorted keys; values are the original positions. */
    for (index_t i = 0; i < n; i++) {
        h_keys.data()[i] = static_cast<std::uint64_t>(n - 1 - i) * 2654435761u;
        h_vals.data()[i] = i;
    }
    Array<std::uint64_t, DeviceSpace> d_keys(n);
    Array<index_t, DeviceSpace> d_vals(n);
    deep_copy(d_keys, h_keys);
    deep_copy(d_vals, h_vals);

    device_sort_pairs(d_keys.data(), d_vals.data(), n);
    deep_copy(h_keys, d_keys);
    deep_copy(h_vals, d_vals);

    for (index_t i = 1; i < n; i++)
        ASSERT_LE(h_keys.data()[i - 1], h_keys.data()[i]) << "unsorted at " << i;
    /* The reversed input means the value carried to slot i is (n-1-i). */
    for (index_t i = 0; i < n; i++)
        ASSERT_EQ(h_vals.data()[i], n - 1 - i) << "value mispaired at " << i;
}

TEST(DevicePrimitives, NeedsRebuild) {
    if (!gpu_device_present()) GTEST_SKIP() << "no GPU device";
    const index_t nat = 1000; /* several blocks */
    const double skin = 0.5;
    Array<real_t> h(3 * nat);
    for (index_t k = 0; k < 3 * nat; k++) h.data()[k] = 0.01 * k;
    Array<real_t, DeviceSpace> d(3 * nat);
    deep_copy(d, h);
    const auto ref = device_clone_positions(d.data(), 3 * nat);

    const auto flag = [&](index_t k, real_t shift) {
        const real_t old = h.data()[k];
        h.data()[k] += shift;
        deep_copy(d, h); /* also shows that `ref` is a copy */
        h.data()[k] = old;
        const auto out = device_needs_rebuild(d.data(), ref.data(), nat, skin);
        std::uint8_t v = 2;
        device_copy_to_host(&v, out.data(), 1);
        return static_cast<int>(v);
    };
    EXPECT_EQ(flag(0, 0.0), 0);
    for (const index_t k : {index_t{0}, 3 * nat / 2, 3 * nat - 1}) {
        EXPECT_EQ(flag(k, 0.49), 0) << k;
        EXPECT_EQ(flag(k, -0.51), 1) << k;
        EXPECT_EQ(flag(k, std::nan("")), 1) << k;
        EXPECT_EQ(flag(k, HUGE_VAL), 1) << k;
    }
    const auto none = device_needs_rebuild(d.data(), ref.data(), 0, skin);
    std::uint8_t v = 2;
    device_copy_to_host(&v, none.data(), 1);
    EXPECT_EQ(v, 0);
}
