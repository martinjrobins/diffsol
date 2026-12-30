// Norm reductions and root finding.
//
// Each of `norm`, `norm_lk` and `squared_norm` has two shapes, because a batch lane either
// fits inside a block or it does not. The host picks by `nstates` against `SMALL_NSTATES`
// (`src/vector/cuda.rs`).
//
// Small `nstates`: a block owns `cols_per_block = BLOCK_SIZE / nstates` whole lanes, so a lane
// sum is complete inside one block and the maximum over lanes goes straight into `*out`.
//
// Large `nstates`: a block walks one lane with a block-stride loop and reduces with `block_sum`,
// then jumps `gridDim.x / blocks_per_lane` lanes along. When there are too few lanes to fill the
// device, `blocks_per_lane > 1` blocks share a lane and write `partials` for `lane_sum_max`.
//
// Every shape leaves the maximum over lanes of the per-lane sum in `*out`, as f64 bits. The host
// clears `*out` to zero before the launch.
#pragma once
#include "common.cuh"

// ---------------------------------------------------------------------------------------------
// Large shape
// ---------------------------------------------------------------------------------------------

#define LARGE_REDUCTION_LOOP(TERM)                                                             \
    u32 bpl = blocks_per_lane;                                                                 \
    u32 block = blockIdx.x;                                                                    \
    u32 b = block / bpl;                                                                       \
    u32 blk = block % bpl;                                                                     \
    u32 lane_step = gridDim.x / bpl;                                                           \
    u32 step = bpl * blockDim.x;                                                               \
    for (; b < nbatch; b += lane_step) {                                                       \
        T local = T(0);                                                                        \
        for (u32 i = blk * blockDim.x + threadIdx.x; i < nstates; i += step) {                 \
            local += (TERM);                                                                   \
        }                                                                                      \
        publish_block_sum(out, partials, blocks_per_lane, (usize)b * bpl + blk, local);        \
    }

// Sum of x[b, i]^2, for the 2-norm
template <typename T>
__device__ __forceinline__ T sq(T v) {
    return v * v;
}

template <typename T>
__device__ __forceinline__ void vec_norm_impl(u64* out, T* partials, const T* __restrict__ x,
                                              u32 nstates, u32 nbatch, u32 x_stride,
                                              u32 blocks_per_lane) {
    LARGE_REDUCTION_LOOP(sq(x[(usize)b * x_stride + i]))
}
INSTANTIATE(vec_norm,
            (u64 * out, T* partials, const T* __restrict__ x, u32 nstates, u32 nbatch,
             u32 x_stride, u32 blocks_per_lane),
            (out, partials, x, nstates, nbatch, x_stride, blocks_per_lane))

// Sum of |x[b, i]|^k, for the k-norm
template <typename T>
__device__ __forceinline__ void vec_norm_lk_impl(u64* out, T* partials, const T* __restrict__ x,
                                                 u32 nstates, u32 nbatch, u32 x_stride,
                                                 u32 blocks_per_lane, int k) {
    LARGE_REDUCTION_LOOP(powi(fabs(x[(usize)b * x_stride + i]), k))
}
INSTANTIATE(vec_norm_lk,
            (u64 * out, T* partials, const T* __restrict__ x, u32 nstates, u32 nbatch,
             u32 x_stride, u32 blocks_per_lane, int k),
            (out, partials, x, nstates, nbatch, x_stride, blocks_per_lane, k))

// The error-norm term (y / (|y0| * rtol + atol))^2
template <typename T>
__device__ __forceinline__ T squared_norm_term(const T* __restrict__ y,
                                               const T* __restrict__ y0,
                                               const T* __restrict__ atol, T rtol, u32 b,
                                               u32 i, u32 nbatch, u32 y_stride, u32 y0_stride,
                                               u32 y0_nbatch, u32 atol_stride,
                                               u32 atol_nbatch) {
    T denom = fabs(y0[broadcast_src(b, y0_stride, y0_nbatch, nbatch, i)]) * rtol +
              atol[broadcast_src(b, atol_stride, atol_nbatch, nbatch, i)];
    T ratio = y[(usize)b * y_stride + i] / denom;
    return ratio * ratio;
}

template <typename T>
__device__ __forceinline__ void vec_squared_norm_impl(
    u64* out, T* partials, const T* __restrict__ y, const T* __restrict__ y0,
    const T* __restrict__ atol, T rtol, u32 nstates, u32 nbatch, u32 y_stride, u32 y0_stride,
    u32 y0_nbatch, u32 atol_stride, u32 atol_nbatch, u32 blocks_per_lane) {
    LARGE_REDUCTION_LOOP(squared_norm_term(y, y0, atol, rtol, b, i, nbatch, y_stride, y0_stride,
                                           y0_nbatch, atol_stride, atol_nbatch))
}
INSTANTIATE(vec_squared_norm,
            (u64 * out, T* partials, const T* __restrict__ y, const T* __restrict__ y0,
             const T* __restrict__ atol, T rtol, u32 nstates, u32 nbatch, u32 y_stride,
             u32 y0_stride, u32 y0_nbatch, u32 atol_stride, u32 atol_nbatch,
             u32 blocks_per_lane),
            (out, partials, y, y0, atol, rtol, nstates, nbatch, y_stride, y0_stride, y0_nbatch,
             atol_stride, atol_nbatch, blocks_per_lane))

// Folds the large kernels' per-lane partial sums into the one maximum. `partials` is `nbatch`
// runs of `blocks_per_lane` values; a thread sums its lane's run in index order and
// grid-strides over lanes.
template <typename T>
__device__ __forceinline__ void lane_sum_max_impl(u64* out, const T* __restrict__ partials,
                                                  u32 nbatch, u32 blocks_per_lane) {
    u32 step = blockDim.x * gridDim.x;
    T local = T(0);
    for (u32 b = flat_index(); b < nbatch; b += step) {
        T sum = T(0);
        usize base = (usize)b * blocks_per_lane;
        for (u32 j = 0; j < blocks_per_lane; j++) {
            sum += partials[base + j];
        }
        // NaN must win so a failed lane fails the error test
        if (isnan(sum) || sum > local) {
            local = sum;
        }
    }
    block_max_into(out, local);
}
INSTANTIATE(lane_sum_max, (u64 * out, const T* __restrict__ partials, u32 nbatch,
                           u32 blocks_per_lane),
            (out, partials, nbatch, blocks_per_lane))

// ---------------------------------------------------------------------------------------------
// Small shape
// ---------------------------------------------------------------------------------------------

#define SMALL_REDUCTION(TERM)                                                                  \
    u32 tid = threadIdx.x;                                                                     \
    u32 first = blockIdx.x * cols_per_block;                                                   \
    u32 b, elem;                                                                               \
    T term = T(0);                                                                             \
    if (lane_element(first, nstates, cols_per_block, nbatch, tid, &b, &elem)) {                \
        term = (TERM);                                                                         \
    }                                                                                          \
    block_max_into(out, small_lane_sum(term, first, nstates, cols_per_block, nbatch));

template <typename T>
__device__ __forceinline__ void vec_norm_small_impl(u64* out, const T* __restrict__ x,
                                                    u32 nstates, u32 nbatch, u32 x_stride,
                                                    u32 cols_per_block) {
    SMALL_REDUCTION(sq(x[(usize)b * x_stride + elem]))
}
INSTANTIATE(vec_norm_small,
            (u64 * out, const T* __restrict__ x, u32 nstates, u32 nbatch, u32 x_stride,
             u32 cols_per_block),
            (out, x, nstates, nbatch, x_stride, cols_per_block))

template <typename T>
__device__ __forceinline__ void vec_norm_lk_small_impl(u64* out, const T* __restrict__ x,
                                                       u32 nstates, u32 nbatch, u32 x_stride,
                                                       u32 cols_per_block, int k) {
    SMALL_REDUCTION(powi(fabs(x[(usize)b * x_stride + elem]), k))
}
INSTANTIATE(vec_norm_lk_small,
            (u64 * out, const T* __restrict__ x, u32 nstates, u32 nbatch, u32 x_stride,
             u32 cols_per_block, int k),
            (out, x, nstates, nbatch, x_stride, cols_per_block, k))

template <typename T>
__device__ __forceinline__ void vec_squared_norm_small_impl(
    u64* out, const T* __restrict__ y, const T* __restrict__ y0, const T* __restrict__ atol,
    T rtol, u32 nstates, u32 nbatch, u32 y_stride, u32 y0_stride, u32 y0_nbatch,
    u32 atol_stride, u32 atol_nbatch, u32 cols_per_block) {
    SMALL_REDUCTION(squared_norm_term(y, y0, atol, rtol, b, elem, nbatch, y_stride, y0_stride,
                                      y0_nbatch, atol_stride, atol_nbatch))
}
INSTANTIATE(vec_squared_norm_small,
            (u64 * out, const T* __restrict__ y, const T* __restrict__ y0,
             const T* __restrict__ atol, T rtol, u32 nstates, u32 nbatch, u32 y_stride,
             u32 y0_stride, u32 y0_nbatch, u32 atol_stride, u32 atol_nbatch,
             u32 cols_per_block),
            (out, y, y0, atol, rtol, nstates, nbatch, y_stride, y0_stride, y0_nbatch,
             atol_stride, atol_nbatch, cols_per_block))

// ---------------------------------------------------------------------------------------------
// Root finding
// ---------------------------------------------------------------------------------------------

// Sets `*out` to 1 if `vec_root_finding` would find a zero or a sign change in any batch. One
// thread per element. The host clears `*out` to zero before the launch.
template <typename T>
__device__ __forceinline__ void vec_has_root_impl(u64* out, const T* __restrict__ g0,
                                                  const T* __restrict__ g1, u32 n, u32 nstates,
                                                  u32 nbatch, u32 g0_stride, u32 g1_stride,
                                                  u32 g1_nbatch) {
    u32 i = flat_index();
    if (i >= n) return;
    u32 b, elem;
    split(i, nstates, &b, &elem);
    T v0 = g0[(usize)b * g0_stride + elem];
    T v1 = g1[broadcast_src(b, g1_stride, g1_nbatch, nbatch, elem)];
    if (v1 == T(0) || v0 * v1 < T(0)) *out = 1;
}
INSTANTIATE(vec_has_root,
            (u64 * out, const T* __restrict__ g0, const T* __restrict__ g1, u32 n, u32 nstates,
             u32 nbatch, u32 g0_stride, u32 g1_stride, u32 g1_nbatch),
            (out, g0, g1, n, nstates, nbatch, g0_stride, g1_stride, g1_nbatch))

// ---------------------------------------------------------------------------------------------
// Root finding (2-D launch: grid.x over the elements, grid.y over the batches)
// ---------------------------------------------------------------------------------------------

// For every `i` where `g0[i] * g1[i] < 0`, tracks `max |g1[i] / (g1[i] - g0[i])|` and the `i`
// that attains it; `flags` reports whether any `g1[i]` is exactly zero. One result per
// (batch, block), in slot `b * gridDim.x + blockIdx.x`; the host reduces them.
template <typename T>
__device__ __forceinline__ void vec_root_finding_impl(T* max_vals, int* max_idxs, int* flags,
                                                      const T* __restrict__ g0,
                                                      const T* __restrict__ g1, u32 nstates,
                                                      u32 nbatch, u32 g0_stride, u32 g1_stride,
                                                      u32 g1_nbatch) {
    __shared__ T svals[BLOCK_SIZE];
    __shared__ int sidxs[BLOCK_SIZE];
    __shared__ int sflags[BLOCK_SIZE];

    u32 b = blockIdx.y;
    T local_max = T(0);
    int local_idx = -1;
    int local_flag = 0;
    u32 step = blockDim.x * gridDim.x;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < nstates; i += step) {
        T v0 = g0[(usize)b * g0_stride + i];
        T v1 = g1[broadcast_src(b, g1_stride, g1_nbatch, nbatch, i)];
        if (v1 == T(0)) {
            local_flag = 1;
        }
        if (v0 * v1 < T(0)) {
            T val = fabs(v1 / (v1 - v0));
            if (val > local_max) {
                local_max = val;
                local_idx = (int)i;
            }
        }
    }

    u32 tid = threadIdx.x;
    svals[tid] = local_max;
    sidxs[tid] = local_idx;
    sflags[tid] = local_flag;
    __syncthreads();

    for (u32 s = BLOCK_SIZE / 2; s > 0; s /= 2) {
        if (tid < s) {
            if (svals[tid] < svals[tid + s]) {
                svals[tid] = svals[tid + s];
                sidxs[tid] = sidxs[tid + s];
            }
            if (sflags[tid + s] != 0) {
                sflags[tid] = 1;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        usize slot = (usize)b * gridDim.x + blockIdx.x;
        max_vals[slot] = svals[0];
        max_idxs[slot] = sidxs[0];
        flags[slot] = sflags[0];
    }
}
INSTANTIATE(vec_root_finding,
            (T * max_vals, int* max_idxs, int* flags, const T* __restrict__ g0,
             const T* __restrict__ g1, u32 nstates, u32 nbatch, u32 g0_stride, u32 g1_stride,
             u32 g1_nbatch),
            (max_vals, max_idxs, flags, g0, g1, nstates, nbatch, g0_stride, g1_stride,
             g1_nbatch))
