// Shared definitions for the `cuda` backend kernels.
//
// These kernels are a C++ port of the `cuda-oxide` kernels in `src/cuda_oxide_kernels.rs`.
// Keep the two in step: the argument order, the launch shapes and the rounding order are the
// same, so the two backends give the same results.
//
// Launch shape: every kernel except `vec_root_finding` is launched flat, one thread per work
// item over `n = nstates * nbatch` items, block (BLOCK_SIZE, 1, 1), grid.y = 1. Thread `i` is
// split into a batch lane and an element with `split`.
//
// Pointers: the host gives each operand as a pointer that already starts at the operand's first
// element (a "window" into the buffer), with its stride between batches and its batch count.
//
// Each kernel is a `template <typename T> __device__` body named `<name>_impl`. The
// `INSTANTIATE` macro emits the `extern "C"` entry points `<name>_f32` and `<name>_f64` that the
// host loads by name.
#pragma once

// Block size of every launch. Must match `CUDA_BLOCK_SIZE` in `src/context/cuda.rs`.
#define BLOCK_SIZE 256
#define WARP_SIZE 32
#define WARPS_PER_BLOCK (BLOCK_SIZE / WARP_SIZE)
#define FULL_MASK 0xffffffffu

// Largest column range the small-coefficient kernels accept, and the size of the by-value
// coefficient arrays they take. Must match `MAX_SMALL_COLS` in `src/matrix/mod.rs`.
#define MAX_SMALL_COLS 8

typedef unsigned int u32;
typedef unsigned long long u64;
typedef size_t usize;

// Emits the f32 and f64 entry points of kernel `NAME`. `PARAMS` is the parenthesised parameter
// list, written with `T` for the scalar type, and `ARGS` the parenthesised argument list passed
// on to `NAME##_impl<T>`.
#define INSTANTIATE(NAME, PARAMS, ARGS)                                                        \
    namespace ns_f64_##NAME {                                                                  \
    typedef double T;                                                                          \
    extern "C" __global__ void __launch_bounds__(BLOCK_SIZE) NAME##_f64 PARAMS {               \
        NAME##_impl<T> ARGS;                                                                   \
    }                                                                                          \
    }                                                                                          \
    namespace ns_f32_##NAME {                                                                  \
    typedef float T;                                                                           \
    extern "C" __global__ void __launch_bounds__(BLOCK_SIZE) NAME##_f32 PARAMS {               \
        NAME##_impl<T> ARGS;                                                                   \
    }                                                                                          \
    }

// Flat work item index of this thread.
__device__ __forceinline__ u32 flat_index() { return blockIdx.x * blockDim.x + threadIdx.x; }

// Batch lane and element for flat work item `i`. The host guarantees `nstates > 0`.
__device__ __forceinline__ void split(u32 i, u32 nstates, u32* b, u32* elem) {
    *b = i / nstates;
    *elem = i - *b * nstates;
}

// Flat index of element `elem` of the source batch that feeds destination batch `b`, for a
// source with `src_nbatch` batches `src_stride` apart.
//
// Broadcast is grouped: a source with `src_nbatch` batches repeats each of them over
// `nbatch / src_nbatch` contiguous destination batches. Device mirror of
// `crate::context::broadcast_batch`.
__device__ __forceinline__ usize broadcast_src(u32 b, u32 src_stride, u32 src_nbatch, u32 nbatch,
                                               usize elem) {
    usize src_b = (usize)b * src_nbatch / nbatch;
    return src_b * src_stride + elem;
}

// `|x|^k` for an integer `k`, by repeated squaring (the same as `powi`).
template <typename T>
__device__ __forceinline__ T powi(T x, int k) {
    bool inv = k < 0;
    unsigned int e = inv ? (unsigned int)(-k) : (unsigned int)k;
    T result = T(1);
    T base = x;
    while (e) {
        if (e & 1u) result *= base;
        base *= base;
        e >>= 1;
    }
    return inv ? T(1) / result : result;
}

template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T v) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        v += __shfl_xor_sync(FULL_MASK, v, offset);
    }
    return v;
}

// Folds a non-negative `value` into `*out`, the reductions' one output.
//
// `*out` holds an f64 as its IEEE bit pattern. For non-negative doubles that pattern is
// monotonic in the value, so an unsigned atomic max is an f64 max. f32 values are widened to f64
// first. The guard skips the identity (zero) but keeps NaN: the bit pattern of every positive NaN
// is above that of +inf, so it wins the max and a failed lane fails the error test.
template <typename T>
__device__ __forceinline__ void atomic_max_into(u64* out, T value) {
    if (value > T(0) || isnan(value)) {
        atomicMax(out, (u64)__double_as_longlong((double)value));
    }
}

// Reduces `value` to the block maximum (NaN wins) and folds that into `*out`.
template <typename T>
__device__ __forceinline__ void block_max_into(u64* out, T value) {
    __shared__ T smax[BLOCK_SIZE];
    u32 tid = threadIdx.x;
    smax[tid] = value;
    __syncthreads();
    for (u32 s = BLOCK_SIZE / 2; s > 0; s /= 2) {
        if (tid < s) {
            T other = smax[tid + s];
            if (isnan(other) || smax[tid] < other) {
                smax[tid] = other;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomic_max_into(out, smax[0]);
    }
}

// Sums `local` across the block. Thread 0 gets the total, every other thread zero.
//
// Each warp folds its 32 values with shuffles, lane 0 of each warp publishes one total, and
// warp 0 folds those the same way. The trailing barrier makes it safe to call in a loop.
template <typename T>
__device__ __forceinline__ T block_sum(T local, bool* is_total) {
    __shared__ T swarp[WARPS_PER_BLOCK];
    u32 lane = threadIdx.x % WARP_SIZE;
    u32 w = threadIdx.x / WARP_SIZE;
    T warp_total = warp_reduce_sum(local);
    if (lane == 0) {
        swarp[w] = warp_total;
    }
    __syncthreads();
    T total = T(0);
    *is_total = false;
    if (w == 0) {
        T slot = lane < WARPS_PER_BLOCK ? swarp[lane] : T(0);
        T sum = warp_reduce_sum(slot);
        if (lane == 0) {
            total = sum;
            *is_total = true;
        }
    }
    __syncthreads();
    return total;
}

// Sums `local` across the block and publishes the block total: straight into `*out` when the
// block owns its whole lane (`blocks_per_lane == 1`), otherwise into `partials[slot]` for the
// second `lane_sum_max` pass.
template <typename T>
__device__ __forceinline__ void publish_block_sum(u64* out, T* partials, u32 blocks_per_lane,
                                                  usize slot, T local) {
    bool is_total;
    T total = block_sum(local, &is_total);
    if (is_total) {
        if (blocks_per_lane == 1) {
            atomic_max_into(out, total);
        } else {
            partials[slot] = total;
        }
    }
}

// Second phase of a small reduction: publishes every thread's `term` to shared memory, then
// gives thread `c` the sum of lane `first + c` in index order, or zero when it owns no lane.
template <typename T>
__device__ __forceinline__ T small_lane_sum(T term, u32 first, u32 nstates, u32 cols,
                                            u32 nbatch) {
    __shared__ T sdata[BLOCK_SIZE];
    u32 tid = threadIdx.x;
    sdata[tid] = term;
    __syncthreads();
    T sum = T(0);
    if (tid < cols && first + tid < nbatch) {
        u32 base = tid * nstates;
        for (u32 j = 0; j < nstates; j++) {
            sum += sdata[base + j];
        }
    }
    return sum;
}

// The `(lane, element)` thread `tid` loads in a small reduction's first phase. Returns false
// when it has none: `BLOCK_SIZE % nstates` threads are spare, and the last block can reach past
// `nbatch`.
__device__ __forceinline__ bool lane_element(u32 first, u32 nstates, u32 cols, u32 nbatch,
                                             u32 tid, u32* b, u32* elem) {
    if (tid >= cols * nstates) return false;
    *b = first + tid / nstates;
    if (*b >= nbatch) return false;
    *elem = tid % nstates;
    return true;
}
