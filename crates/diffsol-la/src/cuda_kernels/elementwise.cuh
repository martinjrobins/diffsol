// Elementwise and index-driven vector kernels. See `common.cuh` for the launch shape.
#pragma once
#include "common.cuh"

// ---------------------------------------------------------------------------------------------
// Contiguous destination: the destination holds exactly `n` elements.
// ---------------------------------------------------------------------------------------------

// lhs[i] = value
template <typename T>
__device__ __forceinline__ void vec_fill_impl(T* lhs, T value, u32 n) {
    u32 i = flat_index();
    if (i < n) lhs[i] = value;
}
INSTANTIATE(vec_fill, (T * lhs, T value, u32 n), (lhs, value, n))

// lhs[b * stride] = value, one thread per lane
template <typename T>
__device__ __forceinline__ void vec_fill_strided_impl(T* lhs, T value, u32 nbatch, u32 stride) {
    u32 b = flat_index();
    if (b < nbatch) lhs[(usize)b * stride] = value;
}
INSTANTIATE(vec_fill_strided, (T * lhs, T value, u32 nbatch, u32 stride),
            (lhs, value, nbatch, stride))

// The `lhs[i] op= rhs[..]` kernels with a contiguous destination.
#define CONTIGUOUS_ASSIGN(NAME, EXPR)                                                          \
    template <typename T>                                                                      \
    __device__ __forceinline__ void NAME##_impl(T* lhs, const T* __restrict__ rhs, u32 n,      \
                                                u32 nstates, u32 rhs_stride, u32 rhs_nbatch,   \
                                                u32 nbatch) {                                  \
        u32 i = flat_index();                                                                  \
        if (i >= n) return;                                                                    \
        u32 b, elem;                                                                           \
        split(i, nstates, &b, &elem);                                                          \
        T value = rhs[broadcast_src(b, rhs_stride, rhs_nbatch, nbatch, elem)];                 \
        T old = lhs[i];                                                                        \
        lhs[i] = EXPR;                                                                         \
    }                                                                                          \
    INSTANTIATE(NAME,                                                                          \
                (T * lhs, const T* __restrict__ rhs, u32 n, u32 nstates, u32 rhs_stride,       \
                 u32 rhs_nbatch, u32 nbatch),                                                  \
                (lhs, rhs, n, nstates, rhs_stride, rhs_nbatch, nbatch))

// lhs = rhs - lhs
CONTIGUOUS_ASSIGN(vec_sub_assign_rev, value - old)
// lhs *= rhs
CONTIGUOUS_ASSIGN(vec_mul_assign, old * value)
// lhs /= rhs
CONTIGUOUS_ASSIGN(vec_div_assign, old / value)

// ret = lhs + rhs, ret = lhs - rhs, for the allocating `&a + &b` / `&a - &b`
#define BINARY(NAME, OP)                                                                       \
    template <typename T>                                                                      \
    __device__ __forceinline__ void NAME##_impl(                                               \
        T* ret, const T* __restrict__ lhs, const T* __restrict__ rhs, u32 n, u32 nstates,      \
        u32 lhs_stride, u32 lhs_nbatch, u32 rhs_stride, u32 rhs_nbatch, u32 nbatch) {          \
        u32 i = flat_index();                                                                  \
        if (i >= n) return;                                                                    \
        u32 b, elem;                                                                           \
        split(i, nstates, &b, &elem);                                                          \
        T a = lhs[broadcast_src(b, lhs_stride, lhs_nbatch, nbatch, elem)];                     \
        T c = rhs[broadcast_src(b, rhs_stride, rhs_nbatch, nbatch, elem)];                     \
        ret[i] = a OP c;                                                                       \
    }                                                                                          \
    INSTANTIATE(NAME,                                                                          \
                (T * ret, const T* __restrict__ lhs, const T* __restrict__ rhs, u32 n,         \
                 u32 nstates, u32 lhs_stride, u32 lhs_nbatch, u32 rhs_stride, u32 rhs_nbatch,  \
                 u32 nbatch),                                                                  \
                (ret, lhs, rhs, n, nstates, lhs_stride, lhs_nbatch, rhs_stride, rhs_nbatch,    \
                 nbatch))

BINARY(vec_add, +)
BINARY(vec_sub, -)

// ret = scalar * src
template <typename T>
__device__ __forceinline__ void vec_mul_scalar_impl(T* ret, const T* __restrict__ src, T scalar,
                                                    u32 n, u32 nstates, u32 src_stride,
                                                    u32 src_nbatch, u32 nbatch) {
    u32 i = flat_index();
    if (i >= n) return;
    u32 b, elem;
    split(i, nstates, &b, &elem);
    ret[i] = scalar * src[broadcast_src(b, src_stride, src_nbatch, nbatch, elem)];
}
INSTANTIATE(vec_mul_scalar,
            (T * ret, const T* __restrict__ src, T scalar, u32 n, u32 nstates, u32 src_stride,
             u32 src_nbatch, u32 nbatch),
            (ret, src, scalar, n, nstates, src_stride, src_nbatch, nbatch))

// y = alpha[b] * x + beta * y, one alpha per batch lane
template <typename T>
__device__ __forceinline__ void vec_batched_axpy_impl(T* y, const T* __restrict__ x,
                                                      const T* __restrict__ alpha, T beta, u32 n,
                                                      u32 nstates, u32 x_stride, u32 x_nbatch,
                                                      u32 nbatch) {
    u32 i = flat_index();
    if (i >= n) return;
    u32 b, elem;
    split(i, nstates, &b, &elem);
    T xv = x[broadcast_src(b, x_stride, x_nbatch, nbatch, elem)];
    T a = alpha[b];
    y[i] = a * xv + beta * y[i];
}
INSTANTIATE(vec_batched_axpy,
            (T * y, const T* __restrict__ x, const T* __restrict__ alpha, T beta, u32 n,
             u32 nstates, u32 x_stride, u32 x_nbatch, u32 nbatch),
            (y, x, alpha, beta, n, nstates, x_stride, x_nbatch, nbatch))

// ---------------------------------------------------------------------------------------------
// Destination may be a matrix column: element `(b, elem)` is at `b * lhs_stride + elem`.
// ---------------------------------------------------------------------------------------------

#define STRIDED_ASSIGN(NAME, EXPR)                                                             \
    template <typename T>                                                                      \
    __device__ __forceinline__ void NAME##_impl(T* lhs, const T* __restrict__ rhs, u32 n,      \
                                                u32 nstates, u32 lhs_stride, u32 rhs_stride,   \
                                                u32 rhs_nbatch, u32 nbatch) {                  \
        u32 i = flat_index();                                                                  \
        if (i >= n) return;                                                                    \
        u32 b, elem;                                                                           \
        split(i, nstates, &b, &elem);                                                          \
        T value = rhs[broadcast_src(b, rhs_stride, rhs_nbatch, nbatch, elem)];                 \
        T* p = lhs + ((usize)b * lhs_stride + elem);                                           \
        *p = EXPR;                                                                             \
    }                                                                                          \
    INSTANTIATE(NAME,                                                                          \
                (T * lhs, const T* __restrict__ rhs, u32 n, u32 nstates, u32 lhs_stride,       \
                 u32 rhs_stride, u32 rhs_nbatch, u32 nbatch),                                  \
                (lhs, rhs, n, nstates, lhs_stride, rhs_stride, rhs_nbatch, nbatch))

// lhs = rhs
STRIDED_ASSIGN(vec_copy, value)
// lhs += rhs
STRIDED_ASSIGN(vec_add_assign, *p + value)
// lhs -= rhs
STRIDED_ASSIGN(vec_sub_assign, *p - value)

// lhs *= scalar
template <typename T>
__device__ __forceinline__ void vec_mul_assign_scalar_impl(T* lhs, T scalar, u32 n, u32 nstates,
                                                           u32 lhs_stride, u32 nbatch) {
    (void)nbatch;
    u32 i = flat_index();
    if (i >= n) return;
    u32 b, elem;
    split(i, nstates, &b, &elem);
    lhs[(usize)b * lhs_stride + elem] *= scalar;
}
INSTANTIATE(vec_mul_assign_scalar,
            (T * lhs, T scalar, u32 n, u32 nstates, u32 lhs_stride, u32 nbatch),
            (lhs, scalar, n, nstates, lhs_stride, nbatch))

// y = alpha * x + beta * y
template <typename T>
__device__ __forceinline__ void vec_axpy_impl(T* y, const T* __restrict__ x, T alpha, T beta,
                                              u32 n, u32 nstates, u32 y_stride, u32 x_stride,
                                              u32 x_nbatch, u32 nbatch) {
    u32 i = flat_index();
    if (i >= n) return;
    u32 b, elem;
    split(i, nstates, &b, &elem);
    T xv = x[broadcast_src(b, x_stride, x_nbatch, nbatch, elem)];
    T* p = y + ((usize)b * y_stride + elem);
    *p = alpha * xv + beta * *p;
}
INSTANTIATE(vec_axpy,
            (T * y, const T* __restrict__ x, T alpha, T beta, u32 n, u32 nstates, u32 y_stride,
             u32 x_stride, u32 x_nbatch, u32 nbatch),
            (y, x, alpha, beta, n, nstates, y_stride, x_stride, x_nbatch, nbatch))

// ---------------------------------------------------------------------------------------------
// Index-driven copies. One thread per `(b, j)` over `n = nindices * nbatch` items.
// ---------------------------------------------------------------------------------------------

// `SRC_IDX` and `DST_IDX` are the element indices in the source and the destination lane, as
// expressions of `j` and `indices`.
#define INDEXED_COPY(NAME, SRC_IDX, DST_IDX)                                                   \
    template <typename T>                                                                      \
    __device__ __forceinline__ void NAME##_impl(T* dest, const T* __restrict__ src,            \
                                                const int* __restrict__ indices, u32 n,        \
                                                u32 nindices, u32 dest_stride, u32 src_stride, \
                                                u32 src_nbatch, u32 nbatch) {                  \
        u32 i = flat_index();                                                                  \
        if (i >= n) return;                                                                    \
        u32 b, j;                                                                              \
        split(i, nindices, &b, &j);                                                            \
        T value = src[broadcast_src(b, src_stride, src_nbatch, nbatch, (usize)(SRC_IDX))];     \
        dest[(usize)b * dest_stride + (usize)(DST_IDX)] = value;                               \
    }                                                                                          \
    INSTANTIATE(NAME,                                                                          \
                (T * dest, const T* __restrict__ src, const int* __restrict__ indices, u32 n,  \
                 u32 nindices, u32 dest_stride, u32 src_stride, u32 src_nbatch, u32 nbatch),   \
                (dest, src, indices, n, nindices, dest_stride, src_stride, src_nbatch, nbatch))

// dest[b, j] = src[.., indices[j]]
INDEXED_COPY(vec_gather, indices[j], j)
// dest[b, indices[j]] = src[.., j]
INDEXED_COPY(vec_scatter, j, indices[j])
// dest[b, indices[j]] = src[.., indices[j]]
INDEXED_COPY(vec_copy_from_indices, indices[j], indices[j])

// dest[b, j] = src[lanes[b], j]: a gather over whole lanes. One thread per `(b, j)` over
// `n = nstates * nbatch` items.
template <typename T>
__device__ __forceinline__ void vec_gather_batches_impl(T* dest, const T* __restrict__ src,
                                                        const int* __restrict__ lanes, u32 n,
                                                        u32 nstates, u32 dest_stride,
                                                        u32 src_stride) {
    u32 i = flat_index();
    if (i >= n) return;
    u32 b, j;
    split(i, nstates, &b, &j);
    dest[(usize)b * dest_stride + j] = src[(usize)lanes[b] * src_stride + j];
}
INSTANTIATE(vec_gather_batches,
            (T * dest, const T* __restrict__ src, const int* __restrict__ lanes, u32 n,
             u32 nstates, u32 dest_stride, u32 src_stride),
            (dest, src, lanes, n, nstates, dest_stride, src_stride))

// dest[b, indices[j]] = value
template <typename T>
__device__ __forceinline__ void vec_assign_at_indices_impl(T* dest,
                                                           const int* __restrict__ indices,
                                                           T value, u32 n, u32 nindices,
                                                           u32 dest_stride) {
    u32 i = flat_index();
    if (i >= n) return;
    u32 b, j;
    split(i, nindices, &b, &j);
    dest[(usize)b * dest_stride + (usize)indices[j]] = value;
}
INSTANTIATE(vec_assign_at_indices,
            (T * dest, const int* __restrict__ indices, T value, u32 n, u32 nindices,
             u32 dest_stride),
            (dest, indices, value, n, nindices, dest_stride))
