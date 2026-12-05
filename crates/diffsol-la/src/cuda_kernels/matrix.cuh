// Matrix kernels.
//
// A matrix is column-major with whole batches contiguous, so its stride between batches is
// `nrows * ncols` and column `j` of batch `b` starts at `b * stride + j * nrows`. Operations on a
// single column reuse the vector kernels with a window that starts at `j * nrows`. Only the ones
// that touch several columns per thread have a kernel here.
#pragma once
#include "common.cuh"

// Coefficients passed by value: at most MAX_SMALL_COLS of them, so a small host-computed
// coefficient block reaches the device without a copy per call. Layout matches the
// `#[repr(C)]` mirrors in `src/matrix/cuda.rs`.
template <typename T>
struct SmallCols {
    T w[MAX_SMALL_COLS];
};
template <typename T>
struct SmallColsSq {
    T m[MAX_SMALL_COLS * MAX_SMALL_COLS];
};

// diag[b, row] = mat[.., row * nrows + row]
template <typename T>
__device__ __forceinline__ void mat_get_diagonal_impl(T* diag, const T* __restrict__ mat, u32 n,
                                                      u32 nrows, u32 mat_stride, u32 mat_nbatch,
                                                      u32 nbatch) {
    u32 i = flat_index();
    if (i >= n) return;
    u32 b, row;
    split(i, nrows, &b, &row);
    usize mi = (usize)row * nrows + row;
    diag[i] = mat[broadcast_src(b, mat_stride, mat_nbatch, nbatch, mi)];
}
INSTANTIATE(mat_get_diagonal,
            (T * diag, const T* __restrict__ mat, u32 n, u32 nrows, u32 mat_stride,
             u32 mat_nbatch, u32 nbatch),
            (diag, mat, n, nrows, mat_stride, mat_nbatch, nbatch))

// mat[b, row * nrows + row] = diag[.., row], on a matrix that is already zero
template <typename T>
__device__ __forceinline__ void mat_from_diagonal_impl(T* mat, const T* __restrict__ diag, u32 n,
                                                       u32 nrows, u32 mat_stride,
                                                       u32 diag_stride, u32 diag_nbatch,
                                                       u32 nbatch) {
    u32 i = flat_index();
    if (i >= n) return;
    u32 b, row;
    split(i, nrows, &b, &row);
    T value = diag[broadcast_src(b, diag_stride, diag_nbatch, nbatch, row)];
    mat[(usize)b * mat_stride + (usize)row * nrows + row] = value;
}
INSTANTIATE(mat_from_diagonal,
            (T * mat, const T* __restrict__ diag, u32 n, u32 nrows, u32 mat_stride,
             u32 diag_stride, u32 diag_nbatch, u32 nbatch),
            (mat, diag, n, nrows, mat_stride, diag_stride, diag_nbatch, nbatch))

// dest[b, dst_indices[j]] = src[.., src_indices[j]]
template <typename T>
__device__ __forceinline__ void mat_set_data_with_indices_impl(
    T* dest, const T* __restrict__ src, const int* __restrict__ dst_indices,
    const int* __restrict__ src_indices, u32 n, u32 nindices, u32 dest_stride, u32 src_stride,
    u32 src_nbatch, u32 nbatch) {
    u32 i = flat_index();
    if (i >= n) return;
    u32 b, j;
    split(i, nindices, &b, &j);
    T value = src[broadcast_src(b, src_stride, src_nbatch, nbatch, (usize)src_indices[j])];
    dest[(usize)b * dest_stride + (usize)dst_indices[j]] = value;
}
INSTANTIATE(mat_set_data_with_indices,
            (T * dest, const T* __restrict__ src, const int* __restrict__ dst_indices,
             const int* __restrict__ src_indices, u32 n, u32 nindices, u32 dest_stride,
             u32 src_stride, u32 src_nbatch, u32 nbatch),
            (dest, src, dst_indices, src_indices, n, nindices, dest_stride, src_stride,
             src_nbatch, nbatch))

// dest[b, elem] = x[..] + beta * y[..]
template <typename T>
__device__ __forceinline__ void mat_scale_add_assign_impl(T* dest, const T* __restrict__ x,
                                                          const T* __restrict__ y, T beta, u32 n,
                                                          u32 nstates, u32 x_stride,
                                                          u32 x_nbatch, u32 y_stride,
                                                          u32 y_nbatch, u32 nbatch) {
    u32 i = flat_index();
    if (i >= n) return;
    u32 b, elem;
    split(i, nstates, &b, &elem);
    T xv = x[broadcast_src(b, x_stride, x_nbatch, nbatch, elem)];
    T yv = y[broadcast_src(b, y_stride, y_nbatch, nbatch, elem)];
    dest[i] = xv + beta * yv;
}
INSTANTIATE(mat_scale_add_assign,
            (T * dest, const T* __restrict__ x, const T* __restrict__ y, T beta, u32 n,
             u32 nstates, u32 x_stride, u32 x_nbatch, u32 y_stride, u32 y_nbatch, u32 nbatch),
            (dest, x, y, beta, n, nstates, x_stride, x_nbatch, y_stride, y_nbatch, nbatch))

// y[b, row] = alpha * sum_k w[k] * mat[.., row + k * nrows] + beta * y[b, row], over `nc`
// columns of `mat`. The `mat` window starts at the first column of the range.
//
// A kernel rather than a cuBLAS gemv because `w` is a small *host* slice: cuBLAS needs device
// pointers for its vector arguments, which would cost a host-to-device copy on every call.
template <typename T>
__device__ __forceinline__ void gemv_cols_impl(T* y, const T* __restrict__ mat, SmallCols<T> w,
                                               u32 nc, T alpha, T beta, u32 n, u32 nstates,
                                               u32 nrows, u32 mat_stride, u32 mat_nbatch,
                                               u32 nbatch) {
    u32 i = flat_index();
    if (i >= n) return;
    u32 b, row;
    split(i, nstates, &b, &row);
    if (row >= nrows) return;
    usize base = broadcast_src(b, mat_stride, mat_nbatch, nbatch, row);
    // consecutive threads are consecutive rows within a column, so each read is coalesced
    T acc = T(0);
    for (u32 k = 0; k < nc; k++) {
        acc += w.w[k] * mat[base + (usize)k * nrows];
    }
    // beta == 0 must not read y: it may hold uninitialised values
    y[i] = (beta == T(0)) ? alpha * acc : alpha * acc + beta * y[i];
}
INSTANTIATE(gemv_cols,
            (T * y, const T* __restrict__ mat, SmallCols<T> w, u32 nc, T alpha, T beta, u32 n,
             u32 nstates, u32 nrows, u32 mat_stride, u32 mat_nbatch, u32 nbatch),
            (y, mat, w, nc, alpha, beta, n, nstates, nrows, mat_stride, mat_nbatch, nbatch))

// mat[b, row + k * nrows] += alpha * w[k] * y[.., row] over `nc` columns of `mat`: the rank-1
// update that is the transpose of `gemv_cols`. One thread per `(row, batch)`.
template <typename T>
__device__ __forceinline__ void ger_cols_impl(T* mat, const T* __restrict__ y, SmallCols<T> w,
                                              u32 nc, T alpha, u32 n, u32 nrows, u32 mat_stride,
                                              u32 y_stride, u32 y_nbatch, u32 nbatch) {
    u32 i = flat_index();
    if (i >= n || nc == 0) return;
    u32 b, row;
    split(i, nrows, &b, &row);
    usize base = (usize)b * mat_stride + row;
    T yv = y[broadcast_src(b, y_stride, y_nbatch, nbatch, row)];
    for (u32 k = 0; k < nc; k++) {
        // `(alpha * w[k]) * y`, the order the host backends round in
        mat[base + (usize)k * nrows] += alpha * w.w[k] * yv;
    }
}
INSTANTIATE(ger_cols,
            (T * mat, const T* __restrict__ y, SmallCols<T> w, u32 nc, T alpha, u32 n, u32 nrows,
             u32 mat_stride, u32 y_stride, u32 y_nbatch, u32 nbatch),
            (mat, y, w, nc, alpha, n, nrows, mat_stride, y_stride, y_nbatch, nbatch))

// In-place `C = C * B` with a small `B`:
//   mat[b, 0..ncols] = mat[b, 0..ncols] * rhs[0..ncols, 0..ncols]
// with `rhs` column-major. Each thread owns one `(row, batch)`, reads that row's `ncols` values
// into registers and writes the results back, so the update needs no scratch matrix.
template <typename T>
__device__ __forceinline__ void mul_cols_by_impl(T* mat, SmallColsSq<T> rhs, u32 n, u32 ncols,
                                                 u32 nrows, u32 mat_stride) {
    u32 i = flat_index();
    if (i >= n || ncols == 0) return;
    u32 b, row;
    split(i, nrows, &b, &row);
    usize base = (usize)b * mat_stride + row;
    T old[MAX_SMALL_COLS];
    for (u32 l = 0; l < ncols; l++) {
        old[l] = mat[base + (usize)l * nrows];
    }
    for (u32 j = 0; j < ncols; j++) {
        T acc = T(0);
        for (u32 l = 0; l < ncols; l++) {
            acc += old[l] * rhs.m[j * ncols + l];
        }
        mat[base + (usize)j * nrows] = acc;
    }
}
INSTANTIATE(mul_cols_by,
            (T * mat, SmallColsSq<T> rhs, u32 n, u32 ncols, u32 nrows, u32 mat_stride),
            (mat, rhs, n, ncols, nrows, mat_stride))

// Fused BDF backward-difference table update:
//   diff[:, order+2] = d - diff[:, order+1]
//   for i in order+1 down to 0: diff[:, i] += diff[:, i+1]
// One thread per `(row, batch)`.
template <typename T>
__device__ __forceinline__ void backward_diff_update_impl(T* diff, const T* __restrict__ d,
                                                          u32 order, u32 n, u32 nrows,
                                                          u32 diff_stride, u32 d_stride,
                                                          u32 d_nbatch, u32 nbatch) {
    u32 i = flat_index();
    if (i >= n) return;
    u32 b, elem;
    split(i, nrows, &b, &elem);
    T dv = d[broadcast_src(b, d_stride, d_nbatch, nbatch, elem)];
    T* p = diff + ((usize)b * diff_stride + elem);
    usize stride = nrows;
    T carry = dv - p[(usize)(order + 1) * stride];
    p[(usize)(order + 2) * stride] = carry;
    for (int c = (int)order + 1; c >= 0; c--) {
        carry += p[(usize)c * stride];
        p[(usize)c * stride] = carry;
    }
}
INSTANTIATE(backward_diff_update,
            (T * diff, const T* __restrict__ d, u32 order, u32 n, u32 nrows, u32 diff_stride,
             u32 d_stride, u32 d_nbatch, u32 nbatch),
            (diff, d, order, n, nrows, diff_stride, d_stride, d_nbatch, nbatch))
