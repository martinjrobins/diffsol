//! Host logic shared by the two CUDA backends, `cuda` and `cuda-oxide`.
//!
//! Both backends call cuBLAS and cuSOLVER through cudarc's raw `sys` bindings with raw device
//! pointers, and both use the primary context of a device, so a pointer means the same thing to
//! either. Keeping the routing decisions here means that the two backends make the same library
//! calls for the same shapes.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_int;
use std::mem::MaybeUninit;

use cudarc::cublas::sys as cublas;
use cudarc::cusolver::sys::{
    self as cusolver, cublasOperation_t, cusolverDnHandle_t, cusolverStatus_t,
};

use crate::context::broadcast_batch;
use crate::{CudaType, IndexType, ScalarCuda};

// ============================================================
// cuBLAS handles
// ============================================================

/// A cuBLAS handle owned by one thread, for one device ordinal.
///
/// A handle is bound to the context that is current when it is created, and cuBLAS does not
/// support concurrent calls on one handle, so handles are kept per thread.
struct BlasHandle {
    handle: cublas::cublasHandle_t,
    /// The stream the handle is bound to now, so `cublasSetStream` runs only on a change.
    stream: Option<cublas::cudaStream_t>,
}

impl Drop for BlasHandle {
    fn drop(&mut self) {
        // SAFETY: created by `cublasCreate_v2` below and not used again.
        unsafe { cublas::cublasDestroy_v2(self.handle) };
    }
}

thread_local! {
    static BLAS: RefCell<HashMap<usize, BlasHandle>> = RefCell::new(HashMap::new());
}

/// `per_lane * nbatch`, the work-item count of a flat launch.
///
/// The kernels index with `u32`, so a larger count would wrap and leave lanes unwritten.
pub(crate) fn flat_count(per_lane: usize, nbatch: usize) -> u32 {
    per_lane
        .checked_mul(nbatch)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or_else(|| {
            panic!("{per_lane} x {nbatch} elements exceeds the u32 limit of the CUDA kernels")
        })
}

/// Runs `f` with this thread's cuBLAS handle for device `ordinal`, bound to `stream`, so the
/// cuBLAS work is ordered against the kernel launches on that stream.
///
/// The primary context of the device must be current on this thread.
pub(crate) fn with_blas<R>(
    ordinal: usize,
    stream: cublas::cudaStream_t,
    f: impl FnOnce(cublas::cublasHandle_t) -> R,
) -> R {
    BLAS.with(|handles| {
        let mut handles = handles.borrow_mut();
        let handle = handles.entry(ordinal).or_insert_with(|| {
            let mut handle = MaybeUninit::uninit();
            // SAFETY: `handle` is a valid out-pointer, and the caller has made the context
            // current.
            unsafe { cublas::cublasCreate_v2(handle.as_mut_ptr()) }
                .result()
                .expect("Failed to create cuBLAS handle");
            // SAFETY: `cublasCreate_v2` succeeded, so it wrote the handle.
            let handle = unsafe { handle.assume_init() };
            BlasHandle {
                handle,
                stream: None,
            }
        });
        if handle.stream != Some(stream) {
            // SAFETY: the handle is live and the stream belongs to the same context.
            unsafe {
                cublas::cublasSetStream_v2(handle.handle, stream)
                    .result()
                    .expect("Failed to set cuBLAS stream");
            }
            handle.stream = Some(stream);
        }
        f(handle.handle)
    })
}

/// `y = alpha * a * x + beta * y` over `count` lanes, column-major with unit increments,
/// consecutive lanes `stride_*` elements apart. A stride of zero feeds every lane from the same
/// operand.
///
/// # Safety
///
/// The pointers must be device pointers in the context of `handle`, and address at least
/// `nrows * ncols`, `ncols` and `nrows` elements per lane.
#[allow(clippy::too_many_arguments)]
unsafe fn gemv_strided_batched<T: ScalarCuda>(
    handle: cublas::cublasHandle_t,
    nrows: IndexType,
    ncols: IndexType,
    alpha: T,
    beta: T,
    a: u64,
    stride_a: i64,
    x: u64,
    stride_x: i64,
    y: u64,
    stride_y: i64,
    count: IndexType,
) {
    // cuBLAS has one entry point per scalar type
    macro_rules! gemv {
        ($f:ident, $t:ty) => {
            // SAFETY: the caller guarantees the device pointers and their sizes. `alpha` and
            // `beta` are host values that live during the call, and `T` is `$t`.
            unsafe {
                cublas::$f(
                    handle,
                    cublas::cublasOperation_t::CUBLAS_OP_N,
                    nrows as c_int,
                    ncols as c_int,
                    &alpha as *const T as *const $t,
                    a as *const $t,
                    nrows as c_int,
                    stride_a,
                    x as *const $t,
                    1,
                    stride_x,
                    &beta as *const T as *const $t,
                    y as *mut $t,
                    1,
                    stride_y,
                    count as c_int,
                )
            }
        };
    }
    match T::as_enum() {
        CudaType::F32 => gemv!(cublasSgemvStridedBatched, f32),
        CudaType::F64 => gemv!(cublasDgemvStridedBatched, f64),
    }
    .result()
    .expect("Failed to launch batched gemv");
}

/// [`gemv_strided_batched`] where the `x` and `y` of each lane hold `k` columns: one matrix
/// product per lane, column-major.
///
/// # Safety
///
/// As [`gemv_strided_batched`], with `x` and `y` holding `k` columns per lane.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_strided_batched<T: ScalarCuda>(
    handle: cublas::cublasHandle_t,
    nrows: IndexType,
    k: IndexType,
    ncols: IndexType,
    alpha: T,
    beta: T,
    a: u64,
    stride_a: i64,
    x: u64,
    stride_x: i64,
    y: u64,
    stride_y: i64,
    count: IndexType,
) {
    macro_rules! gemm {
        ($f:ident, $t:ty) => {
            // SAFETY: the caller guarantees the device pointers and their sizes. `alpha` and
            // `beta` are host values that live during the call, and `T` is `$t`.
            unsafe {
                cublas::$f(
                    handle,
                    cublas::cublasOperation_t::CUBLAS_OP_N,
                    cublas::cublasOperation_t::CUBLAS_OP_N,
                    nrows as c_int,
                    k as c_int,
                    ncols as c_int,
                    &alpha as *const T as *const $t,
                    a as *const $t,
                    nrows as c_int,
                    stride_a,
                    x as *const $t,
                    ncols as c_int,
                    stride_x,
                    &beta as *const T as *const $t,
                    y as *mut $t,
                    nrows as c_int,
                    stride_y,
                    count as c_int,
                )
            }
        };
    }
    match T::as_enum() {
        CudaType::F32 => gemm!(cublasSgemmStridedBatched, f32),
        CudaType::F64 => gemm!(cublasDgemmStridedBatched, f64),
    }
    .result()
    .expect("Failed to launch batched gemm");
}

// ============================================================
// gemv routing
// ============================================================

/// Group width at which one batched gemm beats `k` batched gemvs whatever the matrix size.
const GEMM_MIN_GROUP: usize = 16;

/// Matrix size below which one batched gemm wins at any group width.
const GEMM_MAX_NROWS: usize = 128;

/// Whether a grouped broadcast of `k` result lanes per matrix lane goes through one batched gemm
/// rather than `k` batched gemvs.
///
/// A gemm reads the matrix once per group instead of once per result lane, but cuBLAS pays for a
/// full tile width whatever `k` is, so a narrow group over a large matrix is faster as `k` gemvs
/// (A40, k = 4: 2.4x at 256 rows, 2.2x at 500; the gemm wins everywhere by k = 16).
fn grouped_as_gemm(nrows: IndexType, k: IndexType) -> bool {
    k >= GEMM_MIN_GROUP || nrows <= GEMM_MAX_NROWS
}

/// The cuBLAS calls a `Matrix::gemv` maps onto, chosen by [`GemvPlan::choose`].
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum GemvPlan {
    /// `k` batched gemvs, sub-batch `j` covering result lanes `j, j + k, j + 2k, ...`: `count`
    /// lanes with each operand walking `stride_*` elements per lane. `k == 1` is the whole batch
    /// in one launch.
    Strided {
        k: IndexType,
        count: IndexType,
        stride_a: i64,
        stride_x: i64,
    },
    /// One batched gemm per matrix lane, `k` result lanes wide.
    Gemm { k: IndexType },
}

impl GemvPlan {
    /// How `nbatch` lanes of an `nrows x ncols` matrix and `x_nbatch` lanes of `x` multiply into
    /// `y_nbatch` result lanes, which `assert_broadcastable_into` has already checked are a whole
    /// multiple of both.
    pub(crate) fn choose(
        nrows: IndexType,
        ncols: IndexType,
        nbatch: IndexType,
        x_nbatch: IndexType,
        y_nbatch: IndexType,
    ) -> Self {
        // a grouped operand repeats each of its lanes over `k_src` contiguous result lanes; read
        // once per result lane, or broadcast over all of them, is `k_src == 1`
        let group_width = |src_nbatch: IndexType| {
            if src_nbatch == 1 || src_nbatch == y_nbatch {
                1
            } else {
                y_nbatch / src_nbatch
            }
        };
        let (k_a, k_x) = (group_width(nbatch), group_width(x_nbatch));
        // a grouped matrix against one `x` lane per result: the result lanes of a group are
        // contiguous, and so are their `x` lanes, so the group is one `nrows x k_a` matrix product
        if k_a > 1 && x_nbatch == y_nbatch && grouped_as_gemm(nrows, k_a) {
            return Self::Gemm { k: k_a };
        }
        // otherwise, the result lanes that share a source lane are contiguous, so splitting the
        // launch into `k` interleaved sub-batches gives every operand a constant stride again
        let k = k_a / gcd(k_a, k_x) * k_x;
        let stride = |src_nbatch: IndexType, lane: IndexType| match src_nbatch {
            // one source lane over every result lane
            1 => 0,
            // `k / k_src` source lanes per sub-batch lane, exactly because `k_src` divides `k`
            _ => (k * src_nbatch / y_nbatch * lane) as i64,
        };
        Self::Strided {
            k,
            count: y_nbatch / k,
            stride_a: stride(nbatch, nrows * ncols),
            stride_x: stride(x_nbatch, ncols),
        }
    }

    /// Runs the plan: `y = alpha * a * x + beta * y`, with `a` holding `nbatch` lanes of
    /// `nrows * ncols`, `x` holding `x_nbatch` lanes of `ncols` and `y` holding `y_nbatch` lanes
    /// of `nrows`.
    ///
    /// # Safety
    ///
    /// The pointers must be device pointers in the context of `handle`, sized as above.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn run<T: ScalarCuda>(
        &self,
        handle: cublas::cublasHandle_t,
        nrows: IndexType,
        ncols: IndexType,
        nbatch: IndexType,
        x_nbatch: IndexType,
        y_nbatch: IndexType,
        alpha: T,
        beta: T,
        a: u64,
        x: u64,
        y: u64,
    ) {
        let batch_len = nrows * ncols;
        let elem = size_of::<T>() as u64;
        match *self {
            GemvPlan::Strided {
                k,
                count,
                stride_a,
                stride_x,
            } => {
                for j in 0..k {
                    // sub-batch `j` starts at result lane `j`, so each operand starts at the lane
                    // that one reads
                    let a_off = broadcast_batch(j, nbatch, y_nbatch) * batch_len;
                    let x_off = broadcast_batch(j, x_nbatch, y_nbatch) * ncols;
                    // SAFETY: the caller guarantees the pointers and sizes. Sub-batch `j` starts
                    // at the lane it reads, and its strides stay in the `nbatch`, `x_nbatch` and
                    // `y_nbatch` lanes of the operands.
                    unsafe {
                        gemv_strided_batched(
                            handle,
                            nrows,
                            ncols,
                            alpha,
                            beta,
                            a + a_off as u64 * elem,
                            stride_a,
                            x + x_off as u64 * elem,
                            stride_x,
                            y + (j * nrows) as u64 * elem,
                            (k * nrows) as i64,
                            count,
                        )
                    };
                }
            }
            // SAFETY: the caller guarantees the pointers and sizes. This plan has
            // `x_nbatch == y_nbatch == nbatch * k`, so each of the `nbatch` products reads `k`
            // lanes of `x` and writes `k` lanes of `y`, all in bounds.
            GemvPlan::Gemm { k } => unsafe {
                gemm_strided_batched(
                    handle,
                    nrows,
                    k,
                    ncols,
                    alpha,
                    beta,
                    a,
                    batch_len as i64,
                    x,
                    (k * ncols) as i64,
                    y,
                    (k * nrows) as i64,
                    nbatch,
                )
            },
        }
    }
}

fn gcd(a: IndexType, b: IndexType) -> IndexType {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

// ============================================================
// LU routing and library calls
// ============================================================

/// For nrows above this, cuSOLVER is always faster.
pub(crate) const BATCHED_MAX_N: usize = 1024;

/// For nrows below this, cuBLAS is always faster.
pub(crate) const BATCHED_SMALL_N: usize = 16;

/// When solving, the right-hand-side lanes a batched cuBLAS solve needs to beat the cuSOLVER
/// per-lane loop.
pub(crate) const BATCHED_MIN_SOLVE_LANES: usize = 8;

/// Whether a factorisation of `nbatch` lanes of an `nrows`-square matrix goes through cuBLAS's
/// batched LU rather than the per-lane cuSOLVER loop.
///
/// The two libraries write the same LAPACK factorisation and pivot array, so the factorisation
/// and the solve decide separately.
pub(crate) fn batched_factor(nrows: usize, nbatch: usize) -> bool {
    nrows <= BATCHED_MAX_N && (nbatch > 1 || nrows <= BATCHED_SMALL_N)
}

/// Whether a solve of `nbatch` right-hand-side lanes of size `nrows` goes through cuBLAS's
/// batched triangular solve or cuSOLVER's per-lane loop.
pub(crate) fn batched_solve(nrows: usize, nbatch: usize) -> bool {
    nrows <= BATCHED_MAX_N && (nbatch >= BATCHED_MIN_SOLVE_LANES || nrows <= BATCHED_SMALL_N)
}

/// Check the per-lane LAPACK `info` of `getrf`/`getrfBatched`: `k > 0` means `U[k-1, k-1]` is
/// exactly zero, `k < 0` an invalid parameter.
pub(crate) fn check_factor_info(info: &[i32]) -> Result<(), crate::error::LaError> {
    for (batch, &k) in info.iter().enumerate() {
        assert!(k >= 0, "getrf rejected parameter {}", -k);
        if k > 0 {
            let i = k - 1;
            return Err(crate::linear_solver_error!(
                LuFactorisationFailed,
                format!("batch {batch}: zero pivot at U[{i}, {i}]")
            ));
        }
    }
    Ok(())
}

/// Panics unless a cuSOLVER call succeeded.
pub(crate) fn check(status: cusolverStatus_t, what: &str) {
    assert_eq!(
        status,
        cusolverStatus_t::CUSOLVER_STATUS_SUCCESS,
        "cuSOLVER call {} failed: {:?}",
        what,
        status
    );
}

/// Device pointers to the `nbatch` lanes of a buffer whose lanes are `lane_elems` `T`s apart,
/// with lane `b` reading source lane `broadcast_batch(b, src_nbatch, nbatch)`.
///
/// Pass `src_nbatch == nbatch` for the plain, non-broadcasting list.
pub(crate) fn lane_ptrs<T>(
    base: u64,
    lane_elems: usize,
    src_nbatch: usize,
    nbatch: usize,
) -> Vec<u64> {
    let stride = (lane_elems * size_of::<T>()) as u64;
    (0..nbatch)
        .map(|b| base + broadcast_batch(b, src_nbatch, nbatch) as u64 * stride)
        .collect()
}

// cuSOLVER and cuBLAS have one entry point per scalar type. These pick it from `T` and cast the
// raw device pointers to match; the safety contracts are those of the wrapped calls.

/// # Safety
/// See `cusolverDn<t>getrf_bufferSize`.
pub(crate) unsafe fn getrf_buffer_size<T: ScalarCuda>(
    handle: cusolverDnHandle_t,
    m: c_int,
    n: c_int,
    a: u64,
    lda: c_int,
    lwork: &mut c_int,
) -> cusolverStatus_t {
    match T::as_enum() {
        // SAFETY: the caller keeps the contract of the wrapped call, and `T` is the scalar
        // type of the entry point
        CudaType::F32 => unsafe {
            cusolver::cusolverDnSgetrf_bufferSize(handle, m, n, a as _, lda, lwork)
        },
        // SAFETY: the caller keeps the contract of the wrapped call, and `T` is the scalar
        // type of the entry point
        CudaType::F64 => unsafe {
            cusolver::cusolverDnDgetrf_bufferSize(handle, m, n, a as _, lda, lwork)
        },
    }
}

/// # Safety
/// See `cusolverDn<t>getrf`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn getrf<T: ScalarCuda>(
    handle: cusolverDnHandle_t,
    m: c_int,
    n: c_int,
    a: *mut T,
    lda: c_int,
    ws: *mut T,
    piv: *mut c_int,
    info: *mut c_int,
) -> cusolverStatus_t {
    match T::as_enum() {
        // SAFETY: the caller keeps the contract of the wrapped call, and `T` is the scalar
        // type of the entry point
        CudaType::F32 => unsafe {
            cusolver::cusolverDnSgetrf(handle, m, n, a as _, lda, ws as _, piv, info)
        },
        // SAFETY: the caller keeps the contract of the wrapped call, and `T` is the scalar
        // type of the entry point
        CudaType::F64 => unsafe {
            cusolver::cusolverDnDgetrf(handle, m, n, a as _, lda, ws as _, piv, info)
        },
    }
}

/// # Safety
/// See `cusolverDn<t>getrs`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn getrs<T: ScalarCuda>(
    handle: cusolverDnHandle_t,
    n: c_int,
    transpose: bool,
    nrhs: c_int,
    a: *const T,
    lda: c_int,
    piv: *const c_int,
    b: *mut T,
    ldb: c_int,
    info: *mut c_int,
) -> cusolverStatus_t {
    let op = if transpose {
        cublasOperation_t::CUBLAS_OP_T
    } else {
        cublasOperation_t::CUBLAS_OP_N
    };
    match T::as_enum() {
        // SAFETY: the caller keeps the contract of the wrapped call, and `T` is the scalar
        // type of the entry point
        CudaType::F32 => unsafe {
            cusolver::cusolverDnSgetrs(handle, op, n, nrhs, a as _, lda, piv, b as _, ldb, info)
        },
        // SAFETY: the caller keeps the contract of the wrapped call, and `T` is the scalar
        // type of the entry point
        CudaType::F64 => unsafe {
            cusolver::cusolverDnDgetrs(handle, op, n, nrhs, a as _, lda, piv, b as _, ldb, info)
        },
    }
}

/// # Safety
/// See `cublas<t>getrfBatched`.
pub(crate) unsafe fn getrf_batched<T: ScalarCuda>(
    handle: cublas::cublasHandle_t,
    n: c_int,
    a_ptrs: u64,
    lda: c_int,
    piv: *mut c_int,
    info: *mut c_int,
    nbatch: c_int,
) -> cublas::cublasStatus_t {
    match T::as_enum() {
        // SAFETY: the caller keeps the contract of the wrapped call, and `T` is the scalar
        // type of the entry point
        CudaType::F32 => unsafe {
            cublas::cublasSgetrfBatched(handle, n, a_ptrs as _, lda, piv, info, nbatch)
        },
        // SAFETY: the caller keeps the contract of the wrapped call, and `T` is the scalar
        // type of the entry point
        CudaType::F64 => unsafe {
            cublas::cublasDgetrfBatched(handle, n, a_ptrs as _, lda, piv, info, nbatch)
        },
    }
}

/// # Safety
/// See `cublas<t>getrsBatched`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn getrs_batched<T: ScalarCuda>(
    handle: cublas::cublasHandle_t,
    n: c_int,
    transpose: bool,
    nrhs: c_int,
    a_ptrs: u64,
    lda: c_int,
    piv: *const c_int,
    x_ptrs: u64,
    ldb: c_int,
    info: &mut c_int,
    nbatch: c_int,
) -> cublas::cublasStatus_t {
    let op = if transpose {
        cublas::cublasOperation_t::CUBLAS_OP_T
    } else {
        cublas::cublasOperation_t::CUBLAS_OP_N
    };
    match T::as_enum() {
        // SAFETY: the caller keeps the contract of the wrapped call, and `T` is the scalar
        // type of the entry point
        CudaType::F32 => unsafe {
            cublas::cublasSgetrsBatched(
                handle,
                op,
                n,
                nrhs,
                a_ptrs as _,
                lda,
                piv,
                x_ptrs as _,
                ldb,
                info,
                nbatch,
            )
        },
        // SAFETY: the caller keeps the contract of the wrapped call, and `T` is the scalar
        // type of the entry point
        CudaType::F64 => unsafe {
            cublas::cublasDgetrsBatched(
                handle,
                op,
                n,
                nrhs,
                a_ptrs as _,
                lda,
                piv,
                x_ptrs as _,
                ldb,
                info,
                nbatch,
            )
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shapes `GemvPlan` has to tell apart. Correctness of each variant is covered by the
    /// generated `gemv` tests of each backend; this pins which one a shape picks.
    #[test]
    fn test_gemv_plan() {
        let strided = |k, count, stride_a, stride_x| GemvPlan::Strided {
            k,
            count,
            stride_a,
            stride_x,
        };
        // 4 lanes of a 200x200 matrix against 4 lanes of x: one launch, a lane per result
        assert_eq!(
            GemvPlan::choose(200, 200, 4, 4, 4),
            strided(1, 4, 200 * 200, 200)
        );
        // one matrix, one x, broadcast over 4 result lanes: one launch, nothing striding
        assert_eq!(GemvPlan::choose(200, 200, 1, 1, 4), strided(1, 4, 0, 0));
        // grouped matrix: 2 lanes over 8 results, x per lane
        assert_eq!(GemvPlan::choose(100, 100, 2, 8, 8), GemvPlan::Gemm { k: 4 });
        // the same grouping, but a matrix too large for a 4-column gemm tile: 4 launches of 2
        // lanes, the matrix striding once per sub-batch lane and x four times
        assert_eq!(
            GemvPlan::choose(500, 500, 2, 8, 8),
            strided(4, 2, 500 * 500, 4 * 500)
        );
        // wide groups always go through the gemm
        assert_eq!(
            GemvPlan::choose(500, 500, 2, 32, 32),
            GemvPlan::Gemm { k: 16 }
        );
        // grouped x against a matrix lane per result: the mirror image, 4 launches of 2 lanes
        assert_eq!(
            GemvPlan::choose(500, 500, 8, 2, 8),
            strided(4, 2, 4 * 500 * 500, 500)
        );
        // grouped matrix, x broadcast from one lane: no gemm (x has no columns to multiply), so
        // 4 sub-batches of 2 lanes with x held still
        assert_eq!(
            GemvPlan::choose(500, 500, 2, 1, 8),
            strided(4, 2, 500 * 500, 0)
        );
        // both grouped, different widths: `lcm(4, 2) = 4` sub-batches of 2 lanes
        assert_eq!(
            GemvPlan::choose(500, 500, 2, 4, 8),
            strided(4, 2, 500 * 500, 2 * 500)
        );
    }
}
