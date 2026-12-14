//! Dense LU on cuSOLVER and cuBLAS, for the `cuda` backend.
//!
//! The same design as the `cuda-oxide` backend ([`crate::linear_solver::cuda_oxide::lu`]), and
//! the same library calls (`crate::cuda_common`):
//!
//! Small matrices with many batch lanes go through cuBLAS's batched LU
//! (`getrfBatched`/`getrsBatched`), which factorises or solves every lane in one launch. Large
//! matrices use the per-lane cuSOLVER loop, whose blocked factorisation is faster when there is
//! more work per lane. In both cases the factorisation of one lane can serve several
//! right-hand-side lanes (grouped broadcast).

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_int;
use std::mem::MaybeUninit;

use cudarc::cusolver::sys::{
    cusolverDnCreate, cusolverDnDestroy, cusolverDnHandle_t, cusolverDnSetStream,
};
use cudarc::driver::CudaSlice;

use crate::context::broadcast_batch;
use crate::context::cuda::{copy_at, device_ptr};
use crate::cuda_common::{
    batched_factor, batched_solve, check, check_factor_info, getrf, getrf_batched,
    getrf_buffer_size, getrs, getrs_batched, lane_ptrs,
};
#[cfg(test)]
use crate::cuda_common::{BATCHED_MIN_SOLVE_LANES, BATCHED_SMALL_N};
use crate::vector::cuda::alloc_zeros;
use crate::{
    error::LaError, linear_solver_error, Context, CudaContext, CudaMat, CudaVec, LinearOp,
    LinearSolver, Matrix, ScalarCuda, Vector,
};

/// The right-hand-side pointer array for one lane count. `base` is the vector the array points
/// into now, or 0 before it is first filled.
struct XPtrs {
    base: u64,
    buf: CudaSlice<u64>,
}

pub struct CudaLU<T: ScalarCuda> {
    work: Option<CudaSlice<T>>,
    pivots: Option<CudaSlice<i32>>,
    /// cuSOLVER's per-lane `info` output.
    nfo: Option<CudaSlice<i32>>,
    matrix: Option<CudaMat<T>>,
    handle: cusolverDnHandle_t,
    linearisation_set: bool,
    /// One pointer per matrix lane, for the batched calls. Built in `set_sparsity`.
    a_ptrs: Option<CudaSlice<u64>>,
    /// [`Self::a_ptrs`] under grouped rhs broadcast.
    a_ptrs_bcast: RefCell<Option<(usize, CudaSlice<u64>)>>,
    /// One pointer per right-hand-side lane, one slot per lane count (lane counts can
    /// alternate with sensitivity solves).
    x_ptrs: RefCell<HashMap<usize, XPtrs>>,
    /// The pivots of [`Self::pivots`] repeated per right-hand-side lane, for grouped broadcast,
    /// keyed on that lane count.
    piv_bcast: RefCell<Option<(usize, CudaSlice<i32>)>>,
    /// Set by `set_linearisation`, cleared when [`Self::piv_bcast`] is filled again.
    piv_dirty: Cell<bool>,
}

impl<T: ScalarCuda> Default for CudaLU<T> {
    fn default() -> Self {
        let handle = {
            let mut handle = MaybeUninit::uninit();
            // SAFETY: `handle` is a valid out-pointer.
            check(
                unsafe { cusolverDnCreate(handle.as_mut_ptr()) },
                "cusolverDnCreate",
            );
            // SAFETY: `check` panics unless `cusolverDnCreate` succeeded, so it wrote the handle.
            unsafe { handle.assume_init() }
        };
        Self {
            matrix: None,
            work: None,
            pivots: None,
            nfo: None,
            handle,
            linearisation_set: false,
            a_ptrs: None,
            a_ptrs_bcast: RefCell::new(None),
            x_ptrs: RefCell::new(HashMap::new()),
            piv_bcast: RefCell::new(None),
            piv_dirty: Cell::new(true),
        }
    }
}

impl<T: ScalarCuda> Drop for CudaLU<T> {
    fn drop(&mut self) {
        // SAFETY: created in `Default::default` and not used again.
        unsafe {
            cusolverDnDestroy(self.handle);
        }
    }
}

impl<T: ScalarCuda> CudaLU<T> {
    /// Points cuSOLVER at the stream of the context, so its work is ordered against the kernel
    /// launches.
    fn bind_stream(&self, ctx: &CudaContext) {
        ctx.stream
            .context()
            .bind_to_thread()
            .expect("Failed to bind CUDA context");
        // SAFETY: the handle is live and the stream belongs to this context.
        unsafe {
            check(
                cusolverDnSetStream(self.handle, ctx.stream.cu_stream() as _),
                "cusolverDnSetStream",
            );
        }
    }

    /// Device array of `nbatch` pointers into the factorised matrix, one per right-hand-side
    /// lane.
    fn solve_a_ptrs(
        &self,
        ctx: &CudaContext,
        lane_elems: usize,
        lu_nbatch: usize,
        nbatch: usize,
    ) -> u64 {
        if lu_nbatch == nbatch {
            return device_ptr(self.a_ptrs.as_ref().expect("Pointers not set"));
        }
        let base = device_ptr(&self.matrix.as_ref().unwrap().data);
        let mut cache = self.a_ptrs_bcast.borrow_mut();
        if cache.as_ref().is_none_or(|(n, _)| *n != nbatch) {
            let ptrs = lane_ptrs::<T>(base, lane_elems, lu_nbatch, nbatch);
            let buf = ctx
                .stream
                .clone_htod(&ptrs)
                .expect("Failed to allocate matrix pointers");
            *cache = Some((nbatch, buf));
        }
        device_ptr(&cache.as_ref().unwrap().1)
    }

    /// Device array of `nbatch` pointers into `x`, one per lane.
    fn solve_x_ptrs(
        &self,
        ctx: &CudaContext,
        x: &CudaVec<T>,
        nstates: usize,
        nbatch: usize,
    ) -> u64 {
        let base = device_ptr(&x.data);
        let mut slots = self.x_ptrs.borrow_mut();
        let slot = slots.entry(nbatch).or_insert_with(|| XPtrs {
            base: 0,
            buf: ctx
                .stream
                .alloc_zeros(nbatch)
                .expect("Failed to allocate rhs pointers"),
        });
        if slot.base != base {
            let ptrs = lane_ptrs::<T>(base, nstates, nbatch, nbatch);
            ctx.stream
                .memcpy_htod(&ptrs, &mut slot.buf)
                .expect("Failed to fill rhs pointers");
            slot.base = base;
        }
        device_ptr(&slot.buf)
    }

    /// Pivots laid out per right-hand-side lane, as `getrsBatched` indexes them.
    ///
    /// `devIpiv` is one contiguous array indexed by lane *position*, not a pointer array, so a
    /// factorisation shared by several lanes needs its pivots repeated.
    fn solve_pivots(
        &self,
        ctx: &CudaContext,
        nrows: usize,
        lu_nbatch: usize,
        nbatch: usize,
    ) -> u64 {
        let pivots = self.pivots.as_ref().expect("Pivots not set");
        if lu_nbatch == nbatch {
            return device_ptr(pivots);
        }
        let mut cache = self.piv_bcast.borrow_mut();
        let stale = self.piv_dirty.get() || cache.as_ref().is_none_or(|(n, _)| *n != nbatch);
        if stale {
            let buf = match cache.take() {
                Some((n, buf)) if n == nbatch => buf,
                _ => ctx
                    .stream
                    .alloc_zeros(nrows * nbatch)
                    .expect("Failed to allocate pivots"),
            };
            for b in 0..nbatch {
                let lu_b = broadcast_batch(b, lu_nbatch, nbatch);
                copy_at(&ctx.stream, &buf, b * nrows, pivots, lu_b * nrows, nrows)
                    .expect("Failed to copy pivots");
            }
            *cache = Some((nbatch, buf));
            self.piv_dirty.set(false);
        }
        device_ptr(&cache.as_ref().unwrap().1)
    }

    fn solve_impl(&self, x: &mut CudaVec<T>, transpose: bool) -> Result<(), LaError> {
        let matrix = if let Some(ref matrix) = self.matrix {
            if matrix.nrows() != matrix.ncols() {
                Err(linear_solver_error!(LinearSolverMatrixNotSquare))?;
            }
            matrix
        } else {
            Err(linear_solver_error!(LinearSolverNotSetup))?
        };
        if !self.linearisation_set {
            Err(linear_solver_error!(LinearSolverNotSetup))?;
        }
        let ctx = x.context.clone();
        let nbatch = ctx.nbatch();
        let lu_nbatch = matrix.context().nbatch();
        ctx.assert_broadcastable_into(lu_nbatch, "lu_solve");
        let nrows = matrix.nrows();
        let ncols = matrix.ncols();
        let x_nstates = x.len();
        if x_nstates != nrows {
            Err(linear_solver_error!(LinearSolverMatrixVectorNotCompatible))?;
        }

        let n = c_int::try_from(nrows).unwrap();
        let lda = n;
        let nrhs = 1;

        if batched_solve(nrows, nbatch) {
            let a_ptrs = self.solve_a_ptrs(&ctx, nrows * ncols, lu_nbatch, nbatch);
            let piv = self.solve_pivots(&ctx, nrows, lu_nbatch, nbatch);
            let x_ptrs = self.solve_x_ptrs(&ctx, x, x_nstates, nbatch);
            let mut info = 0;
            ctx.with_blas(|handle| {
                // SAFETY: both pointer arrays hold `nbatch` lane pointers in this context, and
                // the pivots `nbatch` blocks of `nrows`.
                unsafe {
                    getrs_batched::<T>(
                        handle,
                        n,
                        transpose,
                        nrhs,
                        a_ptrs,
                        lda,
                        piv as *const c_int,
                        x_ptrs,
                        n,
                        &mut info,
                        c_int::try_from(nbatch).unwrap(),
                    )
                    .result()
                    .expect("Failed to launch getrsBatched");
                }
            });
            assert_eq!(info, 0, "getrsBatched rejected parameter {}", -info);
            return Ok(());
        }

        self.bind_stream(&ctx);
        let a = device_ptr(&matrix.data) as *const T;
        let piv = device_ptr(self.pivots.as_ref().unwrap()) as *const i32;
        let info = device_ptr(self.nfo.as_ref().expect("Info not set")) as *mut i32;
        let xp = device_ptr(&x.data) as *mut T;
        for b in 0..nbatch {
            // one factorization can serve several right-hand side batches
            let lu_b = broadcast_batch(b, lu_nbatch, nbatch);
            // SAFETY: as in `set_linearisation`; `lu_b < lu_nbatch` by `broadcast_batch`, and
            // `b < nbatch`, which is the lane count of `x`.
            unsafe {
                check(
                    getrs(
                        self.handle,
                        n,
                        transpose,
                        nrhs,
                        a.wrapping_add(lu_b * nrows * ncols),
                        lda,
                        piv.wrapping_add(lu_b * nrows),
                        xp.wrapping_add(b * x_nstates),
                        n,
                        info.wrapping_add(lu_b),
                    ),
                    "getrs",
                );
            }
        }
        Ok(())
    }
}

impl<T: ScalarCuda> LinearSolver<CudaMat<T>> for CudaLU<T> {
    fn set_sparsity<C: LinearOp<T = T, V = CudaVec<T>, M = CudaMat<T>, C = CudaContext>>(
        &mut self,
        op: &C,
    ) {
        let nrows = op.nrows();
        let ncols = op.ncols();
        let ctx = op.context().clone();
        let nbatch = ctx.nbatch();
        let matrix = CudaMat::new_from_sparsity(nrows, ncols, op.sparsity(), ctx.clone());
        self.matrix = Some(matrix);
        self.bind_stream(&ctx);

        let m = c_int::try_from(nrows).unwrap();
        let n = c_int::try_from(ncols).unwrap();
        let lda = m;
        let mut lwork = 0;
        let a = device_ptr(&self.matrix.as_ref().unwrap().data);
        // SAFETY: `a` addresses `nrows * ncols * nbatch` `T`s in this context, so it is a valid
        // `lda`-by-`n` matrix; `lwork` is a valid out-pointer.
        unsafe {
            check(
                getrf_buffer_size::<T>(self.handle, m, n, a, lda, &mut lwork),
                "getrf_bufferSize",
            );
        }

        self.work = Some(alloc_zeros(&ctx, lwork as usize));
        self.pivots = Some(
            ctx.stream
                .alloc_zeros(nrows * nbatch)
                .expect("Failed to allocate pivots"),
        );
        self.nfo = Some(
            ctx.stream
                .alloc_zeros(nbatch)
                .expect("Failed to allocate info"),
        );
        let ptrs = lane_ptrs::<T>(a, nrows * ncols, nbatch, nbatch);
        self.a_ptrs = Some(
            ctx.stream
                .clone_htod(&ptrs)
                .expect("Failed to allocate matrix pointers"),
        );
        *self.a_ptrs_bcast.borrow_mut() = None;
        self.x_ptrs.borrow_mut().clear();
        *self.piv_bcast.borrow_mut() = None;
        self.piv_dirty.set(true);
        self.linearisation_set = false;
    }

    fn set_linearisation<C: LinearOp<T = T, V = CudaVec<T>, M = CudaMat<T>, C = CudaContext>>(
        &mut self,
        op: &C,
    ) -> Result<(), LaError> {
        op.matrix_inplace(self.matrix.as_mut().expect("Matrix not set"));
        let matrix = self.matrix.as_ref().unwrap();
        let ctx = op.context();
        let nbatch = ctx.nbatch();
        let nrows = matrix.nrows();
        let ncols = matrix.ncols();
        self.linearisation_set = false;
        self.bind_stream(ctx);

        let m = c_int::try_from(nrows).unwrap();
        let n = c_int::try_from(ncols).unwrap();
        let lda = m;
        let a = device_ptr(&matrix.data) as *mut T;
        let ws = device_ptr(self.work.as_ref().expect("Work space not set")) as *mut T;
        let piv = device_ptr(self.pivots.as_ref().expect("Pivots not set")) as *mut i32;
        let info = device_ptr(self.nfo.as_ref().expect("Info not set")) as *mut i32;

        if nrows == ncols && batched_factor(nrows, nbatch) {
            let a_ptrs = device_ptr(self.a_ptrs.as_ref().expect("Pointers not set"));
            ctx.with_blas(|handle| {
                // SAFETY: `a_ptrs` holds the `nbatch` lane pointers of the matrix, the pivots
                // `nbatch` blocks of `nrows` and the info array `nbatch` entries, all in this
                // context.
                unsafe {
                    getrf_batched::<T>(
                        handle,
                        n,
                        a_ptrs,
                        lda,
                        piv,
                        info,
                        c_int::try_from(nbatch).unwrap(),
                    )
                    .result()
                    .expect("Failed to launch getrfBatched");
                }
            });
        } else {
            for b in 0..nbatch {
                // SAFETY: lane `b` of each buffer is in bounds: the matrix holds `nbatch` blocks
                // of `nrows * ncols`, the pivots `nbatch` blocks of `nrows`, and the info array
                // `nbatch` entries. The workspace is shared because the factorisations run in
                // sequence on one stream.
                unsafe {
                    check(
                        getrf(
                            self.handle,
                            m,
                            n,
                            a.wrapping_add(b * nrows * ncols),
                            lda,
                            ws,
                            piv.wrapping_add(b * nrows),
                            info.wrapping_add(b),
                        ),
                        "getrf",
                    );
                }
            }
        }
        self.piv_dirty.set(true);
        let nfo = ctx
            .stream
            .clone_dtoh(self.nfo.as_ref().unwrap())
            .expect("Failed to copy info");
        check_factor_info(&nfo)?;
        self.linearisation_set = true;
        Ok(())
    }

    fn solve_in_place(&self, x: &mut CudaVec<T>) -> Result<(), LaError> {
        self.solve_impl(x, false)
    }

    fn solve_transpose_in_place(&self, x: &mut CudaVec<T>) -> Result<(), LaError> {
        self.solve_impl(x, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_solver::tests::{batched_diagonal_op, diagonal_op_n};

    crate::linear_solver::generate_lu_tests!(
        f64,
        CudaMat<f64>,
        CudaLU<f64>,
        CudaContext::default().with_nbatch(2)
    );
    crate::linear_solver::generate_lu_tests!(
        f32,
        CudaMat<f32>,
        CudaLU<f32>,
        CudaContext::default().with_nbatch(2)
    );

    fn fv<T: ScalarCuda>(xs: &[f64]) -> Vec<T> {
        xs.iter().map(|&x| T::from_f64(x).unwrap()).collect()
    }

    /// The batched path with as many right-hand-side lanes as factorisations.
    fn batched_lu<T: ScalarCuda>() {
        let ctx = CudaContext::default().with_nbatch(4);
        let op = batched_diagonal_op::<CudaMat<T>>(&[2.0, 4.0, 5.0, 8.0], ctx.clone());
        let mut s = CudaLU::<T>::default();
        s.set_sparsity(&op);
        s.set_linearisation(&op).unwrap();
        let rhs: Vec<f64> = (1..=8).map(|i| i as f64).collect();
        let b = CudaVec::from_vec(fv(&rhs), ctx.clone());
        let x = s.solve(&b).unwrap();
        let expected = CudaVec::from_vec(fv(&[0.5, 1.0, 0.75, 1.0, 1.0, 1.2, 0.875, 1.0]), ctx);
        x.assert_eq_eps(&expected, 100.0);
    }

    #[test]
    fn test_batched_lu() {
        batched_lu::<f64>();
    }

    #[test]
    fn test_batched_lu_f32() {
        batched_lu::<f32>();
    }

    /// cuSOLVER factorises (one lane, `n` past the small-n cut) and cuBLAS solves the broadcast
    /// right-hand sides: the two write the same LAPACK factorisation and pivots.
    fn cusolver_factor_batched_solve<T: ScalarCuda>() {
        let n = BATCHED_SMALL_N + 4;
        let op = diagonal_op_n::<CudaMat<T>>(n, 2.0, CudaContext::default());
        let mut s = CudaLU::<T>::default();
        s.set_sparsity(&op);
        s.set_linearisation(&op).unwrap();
        let wide = CudaContext::default().with_nbatch(BATCHED_MIN_SOLVE_LANES);
        let b = CudaVec::from_element(n, T::from_f64(4.0).unwrap(), wide.clone());
        let x = s.solve(&b).unwrap();
        x.assert_eq_eps(
            &CudaVec::from_element(n, T::from_f64(2.0).unwrap(), wide),
            100.0,
        );
    }

    #[test]
    fn test_cusolver_factor_batched_solve() {
        cusolver_factor_batched_solve::<f64>();
    }

    #[test]
    fn test_cusolver_factor_batched_solve_f32() {
        cusolver_factor_batched_solve::<f32>();
    }

    /// The per-lane `getrs` path (`n` past the small-n cut, fewer lanes than the batched solve
    /// needs) in both directions, for a tridiagonal `A` whose zero (0, 0) entry forces a pivot.
    /// Two right-hand-side lanes broadcast over the one factorisation.
    fn getrs_transpose<T: ScalarCuda>() {
        let n = BATCHED_SMALL_N + 4;
        let nlanes = 2;
        assert!(!batched_solve(n, nlanes));
        let a = |i: usize, j: usize| match (i, j) {
            (0, 0) => 0.0,
            _ if i == j => 4.0,
            _ if j == i + 1 => 1.0,
            _ if i == j + 1 => 2.0,
            _ => 0.0,
        };
        let indices: Vec<_> = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .filter(|&(i, j)| i.abs_diff(j) <= 1)
            .collect();
        let values: Vec<f64> = indices.iter().map(|&(i, j)| a(i, j)).collect();
        let matrix =
            CudaMat::<T>::try_from_triplets(n, n, indices, fv(&values), CudaContext::default())
                .unwrap();
        let op = crate::linear_solver::tests::DiagonalOp { matrix };
        let mut s = CudaLU::<T>::default();
        s.set_sparsity(&op);
        s.set_linearisation(&op).unwrap();

        let x: Vec<f64> = (1..=n).map(|i| i as f64).collect();
        let mul = |transpose: bool| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| if transpose { a(j, i) } else { a(i, j) } * x[j])
                        .sum()
                })
                .collect()
        };
        let lanes = |v: &[f64]| v.repeat(nlanes);
        let wide = CudaContext::default().with_nbatch(nlanes);
        let expected = CudaVec::from_vec(fv(&lanes(&x)), wide.clone());

        let mut b = CudaVec::from_vec(fv(&lanes(&mul(false))), wide.clone());
        s.solve_in_place(&mut b).unwrap();
        b.assert_eq_eps(&expected, 100.0);

        let mut b = CudaVec::from_vec(fv(&lanes(&mul(true))), wide);
        s.solve_transpose_in_place(&mut b).unwrap();
        b.assert_eq_eps(&expected, 100.0);
    }

    #[test]
    fn test_getrs_transpose() {
        getrs_transpose::<f64>();
    }

    #[test]
    fn test_getrs_transpose_f32() {
        getrs_transpose::<f32>();
    }
}
