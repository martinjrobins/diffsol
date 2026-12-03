//! Dense matrices for the `cuda` backend.
//!
//! Column-major, `nrows * ncols` elements per batch, whole batches contiguous:
//!
//! ```text
//! Device memory: [b0(all), b1(all), ..., bN(all)]
//! ```
//!
//! Because the elements of a batch are contiguous, most matrix operations are the vector
//! kernels over `nrows * ncols` elements, and a single column is a window that starts at
//! `j * nrows`, so `set_column`, `column`, `column_mut` and `add_column_to_vector` need no
//! matrix kernel. The same design as the `cuda-oxide` backend ([`crate::matrix::cuda_oxide`]).

use std::ops::{Add, AddAssign, Mul, MulAssign, Sub, SubAssign};

use cudarc::cublas::sys as cublas;
use cudarc::driver::CudaSlice;

use crate::context::cuda::{copy_at, device_ptr, launch, read_at, write_at};
use crate::cuda_common::{flat_count, with_blas, GemvPlan};
use crate::vector::cuda::{
    alloc_lanes, alloc_zeros, launch_assign, launch_axpy, launch_fill, launch_indexed,
    launch_mul_assign_scalar, launch_mul_scalar, AssignOp, Operand, OperandMut,
};
use crate::{
    error::LaError, linear_solver::cuda::lu::CudaLU, matrix::default_solver::DefaultSolver,
    matrix_error, Context, CudaContext, CudaVec, CudaVecMut, CudaVecRef, IndexType, MatrixCommon,
    ScalarCuda, Scale, Vector, VectorIndex,
};

use super::{
    sparsity::{Dense, DenseRef},
    DenseMatrix, Matrix, MAX_SMALL_COLS,
};

/// Dense matrix in GPU memory. See the module docs for the layout.
#[derive(Debug)]
pub struct CudaMat<T: ScalarCuda> {
    pub(crate) data: CudaSlice<T>,
    pub(crate) context: CudaContext,
    nrows: IndexType,
    ncols: IndexType,
}

/// Coefficients passed to a kernel by value. Mirrors `SmallCols<T>` in
/// `src/cuda_kernels/matrix.cuh`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SmallCols<T> {
    w: [T; MAX_SMALL_COLS],
}

/// A small column-major square block passed to a kernel by value. Mirrors `SmallColsSq<T>` in
/// `src/cuda_kernels/matrix.cuh`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SmallColsSq<T> {
    m: [T; MAX_SMALL_COLS * MAX_SMALL_COLS],
}

impl<T: ScalarCuda> SmallCols<T> {
    /// `w` followed by zeros. Panics if `w` has more than `MAX_SMALL_COLS` entries.
    fn from_slice(w: &[T]) -> Self {
        let mut ret = Self {
            w: [T::zero(); MAX_SMALL_COLS],
        };
        ret.w[..w.len()].copy_from_slice(w);
        ret
    }
}

impl<T: ScalarCuda> SmallColsSq<T> {
    /// `m` followed by zeros. Panics if `m` has more than `MAX_SMALL_COLS²` entries.
    fn from_slice(m: &[T]) -> Self {
        let mut ret = Self {
            m: [T::zero(); MAX_SMALL_COLS * MAX_SMALL_COLS],
        };
        ret.m[..m.len()].copy_from_slice(m);
        ret
    }
}

impl<T: ScalarCuda> Clone for CudaMat<T> {
    fn clone(&self) -> Self {
        // SAFETY: the copy below writes every element before any read.
        let data = unsafe { self.context.stream.alloc::<T>(self.data.len()) }
            .expect("Failed to allocate device memory");
        copy_at(
            &self.context.stream,
            &data,
            0,
            &self.data,
            0,
            self.data.len(),
        )
        .expect("Failed to copy device to device");
        Self {
            data,
            context: self.context.clone(),
            nrows: self.nrows,
            ncols: self.ncols,
        }
    }
}

impl CudaContext {
    /// Runs `f` with this thread's cuBLAS handle for this device, bound to the context's stream
    /// so the cuBLAS work is ordered against the kernel launches.
    pub(crate) fn with_blas<R>(&self, f: impl FnOnce(cublas::cublasHandle_t) -> R) -> R {
        self.stream
            .context()
            .bind_to_thread()
            .expect("Failed to bind CUDA context");
        with_blas(
            self.stream.context().ordinal(),
            self.stream.cu_stream() as cublas::cudaStream_t,
            f,
        )
    }
}

impl<T: ScalarCuda> CudaMat<T> {
    pub fn nrows(&self) -> IndexType {
        self.nrows
    }
    pub fn ncols(&self) -> IndexType {
        self.ncols
    }
    /// Elements in one batch.
    fn batch_len(&self) -> IndexType {
        self.nrows * self.ncols
    }
    /// The whole matrix as a launch source: `nrows * ncols` elements per batch.
    pub(crate) fn operand(&self) -> Operand<'_, T> {
        let n = self.batch_len();
        Operand::new(&self.data, 0, n, n, self.context.nbatch())
    }
    /// The whole matrix as a launch destination.
    pub(crate) fn operand_mut(&mut self) -> OperandMut<'_, T> {
        let (n, nbatch) = (self.batch_len(), self.context.nbatch());
        OperandMut::new(&mut self.data, 0, n, n, nbatch)
    }
    /// Columns `start..start + ncols` of every batch, as a launch source of `ncols * nrows`
    /// elements that starts at that column.
    fn cols_operand(&self, start: IndexType, ncols: IndexType) -> Operand<'_, T> {
        Operand::new(
            &self.data,
            start * self.nrows,
            self.batch_len(),
            ncols * self.nrows,
            self.context.nbatch(),
        )
    }
    /// [`Self::cols_operand`] as a launch destination.
    fn cols_operand_mut(&mut self, start: IndexType, ncols: IndexType) -> OperandMut<'_, T> {
        let (offset, stride) = (start * self.nrows, self.batch_len());
        let (nstates, nbatch) = (ncols * self.nrows, self.context.nbatch());
        OperandMut::new(&mut self.data, offset, stride, nstates, nbatch)
    }
    fn col_major_index(&self, i: IndexType, j: IndexType) -> IndexType {
        i + j * self.nrows
    }
    fn get_index_impl(&self, i: IndexType, j: IndexType) -> T {
        let mut out = [T::zero()];
        read_at(
            &self.context.stream,
            &self.data,
            self.col_major_index(i, j),
            &mut out,
        )
        .expect("Failed to copy data from device to host");
        out[0]
    }
    fn set_index_impl(&mut self, i: IndexType, j: IndexType, value: T) {
        let index = self.col_major_index(i, j);
        write_at(&self.context.stream, &self.data, index, &[value])
            .expect("Failed to copy data from host to device");
    }
    fn diagonal(&self) -> CudaVec<T> {
        assert_eq!(
            self.nrows, self.ncols,
            "Matrix must be square to get diagonal"
        );
        let ctx = self.context.clone();
        let nbatch = ctx.nbatch();
        let n = self.nrows;
        // SAFETY: `mat_get_diagonal` writes every element.
        let data = unsafe { alloc_lanes::<T>(&ctx, n) };
        let mut diag = CudaVec {
            data,
            context: ctx.clone(),
        };
        let mat = self.operand();
        let dest = diag.operand_mut();
        let total = flat_count(n, nbatch);
        launch!(ctx, &ctx.k::<T>().mat_get_diagonal, CudaContext::grid_1d(total);
            dest.ptr, mat.ptr, total, n as u32, mat.stride, mat.nbatch, nbatch as u32);
        diag
    }
}

impl<T: ScalarCuda> DefaultSolver for CudaMat<T> {
    type LS = CudaLU<T>;
}

impl<T: ScalarCuda> MatrixCommon for CudaMat<T> {
    type T = T;
    type V = CudaVec<T>;
    type C = CudaContext;
    type Inner = CudaSlice<T>;

    fn nrows(&self) -> IndexType {
        self.nrows
    }
    fn ncols(&self) -> IndexType {
        self.ncols
    }
    fn inner(&self) -> &Self::Inner {
        &self.data
    }
}

// ============================================================
// Operators. A matrix batch is contiguous, so these are the vector kernels over
// `nrows * ncols` elements.
// ============================================================

impl<T: ScalarCuda> Mul<Scale<T>> for CudaMat<T> {
    type Output = CudaMat<T>;
    fn mul(mut self, rhs: Scale<T>) -> Self::Output {
        let ctx = self.context.clone();
        let n = self.batch_len();
        let dest = self.operand_mut();
        launch_mul_assign_scalar(&ctx, dest, n, rhs.value());
        self
    }
}

impl<T: ScalarCuda> Mul<Scale<T>> for &CudaMat<T> {
    type Output = CudaMat<T>;
    fn mul(self, rhs: Scale<T>) -> Self::Output {
        let ctx = self.context.clone();
        let n = self.batch_len();
        // SAFETY: `launch_mul_scalar` writes every element.
        let data = unsafe { alloc_lanes::<T>(&ctx, n) };
        let mut ret = CudaMat {
            data,
            context: ctx.clone(),
            nrows: self.nrows,
            ncols: self.ncols,
        };
        let src = self.operand();
        let dest = ret.operand_mut();
        launch_mul_scalar(&ctx, dest, n, &src, rhs.value());
        ret
    }
}

macro_rules! impl_mat_assign {
    ($Op:ident, $method:ident, $op:expr, $label:expr) => {
        impl<T: ScalarCuda> $Op<&CudaMat<T>> for CudaMat<T> {
            fn $method(&mut self, rhs: &CudaMat<T>) {
                let ctx = self.context.clone();
                // `self` is the destination, so `rhs` broadcasts into it
                ctx.assert_broadcastable_into(rhs.context.nbatch(), $label);
                let n = self.batch_len();
                let src = rhs.operand();
                let dest = self.operand_mut();
                launch_assign(&ctx, $op, dest, n, &src);
            }
        }
    };
}

impl_mat_assign!(AddAssign, add_assign, AssignOp::Add, "add_assign");
impl_mat_assign!(SubAssign, sub_assign, AssignOp::Sub, "sub_assign");

impl<T: ScalarCuda> Add<&CudaMat<T>> for CudaMat<T> {
    type Output = CudaMat<T>;
    fn add(mut self, rhs: &CudaMat<T>) -> Self::Output {
        AddAssign::add_assign(&mut self, rhs);
        self
    }
}

impl<T: ScalarCuda> Sub<&CudaMat<T>> for CudaMat<T> {
    type Output = CudaMat<T>;
    fn sub(mut self, rhs: &CudaMat<T>) -> Self::Output {
        SubAssign::sub_assign(&mut self, rhs);
        self
    }
}

// ============================================================
// DenseMatrix
// ============================================================

impl<T: ScalarCuda> DenseMatrix for CudaMat<T> {
    fn resize_cols(&mut self, new_ncols: IndexType) {
        if new_ncols == self.ncols {
            return;
        }
        let nbatch = self.context.nbatch();
        let nrows = self.nrows;
        let old_ncols = self.ncols;
        let cols_to_copy = old_ncols.min(new_ncols);
        let old_batch_elems = nrows * old_ncols;
        let new_batch_elems = nrows * new_ncols;
        // zeroed, so the columns after `cols_to_copy` need no separate memset
        let new_data = alloc_zeros::<T>(&self.context, new_batch_elems * nbatch);
        let elements_per_batch = nrows * cols_to_copy;
        if elements_per_batch > 0 {
            for b in 0..nbatch {
                copy_at(
                    &self.context.stream,
                    &new_data,
                    b * new_batch_elems,
                    &self.data,
                    b * old_batch_elems,
                    elements_per_batch,
                )
                .expect("Failed to copy data during resize_cols");
            }
        }
        self.data = new_data;
        self.ncols = new_ncols;
    }

    fn from_vec(nrows: IndexType, ncols: IndexType, data: Vec<Self::T>, ctx: Self::C) -> Self {
        assert_eq!(data.len(), nrows * ncols * ctx.nbatch());
        let device_data = ctx
            .stream
            .clone_htod(&data)
            .expect("Failed to copy host to device");
        Self {
            nrows,
            ncols,
            data: device_data,
            context: ctx,
        }
    }

    fn get_index(&self, i: IndexType, j: IndexType) -> Self::T {
        assert_eq!(
            self.context.nbatch(),
            1,
            "get_index not supported for batched matrices"
        );
        self.get_index_impl(i, j)
    }

    fn set_index(&mut self, i: IndexType, j: IndexType, value: Self::T) {
        assert_eq!(
            self.context.nbatch(),
            1,
            "set_index not supported for batched matrices"
        );
        self.set_index_impl(i, j, value);
    }

    fn set_index_batch(&mut self, batch: IndexType, i: IndexType, j: IndexType, value: Self::T) {
        // batches are contiguous blocks of `ncols` columns, so column `j` of batch `batch` is
        // physical column `batch * ncols + j` (see `Matrix::zeros`)
        let j = batch * self.ncols + j;
        self.set_index_impl(i, j, value);
    }

    fn column(&self, i: usize) -> <Self::V as Vector>::View<'_> {
        CudaVecRef {
            data: &self.data,
            context: self.context.clone(),
            nstates: self.nrows,
            stride: self.batch_len(),
            col_offset: i * self.nrows,
        }
    }

    fn column_mut(&mut self, i: usize) -> <Self::V as Vector>::ViewMut<'_> {
        let context = self.context.clone();
        let nrows = self.nrows;
        let stride = self.batch_len();
        CudaVecMut {
            data: &mut self.data,
            context,
            nstates: nrows,
            stride,
            col_offset: i * nrows,
        }
    }

    fn mul_cols_by(&mut self, ncols: IndexType, rhs: &[Self::T]) {
        assert!(
            ncols <= self.ncols,
            "mul_cols_by: column range out of bounds"
        );
        assert_eq!(
            rhs.len(),
            ncols * ncols,
            "mul_cols_by: rhs must hold ncols * ncols values"
        );
        assert!(
            ncols <= MAX_SMALL_COLS,
            "mul_cols_by: ncols exceeds MAX_SMALL_COLS"
        );
        let nrows = self.nrows;
        let nbatch = self.context.nbatch();
        if ncols == 0 || nrows == 0 || nbatch == 0 {
            return;
        }
        let ctx = self.context.clone();
        let kernel_rhs = SmallColsSq::from_slice(rhs);
        let dest = self.operand_mut();
        let n = flat_count(nrows, nbatch);
        launch!(ctx, &ctx.k::<T>().mul_cols_by, CudaContext::grid_1d(n);
            dest.ptr, kernel_rhs, n, ncols as u32, nrows as u32, dest.stride);
    }

    fn update_backward_diff(&mut self, order: IndexType, d: &Self::V) {
        assert!(order + 2 < self.ncols, "order out of bounds");
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(d.context.nbatch(), "update_backward_diff");
        let nrows = self.nrows;
        let nbatch = ctx.nbatch();
        if nrows == 0 {
            return;
        }
        let src = d.operand();
        let dest = self.operand_mut();
        let n = flat_count(nrows, nbatch);
        launch!(ctx, &ctx.k::<T>().backward_diff_update, CudaContext::grid_1d(n);
            dest.ptr, src.ptr, order as u32, n, nrows as u32, dest.stride, src.stride,
            src.nbatch, nbatch as u32);
    }

    fn gemv_cols(
        &self,
        start: IndexType,
        end: IndexType,
        alpha: Self::T,
        x: &[Self::T],
        beta: Self::T,
        y: &mut Self::V,
    ) {
        assert!(start <= end, "gemv_cols: column range start > end");
        assert!(end <= self.ncols, "gemv_cols: column range out of bounds");
        let nc = end - start;
        assert!(
            nc <= MAX_SMALL_COLS,
            "gemv_cols: column range exceeds MAX_SMALL_COLS"
        );
        assert!(
            x.len() >= nc,
            "gemv_cols: x must hold at least end - start values"
        );
        y.context
            .assert_broadcastable_into(self.context.nbatch(), "gemv_cols");
        // an empty column range contributes nothing, so y = beta * y
        if nc == 0 {
            if beta == T::zero() {
                y.fill(T::zero());
            } else if beta != T::one() {
                y.mul_assign(Scale(beta));
            }
            return;
        }
        let nrows = self.nrows;
        if nrows == 0 {
            return;
        }
        let ctx = self.context.clone();
        let y_nbatch = y.context.nbatch();
        let weights = SmallCols::from_slice(&x[..nc]);
        // the start of the column range is in the window, so the kernel indexes from column 0
        let mat = self.cols_operand(start, nc);
        let dest = y.operand_mut();
        let y_nstates = dest.stride;
        let n = flat_count(y_nstates as usize, dest.nbatch as usize);
        launch!(ctx, &ctx.k::<T>().gemv_cols, CudaContext::grid_1d(n);
            dest.ptr, mat.ptr, weights, nc as u32, alpha, beta, n, y_nstates, nrows as u32,
            mat.stride, mat.nbatch, y_nbatch as u32);
    }

    fn ger_cols(
        &mut self,
        start: IndexType,
        end: IndexType,
        alpha: Self::T,
        x: &[Self::T],
        y: &Self::V,
    ) {
        assert!(start <= end, "ger_cols: column range start > end");
        assert!(end <= self.ncols, "ger_cols: column range out of bounds");
        let nc = end - start;
        assert!(
            nc <= MAX_SMALL_COLS,
            "ger_cols: column range exceeds MAX_SMALL_COLS"
        );
        assert!(
            x.len() >= nc,
            "ger_cols: x must hold at least end - start values"
        );
        self.context
            .assert_broadcastable_into(y.context.nbatch(), "ger_cols");
        let nrows = self.nrows;
        let nbatch = self.context.nbatch();
        if nc == 0 || nrows == 0 {
            return;
        }
        let ctx = self.context.clone();
        let weights = SmallCols::from_slice(&x[..nc]);
        let src = y.operand();
        // the start of the column range is in the window, so the kernel indexes from column 0
        let dest = self.cols_operand_mut(start, nc);
        let n = flat_count(nrows, nbatch);
        launch!(ctx, &ctx.k::<T>().ger_cols, CudaContext::grid_1d(n);
            dest.ptr, src.ptr, weights, nc as u32, alpha, n, nrows as u32, dest.stride,
            src.stride, src.nbatch, nbatch as u32);
    }

    fn fill(&mut self, value: Self::T) {
        // batches are contiguous, so the whole matrix is one fill over `nrows * ncols` elements
        // per batch
        let ctx = self.context.clone();
        let nstates = self.batch_len();
        launch_fill(&ctx, self.operand_mut(), nstates, value);
    }
}

// ============================================================
// Matrix
// ============================================================

impl<T: ScalarCuda> Matrix for CudaMat<T> {
    type Sparsity = Dense<Self>;
    type SparsityRef<'a> = DenseRef<'a, Self>;

    fn sparsity(&self) -> Option<Self::SparsityRef<'_>> {
        None
    }
    fn context(&self) -> &Self::C {
        &self.context
    }
    fn inner_mut(&mut self) -> &mut Self::Inner {
        &mut self.data
    }

    fn zeros(nrows: IndexType, ncols: IndexType, ctx: Self::C) -> Self {
        let data = alloc_zeros(&ctx, nrows * ncols * ctx.nbatch());
        Self {
            data,
            context: ctx,
            nrows,
            ncols,
        }
    }

    fn new_from_sparsity(
        nrows: IndexType,
        ncols: IndexType,
        _sparsity: Option<Self::Sparsity>,
        ctx: Self::C,
    ) -> Self {
        Self::zeros(nrows, ncols, ctx)
    }

    fn copy_from(&mut self, other: &Self) {
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(other.context.nbatch(), "copy_from");
        let n = self.batch_len();
        let src = other.operand();
        let dest = self.operand_mut();
        launch_assign(&ctx, AssignOp::Copy, dest, n, &src);
    }

    fn gather(&mut self, other: &Self, indices: &<Self::V as Vector>::Index) {
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(other.context.nbatch(), "gather");
        let src = other.operand();
        launch_indexed(
            &ctx,
            &ctx.k::<T>().vec_gather,
            self.operand_mut(),
            &src,
            indices,
        );
    }

    fn set_data_with_indices(
        &mut self,
        dst_indices: &<Self::V as Vector>::Index,
        src_indices: &<Self::V as Vector>::Index,
        data: &Self::V,
    ) {
        assert_eq!(
            dst_indices.len(),
            src_indices.len(),
            "Destination and source indices must have the same length"
        );
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(data.context.nbatch(), "set_data_with_indices");
        let nindices = dst_indices.len();
        if nindices == 0 {
            return;
        }
        let src = data.operand();
        let dest = self.operand_mut();
        let nindices_u32 = nindices as u32;
        let (nbatch_u32, dest_stride) = (dest.nbatch, dest.stride);
        let n = flat_count(nindices_u32 as usize, nbatch_u32 as usize);
        let (dst_idx, src_idx) = (device_ptr(&dst_indices.data), device_ptr(&src_indices.data));
        launch!(ctx, &ctx.k::<T>().mat_set_data_with_indices, CudaContext::grid_1d(n);
            dest.ptr, src.ptr, dst_idx, src_idx, n, nindices_u32, dest_stride, src.stride,
            src.nbatch, nbatch_u32);
    }

    fn add_column_to_vector(&self, j: IndexType, v: &mut Self::V) {
        let ctx = v.context.clone();
        // `v` is the destination, so it has the batch count of the launch and the matrix
        // broadcasts over it (as on the CPU backends)
        ctx.assert_broadcastable_into(self.context.nbatch(), "add_column_to_vector");
        let nrows = self.nrows;
        // column `j` as an operand is a window into the matrix, so this is a plain axpy
        let col = self.cols_operand(j, 1);
        let dest = v.operand_mut();
        launch_axpy(&ctx, dest, nrows, T::one(), &col, T::one());
    }

    fn add_columns_to_batched_vector(&self, v: &mut Self::V) {
        let nrows = self.nrows;
        let ncols = self.ncols;
        let nbatch = self.context.nbatch();
        assert_eq!(v.len(), nrows, "row count mismatch");
        assert_eq!(
            v.context.nbatch(),
            nbatch * ncols,
            "batch count mismatch: the destination holds one lane per (batch, column)"
        );
        // column `j` of batch `b` is at offset `(b * ncols + j) * nrows`, which is the offset of
        // the destination lane, so the matrix is a vector of `nbatch * ncols` lanes and this is
        // a plain batched axpy over the whole buffer
        let columns_as_lanes = CudaVecRef {
            data: &self.data,
            context: v.context.clone(),
            nstates: nrows,
            stride: nrows,
            col_offset: 0,
        };
        v.axpy_v(T::one(), &columns_as_lanes, T::one());
    }

    fn gemv(&self, alpha: Self::T, x: &Self::V, beta: Self::T, y: &mut Self::V) {
        let nbatch = self.context.nbatch();
        let x_nbatch = x.context.nbatch();
        let y_nbatch = y.context.nbatch();
        // `y` is the destination, so it has the batch count of the result
        y.context.assert_broadcastable_into(nbatch, "gemv");
        y.context.assert_broadcastable_into(x_nbatch, "gemv");
        if y_nbatch == 0 {
            return;
        }
        let (nrows, ncols) = (self.nrows, self.ncols);
        let (a, xp, yp) = (
            device_ptr(&self.data),
            device_ptr(&x.data),
            device_ptr(&y.data),
        );
        let plan = GemvPlan::choose(nrows, ncols, nbatch, x_nbatch, y_nbatch);
        y.context.with_blas(|handle| {
            // SAFETY: the three buffers are device memory in this context, holding `nbatch`,
            // `x_nbatch` and `y_nbatch` lanes of their operand.
            unsafe {
                plan.run::<T>(
                    handle, nrows, ncols, nbatch, x_nbatch, y_nbatch, alpha, beta, a, xp, yp,
                )
            }
        });
    }

    fn from_diagonal(v: &Self::V) -> Self {
        let ctx = v.context.clone();
        let nbatch = ctx.nbatch();
        let n = v.len();
        let mut ret = Self::zeros(n, n, ctx.clone());
        if n == 0 {
            return ret;
        }
        let diag = v.operand();
        let dest = ret.operand_mut();
        let total = flat_count(n, nbatch);
        launch!(ctx, &ctx.k::<T>().mat_from_diagonal, CudaContext::grid_1d(total);
            dest.ptr, diag.ptr, total, n as u32, dest.stride, diag.stride, diag.nbatch,
            nbatch as u32);
        ret
    }

    fn set_column(&mut self, j: IndexType, v: &Self::V) {
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(v.context.nbatch(), "set_column");
        let nrows = self.nrows;
        assert_eq!(
            v.len(),
            nrows,
            "Column length mismatch: {} != {}",
            v.len(),
            nrows
        );
        // column `j` is a window, so this is a plain copy
        let src = v.operand();
        let dest = self.cols_operand_mut(j, 1);
        launch_assign(&ctx, AssignOp::Copy, dest, nrows, &src);
    }

    /// `self = x + beta * y`
    fn scale_add_and_assign(&mut self, x: &Self, beta: Self::T, y: &Self) {
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(x.context.nbatch(), "scale_add_and_assign_x");
        ctx.assert_broadcastable_into(y.context.nbatch(), "scale_add_and_assign_y");
        let n = self.batch_len();
        if n == 0 {
            return;
        }
        let x_op = x.operand();
        let y_op = y.operand();
        let dest = self.operand_mut();
        let nbatch_u32 = dest.nbatch;
        let total = flat_count(n, nbatch_u32 as usize);
        launch!(ctx, &ctx.k::<T>().mat_scale_add_assign, CudaContext::grid_1d(total);
            dest.ptr, x_op.ptr, y_op.ptr, beta, total, n as u32, x_op.stride, x_op.nbatch,
            y_op.stride, y_op.nbatch, nbatch_u32);
    }

    fn partition_indices_by_zero_diagonal(
        &self,
    ) -> (<Self::V as Vector>::Index, <Self::V as Vector>::Index) {
        let diagonal = self.diagonal().clone_as_vec();
        let (zero_indices, nonzero_indices) = (0..self.nrows).fold(
            (Vec::new(), Vec::new()),
            |(mut zero_indices, mut nonzero_indices), i| {
                if diagonal[i] == T::zero() {
                    zero_indices.push(i);
                } else {
                    nonzero_indices.push(i);
                }
                (zero_indices, nonzero_indices)
            },
        );
        (
            <Self::V as Vector>::Index::from_vec(zero_indices, self.context.clone()),
            <Self::V as Vector>::Index::from_vec(nonzero_indices, self.context.clone()),
        )
    }

    fn triplet_iter(
        &self,
    ) -> (
        impl Iterator<Item = (IndexType, IndexType)> + '_,
        impl Iterator<Item = Self::T> + '_,
    ) {
        let nrows = self.nrows;
        let ncols = self.ncols;
        let nbatch = self.context.nbatch();
        let data = self
            .context
            .stream
            .clone_dtoh(&self.data)
            .expect("Failed to copy data from device to host");
        let indices = (0..ncols).flat_map(move |j| (0..nrows).map(move |i| (i, j)));
        let mut values = Vec::with_capacity(nrows * ncols * nbatch);
        for b in 0..nbatch {
            let offset = b * nrows * ncols;
            for j in 0..ncols {
                for i in 0..nrows {
                    values.push(data[offset + i + j * nrows]);
                }
            }
        }
        (indices, values.into_iter())
    }

    fn try_from_triplets(
        nrows: IndexType,
        ncols: IndexType,
        indices: Vec<(IndexType, IndexType)>,
        values: Vec<Self::T>,
        ctx: Self::C,
    ) -> Result<Self, LaError> {
        let nbatch = ctx.nbatch();
        let nnz = indices.len();
        assert_eq!(
            values.len(),
            nnz * nbatch,
            "Expected {} values ({} triplets * {} batches), got {}",
            nnz * nbatch,
            nnz,
            nbatch,
            values.len()
        );
        let mut m = vec![T::zero(); nrows * ncols * nbatch];
        for b in 0..nbatch {
            let batch_offset = b * nrows * ncols;
            for (k, &(i, j)) in indices.iter().enumerate() {
                if i >= nrows || j >= ncols {
                    return Err(matrix_error!(IndexOutOfBounds));
                }
                m[batch_offset + i + j * nrows] = values[b * nnz + k];
            }
        }
        Ok(<Self as DenseMatrix>::from_vec(nrows, ncols, m, ctx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    super::super::generate_matrix_tests_nonbatched!(cuda, CudaMat<f64>);
    super::super::generate_matrix_tests_nonbatched!(cuda_f32, CudaMat<f32>);

    super::super::generate_matrix_tests_batched!(
        cuda,
        CudaMat<f64>,
        CudaContext::default(),
        CudaContext::default().with_nbatch(2)
    );
    super::super::generate_matrix_tests_batched!(
        cuda_f32,
        CudaMat<f32>,
        CudaContext::default(),
        CudaContext::default().with_nbatch(2)
    );

    super::super::generate_dense_matrix_tests_nonbatched!(cuda, CudaMat<f64>);
    super::super::generate_dense_matrix_tests_nonbatched!(cuda_f32, CudaMat<f32>);

    super::super::generate_dense_matrix_tests_batched!(
        cuda,
        CudaMat<f64>,
        CudaContext::default(),
        CudaContext::default().with_nbatch(2)
    );
    super::super::generate_dense_matrix_tests_batched!(
        cuda_f32,
        CudaMat<f32>,
        CudaContext::default(),
        CudaContext::default().with_nbatch(2)
    );
}
