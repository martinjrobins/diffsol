//! Vectors for the `cuda` backend.
//!
//! The layout, batching, broadcast rules and launch shapes are the same as the `cuda-oxide`
//! backend ([`crate::vector::cuda_oxide`]). Device memory is a cudarc [`CudaSlice`], and the
//! kernels are the C++ ones in `src/cuda_kernels`, generic over [`ScalarCuda`] (f32 and f64).

use std::ffi::c_int;
use std::marker::PhantomData;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Sub, SubAssign};

use cudarc::driver::{result, CudaSlice};

use super::{common_root, VectorIndex, VectorView, VectorViewMut};
use crate::context::broadcast_batch;
use crate::context::cuda::{
    copy_at, device_ptr, launch, offset_ptr, read_at, ReduceScratch, CUDA_BLOCK_SIZE,
    CUDA_SMALL_NSTATES,
};
use crate::cuda_common::flat_count;
use crate::error::LaError;
use crate::{
    Context, CudaContext, CudaMat, DefaultDenseMatrix, IndexType, ScalarCuda, Scale, Vector,
    VectorCommon,
};

/// Dense vector in GPU memory.
///
/// # Data layout with batching
///
/// When `nbatch > 1`, data is a flat contiguous array of `nstates * nbatch` elements. Batch *b*
/// occupies `[b * nstates, (b+1) * nstates)`. [`len`](Vector::len) returns the per-batch length
/// `nstates`.
#[derive(Debug)]
pub struct CudaVec<T: ScalarCuda> {
    pub(crate) data: CudaSlice<T>,
    pub(crate) context: CudaContext,
}

/// Integer indices in GPU memory, for gather/scatter. Shared across batches.
#[derive(Debug)]
pub struct CudaIndex {
    pub(crate) data: CudaSlice<c_int>,
    pub(crate) context: CudaContext,
}

/// Immutable, possibly strided view of a vector's device memory.
///
/// `stride` is the distance between batches and `col_offset` where the `nstates` elements of
/// each batch start within it. This is what makes a column of a batched matrix a zero-copy
/// vector view.
#[derive(Debug)]
pub struct CudaVecRef<'a, T: ScalarCuda> {
    pub(crate) data: &'a CudaSlice<T>,
    pub(crate) context: CudaContext,
    pub(crate) nstates: IndexType,
    pub(crate) stride: IndexType,
    pub(crate) col_offset: IndexType,
}

/// Mutable counterpart of [`CudaVecRef`].
#[derive(Debug)]
pub struct CudaVecMut<'a, T: ScalarCuda> {
    pub(crate) data: &'a mut CudaSlice<T>,
    pub(crate) context: CudaContext,
    pub(crate) nstates: IndexType,
    pub(crate) stride: IndexType,
    pub(crate) col_offset: IndexType,
}

/// Allocates `len` zeroed elements on the stream of `ctx`.
pub(crate) fn alloc_zeros<T: ScalarCuda>(ctx: &CudaContext, len: usize) -> CudaSlice<T> {
    ctx.stream
        .alloc_zeros::<T>(len)
        .expect("Failed to allocate device memory")
}

/// Uninitialised device memory for `nstates` elements in each lane of `ctx`.
///
/// # Safety
/// The caller must write every element before any read.
pub(crate) unsafe fn alloc_lanes<T: ScalarCuda>(ctx: &CudaContext, nstates: usize) -> CudaSlice<T> {
    // SAFETY: the caller guarantees that every element is written before any read
    unsafe { ctx.stream.alloc::<T>(nstates * ctx.nbatch()) }
        .expect("Failed to allocate device memory")
}

/// Device-to-device copy of a whole buffer into a new one.
fn clone_slice<T: ScalarCuda>(ctx: &CudaContext, src: &CudaSlice<T>) -> CudaSlice<T> {
    // SAFETY: the copy below writes every element before any read.
    let dst = unsafe { ctx.stream.alloc::<T>(src.len()) }.expect("Failed to allocate");
    copy_at(&ctx.stream, &dst, 0, src, 0, src.len()).expect("Failed to copy device to device");
    dst
}

impl<T: ScalarCuda> Clone for CudaVec<T> {
    fn clone(&self) -> Self {
        Self {
            data: clone_slice(&self.context, &self.data),
            context: self.context.clone(),
        }
    }
}

impl Clone for CudaIndex {
    fn clone(&self) -> Self {
        let data = self
            .context
            .stream
            .clone_dtod(&self.data)
            .expect("Failed to copy device to device");
        Self {
            data,
            context: self.context.clone(),
        }
    }
}

// ============================================================
// Operands: the (pointer, stride, nbatch) view of a buffer that a kernel launch needs.
// ============================================================

/// Device address of the operand that starts at element `col_offset` of `data` and has
/// `nbatch` batches of `nstates` elements `stride` apart. Checked to be inside `data`.
fn window_ptr<T>(
    data: &CudaSlice<T>,
    col_offset: IndexType,
    stride: IndexType,
    nstates: IndexType,
    nbatch: IndexType,
) -> u64 {
    // the highest element any lane touches is `(nbatch - 1) * stride + nstates - 1`
    offset_ptr(data, col_offset, (nbatch - 1) * stride + nstates)
}

/// One source operand of a launch: where its data starts, how far apart its batches are, and
/// how many batches it has.
pub(crate) struct Operand<'a, T: ScalarCuda> {
    pub(crate) ptr: u64,
    _base: PhantomData<&'a CudaSlice<T>>,
    pub(crate) stride: u32,
    pub(crate) nbatch: u32,
}

/// The destination operand of a launch. The same as [`Operand`], but built from a
/// `&mut CudaSlice<T>`, so the borrow says the launch writes the range.
pub(crate) struct OperandMut<'a, T: ScalarCuda> {
    pub(crate) ptr: u64,
    _base: PhantomData<&'a mut CudaSlice<T>>,
    pub(crate) stride: u32,
    pub(crate) nbatch: u32,
}

impl<'a, T: ScalarCuda> Operand<'a, T> {
    pub(crate) fn new(
        data: &'a CudaSlice<T>,
        col_offset: IndexType,
        stride: IndexType,
        nstates: IndexType,
        nbatch: IndexType,
    ) -> Self {
        Self {
            ptr: window_ptr(data, col_offset, stride, nstates, nbatch),
            _base: PhantomData,
            stride: stride as u32,
            nbatch: nbatch as u32,
        }
    }
}

impl<'a, T: ScalarCuda> OperandMut<'a, T> {
    pub(crate) fn new(
        data: &'a mut CudaSlice<T>,
        col_offset: IndexType,
        stride: IndexType,
        nstates: IndexType,
        nbatch: IndexType,
    ) -> Self {
        Self {
            ptr: window_ptr(data, col_offset, stride, nstates, nbatch),
            _base: PhantomData,
            stride: stride as u32,
            nbatch: nbatch as u32,
        }
    }
}

impl<T: ScalarCuda> CudaVec<T> {
    /// This vector as a launch source.
    pub(crate) fn operand(&self) -> Operand<'_, T> {
        let nstates = self.len();
        Operand::new(&self.data, 0, nstates, nstates, self.context.nbatch())
    }
    /// This vector as a launch destination.
    pub(crate) fn operand_mut(&mut self) -> OperandMut<'_, T> {
        let (nstates, nbatch) = (self.len(), self.context.nbatch());
        OperandMut::new(&mut self.data, 0, nstates, nstates, nbatch)
    }
}

impl<T: ScalarCuda> CudaVecRef<'_, T> {
    pub(crate) fn len(&self) -> IndexType {
        self.nstates
    }
    pub(crate) fn operand(&self) -> Operand<'_, T> {
        Operand::new(
            self.data,
            self.col_offset,
            self.stride,
            self.nstates,
            self.context.nbatch(),
        )
    }
}

impl<T: ScalarCuda> CudaVecMut<'_, T> {
    pub(crate) fn len(&self) -> IndexType {
        self.nstates
    }
    pub(crate) fn operand(&self) -> Operand<'_, T> {
        Operand::new(
            self.data,
            self.col_offset,
            self.stride,
            self.nstates,
            self.context.nbatch(),
        )
    }
    pub(crate) fn operand_mut(&mut self) -> OperandMut<'_, T> {
        let (col_offset, stride, nstates) = (self.col_offset, self.stride, self.nstates);
        let nbatch = self.context.nbatch();
        OperandMut::new(&mut *self.data, col_offset, stride, nstates, nbatch)
    }
}

// ============================================================
// Kernel launches. Every elementwise launch in this module goes through one of these.
// ============================================================

/// The `dest op= rhs` family.
#[derive(Copy, Clone)]
pub(crate) enum AssignOp {
    Copy,
    Add,
    Sub,
    SubRev,
    Mul,
    Div,
}

/// `dest op= rhs`, over `nstates` elements of `dest.nbatch` batches.
///
/// `Copy`/`Add`/`Sub` may have a matrix column as the destination, so they take its stride.
/// The other three always have a contiguous destination.
pub(crate) fn launch_assign<T: ScalarCuda>(
    ctx: &CudaContext,
    op: AssignOp,
    dest: OperandMut<'_, T>,
    nstates: IndexType,
    rhs: &Operand<'_, T>,
) {
    let (nbatch, stride) = (dest.nbatch, dest.stride);
    let n = flat_count(nstates, nbatch as usize);
    let nstates = nstates as u32;
    let grid = CudaContext::grid_1d(n);
    let k = ctx.k::<T>();
    let (d, r) = (dest.ptr, rhs.ptr);
    match op {
        AssignOp::Copy | AssignOp::Add | AssignOp::Sub => {
            let f = match op {
                AssignOp::Copy => &k.vec_copy,
                AssignOp::Add => &k.vec_add_assign,
                _ => &k.vec_sub_assign,
            };
            launch!(ctx, f, grid; d, r, n, nstates, stride, rhs.stride, rhs.nbatch, nbatch);
        }
        AssignOp::SubRev | AssignOp::Mul | AssignOp::Div => {
            let f = match op {
                AssignOp::SubRev => &k.vec_sub_assign_rev,
                AssignOp::Mul => &k.vec_mul_assign,
                _ => &k.vec_div_assign,
            };
            launch!(ctx, f, grid; d, r, n, nstates, rhs.stride, rhs.nbatch, nbatch);
        }
    }
}

// An empty launch (`nstates == 0` or `nbatch == 0`) gives an empty grid, and `launch_raw`
// returns before it calls the driver. So the helpers below need no guard for it.

/// `ret = lhs + rhs` or `ret = lhs - rhs`, into a contiguous `ret`.
pub(crate) fn launch_binary<T: ScalarCuda>(
    ctx: &CudaContext,
    add: bool,
    ret: OperandMut<'_, T>,
    nstates: IndexType,
    lhs: &Operand<'_, T>,
    rhs: &Operand<'_, T>,
) {
    let nbatch = ret.nbatch;
    let n = flat_count(nstates, nbatch as usize);
    let nstates = nstates as u32;
    let k = ctx.k::<T>();
    let f = if add { &k.vec_add } else { &k.vec_sub };
    launch!(ctx, f, CudaContext::grid_1d(n);
        ret.ptr, lhs.ptr, rhs.ptr, n, nstates, lhs.stride, lhs.nbatch, rhs.stride, rhs.nbatch,
        nbatch);
}

/// `dest = alpha * x + beta * dest`
pub(crate) fn launch_axpy<T: ScalarCuda>(
    ctx: &CudaContext,
    dest: OperandMut<'_, T>,
    nstates: IndexType,
    alpha: T,
    x: &Operand<'_, T>,
    beta: T,
) {
    let (nbatch, stride) = (dest.nbatch, dest.stride);
    let n = flat_count(nstates, nbatch as usize);
    let nstates = nstates as u32;
    launch!(ctx, &ctx.k::<T>().vec_axpy, CudaContext::grid_1d(n);
        dest.ptr, x.ptr, alpha, beta, n, nstates, stride, x.stride, x.nbatch, nbatch);
}

/// `dest *= scalar`
pub(crate) fn launch_mul_assign_scalar<T: ScalarCuda>(
    ctx: &CudaContext,
    dest: OperandMut<'_, T>,
    nstates: IndexType,
    scalar: T,
) {
    let (nbatch, stride) = (dest.nbatch, dest.stride);
    let n = flat_count(nstates, nbatch as usize);
    let nstates = nstates as u32;
    launch!(ctx, &ctx.k::<T>().vec_mul_assign_scalar, CudaContext::grid_1d(n);
        dest.ptr, scalar, n, nstates, stride, nbatch);
}

/// `ret = scalar * src`, into a contiguous `ret`.
pub(crate) fn launch_mul_scalar<T: ScalarCuda>(
    ctx: &CudaContext,
    ret: OperandMut<'_, T>,
    nstates: IndexType,
    src: &Operand<'_, T>,
    scalar: T,
) {
    let nbatch = ret.nbatch;
    let n = flat_count(nstates, nbatch as usize);
    let nstates = nstates as u32;
    launch!(ctx, &ctx.k::<T>().vec_mul_scalar, CudaContext::grid_1d(n);
        ret.ptr, src.ptr, scalar, n, nstates, src.stride, src.nbatch, nbatch);
}

/// `dest = value`, on a contiguous `dest`.
pub(crate) fn launch_fill<T: ScalarCuda>(
    ctx: &CudaContext,
    dest: OperandMut<'_, T>,
    nstates: IndexType,
    value: T,
) {
    let n = flat_count(nstates, dest.nbatch as usize);
    launch!(ctx, &ctx.k::<T>().vec_fill, CudaContext::grid_1d(n); dest.ptr, value, n);
}

/// `dest[b * stride] = value` for every lane `b`
fn launch_fill_strided<T: ScalarCuda>(ctx: &CudaContext, dest: OperandMut<'_, T>, value: T) {
    launch!(ctx, &ctx.k::<T>().vec_fill_strided, CudaContext::grid_1d(dest.nbatch);
        dest.ptr, value, dest.nbatch, dest.stride);
}

/// The index-driven copies (`gather`, `scatter`, `copy_from_indices`), which share an argument
/// list.
pub(crate) fn launch_indexed<T: ScalarCuda>(
    ctx: &CudaContext,
    f: &cudarc::driver::CudaFunction,
    dest: OperandMut<'_, T>,
    src: &Operand<'_, T>,
    indices: &CudaIndex,
) {
    let nindices = indices.data.len() as u32;
    let nbatch = dest.nbatch;
    let n = flat_count(nindices as usize, nbatch as usize);
    let idx = device_ptr(&indices.data);
    launch!(ctx, f, CudaContext::grid_1d(n);
        dest.ptr, src.ptr, idx, n, nindices, dest.stride, src.stride, src.nbatch, nbatch);
}

/// Where one of the reduction kernels writes, and the geometry it runs at.
///
/// Which shape a reduction gets is decided by `nstates` against [`CUDA_SMALL_NSTATES`]; see
/// `src/cuda_kernels/reductions.cuh`.
enum ReduceOut {
    /// A block owns `cols_per_block` whole lanes, so a lane sum is complete inside one block
    /// and the maximum over lanes is taken on the device.
    Small {
        out: u64,
        grid: (u32, u32, u32),
        cols_per_block: u32,
    },
    /// One block per lane, or `blocks_per_lane` of them that share a lane when there are too
    /// few lanes to fill the device. The shared-lane case writes `partials` for `lane_sum_max`.
    Large {
        out: u64,
        partials: u64,
        grid: (u32, u32, u32),
        blocks_per_lane: u32,
    },
}

/// Clears the one-cell output of the reduction scratch of `ctx`, runs `launch(scratch, out)`, and
/// returns the cell.
///
/// The buffers are reused, so this costs the kernels and one 8-byte readback, not an allocation.
fn reduce_to_cell(ctx: &CudaContext, launch: impl FnOnce(&ReduceScratch, u64)) -> u64 {
    let stream = &ctx.stream;
    stream
        .context()
        .bind_to_thread()
        .expect("Failed to bind CUDA context");
    let guard = ctx
        .scratch
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let scratch = &*guard;
    let out = device_ptr(&scratch.out);
    // SAFETY: `out` is one live 8-byte cell.
    unsafe { result::memset_d8_async(out, 0, 8, stream.cu_stream()) }
        .expect("Failed to clear reduction output");
    launch(scratch, out);
    // SAFETY: `readback_ptr` is one pinned `u64` that `scratch` owns, and `scratch` is locked,
    // so nothing else uses it.
    let dst = unsafe { std::slice::from_raw_parts_mut(scratch.readback_ptr, 1) };
    // SAFETY: `out` is one `u64` cell, and the event below completes the copy into `dst` before
    // the read.
    unsafe { result::memcpy_dtoh_async(dst, out, stream.cu_stream()) }
        .and_then(|()| scratch.done.record(stream))
        .and_then(|()| scratch.done.synchronize())
        .expect("Failed to copy reduction output");
    // SAFETY: the copy into the pinned cell is complete (the event synchronized above).
    unsafe { std::ptr::read_volatile(scratch.readback_ptr) }
}

/// Runs one of the reductions and returns the largest per-lane sum.
///
/// Both shapes leave the maximum in one device `u64` (the IEEE bit pattern, which is monotonic
/// for the non-negative sums these kernels make), so the host reads back 8 bytes whatever
/// `nbatch` is. `sqrt`, `powf(1/k)` and `/nstates` are all monotonic on non-negative values, so
/// callers apply theirs to this maximum instead of per lane.
fn reduce<T: ScalarCuda, F>(
    ctx: &CudaContext,
    nstates: IndexType,
    nbatch: IndexType,
    launch: F,
) -> f64
where
    F: FnOnce(ReduceOut),
{
    // zero is the identity for the atomic max that the kernels fold into `out`
    let value = reduce_to_cell(ctx, |scratch, out| {
        if nstates as u32 <= CUDA_SMALL_NSTATES {
            let cols_per_block = CUDA_BLOCK_SIZE / nstates as u32;
            launch(ReduceOut::Small {
                out,
                grid: CudaContext::grid_1d_blocks((nbatch as u32).div_ceil(cols_per_block)),
                cols_per_block,
            });
        } else {
            // Fill the device: one block per lane when there are enough lanes, several that share
            // a lane when there are not. Capped at the blocks a lane can keep busy.
            let blocks_per_lane = (ctx.target_blocks / nbatch as u32)
                .max(1)
                .min((nstates as u32).div_ceil(CUDA_BLOCK_SIZE));
            let lanes_per_pass = (nbatch as u32).min(ctx.target_blocks.div_ceil(blocks_per_lane));
            // The kernels write `blocks_per_lane * nbatch` slots, which is at most
            // `max(nbatch, target_blocks)`: the size of `partials` in `ReduceScratch`.
            const { assert!(size_of::<T>() <= size_of::<f64>() && align_of::<T>() <= align_of::<f64>()) };
            let partials = device_ptr(&scratch.partials);
            launch(ReduceOut::Large {
                out,
                partials,
                grid: CudaContext::grid_1d_blocks(blocks_per_lane * lanes_per_pass),
                blocks_per_lane,
            });
            if blocks_per_lane > 1 {
                // lanes spanned several blocks, so no block wrote a whole lane sum
                let nb = nbatch as u32;
                launch!(ctx, &ctx.k::<T>().lane_sum_max, CudaContext::grid_1d(nb);
                out, partials, nb, blocks_per_lane);
            }
        }
    });
    f64::from_bits(value)
}

impl CudaContext {
    /// `max_b (sum_i |x_i|^k)^(1/k)`, over the batches of `x`.
    fn lk_norm<T: ScalarCuda>(
        &self,
        x: &Operand<'_, T>,
        nstates: IndexType,
        nbatch: IndexType,
        k: i32,
    ) -> T {
        let n = nstates as u32;
        let nb = nbatch as u32;
        let kern = self.k::<T>();
        let max_sum = reduce::<T, _>(self, nstates, nbatch, |out| match out {
            ReduceOut::Small {
                out,
                grid,
                cols_per_block,
            } => {
                if k == 2 {
                    launch!(self, &kern.vec_norm_small, grid;
                        out, x.ptr, n, nb, x.stride, cols_per_block);
                } else {
                    launch!(self, &kern.vec_norm_lk_small, grid;
                        out, x.ptr, n, nb, x.stride, cols_per_block, k);
                }
            }
            ReduceOut::Large {
                out,
                partials,
                grid,
                blocks_per_lane,
            } => {
                if k == 2 {
                    launch!(self, &kern.vec_norm, grid;
                        out, partials, x.ptr, n, nb, x.stride, blocks_per_lane);
                } else {
                    launch!(self, &kern.vec_norm_lk, grid;
                        out, partials, x.ptr, n, nb, x.stride, blocks_per_lane, k);
                }
            }
        });
        let norm = if k == 2 {
            max_sum.sqrt()
        } else {
            max_sum.powf(1.0 / k as f64)
        };
        T::from_f64(norm).unwrap()
    }
}

impl<T: ScalarCuda> DefaultDenseMatrix for CudaVec<T> {
    type M = CudaMat<T>;
}

macro_rules! impl_vector_common {
    ($vec:ty) => {
        impl<T: ScalarCuda> VectorCommon for $vec {
            type T = T;
            type C = CudaContext;
            type Inner = CudaSlice<T>;
            fn inner(&self) -> &Self::Inner {
                self.data
            }
        }
    };
    (owned $vec:ty) => {
        impl<T: ScalarCuda> VectorCommon for $vec {
            type T = T;
            type C = CudaContext;
            type Inner = CudaSlice<T>;
            fn inner(&self) -> &Self::Inner {
                &self.data
            }
        }
    };
}
impl_vector_common!(owned CudaVec<T>);
impl_vector_common!(CudaVecRef<'_, T>);
impl_vector_common!(CudaVecMut<'_, T>);

// ============================================================
// Operators, for each operand flavour. The same macro set as the `cuda-oxide` backend.
// ============================================================

/// Allocating binary op: `&lhs + &rhs -> CudaVec`.
macro_rules! impl_binary_ref_ref {
    ([$($g:tt)*], $Op:ident, $method:ident, $add:expr, $label:expr, $Lhs:ty, $Rhs:ty) => {
        impl<$($g)*> $Op<$Rhs> for $Lhs {
            type Output = CudaVec<T>;
            fn $method(self, rhs: $Rhs) -> CudaVec<T> {
                let ctx = self.context.clone();
                // neither operand is owned, so the result has the batch count of the left-hand
                // side and `rhs` broadcasts into it
                ctx.assert_broadcastable_into(rhs.context.nbatch(), $label);
                let nstates = self.len();
                // SAFETY: `launch_binary` writes every element.
                let data = unsafe { alloc_lanes::<T>(&ctx, nstates) };
                let mut ret = CudaVec { data, context: ctx.clone() };
                let ret_op = ret.operand_mut();
                launch_binary(&ctx, $add, ret_op, nstates, &self.operand(), &rhs.operand());
                ret
            }
        }
    };
}

/// In-place assign: `lhs += rhs` / `lhs -= rhs`.
macro_rules! impl_assign {
    ([$($g:tt)*], $Op:ident, $method:ident, $op:expr, $label:expr,
     $Lhs:ty, $RhsRef:ty, $RhsOwned:ty) => {
        impl<$($g)*> $Op<$RhsOwned> for $Lhs {
            fn $method(&mut self, rhs: $RhsOwned) {
                self.$method(&rhs);
            }
        }
        impl<$($g)*> $Op<$RhsRef> for $Lhs {
            fn $method(&mut self, rhs: $RhsRef) {
                let ctx = self.context.clone();
                ctx.assert_broadcastable_into(rhs.context.nbatch(), $label);
                let nstates = self.len();
                let rhs_op = rhs.operand();
                let dest = self.operand_mut();
                launch_assign(&ctx, $op, dest, nstates, &rhs_op);
            }
        }
    };
}

/// `self` is the owned operand, so it is the destination and the in-place op is the whole
/// implementation.
macro_rules! impl_binary_owned_lhs {
    ($Op:ident, $method:ident, $AssignOp:ident, $assign:ident, $Rhs:ty) => {
        impl<'a, T: ScalarCuda> $Op<$Rhs> for CudaVec<T> {
            type Output = CudaVec<T>;
            fn $method(mut self, rhs: $Rhs) -> Self::Output {
                $AssignOp::$assign(&mut self, rhs);
                self
            }
        }
    };
}

/// `rhs` is the owned operand, so it is the destination. A commutative op is the in-place op
/// with the operands swapped; a non-commutative one launches the reversed assign kernel
/// (`dest = src - dest`) instead.
macro_rules! impl_binary_owned_rhs {
    (commutes, $Op:ident, $method:ident, $AssignOp:ident, $assign:ident, $Lhs:ty, $label:expr) => {
        impl<'a, T: ScalarCuda> $Op<CudaVec<T>> for $Lhs {
            type Output = CudaVec<T>;
            fn $method(self, mut rhs: CudaVec<T>) -> Self::Output {
                $AssignOp::$assign(&mut rhs, self);
                rhs
            }
        }
    };
    (noncommutes, $Op:ident, $method:ident, $AssignOp:ident, $assign:ident, $Lhs:ty, $label:expr) => {
        impl<'a, T: ScalarCuda> $Op<CudaVec<T>> for $Lhs {
            type Output = CudaVec<T>;
            fn $method(self, mut rhs: CudaVec<T>) -> Self::Output {
                let ctx = rhs.context.clone();
                ctx.assert_broadcastable_into(self.context.nbatch(), $label);
                let nstates = self.len();
                let lhs_op = self.operand();
                let dest = rhs.operand_mut();
                launch_assign(&ctx, AssignOp::SubRev, dest, nstates, &lhs_op);
                rhs
            }
        }
    };
}

/// Every operand flavour of one operator.
macro_rules! impl_binary_set {
    ($Op:ident, $method:ident, $AssignOp:ident, $assign:ident, $commutes:ident, $add:expr, $label:expr) => {
        impl_binary_owned_lhs!($Op, $method, $AssignOp, $assign, CudaVec<T>);
        impl_binary_owned_lhs!($Op, $method, $AssignOp, $assign, &CudaVec<T>);
        impl_binary_owned_lhs!($Op, $method, $AssignOp, $assign, CudaVecRef<'a, T>);
        impl_binary_owned_lhs!($Op, $method, $AssignOp, $assign, &CudaVecRef<'a, T>);
        impl_binary_owned_rhs!($commutes, $Op, $method, $AssignOp, $assign, CudaVecRef<'a, T>, $label);
        impl_binary_owned_rhs!($commutes, $Op, $method, $AssignOp, $assign, &CudaVec<T>, $label);
        impl_binary_ref_ref!(['a, T: ScalarCuda], $Op, $method, $add, $label, CudaVecRef<'a, T>, &CudaVec<T>);
        impl_binary_ref_ref!(['a, 'b, T: ScalarCuda], $Op, $method, $add, $label, CudaVecRef<'a, T>, CudaVecRef<'b, T>);
        impl_binary_ref_ref!(['a, 'b, T: ScalarCuda], $Op, $method, $add, $label, CudaVecRef<'a, T>, &CudaVecRef<'b, T>);
        impl_binary_ref_ref!([T: ScalarCuda], $Op, $method, $add, $label, &CudaVec<T>, &CudaVec<T>);
        impl_binary_ref_ref!(['a, T: ScalarCuda], $Op, $method, $add, $label, &CudaVec<T>, CudaVecRef<'a, T>);
        impl_binary_ref_ref!(['a, T: ScalarCuda], $Op, $method, $add, $label, &CudaVec<T>, &CudaVecRef<'a, T>);
    };
}

/// Both destinations (an owned vector and a mutable view) against both source flavours.
macro_rules! impl_assign_set {
    ($Op:ident, $method:ident, $op:expr, $label:expr) => {
        impl_assign!([T: ScalarCuda], $Op, $method, $op, $label, CudaVec<T>, &CudaVec<T>, CudaVec<T>);
        impl_assign!(['a, T: ScalarCuda], $Op, $method, $op, $label, CudaVec<T>, &CudaVecRef<'a, T>, CudaVecRef<'a, T>);
        impl_assign!(['a, T: ScalarCuda], $Op, $method, $op, $label, CudaVecMut<'a, T>, &CudaVec<T>, CudaVec<T>);
        impl_assign!(
            ['a, 'b, T: ScalarCuda], $Op, $method, $op, $label,
            CudaVecMut<'a, T>, &CudaVecRef<'b, T>, CudaVecRef<'b, T>
        );
    };
}

impl_binary_set!(Add, add, AddAssign, add_assign, commutes, true, "add");
impl_binary_set!(Sub, sub, SubAssign, sub_assign, noncommutes, false, "sub");
impl_assign_set!(AddAssign, add_assign, AssignOp::Add, "add_assign");
impl_assign_set!(SubAssign, sub_assign, AssignOp::Sub, "sub_assign");

// ============================================================
// Scalar multiply / divide
// ============================================================

macro_rules! impl_mul_scalar_alloc {
    ([$($g:tt)*], $lhs:ty) => {
        impl<$($g)*> Mul<Scale<T>> for $lhs {
            type Output = CudaVec<T>;
            fn mul(self, rhs: Scale<T>) -> Self::Output {
                let ctx = self.context.clone();
                let nstates = self.len();
                // SAFETY: `launch_mul_scalar` writes every element.
                let data = unsafe { alloc_lanes::<T>(&ctx, nstates) };
                let mut ret = CudaVec { data, context: ctx.clone() };
                let src = self.operand();
                let ret_op = ret.operand_mut();
                launch_mul_scalar(&ctx, ret_op, nstates, &src, rhs.value());
                ret
            }
        }
    };
}

impl_mul_scalar_alloc!([T: ScalarCuda], &CudaVec<T>);
impl_mul_scalar_alloc!(['a, T: ScalarCuda], CudaVecRef<'a, T>);
impl_mul_scalar_alloc!(['a, T: ScalarCuda], CudaVecMut<'a, T>);

macro_rules! impl_mul_assign_scalar {
    ([$($g:tt)*], $ty:ty) => {
        impl<$($g)*> MulAssign<Scale<T>> for $ty {
            fn mul_assign(&mut self, rhs: Scale<T>) {
                let ctx = self.context.clone();
                let nstates = self.len();
                let dest = self.operand_mut();
                launch_mul_assign_scalar(&ctx, dest, nstates, rhs.value());
            }
        }
    };
}

impl_mul_assign_scalar!([T: ScalarCuda], CudaVec<T>);
impl_mul_assign_scalar!(['a, T: ScalarCuda], CudaVecMut<'a, T>);

impl<T: ScalarCuda> Mul<Scale<T>> for CudaVec<T> {
    type Output = CudaVec<T>;
    fn mul(mut self, rhs: Scale<T>) -> Self::Output {
        MulAssign::mul_assign(&mut self, rhs);
        self
    }
}

impl<T: ScalarCuda> Div<Scale<T>> for CudaVec<T> {
    type Output = CudaVec<T>;
    fn div(self, rhs: Scale<T>) -> Self::Output {
        self.mul(Scale(T::one() / rhs.value()))
    }
}

// ============================================================
// VectorIndex
// ============================================================

impl VectorIndex for CudaIndex {
    type C = CudaContext;
    fn context(&self) -> &Self::C {
        &self.context
    }
    fn len(&self) -> IndexType {
        self.data.len() as IndexType
    }
    fn zeros(len: IndexType, ctx: Self::C) -> Self {
        let data = ctx
            .stream
            .alloc_zeros::<c_int>(len)
            .expect("Failed to allocate device memory");
        Self { data, context: ctx }
    }
    fn clone_as_vec(&self) -> Vec<IndexType> {
        self.context
            .stream
            .clone_dtoh(&self.data)
            .expect("Failed to copy data from device to host")
            .into_iter()
            .map(|x| x as IndexType)
            .collect()
    }
    fn from_vec(v: Vec<IndexType>, ctx: Self::C) -> Self {
        let v: Vec<c_int> = v.into_iter().map(|x| x as c_int).collect();
        let data = ctx
            .stream
            .clone_htod(&v)
            .expect("Failed to copy host to device");
        Self { data, context: ctx }
    }
}

// ============================================================
// Vector
// ============================================================

impl<T: ScalarCuda> Vector for CudaVec<T> {
    type View<'a> = CudaVecRef<'a, T>;
    type ViewMut<'a> = CudaVecMut<'a, T>;
    type Index = CudaIndex;

    fn context(&self) -> &Self::C {
        &self.context
    }
    fn inner_mut(&mut self) -> &mut Self::Inner {
        &mut self.data
    }
    fn len(&self) -> IndexType {
        self.data.len() as IndexType / self.context.nbatch()
    }
    fn get_index(&self, index: IndexType) -> Self::T {
        assert_eq!(
            self.context.nbatch(),
            1,
            "get_index not supported for batched vectors"
        );
        let mut out = [T::zero()];
        read_at(&self.context.stream, &self.data, index, &mut out)
            .expect("Failed to copy data from device to host");
        out[0]
    }
    fn set_index(&mut self, index: IndexType, value: Self::T) {
        assert_eq!(
            self.context.nbatch(),
            1,
            "set_index not supported for batched vectors, use fill_index"
        );
        self.fill_index(index, value);
    }
    fn fill_index(&mut self, index: IndexType, value: Self::T) {
        let nbatch = self.context.nbatch();
        let nstates = self.len();
        assert!(index < nstates, "Index out of bounds");
        let ctx = self.context.clone();
        let dest = OperandMut::new(&mut self.data, index, nstates, 1, nbatch);
        launch_fill_strided(&ctx, dest, value);
    }
    fn norm(&self, k: i32) -> Self::T {
        let nbatch = self.context.nbatch();
        let nstates = self.len();
        if nstates == 0 {
            return T::zero();
        }
        self.context.lk_norm(&self.operand(), nstates, nbatch, k)
    }
    fn squared_norm(&self, y: &Self, atol: &Self, rtol: Self::T) -> Self::T {
        self.as_view().squared_norm(y, atol, rtol)
    }

    fn from_vec(v: Vec<Self::T>, ctx: Self::C) -> Self {
        Self::from_slice(&v, ctx)
    }
    fn from_slice(slice: &[Self::T], ctx: Self::C) -> Self {
        let nbatch = ctx.nbatch();
        assert!(
            slice.len() % nbatch == 0,
            "slice length {} must be divisible by nbatch {}",
            slice.len(),
            nbatch
        );
        let data = ctx
            .stream
            .clone_htod(slice)
            .expect("Failed to copy host to device");
        Self { data, context: ctx }
    }
    fn from_element(nstates: usize, value: Self::T, ctx: Self::C) -> Self {
        // SAFETY: `fill` writes every element.
        let data = unsafe { alloc_lanes::<T>(&ctx, nstates) };
        let mut ret = Self { data, context: ctx };
        ret.fill(value);
        ret
    }
    fn zeros(nstates: usize, ctx: Self::C) -> Self {
        let data = alloc_zeros(&ctx, nstates * ctx.nbatch());
        Self { data, context: ctx }
    }

    fn fill(&mut self, value: Self::T) {
        let ctx = self.context.clone();
        let nstates = self.len();
        let dest = self.operand_mut();
        launch_fill(&ctx, dest, nstates, value);
    }
    fn as_view(&self) -> Self::View<'_> {
        let nstates = self.len();
        CudaVecRef {
            data: &self.data,
            context: self.context.clone(),
            nstates,
            stride: nstates,
            col_offset: 0,
        }
    }
    fn as_view_mut(&mut self) -> Self::ViewMut<'_> {
        let nstates = self.len();
        let context = self.context.clone();
        CudaVecMut {
            data: &mut self.data,
            context,
            nstates,
            stride: nstates,
            col_offset: 0,
        }
    }
    fn get_batch(&self, batch: usize) -> Self::View<'_> {
        let nstates = self.len();
        assert!(batch < self.context.nbatch(), "Batch index out of bounds");
        CudaVecRef {
            data: &self.data,
            context: self.context.clone_with_nbatch(1).unwrap(),
            nstates,
            stride: nstates,
            col_offset: batch * nstates,
        }
    }
    fn get_batch_mut(&mut self, batch: usize) -> Self::ViewMut<'_> {
        let nstates = self.len();
        assert!(batch < self.context.nbatch(), "Batch index out of bounds");
        let context = self.context.clone_with_nbatch(1).unwrap();
        CudaVecMut {
            data: &mut self.data,
            context,
            nstates,
            stride: nstates,
            col_offset: batch * nstates,
        }
    }
    fn copy_from(&mut self, other: &Self) {
        self.copy_from_view(&other.as_view());
    }
    fn copy_from_view(&mut self, other: &Self::View<'_>) {
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(other.context.nbatch(), "copy_from_view");
        let nstates = self.len();
        let src = other.operand();
        let dest = self.operand_mut();
        launch_assign(&ctx, AssignOp::Copy, dest, nstates, &src);
    }
    fn axpy(&mut self, alpha: Self::T, x: &Self, beta: Self::T) {
        self.axpy_v(alpha, &x.as_view(), beta);
    }
    fn axpy_v(&mut self, alpha: Self::T, x: &Self::View<'_>, beta: Self::T) {
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(x.context.nbatch(), "axpy_v");
        let nstates = self.len();
        let src = x.operand();
        let dest = self.operand_mut();
        launch_axpy(&ctx, dest, nstates, alpha, &src, beta);
    }
    fn batched_axpy(&mut self, alpha: &Self, x: &Self, beta: Self::T) {
        let ctx = self.context.clone();
        let nbatch = ctx.nbatch();
        assert_eq!(
            alpha.len(),
            1,
            "batched_axpy: alpha must be a batched scalar, with len() == 1"
        );
        assert_eq!(
            alpha.context.nbatch(),
            nbatch,
            "batched_axpy: alpha nbatch must equal self.nbatch()"
        );
        ctx.assert_broadcastable_into(x.context.nbatch(), "batched_axpy");
        let nstates = self.len();
        if nstates == 0 {
            return;
        }
        let nstates_u32 = nstates as u32;
        let src = x.operand();
        // `alpha` is already one contiguous value per lane on the device, which is what the
        // kernel reads: no staging buffer is necessary
        let alpha_op = alpha.operand();
        let dest = self.operand_mut();
        let nbatch_u32 = dest.nbatch;
        let n = flat_count(nstates_u32 as usize, nbatch_u32 as usize);
        launch!(ctx, &ctx.k::<T>().vec_batched_axpy, CudaContext::grid_1d(n);
            dest.ptr, src.ptr, alpha_op.ptr, beta, n, nstates_u32, src.stride, src.nbatch,
            nbatch_u32);
    }
    fn clone_as_vec(&self) -> Vec<Self::T> {
        self.context
            .stream
            .clone_dtoh(&self.data)
            .expect("Failed to copy data from device to host")
    }
    fn component_mul_assign(&mut self, other: &Self) {
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(other.context.nbatch(), "component_mul_assign");
        let nstates = self.len();
        let src = other.operand();
        let dest = self.operand_mut();
        launch_assign(&ctx, AssignOp::Mul, dest, nstates, &src);
    }
    fn component_div_assign(&mut self, other: &Self) {
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(other.context.nbatch(), "component_div_assign");
        let nstates = self.len();
        let src = other.operand();
        let dest = self.operand_mut();
        launch_assign(&ctx, AssignOp::Div, dest, nstates, &src);
    }
    fn root_finding(&self, g1: &Self) -> Result<(bool, Self::T, i32), LaError> {
        let nstates = self.len();
        if nstates == 0 {
            return Ok((false, T::zero(), -1));
        }
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(g1.context.nbatch(), "root_finding");
        // as on the CPU backends, the reduction runs over the batches of `self`
        let nbatch = ctx.nbatch();
        assert_eq!(
            nstates,
            g1.len(),
            "Vector length mismatch: {} != {}",
            nstates,
            g1.len()
        );

        let n = nstates as u32;
        let nb = nbatch as u32;
        let g0 = self.operand();
        let g1 = g1.operand();
        // most steps have no root
        let total = flat_count(nstates, nbatch);
        let has_root = reduce_to_cell(&ctx, |_, out| {
            launch!(ctx, &ctx.k::<T>().vec_has_root, CudaContext::grid_1d(total);
                out, g0.ptr, g1.ptr, total, n, nb, g0.stride, g1.stride, g1.nbatch);
        });
        if has_root == 0 {
            return Ok((false, T::zero(), -1));
        }

        // one buffer, so that one copy reads it: the values, the indices and the flags of the
        // blocks. The values are first, because they have the largest alignment.
        let blocks_per_batch = nstates.div_ceil(CUDA_BLOCK_SIZE as usize);
        let nblocks = blocks_per_batch * nbatch;
        let (idxs, flags) = (
            nblocks * size_of::<T>(),
            nblocks * (size_of::<T>() + size_of::<i32>()),
        );
        // SAFETY: the kernel writes every byte, because each block writes its slot
        let results = unsafe { ctx.stream.alloc::<u8>(flags + nblocks * size_of::<i32>()) }
            .expect("Failed to allocate device memory");
        let ptr = device_ptr(&results);
        launch!(ctx, &ctx.k::<T>().vec_root_finding, CudaContext::grid_2d(n, nb);
            ptr, ptr + idxs as u64, ptr + flags as u64, g0.ptr, g1.ptr, n, nb, g0.stride,
            g1.stride, g1.nbatch);
        let results = ctx.stream.clone_dtoh(&results).expect("copy root results");
        let int = |start: usize, i: usize| {
            let start = start + i * size_of::<i32>();
            i32::from_ne_bytes(results[start..start + size_of::<i32>()].try_into().unwrap())
        };
        let value = |i: usize| {
            let ptr = results[i * size_of::<T>()..idxs].as_ptr().cast::<T>();
            // SAFETY: `ptr` is at one of the `nblocks` values of type `T` before `idxs`
            unsafe { ptr.read_unaligned() }
        };

        common_root((0..nbatch).map(|b| {
            let mut root = (false, T::zero(), -1);
            for i in b * blocks_per_batch..(b + 1) * blocks_per_batch {
                root.0 |= int(flags, i) != 0;
                if value(i) > root.1 {
                    (root.1, root.2) = (value(i), int(idxs, i));
                }
            }
            root
        }))
    }
    fn assign_at_indices(&mut self, indices: &Self::Index, value: Self::T) {
        let ctx = self.context.clone();
        let nindices = indices.len();
        if nindices == 0 {
            return;
        }
        let dest = self.operand_mut();
        let nindices_u32 = nindices as u32;
        let (nbatch_u32, dest_stride) = (dest.nbatch, dest.stride);
        let n = flat_count(nindices_u32 as usize, nbatch_u32 as usize);
        let idx = device_ptr(&indices.data);
        launch!(ctx, &ctx.k::<T>().vec_assign_at_indices, CudaContext::grid_1d(n);
            dest.ptr, idx, value, n, nindices_u32, dest_stride);
    }
    fn copy_from_indices(&mut self, other: &Self, indices: &Self::Index) {
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(other.context.nbatch(), "copy_from_indices");
        let src = other.operand();
        let dest = self.operand_mut();
        launch_indexed(
            &ctx,
            &ctx.k::<T>().vec_copy_from_indices,
            dest,
            &src,
            indices,
        );
    }
    fn gather(&mut self, other: &Self, indices: &Self::Index) {
        // as on the CPU backends: the destination is exactly as long as the indices
        assert_eq!(self.len(), indices.len());
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(other.context.nbatch(), "gather");
        let src = other.operand();
        let dest = self.operand_mut();
        launch_indexed(&ctx, &ctx.k::<T>().vec_gather, dest, &src, indices);
    }
    fn gather_batches(&mut self, other: &Self, lanes: &Self::Index) {
        let nstates = self.len();
        let nbatch = self.context.nbatch();
        assert_eq!(
            nstates,
            other.len(),
            "gather_batches: the lanes have different lengths"
        );
        assert_eq!(
            lanes.len(),
            nbatch,
            "gather_batches: there must be one source lane for each lane"
        );
        if nstates == 0 || nbatch == 0 {
            return;
        }
        let ctx = self.context.clone();
        let src = other.operand();
        let dest = self.operand_mut();
        let n = flat_count(nstates, nbatch);
        let idx = device_ptr(&lanes.data);
        launch!(ctx, &ctx.k::<T>().vec_gather_batches, CudaContext::grid_1d(n);
            dest.ptr, src.ptr, idx, n, nstates as u32, dest.stride, src.stride);
    }
    fn scatter(&self, indices: &Self::Index, other: &mut Self) {
        let ctx = other.context.clone();
        ctx.assert_broadcastable_into(self.context.nbatch(), "scatter");
        let src = self.operand();
        let dest = other.operand_mut();
        launch_indexed(&ctx, &ctx.k::<T>().vec_scatter, dest, &src, indices);
    }
    /// The closure is host code, so every operand is copied through host memory.
    ///
    /// This backend has no device path for closures (the kernels are C++, so they cannot run a
    /// Rust closure): `Vector::for_each_batch_mut` and the other closure methods keep their
    /// default and come here. The `cuda-oxide` backend compiles the closure into a kernel.
    fn for_each_batch_mut_host<const M: usize, const N: usize>(
        mut mut_args: [&mut Self; M],
        args: [&Self; N],
        mut f: impl FnMut([&mut [Self::T]; M], [&[Self::T]; N], usize),
    ) {
        assert!(M > 0, "for_each_batch needs at least one mutable operand");
        let nbatch = mut_args[0].context.nbatch();
        {
            let ctx = &mut_args[0].context;
            for arg in mut_args.iter() {
                ctx.assert_broadcastable_into(arg.context.nbatch(), "for_each_batch");
            }
            for arg in args.iter() {
                ctx.assert_broadcastable_into(arg.context.nbatch(), "for_each_batch");
            }
        }
        // The mutable operands carry their own (nstates, nbatch), so the lane slices need no
        // index into `mut_args`.
        let mut host: [(Vec<Self::T>, usize, usize); M] = std::array::from_fn(|i| {
            (
                mut_args[i].clone_as_vec(),
                mut_args[i].len(),
                mut_args[i].context.nbatch(),
            )
        });
        let arg_host: [Vec<Self::T>; N] = args.map(|a| a.clone_as_vec());
        for b in 0..nbatch {
            let ins = std::array::from_fn(|i| {
                let n = args[i].len();
                let ab = broadcast_batch(b, args[i].context.nbatch(), nbatch);
                &arg_host[i][ab * n..(ab + 1) * n]
            });
            let outs = host.each_mut().map(|(h, n, arg_nbatch)| {
                let mb = broadcast_batch(b, *arg_nbatch, nbatch);
                &mut h[mb * *n..(mb + 1) * *n]
            });
            f(outs, ins, b);
        }
        for (v, (h, _, _)) in mut_args.iter_mut().zip(host.iter()) {
            let stream = v.context.stream.clone();
            stream
                .memcpy_htod(h, &mut v.data)
                .expect("Failed to copy data from host to device");
        }
    }
}

// ============================================================
// VectorView / VectorViewMut
// ============================================================

impl<T: ScalarCuda> VectorView<'_> for CudaVecRef<'_, T> {
    type Owned = CudaVec<T>;
    fn get_index(&self, index: IndexType) -> Self::T {
        assert_eq!(
            self.context.nbatch(),
            1,
            "get_index not supported for batched views"
        );
        let mut out = [T::zero()];
        read_at(
            &self.context.stream,
            self.data,
            self.col_offset + index,
            &mut out,
        )
        .expect("Failed to copy data from device to host");
        out[0]
    }
    fn into_owned(self) -> Self::Owned {
        let ctx = self.context.clone();
        // SAFETY: the copy writes every element.
        let data = unsafe { alloc_lanes::<T>(&ctx, self.nstates) };
        let mut ret = CudaVec {
            data,
            context: ctx.clone(),
        };
        // one strided copy for all lanes, contiguous or not
        launch_assign(
            &ctx,
            AssignOp::Copy,
            ret.operand_mut(),
            self.nstates,
            &self.operand(),
        );
        ret
    }
    fn squared_norm(&self, y: &Self::Owned, atol: &Self::Owned, rtol: Self::T) -> Self::T {
        let nstates = self.nstates;
        if nstates == 0 {
            return T::zero();
        }
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(y.context.nbatch(), "squared_norm");
        ctx.assert_broadcastable_into(atol.context.nbatch(), "squared_norm");
        // as on the CPU backends, the reduction runs over the batches of `self` and the kernel
        // broadcasts `y` and `atol` over them
        let nbatch = ctx.nbatch();
        let n = nstates as u32;
        let nb = nbatch as u32;
        let s = self.operand();
        let y = y.operand();
        let a = atol.operand();
        let kern = ctx.k::<T>();
        let max_sum = reduce::<T, _>(&ctx, nstates, nbatch, |out| match out {
            ReduceOut::Small {
                out,
                grid,
                cols_per_block,
            } => {
                launch!(ctx, &kern.vec_squared_norm_small, grid;
                    out, s.ptr, y.ptr, a.ptr, rtol, n, nb, s.stride, y.stride, y.nbatch,
                    a.stride, a.nbatch, cols_per_block);
            }
            ReduceOut::Large {
                out,
                partials,
                grid,
                blocks_per_lane,
            } => {
                launch!(ctx, &kern.vec_squared_norm, grid;
                    out, partials, s.ptr, y.ptr, a.ptr, rtol, n, nb, s.stride, y.stride,
                    y.nbatch, a.stride, a.nbatch, blocks_per_lane);
            }
        });
        T::from_f64(max_sum / nstates as f64).unwrap()
    }
}

impl<'a, T: ScalarCuda> VectorViewMut<'a> for CudaVecMut<'a, T> {
    type Owned = CudaVec<T>;
    type View = CudaVecRef<'a, T>;
    type Index = CudaIndex;
    fn copy_from(&mut self, other: &Self::Owned) {
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(other.context.nbatch(), "copy_from");
        let nstates = self.nstates;
        let src = other.operand();
        let dest = self.operand_mut();
        launch_assign(&ctx, AssignOp::Copy, dest, nstates, &src);
    }
    fn copy_from_view(&mut self, other: &Self::View) {
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(other.context.nbatch(), "copy_from_view");
        let nstates = self.nstates;
        let src = other.operand();
        let dest = self.operand_mut();
        launch_assign(&ctx, AssignOp::Copy, dest, nstates, &src);
    }
    fn set_index(&mut self, index: IndexType, value: Self::T) {
        assert_eq!(
            self.context.nbatch(),
            1,
            "set_index not supported for batched vectors, use fill_index"
        );
        self.fill_index(index, value);
    }
    fn fill_index(&mut self, index: IndexType, value: Self::T) {
        let nbatch = self.context.nbatch();
        assert!(index < self.nstates, "Index out of bounds");
        let ctx = self.context.clone();
        let offset = self.col_offset + index;
        let dest = OperandMut::new(&mut *self.data, offset, self.stride, 1, nbatch);
        launch_fill_strided(&ctx, dest, value);
    }
    fn axpy(&mut self, alpha: Self::T, x: &Self::Owned, beta: Self::T) {
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(x.context.nbatch(), "axpy");
        let nstates = self.nstates;
        let src = x.operand();
        let dest = self.operand_mut();
        launch_axpy(&ctx, dest, nstates, alpha, &src, beta);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `gridDim.y` caps at 65535. The flat launch shape puts the batch on `grid.x`, which caps
    /// at 2^31 - 1.
    #[test]
    fn nbatch_above_grid_y_limit() {
        const NSTATES: usize = 2;
        const NBATCH: usize = 70_000;
        let ctx = CudaContext::default().with_nbatch(NBATCH);
        let mut y = CudaVec::from_element(NSTATES, 1.0, ctx.clone());
        let x = CudaVec::from_element(NSTATES, 2.0, ctx.clone());
        y.axpy(3.0, &x, 10.0);
        let host = y.clone_as_vec();
        assert_eq!(host.len(), NSTATES * NBATCH);
        // 3 * 2 + 10 * 1
        assert!(host.iter().all(|&v| v == 16.0));
    }

    #[test]
    #[should_panic(expected = "exceeds the u32 limit")]
    fn flat_count_overflow() {
        crate::cuda_common::flat_count(1 << 16, 1 << 16);
    }

    /// A thread that did not create the context has no current CUDA context.
    #[test]
    fn ops_on_another_thread() {
        use crate::{matrix::cuda::CudaMat, Matrix};
        let ctx = CudaContext::default();
        let mut y = CudaVec::from_element(4, 1.0, ctx.clone());
        let x = CudaVec::from_element(4, 2.0, ctx.clone());
        let a = CudaMat::<f64>::zeros(4, 4, ctx);
        std::thread::spawn(move || {
            y.axpy(3.0, &x, 1.0);
            assert_eq!(y.squared_norm(&x, &x, 0.0), (7.0f64 / 2.0).powi(2));
            a.gemv(1.0, &x, 1.0, &mut y);
            assert_eq!(y.clone_as_vec(), vec![7.0; 4]);
        })
        .join()
        .unwrap();
    }

    /// `norm(2)`, `norm(1)` and `squared_norm` against host arithmetic.
    ///
    /// The lanes get different magnitudes, so a reduction that dropped the maximum over lanes,
    /// or took the value of lane 0, fails.
    fn check_reductions(nstates: usize, nbatch: usize) {
        const RTOL: f64 = 0.1;
        const ATOL: f64 = 0.25;
        let ctx = CudaContext::default().with_nbatch(nbatch);
        let host: Vec<f64> = (0..nstates * nbatch)
            .map(|i| (1 + i / nstates) as f64 * (1.0 + (i % nstates % 7) as f64))
            .collect();
        let x = CudaVec::from_vec(host.clone(), ctx.clone());
        let atol = CudaVec::from_element(nstates, ATOL, ctx.clone());

        let want = |f: &dyn Fn(&[f64]) -> f64| {
            (0..nbatch)
                .map(|b| f(&host[b * nstates..(b + 1) * nstates]))
                .fold(0.0, f64::max)
        };
        let expected = [
            want(&|l| l.iter().map(|v| v * v).sum::<f64>().sqrt()),
            want(&|l| l.iter().map(|v| v.abs()).sum::<f64>()),
            want(&|l| {
                l.iter()
                    .map(|v| {
                        let r = v / (v.abs() * RTOL + ATOL);
                        r * r
                    })
                    .sum::<f64>()
            }) / nstates as f64,
        ];
        let got = [x.norm(2), x.norm(1), x.squared_norm(&x, &atol, RTOL)];
        for (name, (got, want)) in ["norm(2)", "norm(1)", "squared_norm"]
            .iter()
            .zip(got.iter().zip(expected.iter()))
        {
            // the device sums per warp then across warps, the host in sequence
            assert!(
                ((got - want) / want).abs() < 1e-10,
                "{name} at nstates={nstates} nbatch={nbatch}: {got} != {want}"
            );
        }
    }

    /// [`CUDA_SMALL_NSTATES`] is 85, so 85 uses the several-lanes-per-block kernels and 86 the
    /// one-block-per-lane ones.
    #[test]
    fn reductions_across_the_nstates_threshold() {
        for nstates in [1, 3, 64, 85, 86, 300] {
            for nbatch in [1, 2, 7] {
                check_reductions(nstates, nbatch);
            }
        }
    }

    /// One long lane: `blocks_per_lane > 1`, so several blocks share the lane and
    /// `lane_sum_max` adds a run longer than one.
    #[test]
    fn reduction_with_several_blocks_per_lane() {
        check_reductions(300_000, 1);
    }

    /// Above the 65535 `gridDim.y` limit, on the large path with `nbatch` far above
    /// `target_blocks`, so the lane loop runs many passes.
    #[test]
    fn reduction_above_grid_y_limit() {
        check_reductions(129, 70_000);
    }

    /// A NaN in one lane must win the maximum, so a failed lane fails the error test.
    #[test]
    fn reduction_nan_wins() {
        for nstates in [3, 300] {
            let ctx = CudaContext::default().with_nbatch(3);
            let mut host = vec![1.0; nstates * 3];
            host[nstates + 1] = f64::NAN;
            let x = CudaVec::from_vec(host, ctx);
            assert!(x.norm(2).is_nan(), "nstates={nstates}");
        }
    }

    super::super::generate_vector_tests_nonbatched!(cuda, CudaVec<f64>);
    super::super::generate_vector_tests_nonbatched!(cuda_f32, CudaVec<f32>);

    super::super::generate_vector_tests_batched!(
        cuda,
        CudaVec<f64>,
        CudaContext::default().with_nbatch(2),
        CudaContext::default().with_nbatch(3)
    );
    super::super::generate_vector_tests_batched!(
        cuda_f32,
        CudaVec<f32>,
        CudaContext::default().with_nbatch(2),
        CudaContext::default().with_nbatch(3)
    );
}
