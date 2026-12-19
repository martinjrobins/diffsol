//! Vectors for the `cuda-oxide` backend.
//!
//! The layout, batching and broadcast rules are the same as the `cuda`
//! backend's [`CudaVec`](crate::vector::cuda::CudaVec); what differs is that
//! device memory is a [`cuda_core::DeviceBuffer`] and the kernels are the Rust
//! ones in [`crate::cuda_oxide_kernels`].
//!
//! Both the host types and the kernels are generic over [`ScalarCuda`].

use std::fmt::{self, Debug};
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Sub, SubAssign};

use cuda_core::{
    simt::memory::{memcpy_dtoh_async, memset_d8_async},
    DeviceBuffer, LaunchConfig1D,
};
use cuda_device::atomic::DeviceAtomicU64;
use cuda_host::RowWidth;

use super::{VectorIndex, VectorView, VectorViewMut};
use crate::context::broadcast_batch;
use crate::context::cuda_oxide::{copy_at, read_at};
use crate::cuda_common::flat_count;
use crate::cuda_oxide_kernels::{
    LaneArgs, LaneArgsMut, BLOCK_SIZE, REDUCE_BATCH_SMALL_NSTATES, REDUCE_ELEM_SMALL_NSTATES,
    SMALL_NSTATES, WARPS_PER_BLOCK,
};
use crate::{
    Context, DefaultDenseMatrix, IndexType, OxideContext, OxideMat, ScalarCuda, Scale, Vector,
    VectorCommon,
};

/// Dense vector in GPU memory.
///
/// # Data layout with batching
///
/// When `nbatch > 1`, data is a flat contiguous array of `nstates * nbatch`
/// elements. Batch *b* occupies `[b * nstates, (b+1) * nstates)`. [`len`](Vector::len)
/// returns the per-batch length `nstates`.
pub struct OxideVec<T: ScalarCuda> {
    pub(crate) data: DeviceBuffer<T>,
    pub(crate) context: OxideContext,
}

/// Integer indices in GPU memory, for gather/scatter. Shared across batches.
pub struct OxideIndex {
    pub(crate) data: DeviceBuffer<i32>,
    pub(crate) context: OxideContext,
}

/// Immutable, possibly strided view of a vector's device memory.
///
/// `stride` is the distance between batches and `col_offset` where each
/// batch's `nstates` elements start within it, which is what makes a column of
/// a batched matrix a zero-copy vector view.
pub struct OxideVecRef<'a, T: ScalarCuda> {
    pub(crate) data: &'a DeviceBuffer<T>,
    pub(crate) context: OxideContext,
    pub(crate) nstates: IndexType,
    pub(crate) stride: IndexType,
    pub(crate) col_offset: IndexType,
}

/// Mutable counterpart of [`OxideVecRef`].
pub struct OxideVecMut<'a, T: ScalarCuda> {
    pub(crate) data: &'a mut DeviceBuffer<T>,
    pub(crate) context: OxideContext,
    pub(crate) nstates: IndexType,
    pub(crate) stride: IndexType,
    pub(crate) col_offset: IndexType,
}

// `DeviceBuffer` is not `Debug`, and `VectorCommon` requires it. Print the
// shape rather than the contents: reading the contents would need a device
// copy.
impl<T: ScalarCuda> Debug for OxideVec<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OxideVec")
            .field("nstates", &self.len())
            .field("nbatch", &self.context.nbatch())
            .finish()
    }
}
impl Debug for OxideIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OxideIndex")
            .field("len", &self.data.len())
            .finish()
    }
}
impl<T: ScalarCuda> Debug for OxideVecRef<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OxideVecRef")
            .field("nstates", &self.nstates)
            .field("stride", &self.stride)
            .field("col_offset", &self.col_offset)
            .field("nbatch", &self.context.nbatch())
            .finish()
    }
}
impl<T: ScalarCuda> Debug for OxideVecMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OxideVecMut")
            .field("nstates", &self.nstates)
            .field("stride", &self.stride)
            .field("col_offset", &self.col_offset)
            .field("nbatch", &self.context.nbatch())
            .finish()
    }
}

impl<T: ScalarCuda> Clone for OxideVec<T> {
    fn clone(&self) -> Self {
        let mut data = DeviceBuffer::zeroed(&self.context.stream, self.data.len())
            .expect("Failed to allocate device memory");
        data.copy_from_device_async(&self.data, &self.context.stream)
            .expect("Failed to copy device to device");
        Self {
            data,
            context: self.context.clone(),
        }
    }
}

impl Clone for OxideIndex {
    fn clone(&self) -> Self {
        let mut data = DeviceBuffer::zeroed(&self.context.stream, self.data.len())
            .expect("Failed to allocate device memory");
        data.copy_from_device_async(&self.data, &self.context.stream)
            .expect("Failed to copy device to device");
        Self {
            data,
            context: self.context.clone(),
        }
    }
}

// ============================================================
// Windows: the (offset, stride, nstates, nbatch) view of a buffer that a
// kernel launch actually needs.
// ============================================================

/// The handle a launch takes for `nbatch` batches of `nstates` elements
/// `stride` apart, starting at element `col_offset` of `data`.
///
/// It has to be a `DeviceBuffer`: the generated sync launchers take slice
/// parameters as `&DeviceBuffer<T>` / `&mut DeviceBuffer<T>`, and the
/// destination kernels index `DisjointSlice` by thread, which is only in
/// bounds because the handle starts at the operand's first element.
///
/// It owns nothing -- the caller's [`Operand`] / [`OperandMut`] holds the
/// borrow of the buffer it points into, and `ManuallyDrop` is what keeps the
/// ownership transfer [`DeviceBuffer::from_raw_parts`] documents from turning
/// into a double free.
fn launch_window<T: ScalarCuda>(
    data: &DeviceBuffer<T>,
    col_offset: IndexType,
    stride: IndexType,
    nstates: IndexType,
    nbatch: IndexType,
) -> ManuallyDrop<DeviceBuffer<T>> {
    // the highest element any lane touches is `(nbatch - 1) * stride + nstates - 1`
    let len = (nbatch - 1) * stride + nstates;
    assert!(
        col_offset + len <= data.len(),
        "operand {col_offset}..{} out of bounds for buffer of {}",
        col_offset + len,
        data.len()
    );
    let ptr = data.cu_deviceptr() + (col_offset * std::mem::size_of::<T>()) as u64;
    // SAFETY: `ptr` is inside `data`'s allocation, so it is a `cuMemAlloc*`
    // pointer in `data`'s context with at least `len * size_of::<T>()` bytes
    // behind it.
    ManuallyDrop::new(unsafe { DeviceBuffer::from_raw_parts(ptr, len, data.context().clone()) })
}

/// Runs `f` once per batch lane on the device, one thread per lane.
///
/// A free function rather than the trait method's body because the kernel's
/// closure type parameter has to be named to be turbofished at the launch.
pub(crate) fn launch_for_each_batch<T: ScalarCuda, const M: usize, const N: usize, F>(
    ctx: &OxideContext,
    f: F,
    outs: LaneArgsMut<T, M>,
    ins: LaneArgs<T, N>,
    nbatch: u32,
) where
    F: Fn([&mut [T]; M], [&[T]; N], usize) + Copy + Send,
{
    let cfg = OxideContext::config_1d(nbatch);
    let m = &ctx.module;
    let p = m
        .prepare_vec_for_each_batch::<T, M, N, F>(cfg)
        .expect("prepare vec_for_each_batch");
    m.vec_for_each_batch::<T, M, N, F>(&ctx.stream, &p, f, outs, ins, nbatch)
        .expect("launch vec_for_each_batch");
}

/// Runs `f` once per element of every batch lane on the device, one thread per
/// `(lane, element)` pair.
///
/// A free function for the same reason as [`launch_for_each_batch`].
pub(crate) fn launch_for_each_elem<T: ScalarCuda, const M: usize, const N: usize, F>(
    ctx: &OxideContext,
    f: F,
    outs: LaneArgsMut<T, M>,
    ins: LaneArgs<T, N>,
    nstates: u32,
    nbatch: u32,
) where
    F: Fn([&mut T; M], [&[T]; N], usize, usize) + Copy + Send,
{
    let n = flat_count(nstates as usize, nbatch as usize);
    let cfg = OxideContext::config_1d(n);
    let m = &ctx.module;
    let p = m
        .prepare_vec_for_each_elem::<T, M, N, F>(cfg)
        .expect("prepare vec_for_each_elem");
    m.vec_for_each_elem::<T, M, N, F>(&ctx.stream, &p, f, outs, ins, n, nstates, nbatch)
        .expect("launch vec_for_each_elem");
}

/// Reduces over the batch dimension on the device, picking the arm for this `nstates`.
///
/// A free function for the same reason as [`launch_for_each_batch`]. The per-arm helpers are
/// separate so the timing tests can run both at the same shape.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_reduce_batch<T: ScalarCuda, const N: usize, F, G>(
    ctx: &OxideContext,
    f: F,
    g: G,
    dest: OperandMut<'_, T>,
    ins: LaneArgs<T, N>,
    init: T,
    nstates: u32,
    nbatch: u32,
) where
    F: Fn([&[T]; N], usize, usize) -> T + Copy + Send,
    G: Fn(T, T) -> T + Copy + Send,
{
    if nstates < REDUCE_BATCH_SMALL_NSTATES {
        launch_reduce_batch_small(ctx, f, g, dest, ins, init, nstates, nbatch);
    } else {
        launch_reduce_batch_large(ctx, f, g, dest, ins, init, nstates, nbatch);
    }
}

/// One thread per element, each folding every lane. Enough parallelism only when `nstates` is
/// itself large.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_reduce_batch_large<T: ScalarCuda, const N: usize, F, G>(
    ctx: &OxideContext,
    f: F,
    g: G,
    mut dest: OperandMut<'_, T>,
    ins: LaneArgs<T, N>,
    init: T,
    nstates: u32,
    nbatch: u32,
) where
    F: Fn([&[T]; N], usize, usize) -> T + Copy + Send,
    G: Fn(T, T) -> T + Copy + Send,
{
    // the kernel writes through `get_mut`, so the grid has to cover every element
    let cfg = OxideContext::config_1d(nstates);
    let m = &ctx.module;
    let p = m
        .prepare_vec_reduce_batch::<T, N, F, G>(cfg)
        .expect("prepare vec_reduce_batch");
    m.vec_reduce_batch::<T, N, F, G>(
        &ctx.stream,
        &p,
        f,
        g,
        &mut dest.window,
        ins,
        init,
        nstates,
        nbatch,
    )
    .expect("launch vec_reduce_batch");
}

/// One warp per element, its threads striding over the lanes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_reduce_batch_small<T: ScalarCuda, const N: usize, F, G>(
    ctx: &OxideContext,
    f: F,
    g: G,
    mut dest: OperandMut<'_, T>,
    ins: LaneArgs<T, N>,
    init: T,
    nstates: u32,
    nbatch: u32,
) where
    F: Fn([&[T]; N], usize, usize) -> T + Copy + Send,
    G: Fn(T, T) -> T + Copy + Send,
{
    // one warp per element, capped so a large `nstates` grid-strides instead of over-launching
    let blocks = nstates
        .div_ceil(WARPS_PER_BLOCK as u32)
        .min(ctx.target_blocks);
    let cfg = OxideContext::config_1d_blocks(blocks);
    let m = &ctx.module;
    let p = m
        .prepare_vec_reduce_batch_small::<T, N, F, G>(cfg)
        .expect("prepare vec_reduce_batch_small");
    m.vec_reduce_batch_small::<T, N, F, G>(
        &ctx.stream,
        &p,
        f,
        g,
        &mut dest.window,
        ins,
        init,
        nstates,
        nbatch,
    )
    .expect("launch vec_reduce_batch_small");
}

/// Reduces each lane over its elements on the device, picking the arm for this `nstates`.
///
/// A free function for the same reason as [`launch_for_each_batch`]. The per-arm helpers are
/// separate so the timing tests can run both at the same shape.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_reduce_elem<T: ScalarCuda, const N: usize, F, G>(
    ctx: &OxideContext,
    f: F,
    g: G,
    dest: OperandMut<'_, T>,
    ins: LaneArgs<T, N>,
    init: T,
    nstates: u32,
    nbatch: u32,
) where
    F: Fn([&[T]; N], usize, usize) -> T + Copy + Send,
    G: Fn(T, T) -> T + Copy + Send,
{
    if nstates <= REDUCE_ELEM_SMALL_NSTATES {
        launch_reduce_elem_small(ctx, f, g, dest, ins, init, nstates, nbatch);
    } else {
        launch_reduce_elem_large(ctx, f, g, dest, ins, init, nstates, nbatch);
    }
}

/// One warp per lane, its threads striding over that lane's elements.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_reduce_elem_large<T: ScalarCuda, const N: usize, F, G>(
    ctx: &OxideContext,
    f: F,
    g: G,
    mut dest: OperandMut<'_, T>,
    ins: LaneArgs<T, N>,
    init: T,
    nstates: u32,
    nbatch: u32,
) where
    F: Fn([&[T]; N], usize, usize) -> T + Copy + Send,
    G: Fn(T, T) -> T + Copy + Send,
{
    // one warp per lane, capped so a large `nbatch` grid-strides instead of over-launching
    let blocks = nbatch
        .div_ceil(WARPS_PER_BLOCK as u32)
        .min(ctx.target_blocks);
    let cfg = OxideContext::config_1d_blocks(blocks);
    let m = &ctx.module;
    let p = m
        .prepare_vec_reduce_elem::<T, N, F, G>(cfg)
        .expect("prepare vec_reduce_elem");
    m.vec_reduce_elem::<T, N, F, G>(
        &ctx.stream,
        &p,
        f,
        g,
        &mut dest.window,
        ins,
        init,
        nstates,
        nbatch,
    )
    .expect("launch vec_reduce_elem");
}

/// One thread per lane, walking that lane itself.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_reduce_elem_small<T: ScalarCuda, const N: usize, F, G>(
    ctx: &OxideContext,
    f: F,
    g: G,
    mut dest: OperandMut<'_, T>,
    ins: LaneArgs<T, N>,
    init: T,
    nstates: u32,
    nbatch: u32,
) where
    F: Fn([&[T]; N], usize, usize) -> T + Copy + Send,
    G: Fn(T, T) -> T + Copy + Send,
{
    // one thread per lane, so the grid has to cover every lane
    let cfg = OxideContext::config_1d(nbatch);
    let m = &ctx.module;
    let p = m
        .prepare_vec_reduce_elem_small::<T, N, F, G>(cfg)
        .expect("prepare vec_reduce_elem_small");
    m.vec_reduce_elem_small::<T, N, F, G>(
        &ctx.stream,
        &p,
        f,
        g,
        &mut dest.window,
        ins,
        init,
        nstates,
        nbatch,
    )
    .expect("launch vec_reduce_elem_small");
}

/// One source operand of a launch: where its data starts, how far apart its
/// batches are, and how many batches it has.
pub(crate) struct Operand<'a, T: ScalarCuda> {
    pub(crate) window: ManuallyDrop<DeviceBuffer<T>>,
    _base: PhantomData<&'a DeviceBuffer<T>>,
    pub(crate) stride: u32,
    pub(crate) nbatch: u32,
}

/// The destination operand of a launch.
///
/// Same handle as [`Operand`], built from `&'a mut DeviceBuffer<T>`: the
/// launchers take a destination as `&mut DeviceBuffer<T>` and the device write
/// wants exclusive authority over the range, so the borrow it is built from
/// says so too.
pub(crate) struct OperandMut<'a, T: ScalarCuda> {
    pub(crate) window: ManuallyDrop<DeviceBuffer<T>>,
    _base: PhantomData<&'a mut DeviceBuffer<T>>,
    pub(crate) stride: u32,
    pub(crate) nbatch: u32,
}

impl<'a, T: ScalarCuda> Operand<'a, T> {
    pub(crate) fn new(
        data: &'a DeviceBuffer<T>,
        col_offset: IndexType,
        stride: IndexType,
        nstates: IndexType,
        nbatch: IndexType,
    ) -> Self {
        Self {
            window: launch_window(data, col_offset, stride, nstates, nbatch),
            _base: PhantomData,
            stride: stride as u32,
            nbatch: nbatch as u32,
        }
    }
}

impl<'a, T: ScalarCuda> OperandMut<'a, T> {
    pub(crate) fn new(
        data: &'a mut DeviceBuffer<T>,
        col_offset: IndexType,
        stride: IndexType,
        nstates: IndexType,
        nbatch: IndexType,
    ) -> Self {
        Self {
            window: launch_window(data, col_offset, stride, nstates, nbatch),
            _base: PhantomData,
            stride: stride as u32,
            nbatch: nbatch as u32,
        }
    }
}

impl<T: ScalarCuda> OxideVec<T> {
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
    /// The device address a lane-closure launch hands the kernel.
    ///
    /// An empty operand's buffer has no address to give, and a zero-length slice still has to be
    /// built from a non-null aligned pointer.
    pub(crate) fn device_ptr(&self) -> *mut T {
        if self.is_empty() {
            std::ptr::NonNull::<T>::dangling().as_ptr()
        } else {
            self.data.cu_deviceptr() as *mut T
        }
    }
}

impl<T: ScalarCuda> OxideVecRef<'_, T> {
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

impl<T: ScalarCuda> OxideVecMut<'_, T> {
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
// Kernel launches. Every launch in this module goes through one of these, so
// the `prepare_*` / block-shape bookkeeping lives in one place.
//
// `prepare_*` is called per launch rather than cached. That looks wasteful --
// it re-runs 11 driver attribute queries (8 `cuDeviceGetAttribute`, 3
// `cuFuncGetAttribute`), `cuda-core` memoises none of them, and its own docs
// recommend reusing a `PreparedLaunch`. It was measured before assuming so, at
// `nstates = 3, nbatch = 1000` (`timing_breakdown` in the tests below):
//
//        debug          release
//        1.45us          285ns   prepare alone
//        3.19us         2.38us   launch alone, prepared hoisted out of the loop
//        4.49us         2.4us    the whole public path
//
// In release it is ~12% of the op and hoisting it makes no measurable
// difference -- run-to-run variance on the full path is ~+/-0.35us, several
// times the 285ns at stake. The 1.45us that made it look worth fixing was
// debug-build wrapper overhead, not the driver calls.
//
// A cache would have to be per `OxideContext` (augmented equations run at a
// different `nbatch`, so a device-global one would thrash) and several ways
// wide per kernel (`nout`-length vectors give a second config within one
// context), with a fresh cache on `clone_with_nbatch` but a shared one on
// `Clone`. That is a lot of invariant for 285ns.
//
// ponytail: no prepared-launch cache; revisit only if a profile shows
// `prepare_*` mattering, and prefer memoising the attribute queries upstream in
// `cuda-core` -- they are device and function constants.
// ============================================================

/// The `dest op= rhs` family, all sharing one argument list.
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
/// `Copy`/`Add`/`Sub` may be given a matrix column as the destination, so they
/// take its stride and write through a raw pointer; the other three can only
/// ever have a contiguous destination and stay on the checked path. See the
/// tier discussion in [`crate::cuda_oxide_kernels`].
pub(crate) fn launch_assign<T: ScalarCuda>(
    ctx: &OxideContext,
    op: AssignOp,
    mut dest: OperandMut<'_, T>,
    nstates: IndexType,
    rhs: &Operand<'_, T>,
) {
    if nstates == 0 {
        return;
    }
    let nstates = nstates as u32;
    let (nbatch, stride) = (dest.nbatch, dest.stride);
    let n = flat_count(nstates as usize, nbatch as usize);
    let cfg = OxideContext::config_1d(n);
    let m = &ctx.module;
    let stream = &ctx.stream;
    let d = &mut *dest.window;
    macro_rules! contiguous {
        ($kernel:ident, $prepare:ident) => {{
            let p = m
                .$prepare::<T>(cfg)
                .expect(concat!("prepare ", stringify!($kernel)));
            m.$kernel::<T>(
                stream,
                &p,
                d,
                &rhs.window,
                n,
                nstates,
                rhs.stride,
                rhs.nbatch,
                nbatch,
            )
            .expect(concat!("launch ", stringify!($kernel)))
        }};
    }
    macro_rules! strided {
        ($kernel:ident, $prepare:ident) => {{
            let p = m
                .$prepare::<T>(cfg)
                .expect(concat!("prepare ", stringify!($kernel)));
            m.$kernel::<T>(
                stream,
                &p,
                d,
                &rhs.window,
                n,
                nstates,
                stride,
                rhs.stride,
                rhs.nbatch,
                nbatch,
            )
            .expect(concat!("launch ", stringify!($kernel)))
        }};
    }
    match op {
        AssignOp::Copy => strided!(vec_copy, prepare_vec_copy),
        AssignOp::Add => strided!(vec_add_assign, prepare_vec_add_assign),
        AssignOp::Sub => strided!(vec_sub_assign, prepare_vec_sub_assign),
        AssignOp::SubRev => contiguous!(vec_sub_assign_rev, prepare_vec_sub_assign_rev),
        AssignOp::Mul => contiguous!(vec_mul_assign, prepare_vec_mul_assign),
        AssignOp::Div => contiguous!(vec_div_assign, prepare_vec_div_assign),
    }
}

/// `ret = lhs + rhs` or `ret = lhs - rhs`, allocating into `ret`.
pub(crate) fn launch_binary<T: ScalarCuda>(
    ctx: &OxideContext,
    add: bool,
    mut ret: OperandMut<'_, T>,
    nstates: IndexType,
    lhs: &Operand<'_, T>,
    rhs: &Operand<'_, T>,
) {
    if nstates == 0 {
        return;
    }
    let nstates = nstates as u32;
    let nbatch = ret.nbatch;
    let n = flat_count(nstates as usize, nbatch as usize);
    let cfg = OxideContext::config_1d(n);
    let m = &ctx.module;
    let stream = &ctx.stream;
    let d = &mut *ret.window;
    if add {
        let p = m.prepare_vec_add::<T>(cfg).expect("prepare vec_add");
        m.vec_add::<T>(
            stream,
            &p,
            d,
            &lhs.window,
            &rhs.window,
            n,
            nstates,
            lhs.stride,
            lhs.nbatch,
            rhs.stride,
            rhs.nbatch,
            nbatch,
        )
        .expect("launch vec_add");
    } else {
        let p = m.prepare_vec_sub::<T>(cfg).expect("prepare vec_sub");
        m.vec_sub::<T>(
            stream,
            &p,
            d,
            &lhs.window,
            &rhs.window,
            n,
            nstates,
            lhs.stride,
            lhs.nbatch,
            rhs.stride,
            rhs.nbatch,
            nbatch,
        )
        .expect("launch vec_sub");
    }
}

/// `dest = alpha * x + beta * dest`
pub(crate) fn launch_axpy<T: ScalarCuda>(
    ctx: &OxideContext,
    mut dest: OperandMut<'_, T>,
    nstates: IndexType,
    alpha: T,
    x: &Operand<'_, T>,
    beta: T,
) {
    if nstates == 0 {
        return;
    }
    let nstates = nstates as u32;
    let (nbatch, stride) = (dest.nbatch, dest.stride);
    let n = flat_count(nstates as usize, nbatch as usize);
    let cfg = OxideContext::config_1d(n);
    let m = &ctx.module;
    let p = m.prepare_vec_axpy::<T>(cfg).expect("prepare vec_axpy");
    m.vec_axpy::<T>(
        &ctx.stream,
        &p,
        &mut dest.window,
        &x.window,
        alpha,
        beta,
        n,
        nstates,
        stride,
        x.stride,
        x.nbatch,
        nbatch,
    )
    .expect("launch vec_axpy");
}

/// `dest *= scalar`
pub(crate) fn launch_mul_assign_scalar<T: ScalarCuda>(
    ctx: &OxideContext,
    mut dest: OperandMut<'_, T>,
    nstates: IndexType,
    scalar: T,
) {
    if nstates == 0 {
        return;
    }
    let nstates = nstates as u32;
    let (nbatch, stride) = (dest.nbatch, dest.stride);
    let n = flat_count(nstates as usize, nbatch as usize);
    let cfg = OxideContext::config_1d(n);
    let m = &ctx.module;
    let p = m
        .prepare_vec_mul_assign_scalar::<T>(cfg)
        .expect("prepare vec_mul_assign_scalar");
    m.vec_mul_assign_scalar::<T>(
        &ctx.stream,
        &p,
        &mut dest.window,
        scalar,
        n,
        nstates,
        stride,
        nbatch,
    )
    .expect("launch vec_mul_assign_scalar");
}

/// `ret = scalar * src`
pub(crate) fn launch_mul_scalar<T: ScalarCuda>(
    ctx: &OxideContext,
    mut ret: OperandMut<'_, T>,
    nstates: IndexType,
    src: &Operand<'_, T>,
    scalar: T,
) {
    if nstates == 0 {
        return;
    }
    let nstates = nstates as u32;
    let nbatch = ret.nbatch;
    let n = flat_count(nstates as usize, nbatch as usize);
    let cfg = OxideContext::config_1d(n);
    let m = &ctx.module;
    let p = m
        .prepare_vec_mul_scalar::<T>(cfg)
        .expect("prepare vec_mul_scalar");
    m.vec_mul_scalar::<T>(
        &ctx.stream,
        &p,
        &mut ret.window,
        &src.window,
        scalar,
        n,
        nstates,
        src.stride,
        src.nbatch,
        nbatch,
    )
    .expect("launch vec_mul_scalar");
}

/// `dest = value`
pub(crate) fn launch_fill<T: ScalarCuda>(
    ctx: &OxideContext,
    mut dest: OperandMut<'_, T>,
    nstates: IndexType,
    value: T,
) {
    if nstates == 0 {
        return;
    }
    let n = flat_count(nstates, dest.nbatch as usize);
    let cfg = OxideContext::config_1d(n);
    let m = &ctx.module;
    let p = m.prepare_vec_fill::<T>(cfg).expect("prepare vec_fill");
    m.vec_fill::<T>(&ctx.stream, &p, &mut dest.window, value, n)
        .expect("launch vec_fill");
}

/// `dest[b * stride] = value` for every lane `b`
fn launch_fill_strided<T: ScalarCuda>(ctx: &OxideContext, mut dest: OperandMut<'_, T>, value: T) {
    let cfg = OxideContext::config_1d(dest.nbatch);
    let m = &ctx.module;
    let p = m
        .prepare_vec_fill_strided::<T>(cfg)
        .expect("prepare vec_fill_strided");
    m.vec_fill_strided::<T>(
        &ctx.stream,
        &p,
        &mut dest.window,
        value,
        dest.nbatch,
        dest.stride,
    )
    .expect("launch vec_fill_strided");
}

/// Where one of the reduction kernels writes, and the geometry it runs at.
///
/// Which arm a reduction gets is decided by `nstates` against
/// [`SMALL_NSTATES`]; see the section comment above the kernels.
enum ReduceOut<'a, T: ScalarCuda> {
    /// A block owns `cols_per_block` whole lanes, so a lane sum is complete
    /// inside one block and the cross-lane maximum is taken on the device.
    Small {
        out: &'a DeviceBuffer<DeviceAtomicU64>,
        cfg: LaunchConfig1D,
        cols_per_block: u32,
    },
    /// One block per lane, or `blocks_per_lane` of them sharing a lane when
    /// there are too few lanes to fill the device. A block that owns its whole
    /// lane folds into `out` itself; the shared-lane case writes `partials` for
    /// `lane_sum_max`, so the kernel takes both.
    Large {
        out: &'a DeviceBuffer<DeviceAtomicU64>,
        partials: &'a mut DeviceBuffer<T>,
        cfg: LaunchConfig1D,
        blocks_per_lane: u32,
    },
}

/// Runs one of the reductions and returns the largest per-lane sum.
///
/// Both shapes leave the maximum in a single device `u64` -- the IEEE bit
/// pattern, which is monotonic for the non-negative sums these kernels produce
/// -- so the host reads back 8 bytes whatever `nbatch` is. `sqrt`, `powf(1/k)`
/// and `/nstates` are all monotonic on non-negative values, so callers apply
/// theirs to this maximum instead of per lane.
///
/// The buffers come from the context's [`ReduceScratch`] rather than a fresh
/// allocation, which is what makes this cost the kernel and one 8-byte readback
/// instead of a `cuMemAlloc`/`cuMemFree` pair.
fn reduce<T: ScalarCuda, F>(
    ctx: &OxideContext,
    nstates: IndexType,
    nbatch: IndexType,
    launch: F,
) -> f64
where
    F: FnOnce(ReduceOut<'_, T>),
{
    let stream = &ctx.stream;
    stream
        .context()
        .bind_to_thread()
        .expect("Failed to bind CUDA context");
    let mut guard = ctx
        .scratch
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let scratch = &mut *guard;
    // SAFETY: `out` is one live 8-byte cell, and zero is the identity for the
    // `atom.max` the kernels fold into it.
    unsafe {
        memset_d8_async(
            scratch.out.cu_deviceptr(),
            0,
            scratch.out.num_bytes(),
            stream.cu_stream(),
        )
    }
    .expect("Failed to clear reduction output");
    let out = &scratch.out;

    if nstates as u32 <= SMALL_NSTATES {
        let cols_per_block = BLOCK_SIZE / nstates as u32;
        launch(ReduceOut::Small {
            out,
            cfg: OxideContext::config_1d_blocks((nbatch as u32).div_ceil(cols_per_block)),
            cols_per_block,
        });
    } else {
        // Fill the device: one block per lane when there are enough lanes,
        // several sharing a lane when there are not -- `nbatch = 1` with a long
        // state vector would otherwise reduce on a single SM. Capped at the
        // blocks a lane can actually keep busy.
        let blocks_per_lane = (ctx.target_blocks / nbatch as u32)
            .max(1)
            .min((nstates as u32).div_ceil(BLOCK_SIZE));
        let lanes_per_pass = (nbatch as u32).min(ctx.target_blocks.div_ceil(blocks_per_lane));
        // The kernels write `blocks_per_lane * nbatch` slots, which is at most
        // `max(nbatch, target_blocks)` -- how `ReduceScratch` sizes `partials`.
        let partials = &mut scratch.partials;
        // the scratch is sized and aligned for `f64`, the widest `ScalarCuda`
        const { assert!(size_of::<T>() <= size_of::<f64>() && align_of::<T>() <= align_of::<f64>()) };
        let len = partials.len() / size_of::<T>();
        // SAFETY: the whole of `partials`' allocation, which `ReduceScratch::new` checks is
        // aligned for `f64` and so for `T`, and `ManuallyDrop` leaves freeing it to `scratch`.
        let mut partials = ManuallyDrop::new(unsafe {
            DeviceBuffer::<T>::from_raw_parts(
                partials.cu_deviceptr(),
                len,
                partials.context().clone(),
            )
        });
        launch(ReduceOut::Large {
            out,
            partials: &mut partials,
            cfg: OxideContext::config_1d_blocks(blocks_per_lane * lanes_per_pass),
            blocks_per_lane,
        });
        if blocks_per_lane > 1 {
            // lanes spanned several blocks, so no block wrote a whole lane sum
            let m = &ctx.module;
            let cfg = OxideContext::config_1d(nbatch as u32);
            let p = m
                .prepare_lane_sum_max::<T>(cfg)
                .expect("prepare lane_sum_max");
            m.lane_sum_max::<T>(stream, &p, out, &partials, nbatch as u32, blocks_per_lane)
                .expect("launch lane_sum_max");
        }
    }

    // SAFETY: `out` is one `u64`-sized cell and `readback` one pinned `u64`; the
    // event completes the copy before it is read.
    unsafe {
        memcpy_dtoh_async(
            scratch.readback.as_mut_ptr(),
            scratch.out.cu_deviceptr(),
            scratch.out.num_bytes(),
            stream.cu_stream(),
        )
    }
    .and_then(|()| scratch.done.record(stream))
    .and_then(|()| scratch.done.synchronize())
    .expect("Failed to copy reduction output");
    f64::from_bits(scratch.readback.as_slice()[0])
}

impl OxideContext {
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
        let m = &self.module;
        let max_sum = reduce(self, nstates, nbatch, |out| match out {
            ReduceOut::Small {
                out,
                cfg,
                cols_per_block,
            } => {
                if k == 2 {
                    let p = m
                        .prepare_vec_norm_small::<T>(cfg)
                        .expect("prepare vec_norm_small");
                    m.vec_norm_small::<T>(
                        &self.stream,
                        &p,
                        out,
                        &x.window,
                        n,
                        nb,
                        x.stride,
                        cols_per_block,
                    )
                    .expect("launch vec_norm_small");
                } else {
                    let p = m
                        .prepare_vec_norm_lk_small::<T>(cfg)
                        .expect("prepare vec_norm_lk_small");
                    m.vec_norm_lk_small::<T>(
                        &self.stream,
                        &p,
                        out,
                        &x.window,
                        n,
                        nb,
                        x.stride,
                        cols_per_block,
                        k,
                    )
                    .expect("launch vec_norm_lk_small");
                }
            }
            ReduceOut::Large {
                out,
                partials,
                cfg,
                blocks_per_lane,
            } => {
                if k == 2 {
                    let p = m.prepare_vec_norm::<T>(cfg).expect("prepare vec_norm");
                    m.vec_norm::<T>(
                        &self.stream,
                        &p,
                        out,
                        partials,
                        &x.window,
                        n,
                        nb,
                        x.stride,
                        blocks_per_lane,
                    )
                    .expect("launch vec_norm");
                } else {
                    let p = m
                        .prepare_vec_norm_lk::<T>(cfg)
                        .expect("prepare vec_norm_lk");
                    m.vec_norm_lk::<T>(
                        &self.stream,
                        &p,
                        out,
                        partials,
                        &x.window,
                        n,
                        nb,
                        x.stride,
                        blocks_per_lane,
                        k,
                    )
                    .expect("launch vec_norm_lk");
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

impl<T: ScalarCuda> DefaultDenseMatrix for OxideVec<T> {
    type M = OxideMat<T>;
}

macro_rules! impl_vector_common {
    ($vec:ty) => {
        impl<T: ScalarCuda> VectorCommon for $vec {
            type T = T;
            type C = OxideContext;
            type Inner = DeviceBuffer<T>;
            fn inner(&self) -> &Self::Inner {
                self.data
            }
        }
    };
    (owned $vec:ty) => {
        impl<T: ScalarCuda> VectorCommon for $vec {
            type T = T;
            type C = OxideContext;
            type Inner = DeviceBuffer<T>;
            fn inner(&self) -> &Self::Inner {
                &self.data
            }
        }
    };
}
impl_vector_common!(owned OxideVec<T>);
impl_vector_common!(OxideVecRef<'_, T>);
impl_vector_common!(OxideVecMut<'_, T>);

// ============================================================
// Operators, fanned out over the operand flavours. Mirrors the `cuda`
// backend's macro set.
// ============================================================

/// Allocating binary op: `&lhs + &rhs -> OxideVec`.
macro_rules! impl_binary_ref_ref {
    ([$($g:tt)*], $Op:ident, $method:ident, $add:expr, $label:expr, $Lhs:ty, $Rhs:ty) => {
        impl<$($g)*> $Op<$Rhs> for $Lhs {
            type Output = OxideVec<T>;
            fn $method(self, rhs: $Rhs) -> OxideVec<T> {
                let ctx = self.context.clone();
                // neither operand is owned, so the result carries the left-hand side's batch
                // count and `rhs` broadcasts into it
                ctx.assert_broadcastable_into(rhs.context.nbatch(), $label);
                let nstates = self.len();
                let mut ret = OxideVec::zeros(nstates, ctx.clone());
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

/// `self` is the owned operand, so it is the destination and the in-place op is
/// the whole implementation.
macro_rules! impl_binary_owned_lhs {
    ($Op:ident, $method:ident, $AssignOp:ident, $assign:ident, $Rhs:ty) => {
        impl<'a, T: ScalarCuda> $Op<$Rhs> for OxideVec<T> {
            type Output = OxideVec<T>;
            fn $method(mut self, rhs: $Rhs) -> Self::Output {
                $AssignOp::$assign(&mut self, rhs);
                self
            }
        }
    };
}

/// `rhs` is the owned operand, so it is the destination. A commutative op is
/// the in-place op with the operands swapped; a non-commutative one launches
/// the reversed assign kernel (`dest = src - dest`) instead.
macro_rules! impl_binary_owned_rhs {
    (commutes, $Op:ident, $method:ident, $AssignOp:ident, $assign:ident, $Lhs:ty, $label:expr) => {
        impl<'a, T: ScalarCuda> $Op<OxideVec<T>> for $Lhs {
            type Output = OxideVec<T>;
            fn $method(self, mut rhs: OxideVec<T>) -> Self::Output {
                $AssignOp::$assign(&mut rhs, self);
                rhs
            }
        }
    };
    (noncommutes, $Op:ident, $method:ident, $AssignOp:ident, $assign:ident, $Lhs:ty, $label:expr) => {
        impl<'a, T: ScalarCuda> $Op<OxideVec<T>> for $Lhs {
            type Output = OxideVec<T>;
            fn $method(self, mut rhs: OxideVec<T>) -> Self::Output {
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
        impl_binary_owned_lhs!($Op, $method, $AssignOp, $assign, OxideVec<T>);
        impl_binary_owned_lhs!($Op, $method, $AssignOp, $assign, &OxideVec<T>);
        impl_binary_owned_lhs!($Op, $method, $AssignOp, $assign, OxideVecRef<'a, T>);
        impl_binary_owned_lhs!($Op, $method, $AssignOp, $assign, &OxideVecRef<'a, T>);
        impl_binary_owned_rhs!($commutes, $Op, $method, $AssignOp, $assign, OxideVecRef<'a, T>, $label);
        impl_binary_owned_rhs!($commutes, $Op, $method, $AssignOp, $assign, &OxideVec<T>, $label);
        impl_binary_ref_ref!(['a, T: ScalarCuda], $Op, $method, $add, $label, OxideVecRef<'a, T>, &OxideVec<T>);
        impl_binary_ref_ref!(['a, 'b, T: ScalarCuda], $Op, $method, $add, $label, OxideVecRef<'a, T>, OxideVecRef<'b, T>);
        impl_binary_ref_ref!(['a, 'b, T: ScalarCuda], $Op, $method, $add, $label, OxideVecRef<'a, T>, &OxideVecRef<'b, T>);
        impl_binary_ref_ref!([T: ScalarCuda], $Op, $method, $add, $label, &OxideVec<T>, &OxideVec<T>);
        impl_binary_ref_ref!(['a, T: ScalarCuda], $Op, $method, $add, $label, &OxideVec<T>, OxideVecRef<'a, T>);
        impl_binary_ref_ref!(['a, T: ScalarCuda], $Op, $method, $add, $label, &OxideVec<T>, &OxideVecRef<'a, T>);
    };
}

/// Both destinations (an owned vector and a mutable view) against both source
/// flavours.
macro_rules! impl_assign_set {
    ($Op:ident, $method:ident, $op:expr, $label:expr) => {
        impl_assign!([T: ScalarCuda], $Op, $method, $op, $label, OxideVec<T>, &OxideVec<T>, OxideVec<T>);
        impl_assign!(['a, T: ScalarCuda], $Op, $method, $op, $label, OxideVec<T>, &OxideVecRef<'a, T>, OxideVecRef<'a, T>);
        impl_assign!(['a, T: ScalarCuda], $Op, $method, $op, $label, OxideVecMut<'a, T>, &OxideVec<T>, OxideVec<T>);
        impl_assign!(
            ['a, 'b, T: ScalarCuda], $Op, $method, $op, $label,
            OxideVecMut<'a, T>, &OxideVecRef<'b, T>, OxideVecRef<'b, T>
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
            type Output = OxideVec<T>;
            fn mul(self, rhs: Scale<T>) -> Self::Output {
                let ctx = self.context.clone();
                let nstates = self.len();
                let mut ret = OxideVec::zeros(nstates, ctx.clone());
                let src = self.operand();
                let ret_op = ret.operand_mut();
                launch_mul_scalar(&ctx, ret_op, nstates, &src, rhs.value());
                ret
            }
        }
    };
}

impl_mul_scalar_alloc!([T: ScalarCuda], &OxideVec<T>);
impl_mul_scalar_alloc!(['a, T: ScalarCuda], OxideVecRef<'a, T>);
impl_mul_scalar_alloc!(['a, T: ScalarCuda], OxideVecMut<'a, T>);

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

impl_mul_assign_scalar!([T: ScalarCuda], OxideVec<T>);
impl_mul_assign_scalar!(['a, T: ScalarCuda], OxideVecMut<'a, T>);

impl<T: ScalarCuda> Mul<Scale<T>> for OxideVec<T> {
    type Output = OxideVec<T>;
    fn mul(mut self, rhs: Scale<T>) -> Self::Output {
        MulAssign::mul_assign(&mut self, rhs);
        self
    }
}

impl<T: ScalarCuda> Div<Scale<T>> for OxideVec<T> {
    type Output = OxideVec<T>;
    fn div(self, rhs: Scale<T>) -> Self::Output {
        self.mul(Scale(T::one() / rhs.value()))
    }
}

// ============================================================
// VectorIndex
// ============================================================

impl VectorIndex for OxideIndex {
    type C = OxideContext;
    fn context(&self) -> &Self::C {
        &self.context
    }
    fn len(&self) -> IndexType {
        self.data.len() as IndexType
    }
    fn zeros(len: IndexType, ctx: Self::C) -> Self {
        let data =
            DeviceBuffer::zeroed(&ctx.stream, len).expect("Failed to allocate device memory");
        Self { data, context: ctx }
    }
    fn clone_as_vec(&self) -> Vec<IndexType> {
        self.data
            .to_host_vec(&self.context.stream)
            .expect("Failed to copy data from device to host")
            .into_iter()
            .map(|x| x as IndexType)
            .collect()
    }
    fn from_vec(v: Vec<IndexType>, ctx: Self::C) -> Self {
        let v: Vec<i32> = v.into_iter().map(|x| x as i32).collect();
        let data = DeviceBuffer::from_host(&ctx.stream, &v).expect("Failed to copy host to device");
        Self { data, context: ctx }
    }
}

// ============================================================
// Vector
// ============================================================

impl<T: ScalarCuda> Vector for OxideVec<T> {
    type View<'a> = OxideVecRef<'a, T>;
    type ViewMut<'a> = OxideVecMut<'a, T>;
    type Index = OxideIndex;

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
        let data =
            DeviceBuffer::from_host(&ctx.stream, slice).expect("Failed to copy host to device");
        Self { data, context: ctx }
    }
    fn from_element(nstates: usize, value: Self::T, ctx: Self::C) -> Self {
        let mut ret = Self::zeros(nstates, ctx);
        ret.fill(value);
        ret
    }
    fn zeros(nstates: usize, ctx: Self::C) -> Self {
        let total = nstates * ctx.nbatch();
        let data =
            DeviceBuffer::zeroed(&ctx.stream, total).expect("Failed to allocate device memory");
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
        OxideVecRef {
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
        OxideVecMut {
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
        OxideVecRef {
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
        OxideVecMut {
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
        // `alpha` is already one contiguous value per lane on the device, which
        // is exactly what the kernel reads -- no staging buffer needed
        let alpha_op = alpha.operand();
        let mut dest = self.operand_mut();
        let nbatch_u32 = dest.nbatch;
        let n = flat_count(nstates_u32 as usize, nbatch_u32 as usize);
        let cfg = OxideContext::config_1d(n);
        let m = &ctx.module;
        let p = m
            .prepare_vec_batched_axpy::<T>(cfg)
            .expect("prepare vec_batched_axpy");
        m.vec_batched_axpy::<T>(
            &ctx.stream,
            &p,
            &mut dest.window,
            &src.window,
            &alpha_op.window,
            beta,
            n,
            nstates_u32,
            src.stride,
            src.nbatch,
            nbatch_u32,
        )
        .expect("launch vec_batched_axpy");
    }
    fn clone_as_vec(&self) -> Vec<Self::T> {
        self.data
            .to_host_vec(&self.context.stream)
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
    fn root_finding(&self, g1: &Self) -> (bool, Self::T, i32) {
        let nstates = self.len();
        if nstates == 0 {
            return (false, T::zero(), -1);
        }
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(g1.context.nbatch(), "root_finding");
        // as on the CPU backends, the reduction runs over `self`'s batches
        let nbatch = ctx.nbatch();
        assert_eq!(
            nstates,
            g1.len(),
            "Vector length mismatch: {} != {}",
            nstates,
            g1.len()
        );

        let n = nstates as u32;
        let blocks_per_batch = n.div_ceil(BLOCK_SIZE);
        let total = blocks_per_batch as usize * nbatch;
        let stream = &ctx.stream;
        let mut max_vals =
            DeviceBuffer::<T>::zeroed(stream, total).expect("Failed to allocate max_vals");
        let mut max_idxs =
            DeviceBuffer::<i32>::zeroed(stream, total).expect("Failed to allocate max_idxs");
        let mut flags =
            DeviceBuffer::<i32>::zeroed(stream, total).expect("Failed to allocate flags");
        let g0_op = self.operand();
        let g1_op = g1.operand();
        {
            let cfg = OxideContext::config_2d(n, nbatch as u32);
            let m = &ctx.module;
            let p = m
                .prepare_vec_root_finding::<T>(cfg)
                .expect("prepare vec_root_finding");
            m.vec_root_finding::<T>(
                stream,
                &p,
                RowWidth::new(&mut max_vals, blocks_per_batch),
                RowWidth::new(&mut max_idxs, blocks_per_batch),
                RowWidth::new(&mut flags, blocks_per_batch),
                &g0_op.window,
                &g1_op.window,
                n,
                nbatch as u32,
                g0_op.stride,
                g1_op.stride,
                g1_op.nbatch,
            )
            .expect("launch vec_root_finding");
        }
        let h_max_vals = max_vals.to_host_vec(stream).expect("copy max_vals");
        let h_max_idxs = max_idxs.to_host_vec(stream).expect("copy max_idxs");
        let h_flags = flags.to_host_vec(stream).expect("copy flags");

        let mut first_result: Option<(bool, T, i32)> = None;
        for b in 0..nbatch {
            let start = b * blocks_per_batch as usize;
            let end = start + blocks_per_batch as usize;
            let found_root = h_flags[start..end].iter().any(|&f| f != 0);
            let mut max_val = T::zero();
            let mut max_idx = -1;
            for i in start..end {
                if h_max_vals[i] > max_val {
                    max_val = h_max_vals[i];
                    max_idx = h_max_idxs[i];
                }
            }
            let result = (found_root, max_val, max_idx);
            if let Some(ref first) = first_result {
                if first.0 != result.0 || first.2 != result.2 {
                    panic!(
                        "Root finding results differ across batches: batch 0 = {:?}, batch {} = {:?}",
                        first, b, result
                    );
                }
            } else {
                first_result = Some(result);
            }
        }
        first_result.unwrap()
    }
    fn assign_at_indices(&mut self, indices: &Self::Index, value: Self::T) {
        let ctx = self.context.clone();
        let nindices = indices.len();
        if nindices == 0 {
            return;
        }
        let mut dest = self.operand_mut();
        let nindices_u32 = nindices as u32;
        let (nbatch_u32, dest_stride) = (dest.nbatch, dest.stride);
        let n = flat_count(nindices_u32 as usize, nbatch_u32 as usize);
        let cfg = OxideContext::config_1d(n);
        let m = &ctx.module;
        let p = m
            .prepare_vec_assign_at_indices::<T>(cfg)
            .expect("prepare vec_assign_at_indices");
        m.vec_assign_at_indices::<T>(
            &ctx.stream,
            &p,
            &mut dest.window,
            &indices.data,
            value,
            n,
            nindices_u32,
            dest_stride,
        )
        .expect("launch vec_assign_at_indices");
    }
    fn copy_from_indices(&mut self, other: &Self, indices: &Self::Index) {
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(other.context.nbatch(), "copy_from_indices");
        let nindices = indices.len();
        if nindices == 0 {
            return;
        }
        let src = other.operand();
        let mut dest = self.operand_mut();
        let nindices_u32 = nindices as u32;
        let (nbatch_u32, dest_stride) = (dest.nbatch, dest.stride);
        let n = flat_count(nindices_u32 as usize, nbatch_u32 as usize);
        let cfg = OxideContext::config_1d(n);
        let m = &ctx.module;
        let p = m
            .prepare_vec_copy_from_indices::<T>(cfg)
            .expect("prepare vec_copy_from_indices");
        m.vec_copy_from_indices::<T>(
            &ctx.stream,
            &p,
            &mut dest.window,
            &src.window,
            &indices.data,
            n,
            nindices_u32,
            dest_stride,
            src.stride,
            src.nbatch,
            nbatch_u32,
        )
        .expect("launch vec_copy_from_indices");
    }
    fn gather(&mut self, other: &Self, indices: &Self::Index) {
        // as on the CPU backends: the destination is exactly the indices long
        assert_eq!(self.len(), indices.len());
        let ctx = self.context.clone();
        ctx.assert_broadcastable_into(other.context.nbatch(), "gather");
        let nindices = indices.len();
        if nindices == 0 {
            return;
        }
        let src = other.operand();
        let mut dest = self.operand_mut();
        let nindices_u32 = nindices as u32;
        let (nbatch_u32, dest_stride) = (dest.nbatch, dest.stride);
        let n = flat_count(nindices_u32 as usize, nbatch_u32 as usize);
        let cfg = OxideContext::config_1d(n);
        let m = &ctx.module;
        let p = m.prepare_vec_gather::<T>(cfg).expect("prepare vec_gather");
        m.vec_gather::<T>(
            &ctx.stream,
            &p,
            &mut dest.window,
            &src.window,
            &indices.data,
            n,
            nindices_u32,
            dest_stride,
            src.stride,
            src.nbatch,
            nbatch_u32,
        )
        .expect("launch vec_gather");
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
        let mut dest = self.operand_mut();
        let n = flat_count(nstates, nbatch);
        let cfg = OxideContext::config_1d(n);
        let m = &ctx.module;
        let p = m
            .prepare_vec_gather_batches::<T>(cfg)
            .expect("prepare vec_gather_batches");
        m.vec_gather_batches::<T>(
            &ctx.stream,
            &p,
            &mut dest.window,
            &src.window,
            &lanes.data,
            n,
            nstates as u32,
            dest.stride,
            src.stride,
        )
        .expect("launch vec_gather_batches");
    }
    fn scatter(&self, indices: &Self::Index, other: &mut Self) {
        let ctx = other.context.clone();
        ctx.assert_broadcastable_into(self.context.nbatch(), "scatter");
        let nindices = indices.len();
        if nindices == 0 {
            return;
        }
        let src = self.operand();
        let mut dest = other.operand_mut();
        let nindices_u32 = nindices as u32;
        let (nbatch_u32, dest_stride) = (dest.nbatch, dest.stride);
        let n = flat_count(nindices_u32 as usize, nbatch_u32 as usize);
        let cfg = OxideContext::config_1d(n);
        let m = &ctx.module;
        let p = m
            .prepare_vec_scatter::<T>(cfg)
            .expect("prepare vec_scatter");
        m.vec_scatter::<T>(
            &ctx.stream,
            &p,
            &mut dest.window,
            &src.window,
            &indices.data,
            n,
            nindices_u32,
            dest_stride,
            src.stride,
            src.nbatch,
            nbatch_u32,
        )
        .expect("launch vec_scatter");
    }
    /// The closure runs on the host, so every operand is staged through host
    /// memory. [`Vector::for_each_batch_mut`] below compiles the closure into a
    /// kernel instead.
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
        // The mutable operands carry their own (nstates, nbatch) so the lane
        // slices need no index into `mut_args`.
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
            v.data
                .copy_from_host(&stream, h)
                .expect("Failed to copy data from host to device");
        }
    }

    /// The closure is run one lane per thread, so no operand travels through host memory.
    ///
    /// Panics if a written operand has fewer lanes than the output..
    fn for_each_batch_mut<const M: usize, const N: usize>(
        mut_args: [&mut Self; M],
        args: [&Self; N],
        f: impl Fn([&mut [Self::T]; M], [&[Self::T]; N], usize) + Copy + Send,
    ) {
        let nbatch = check_lane_operands(&mut_args, &args, "for_each_batch");
        let ctx = mut_args[0].context.clone();
        let outs = LaneArgsMut {
            ptr: std::array::from_fn(|i| mut_args[i].device_ptr()),
            nstates: std::array::from_fn(|i| mut_args[i].len() as u32),
        };
        let ins = lane_args_in(&args);
        launch_for_each_batch(&ctx, f, outs, ins, nbatch as u32);
    }

    /// The closure is run one thread per `(lane, element)` pair, so no operand travels through
    /// host memory.
    ///
    /// Panics if a written operand has fewer lanes than the output, or if the written operands
    /// differ in length.
    fn for_each_elem_mut<const M: usize, const N: usize>(
        mut_args: [&mut Self; M],
        args: [&Self; N],
        f: impl Fn([&mut Self::T; M], [&[Self::T]; N], usize, usize) + Copy + Send,
    ) {
        let nbatch = check_lane_operands(&mut_args, &args, "for_each_elem");
        let ctx = mut_args[0].context.clone();
        let nstates = mut_args[0].len();
        assert!(
            mut_args.iter().all(|a| a.len() == nstates),
            "for_each_elem_mut hands the closure one element index, so every mutable operand \
             needs the same length"
        );
        if nstates == 0 || nbatch == 0 {
            return;
        }
        let outs = LaneArgsMut {
            ptr: std::array::from_fn(|i| mut_args[i].device_ptr()),
            nstates: [nstates as u32; M],
        };
        let ins = lane_args_in(&args);
        launch_for_each_elem(&ctx, f, outs, ins, nstates as u32, nbatch as u32);
    }

    /// The reduction runs on the device, so no operand travels through host memory.
    ///
    /// Panics if `dest` is batched, or if `N == 0`.
    fn reduce_batch<const N: usize>(
        dest: &mut Self,
        args: [&Self; N],
        init: Self::T,
        map: impl Fn([&[Self::T]; N], usize, usize) -> Self::T + Copy + Send,
        combine: impl Fn(Self::T, Self::T) -> Self::T + Copy + Send,
    ) {
        assert!(N > 0, "reduce_batch takes the lane count from args[0]");
        assert_eq!(
            dest.context.nbatch(),
            1,
            "reduce_batch removes the batch dimension, so dest must be unbatched"
        );
        let nstates = dest.len();
        let nbatch = args[0].context.nbatch();
        for arg in args.iter() {
            args[0]
                .context
                .assert_broadcastable_into(arg.context.nbatch(), "reduce_batch");
        }
        if nstates == 0 || nbatch == 0 {
            return;
        }
        let ctx = dest.context.clone();
        let ins = lane_args_in(&args);
        launch_reduce_batch(
            &ctx,
            map,
            combine,
            dest.operand_mut(),
            ins,
            init,
            nstates as u32,
            nbatch as u32,
        );
    }

    /// The reduction runs on the device, so no operand travels through host memory.
    ///
    /// Panics if `dest` is not a batched scalar, or if `N == 0`.
    fn reduce_elem<const N: usize>(
        dest: &mut Self,
        args: [&Self; N],
        init: Self::T,
        map: impl Fn([&[Self::T]; N], usize, usize) -> Self::T + Copy + Send,
        combine: impl Fn(Self::T, Self::T) -> Self::T + Copy + Send,
    ) {
        assert!(N > 0, "reduce_elem takes the element range from args[0]");
        assert_eq!(
            dest.len(),
            1,
            "reduce_elem removes the element dimension, so dest must be a batched scalar"
        );
        let nbatch = dest.context.nbatch();
        for arg in args.iter() {
            dest.context
                .assert_broadcastable_into(arg.context.nbatch(), "reduce_elem");
        }
        let nstates = args[0].len();
        if nstates == 0 || nbatch == 0 {
            return;
        }
        let ctx = dest.context.clone();
        let ins = lane_args_in(&args);
        launch_reduce_elem(
            &ctx,
            map,
            combine,
            dest.operand_mut(),
            ins,
            init,
            nstates as u32,
            nbatch as u32,
        );
    }
}

/// The operand shapes a device lane closure needs, and the lane count it runs at.
///
/// Shared by [`Vector::for_each_batch_mut`] and [`Vector::for_each_elem_mut`].
fn check_lane_operands<T: ScalarCuda, const M: usize, const N: usize>(
    mut_args: &[&mut OxideVec<T>; M],
    args: &[&OxideVec<T>; N],
    name: &str,
) -> IndexType {
    assert!(M > 0, "{name} needs at least one mutable operand");
    let ctx = &mut_args[0].context;
    let nbatch = ctx.nbatch();
    for arg in mut_args.iter() {
        ctx.assert_broadcastable_into(arg.context.nbatch(), name);
    }
    for arg in args.iter() {
        ctx.assert_broadcastable_into(arg.context.nbatch(), name);
    }
    assert!(
        mut_args.iter().all(|a| a.context.nbatch() == nbatch),
        "{name}_mut writes a mutable operand shared by several lanes, which the device cannot \
         order: use for_each_batch_mut_host"
    );
    nbatch
}

/// The read-only operands of a lane-closure launch.
fn lane_args_in<T: ScalarCuda, const N: usize>(args: &[&OxideVec<T>; N]) -> LaneArgs<T, N> {
    LaneArgs {
        ptr: args.map(|a| a.device_ptr() as *const T),
        nstates: args.map(|a| a.len() as u32),
        nbatch: args.map(|a| a.context.nbatch() as u32),
    }
}

// ============================================================
// VectorView / VectorViewMut
// ============================================================

impl<T: ScalarCuda> VectorView<'_> for OxideVecRef<'_, T> {
    type Owned = OxideVec<T>;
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
        let nbatch = self.context.nbatch();
        let ret = OxideVec::zeros(self.nstates, self.context.clone());
        for b in 0..nbatch {
            copy_at(
                &self.context.stream,
                &ret.data,
                b * self.nstates,
                self.data,
                b * self.stride + self.col_offset,
                self.nstates,
            )
            .expect("Failed to copy device to device");
        }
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
        // as on the CPU backends, the reduction runs over `self`'s batches and
        // the kernel broadcasts `y` and `atol` over them
        let nbatch = ctx.nbatch();
        let n = nstates as u32;
        let nb = nbatch as u32;
        let self_op = self.operand();
        let y_op = y.operand();
        let atol_op = atol.operand();
        let m = &ctx.module;
        let max_sum = reduce(&ctx, nstates, nbatch, |out| match out {
            ReduceOut::Small {
                out,
                cfg,
                cols_per_block,
            } => {
                let p = m
                    .prepare_vec_squared_norm_small::<T>(cfg)
                    .expect("prepare vec_squared_norm_small");
                m.vec_squared_norm_small::<T>(
                    &ctx.stream,
                    &p,
                    out,
                    &self_op.window,
                    &y_op.window,
                    &atol_op.window,
                    rtol,
                    n,
                    nb,
                    self_op.stride,
                    y_op.stride,
                    y_op.nbatch,
                    atol_op.stride,
                    atol_op.nbatch,
                    cols_per_block,
                )
                .expect("launch vec_squared_norm_small");
            }
            ReduceOut::Large {
                out,
                partials,
                cfg,
                blocks_per_lane,
            } => {
                let p = m
                    .prepare_vec_squared_norm::<T>(cfg)
                    .expect("prepare vec_squared_norm");
                m.vec_squared_norm::<T>(
                    &ctx.stream,
                    &p,
                    out,
                    partials,
                    &self_op.window,
                    &y_op.window,
                    &atol_op.window,
                    rtol,
                    n,
                    nb,
                    self_op.stride,
                    y_op.stride,
                    y_op.nbatch,
                    atol_op.stride,
                    atol_op.nbatch,
                    blocks_per_lane,
                )
                .expect("launch vec_squared_norm");
            }
        });
        T::from_f64(max_sum / nstates as f64).unwrap()
    }
}

impl<'a, T: ScalarCuda> VectorViewMut<'a> for OxideVecMut<'a, T> {
    type Owned = OxideVec<T>;
    type View = OxideVecRef<'a, T>;
    type Index = OxideIndex;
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
    use std::time::{Duration, Instant};

    /// A thread that did not create the context has no current CUDA context.
    #[test]
    fn ops_on_another_thread() {
        use crate::{Matrix, OxideMat};
        let ctx = OxideContext::default();
        let mut y = OxideVec::from_element(4, 1.0, ctx.clone());
        let x = OxideVec::from_element(4, 2.0, ctx.clone());
        let a = OxideMat::<f64>::zeros(4, 4, ctx);
        std::thread::spawn(move || {
            y.axpy(3.0, &x, 1.0);
            assert_eq!(y.squared_norm(&x, &x, 0.0), (7.0f64 / 2.0).powi(2));
            a.gemv(1.0, &x, 1.0, &mut y);
            assert_eq!(y.clone_as_vec(), vec![7.0; 4]);
        })
        .join()
        .unwrap();
    }

    /// A mutable operand shared by several lanes is a host-loop shape, and the device method
    /// says so rather than quietly staging it through host memory.
    #[test]
    #[should_panic(expected = "for_each_batch_mut_host")]
    fn for_each_batch_mut_rejects_shared_output() {
        let ctx = OxideContext::default().with_nbatch(2);
        let x = OxideVec::from_element(2, 1.0, ctx.clone());
        let mut y = OxideVec::zeros(2, ctx);
        let mut scratch = OxideVec::zeros(2, OxideContext::default());
        OxideVec::for_each_batch_mut(
            [&mut y, &mut scratch],
            [&x],
            |[y, scratch]: [&mut [f64]; 2], [x]: [&[f64]; 1], _lane: usize| {
                scratch.copy_from_slice(x);
                y.copy_from_slice(scratch);
            },
        );
    }

    /// The element index is shared by every mutable operand, so they have to be the same length.
    #[test]
    #[should_panic(expected = "same length")]
    fn for_each_elem_mut_rejects_ragged_outputs() {
        let ctx = OxideContext::default();
        let x = OxideVec::from_element(2, 1.0, ctx.clone());
        let mut y = OxideVec::zeros(2, ctx.clone());
        let mut wide = OxideVec::zeros(3, ctx);
        OxideVec::for_each_elem_mut(
            [&mut y, &mut wide],
            [&x],
            |[y, wide]: [&mut f64; 2], [x]: [&[f64]; 1], _lane: usize, i: usize| {
                *y = x[i];
                *wide = x[i];
            },
        );
    }

    /// Launch-shape timing, for comparing the 2D and flat-1D launch shapes.
    ///
    /// Run with `just oxide-test -- --ignored --nocapture timing_axpy`.
    #[test]
    #[ignore = "timing only"]
    fn timing_axpy() {
        use std::time::Instant;
        const REPS: u32 = 2000;
        // fixed total element count, varying how it is split -- isolates the
        // launch shape from the amount of work
        for (nstates, nbatch) in [
            (5usize, 60_000usize),
            (30, 10_000),
            (300, 1_000),
            (3_000, 100),
            (300_000, 1),
        ] {
            let ctx = OxideContext::default().with_nbatch(nbatch);
            let mut y = OxideVec::from_element(nstates, 1.0, ctx.clone());
            let x = OxideVec::from_element(nstates, 2.0, ctx.clone());
            for _ in 0..50 {
                y.axpy(1.0, &x, 1.0);
            }
            ctx.stream.synchronize().unwrap();
            let start = Instant::now();
            for _ in 0..REPS {
                y.axpy(1.0, &x, 1.0);
            }
            ctx.stream.synchronize().unwrap();
            let per = start.elapsed() / REPS;
            println!("axpy nstates={nstates:>6} nbatch={nbatch:>5}: {per:?} per launch");
        }
    }

    /// `gridDim.y` caps at 65535, so the 2-D launch shape this backend used to
    /// have could not run more than that many batches at all -- `prepare_*`
    /// rejected it with `DeviceDimensionExceeded`. The flat shape puts the
    /// batch on `grid.x`, which caps at 2^31 - 1.
    #[test]
    fn nbatch_above_grid_y_limit() {
        const NSTATES: usize = 2;
        const NBATCH: usize = 70_000;
        let ctx = OxideContext::default().with_nbatch(NBATCH);
        let mut y = OxideVec::from_element(NSTATES, 1.0, ctx.clone());
        let x = OxideVec::from_element(NSTATES, 2.0, ctx.clone());
        y.axpy(3.0, &x, 10.0);
        let host = y.clone_as_vec();
        assert_eq!(host.len(), NSTATES * NBATCH);
        // 3 * 2 + 10 * 1
        assert!(host.iter().all(|&v| v == 16.0));
    }

    /// `norm(2)`, `norm(1)` and `squared_norm` against host arithmetic.
    ///
    /// The lanes get different magnitudes, so a reduction that dropped the
    /// cross-lane maximum, or took lane 0's, fails instead of passing by
    /// symmetry -- which is the part of these kernels the shared vector suites
    /// do not pin down.
    fn check_reductions(nstates: usize, nbatch: usize) {
        const RTOL: f64 = 0.1;
        const ATOL: f64 = 0.25;
        let ctx = OxideContext::default().with_nbatch(nbatch);
        let host: Vec<f64> = (0..nstates * nbatch)
            .map(|i| (1 + i / nstates) as f64 * (1.0 + (i % nstates % 7) as f64))
            .collect();
        let x = OxideVec::from_vec(host.clone(), ctx.clone());
        let atol = OxideVec::from_element(nstates, ATOL, ctx.clone());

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
            // the device sums per warp then across warps, the host
            // sequentially
            assert!(
                ((got - want) / want).abs() < 1e-10,
                "{name} at nstates={nstates} nbatch={nbatch}: {got} != {want}"
            );
        }
    }

    /// [`SMALL_NSTATES`] is 85, so 85 takes the several-lanes-per-block
    /// kernels and 86 the one-block-per-lane ones.
    #[test]
    fn reductions_across_the_nstates_threshold() {
        for nstates in [1, 3, 64, 85, 86, 300] {
            for nbatch in [1, 2, 7] {
                check_reductions(nstates, nbatch);
            }
        }
    }

    /// A long lane with only one of them: `blocks_per_lane > 1`, so several
    /// blocks share the lane and `lane_sum_max` folds a run longer than one.
    /// This is the shape that would run on a single SM without it.
    #[test]
    fn reduction_with_several_blocks_per_lane() {
        check_reductions(300_000, 1);
    }

    /// Past the 65535 `gridDim.y` the reductions used to be capped by, on the
    /// large path (`nstates > SMALL_NSTATES`) with `nbatch` far above
    /// `target_blocks`, so the lane loop runs many passes.
    #[test]
    fn reduction_above_grid_y_limit() {
        check_reductions(129, 70_000);
    }

    /// Whether the large kernel's cost is its lane loop or its bytes.
    ///
    /// Every shape is 6.5M elements on the large path, so the bytes moved are
    /// identical; what changes is how many lane iterations the grid runs, and so
    /// how many times a thread issues one load, stalls on it, and waits out the
    /// block reduction's barriers before it may issue the next. Bandwidth-bound
    /// would be flat; loop-bound falls as lanes get longer and fewer.
    ///
    /// Run with
    /// `just oxide-test --release -- --ignored --nocapture timing_lane_loop`.
    #[test]
    #[ignore = "timing only"]
    fn timing_lane_loop() {
        use std::time::Instant;
        const REPS: u32 = 50;
        const ELEMS: usize = 6_500_000;
        for nstates in [130usize, 260, 650, 1_300, 6_500, 65_000] {
            let nbatch = ELEMS / nstates;
            let ctx = OxideContext::default().with_nbatch(nbatch);
            let x = OxideVec::from_element(nstates, 2.0, ctx.clone());
            for _ in 0..5 {
                let _ = x.norm(2);
            }
            let start = Instant::now();
            for _ in 0..REPS {
                let _ = x.norm(2);
            }
            let per = start.elapsed() / REPS;
            let gbs = (ELEMS * 8) as f64 / per.as_secs_f64() / 1e9;
            println!("nstates={nstates:>6} nbatch={nbatch:>6}: {per:?}  {gbs:.0} GB/s");
        }
    }

    /// One `norm(2)` on each side of the `SMALL_NSTATES` crossing, for `ncu`.
    ///
    /// One launch per shape, because a profiled launch costs ~100ms. Run with
    /// `ncu --section SpeedOfLight --section WarpStateStats -k regex:vec_norm`
    /// against the release test binary.
    ///
    /// Needs host-level `CAP_SYS_ADMIN`: NVIDIA restricts the counters to
    /// admins, and a namespaced capability does not satisfy that check, so this
    /// cannot be profiled from inside a rootless container. Lifting it means
    /// `NVreg_RestrictProfilingToAdminUsers=0` on the host and a reboot.
    #[test]
    #[ignore = "profiling only"]
    fn ncu_shapes() {
        const NBATCH: usize = 100_000;
        for nstates in [85usize, 86] {
            let ctx = OxideContext::default().with_nbatch(NBATCH);
            let x = OxideVec::from_element(nstates, 2.0, ctx.clone());
            println!("nstates={nstates} norm={}", x.norm(2));
        }
    }

    /// `norm(2)` across the `SMALL_NSTATES` crossing, which is what calibrated
    /// the constant.
    ///
    /// One curve per run: this shows whichever kernel the current threshold
    /// picks. To re-tune it, flip `SMALL_NSTATES` to 256 (the largest
    /// `nstates` the small kernels can take, since `cols_per_block` floors to
    /// 1 there), run this again, and compare the two curves -- the table in
    /// that constant's docs was built exactly that way.
    ///
    /// Run with
    /// Time one arm of `reduce_batch` at a fixed shape.
    ///
    /// The launches are asynchronous and neither arm reads anything back, so the stream has to
    /// be synchronized before the clock is stopped.
    fn time_reduce_batch(small: bool, nstates: usize, nbatch: usize, reps: u32) -> Duration {
        let ctx = OxideContext::default().with_nbatch(nbatch);
        let x = OxideVec::from_element(nstates, 2.0, ctx.clone());
        let mut dest = OxideVec::zeros(nstates, OxideContext::default());
        let map = |[x]: [&[f64]; 1], _lane: usize, i: usize| x[i];
        let combine = |a: f64, b: f64| a + b;
        let run = |dest: &mut OxideVec<f64>| {
            let ins = lane_args_in(&[&x]);
            let arm = if small {
                launch_reduce_batch_small::<f64, 1, _, _>
            } else {
                launch_reduce_batch_large::<f64, 1, _, _>
            };
            arm(
                &ctx,
                map,
                combine,
                dest.operand_mut(),
                ins,
                0.0,
                nstates as u32,
                nbatch as u32,
            );
        };
        for _ in 0..20 {
            run(&mut dest);
        }
        ctx.synchronize();
        let start = Instant::now();
        for _ in 0..reps {
            run(&mut dest);
        }
        ctx.synchronize();
        start.elapsed() / reps
    }

    /// Time one arm of `reduce_elem` at a fixed shape.
    fn time_reduce_elem(small: bool, nstates: usize, nbatch: usize, reps: u32) -> Duration {
        let ctx = OxideContext::default().with_nbatch(nbatch);
        let x = OxideVec::from_element(nstates, 2.0, ctx.clone());
        let mut dest = OxideVec::zeros(1, ctx.clone());
        let map = |[x]: [&[f64]; 1], _lane: usize, i: usize| x[i];
        let combine = |a: f64, b: f64| a + b;
        let run = |dest: &mut OxideVec<f64>| {
            let ins = lane_args_in(&[&x]);
            let arm = if small {
                launch_reduce_elem_small::<f64, 1, _, _>
            } else {
                launch_reduce_elem_large::<f64, 1, _, _>
            };
            arm(
                &ctx,
                map,
                combine,
                dest.operand_mut(),
                ins,
                0.0,
                nstates as u32,
                nbatch as u32,
            );
        };
        for _ in 0..20 {
            run(&mut dest);
        }
        ctx.synchronize();
        let start = Instant::now();
        for _ in 0..reps {
            run(&mut dest);
        }
        ctx.synchronize();
        start.elapsed() / reps
    }

    /// Where `reduce_elem`'s two arms cross, which sets [`SMALL_NSTATES`]'s use here.
    ///
    /// Run with
    /// `just oxide-test --release -- --ignored --nocapture timing_reduce_elem_threshold`.
    #[test]
    #[ignore = "timing only"]
    fn timing_reduce_elem_threshold() {
        const REPS: u32 = 200;
        for nbatch in [10_000usize, 100_000] {
            for nstates in [2usize, 8, 16, 24, 32, 64, 128, 256] {
                let small = time_reduce_elem(true, nstates, nbatch, REPS);
                let large = time_reduce_elem(false, nstates, nbatch, REPS);
                println!(
                    "reduce_elem nbatch={nbatch:>7} nstates={nstates:>5}: small {small:>10?}  large {large:>10?}"
                );
            }
        }
    }

    /// Where `reduce_batch`'s two arms cross, which sets [`REDUCE_BATCH_SMALL_NSTATES`].
    ///
    /// Run with
    /// `just oxide-test --release -- --ignored --nocapture timing_reduce_batch_threshold`.
    #[test]
    #[ignore = "timing only"]
    fn timing_reduce_batch_threshold() {
        const REPS: u32 = 200;
        for nbatch in [10_000usize, 100_000] {
            for nstates in [3usize, 4096, 8192, 10_240, 11_264, 12_288, 16_384, 65_536] {
                let small = time_reduce_batch(true, nstates, nbatch, REPS);
                let large = time_reduce_batch(false, nstates, nbatch, REPS);
                println!(
                    "reduce_batch nbatch={nbatch:>7} nstates={nstates:>5}: small {small:>10?}  large {large:>10?}"
                );
            }
        }
    }

    /// `just oxide-test --release -- --ignored --nocapture timing_threshold`.
    #[test]
    #[ignore = "timing only"]
    fn timing_threshold() {
        use std::time::Instant;
        const REPS: u32 = 200;
        const NBATCH: usize = 10_000;
        for nstates in [64usize, 80, 85, 86, 128, 200] {
            let ctx = OxideContext::default().with_nbatch(NBATCH);
            let x = OxideVec::from_element(nstates, 2.0, ctx.clone());
            for _ in 0..20 {
                let _ = x.norm(2);
            }
            let start = Instant::now();
            for _ in 0..REPS {
                let _ = x.norm(2);
            }
            println!(
                "nbatch={NBATCH} nstates={nstates:>4}: {:?}",
                start.elapsed() / REPS
            );
        }
    }

    /// Reduction cost against launch shape, the same sweep as `timing_axpy`.
    ///
    /// Run with `just oxide-test -- --release --ignored --nocapture timing_norm`.
    #[test]
    #[ignore = "timing only"]
    fn timing_norm() {
        use std::time::Instant;
        const REPS: u32 = 500;
        for (nstates, nbatch) in [
            (5usize, 60_000usize),
            (30, 10_000),
            (100, 10_000),
            (300, 1_000),
            (3_000, 100),
            (300_000, 1),
        ] {
            let ctx = OxideContext::default().with_nbatch(nbatch);
            let x = OxideVec::from_element(nstates, 2.0, ctx.clone());
            let atol = OxideVec::from_element(nstates, 1e-6, ctx.clone());
            for _ in 0..20 {
                let _ = x.norm(2);
            }
            let start = Instant::now();
            for _ in 0..REPS {
                let _ = x.norm(2);
            }
            let norm = start.elapsed() / REPS;
            let start = Instant::now();
            for _ in 0..REPS {
                let _ = x.squared_norm(&x, &atol, 1e-6);
            }
            let sq = start.elapsed() / REPS;
            println!(
                "nstates={nstates:>6} nbatch={nbatch:>5}: norm(2) {norm:?}, squared_norm {sq:?}"
            );
        }
    }

    /// Where the per-op cost goes: `prepare_*` versus the driver launch.
    ///
    /// Run with `just oxide-test -- --release --ignored --nocapture timing_breakdown`.
    #[test]
    #[ignore = "timing only"]
    fn timing_breakdown() {
        use std::time::Instant;
        const REPS: u32 = 2000;
        let (nstates, nbatch) = (3usize, 1000usize);
        let ctx = OxideContext::default().with_nbatch(nbatch);
        let mut y = OxideVec::from_element(nstates, 1.0, ctx.clone());
        let x = OxideVec::from_element(nstates, 2.0, ctx.clone());
        let n = (nstates * nbatch) as u32;
        let cfg = OxideContext::config_1d(n);
        let m = &ctx.module;

        for _ in 0..50 {
            let _ = m.prepare_vec_axpy::<f64>(cfg).unwrap();
        }
        let start = Instant::now();
        for _ in 0..REPS {
            std::hint::black_box(m.prepare_vec_axpy::<f64>(cfg).unwrap());
        }
        println!("prepare only:        {:?}", start.elapsed() / REPS);

        let prepared = m.prepare_vec_axpy::<f64>(cfg).unwrap();
        let mut dest = y.operand_mut();
        let src = x.operand();
        let (stride, nb) = (dest.stride, dest.nbatch);
        macro_rules! launch {
            () => {
                m.vec_axpy::<f64>(
                    &ctx.stream,
                    &prepared,
                    &mut dest.window,
                    &src.window,
                    1.0,
                    1.0,
                    n,
                    nstates as u32,
                    stride,
                    src.stride,
                    src.nbatch,
                    nb,
                )
                .unwrap()
            };
        }
        for _ in 0..50 {
            launch!();
        }
        ctx.stream.synchronize().unwrap();
        let start = Instant::now();
        for _ in 0..REPS {
            launch!();
        }
        ctx.stream.synchronize().unwrap();
        println!("launch only:         {:?}", start.elapsed() / REPS);

        for _ in 0..50 {
            y.axpy(1.0, &x, 1.0);
        }
        ctx.stream.synchronize().unwrap();
        let start = Instant::now();
        for _ in 0..REPS {
            y.axpy(1.0, &x, 1.0);
        }
        ctx.stream.synchronize().unwrap();
        println!("Vector::axpy (both): {:?}", start.elapsed() / REPS);
    }

    super::super::generate_vector_tests_nonbatched!(cuda_oxide, OxideVec<f64>);
    super::super::generate_vector_tests_nonbatched!(cuda_oxide_f32, OxideVec<f32>);

    super::super::generate_vector_tests_batched!(
        cuda_oxide,
        OxideVec<f64>,
        OxideContext::default().with_nbatch(2),
        OxideContext::default().with_nbatch(3)
    );
    super::super::generate_vector_tests_batched!(
        cuda_oxide_f32,
        OxideVec<f32>,
        OxideContext::default().with_nbatch(2),
        OxideContext::default().with_nbatch(3)
    );
}
