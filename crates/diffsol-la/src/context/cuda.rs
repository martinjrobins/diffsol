//! Context for the `cuda` backend.
//!
//! The kernels are C++ (`src/cuda_kernels`), compiled to PTX by `build.rs` and embedded in the
//! crate. The host side follows the `cuda-oxide` backend ([`crate::context::cuda_oxide`]): one
//! stream per context, a fixed block size, reduction scratch that is reused instead of
//! allocated per call, and kernel handles that are loaded once per device.

use std::{
    collections::HashMap,
    ffi::c_void,
    sync::{Arc, LazyLock, Mutex},
};

use cudarc::{
    driver::{
        result, sys, CudaContext as CudaDevice, CudaEvent, CudaFunction, CudaModule, CudaSlice,
        CudaStream, DevicePtr, DriverError, PinnedHostSlice,
    },
    nvrtc::Ptx,
};

use crate::{cuda_error, error::LaError, CudaType, ScalarCuda};

/// Threads per block of every launch. Must match `BLOCK_SIZE` in
/// `src/cuda_kernels/common.cuh`.
pub(crate) const CUDA_BLOCK_SIZE: u32 = 256;

/// Above this `nstates`, the reductions switch from several-lanes-per-block to
/// one-block-per-lane. The same value as the `cuda-oxide` backend.
pub(crate) const CUDA_SMALL_NSTATES: u32 = 85;

/// The kernels, compiled to PTX by `build.rs`.
static PTX_SRC: &str = include_str!(concat!(env!("OUT_DIR"), "/diffsol.ptx"));

/// Declares [`KernelSet`], one loaded function per kernel, for one scalar type.
macro_rules! kernel_set {
    ($($name:ident),* $(,)?) => {
        /// The kernels of the module for one scalar type, loaded once.
        pub(crate) struct KernelSet {
            $(pub(crate) $name: CudaFunction,)*
        }

        impl KernelSet {
            fn load(module: &Arc<CudaModule>, suffix: &str) -> Result<Self, DriverError> {
                Ok(Self {
                    $($name: module.load_function(
                        &format!(concat!(stringify!($name), "_{}"), suffix),
                    )?,)*
                })
            }
        }
    };
}

kernel_set!(
    vec_fill,
    vec_fill_strided,
    vec_sub_assign_rev,
    vec_mul_assign,
    vec_div_assign,
    vec_add,
    vec_sub,
    vec_mul_scalar,
    vec_batched_axpy,
    vec_copy,
    vec_add_assign,
    vec_sub_assign,
    vec_mul_assign_scalar,
    vec_axpy,
    vec_gather,
    vec_gather_batches,
    vec_scatter,
    vec_copy_from_indices,
    vec_assign_at_indices,
    vec_norm,
    vec_norm_small,
    vec_norm_lk,
    vec_norm_lk_small,
    vec_squared_norm,
    vec_squared_norm_small,
    lane_sum_max,
    vec_has_root,
    vec_root_finding,
    mat_get_diagonal,
    mat_from_diagonal,
    mat_set_data_with_indices,
    mat_scale_add_assign,
    gemv_cols,
    ger_cols,
    mul_cols_by,
    backward_diff_update,
);

/// The kernels of the module, for both scalar types.
pub(crate) struct Kernels {
    f32: KernelSet,
    f64: KernelSet,
}

impl Kernels {
    /// The kernels for scalar type `T`.
    pub(crate) fn get<T: ScalarCuda>(&self) -> &KernelSet {
        match T::as_enum() {
            CudaType::F32 => &self.f32,
            CudaType::F64 => &self.f64,
        }
    }
}

impl std::fmt::Debug for Kernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Kernels").finish_non_exhaustive()
    }
}

/// A device, the kernels loaded on it, and its SM count.
type DeviceEntry = (Arc<CudaDevice>, Arc<Kernels>, u32);

/// Devices seen so far, with the kernels loaded on each.
static DEVICES: LazyLock<Mutex<HashMap<usize, DeviceEntry>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Device scratch that the reductions reuse, rather than allocate per call.
pub(crate) struct ReduceScratch {
    /// The one cell that a reduction leaves its result in.
    pub(crate) out: CudaSlice<u64>,
    /// Per-lane partial sums, for the large kernels. Raw bytes, used as the scalar type of the
    /// reduction, sized for the widest (`f64`).
    pub(crate) partials: CudaSlice<u8>,
    /// Pinned host memory that [`Self::out`] is copied back to, so the copy is a direct DMA.
    _readback: PinnedHostSlice<u64>,
    /// Host address of [`Self::_readback`].
    pub(crate) readback_ptr: *mut u64,
    /// Recorded after that copy, so the wait is on the copy rather than on all the work on the
    /// stream.
    pub(crate) done: CudaEvent,
}

// SAFETY: `readback_ptr` points into `_readback`, which this struct owns, and the struct is only
// used behind a `Mutex`.
unsafe impl Send for ReduceScratch {}

impl ReduceScratch {
    fn new(stream: &Arc<CudaStream>, nbatch: usize, target_blocks: u32) -> Result<Self, LaError> {
        let fail =
            |e: DriverError| cuda_error!(Other, format!("Failed to allocate scratch: {}", e));
        let partials: CudaSlice<u8> = stream
            .alloc_zeros(nbatch.max(target_blocks as usize) * size_of::<f64>())
            .map_err(fail)?;
        // `reduce` uses these bytes as any `ScalarCuda`, none aligned more strictly than `f64`
        assert_eq!(
            device_ptr(&partials) % align_of::<f64>() as u64,
            0,
            "reduction scratch is not aligned for f64"
        );
        let out = stream.alloc_zeros::<u64>(1).map_err(fail)?;
        // SAFETY: the memory is written by the device before every read.
        // Flags 0: not write-combined, because the host reads it.
        let mut readback =
            unsafe { stream.context().alloc_pinned_with_flags::<u64>(1, 0) }.map_err(fail)?;
        let readback_ptr = readback.as_mut_ptr().map_err(fail)?;
        let done = stream.context().new_event(None).map_err(fail)?;
        Ok(Self {
            out,
            partials,
            _readback: readback,
            readback_ptr,
            done,
        })
    }
}

impl std::fmt::Debug for ReduceScratch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReduceScratch")
            .field("partials", &self.partials.len())
            .finish()
    }
}

/// Context for the CUDA backend.
///
/// Carries a CUDA stream and the batch count `nbatch`, which is how many independent ODE
/// systems are solved at the same time. All vectors and matrices created with this context share
/// the same batch dimension, and all their work is enqueued on this stream.
#[derive(Clone, Debug)]
pub struct CudaContext {
    pub(crate) stream: Arc<CudaStream>,
    pub(crate) kernels: Arc<Kernels>,
    /// Blocks that the large reductions aim to launch.
    pub(crate) target_blocks: u32,
    /// Shared by `Clone`, so two threads that reduce through clones of one context serialize
    /// instead of overwriting the scratch of each other.
    pub(crate) scratch: Arc<Mutex<ReduceScratch>>,
    nbatch: usize,
}

impl CudaContext {
    fn load_kernels(device: &Arc<CudaDevice>) -> Result<Kernels, LaError> {
        if PTX_SRC.is_empty() {
            return Err(cuda_error!(
                Other,
                "the CUDA kernels were not compiled (built with DIFFSOL_SKIP_NVCC=1)".to_string()
            ));
        }
        let module = device
            .load_module(Ptx::from_src(PTX_SRC))
            .map_err(|e| cuda_error!(Other, format!("Failed to load kernel module: {}", e)))?;
        let load = |suffix| {
            KernelSet::load(&module, suffix)
                .map_err(|e| cuda_error!(Other, format!("Failed to load kernel: {}", e)))
        };
        Ok(Kernels {
            f32: load("f32")?,
            f64: load("f64")?,
        })
    }

    fn get_device_and_kernels(ordinal: usize) -> Result<DeviceEntry, LaError> {
        let mut devices = DEVICES.lock().unwrap();
        let (device, kernels, sms) = match devices.get(&ordinal) {
            Some(entry) => entry.clone(),
            None => {
                let device = CudaDevice::new(ordinal)
                    .map_err(|e| cuda_error!(CudaInitializationError, e.to_string()))?;
                // All the work of one context is on one stream, so cudarc does not need to
                // record an event for each use of each buffer. With tracking off, buffers are
                // allocated without events and launches do not record any.
                //
                // SAFETY: buffers made before this call (none) keep their own tracking; the
                // backend orders all its work on the stream of the context that owns it.
                unsafe { device.disable_event_tracking() };
                let kernels = Arc::new(Self::load_kernels(&device)?);
                let sms = device
                    .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                    .map_err(|e| cuda_error!(CudaInitializationError, e.to_string()))?
                    as u32;
                let entry = (device, kernels, sms);
                devices.insert(ordinal, entry.clone());
                entry
            }
        };
        device
            .bind_to_thread()
            .map_err(|e| cuda_error!(CudaInitializationError, e.to_string()))?;
        Ok((device, kernels, sms))
    }

    fn from_stream(
        stream: Arc<CudaStream>,
        kernels: Arc<Kernels>,
        sms: u32,
    ) -> Result<Self, LaError> {
        let target_blocks = sms * 4;
        let scratch = ReduceScratch::new(&stream, 1, target_blocks)?;
        Ok(Self {
            stream,
            kernels,
            target_blocks,
            scratch: Arc::new(Mutex::new(scratch)),
            nbatch: 1,
        })
    }

    /// Creates a new context on the given device, with a new non-default stream.
    ///
    /// Vectors and matrices of different contexts are on different streams. The backend does
    /// not order work between streams: synchronize one context before you use its data with
    /// another.
    pub fn new_with_stream(ordinal: usize) -> Result<Self, LaError> {
        let (device, kernels, sms) = Self::get_device_and_kernels(ordinal)?;
        let stream = device
            .new_stream()
            .map_err(|e| cuda_error!(Other, format!("Failed to create new stream: {}", e)))?;
        Self::from_stream(stream, kernels, sms)
    }

    /// The ordinal of the device of this context.
    pub fn ordinal(&self) -> usize {
        self.stream.context().ordinal()
    }

    /// Creates a new context on the given device, using its default stream.
    pub fn new(ordinal: usize) -> Result<Self, LaError> {
        let (device, kernels, sms) = Self::get_device_and_kernels(ordinal)?;
        Self::from_stream(device.default_stream(), kernels, sms)
    }

    pub fn with_nbatch(self, nbatch: usize) -> Self {
        self.clone_with_nbatch_inner(nbatch)
            .expect("Failed to allocate reduction scratch")
    }

    /// `clone_with_nbatch`, shared by the builder and the [`crate::Context`] method.
    ///
    /// The clone shares the scratch of `self` when `nbatch` lanes fit in it (for example a
    /// one-lane batch view), so a view costs no allocation. Otherwise it gets a new, larger
    /// scratch. Sharing is safe: the clone uses the same stream, and the mutex serializes the
    /// reductions.
    fn clone_with_nbatch_inner(&self, nbatch: usize) -> Result<Self, LaError> {
        if nbatch == 0 {
            return Err(LaError::Other("nbatch must be greater than 0".to_string()));
        }
        let fits = {
            let scratch = self
                .scratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            nbatch * size_of::<f64>() <= scratch.partials.len()
        };
        let scratch = if fits {
            self.scratch.clone()
        } else {
            let scratch = ReduceScratch::new(&self.stream, nbatch, self.target_blocks)?;
            Arc::new(Mutex::new(scratch))
        };
        Ok(Self {
            stream: self.stream.clone(),
            kernels: self.kernels.clone(),
            target_blocks: self.target_blocks,
            scratch,
            nbatch,
        })
    }

    /// The kernels for scalar type `T`.
    pub(crate) fn k<T: ScalarCuda>(&self) -> &KernelSet {
        self.kernels.get::<T>()
    }

    /// Grid for a flat kernel that covers `n` work items, one thread each.
    pub(crate) fn grid_1d(n: u32) -> (u32, u32, u32) {
        (n.div_ceil(CUDA_BLOCK_SIZE), 1, 1)
    }

    /// Grid for a flat kernel with an explicit block count, for the reductions.
    pub(crate) fn grid_1d_blocks(nblocks: u32) -> (u32, u32, u32) {
        (nblocks, 1, 1)
    }

    /// Grid for `vec_root_finding`, the one kernel on the 2-D shape: `grid.x` over the
    /// elements, `grid.y` over the batches.
    pub(crate) fn grid_2d(nstates: u32, nbatch: u32) -> (u32, u32, u32) {
        (nstates.div_ceil(CUDA_BLOCK_SIZE), nbatch, 1)
    }

    /// Launches `f` on this context's stream with `CUDA_BLOCK_SIZE` threads per block.
    ///
    /// # Safety
    ///
    /// `params` must point to one value per kernel parameter, of the type and in the order the
    /// kernel declares, and every device pointer among them must be valid for the accesses the
    /// kernel makes.
    pub(crate) unsafe fn launch_raw(
        &self,
        f: &CudaFunction,
        grid: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) {
        if grid.0 == 0 || grid.1 == 0 {
            return;
        }
        self.stream
            .context()
            .bind_to_thread()
            .expect("Failed to bind CUDA context");
        // SAFETY: `f` is a kernel of this context, which is bound to this thread, and the
        // caller guarantees that `params` matches the kernel parameters.
        unsafe {
            result::launch_kernel(
                f.cu_function(),
                grid,
                (CUDA_BLOCK_SIZE, 1, 1),
                0,
                self.stream.cu_stream(),
                params,
            )
        }
        .expect("Failed to launch kernel");
    }
}

/// Launches a kernel: `launch!(ctx, function, grid; arg0, arg1, ...)`.
///
/// Each argument must have exactly the type of the kernel parameter: `u64` for device pointers
/// (see [`device_ptr`]), `u32`/`i32` for counts, `T` for scalars.
macro_rules! launch {
    ($ctx:expr, $f:expr, $grid:expr; $($arg:expr),* $(,)?) => {
        // SAFETY: the caller gives the arguments in the order and with the types that the
        // kernel declares. The temporaries live until the end of this statement, so the
        // pointers to them are valid for the whole launch call.
        unsafe {
            $ctx.launch_raw(
                $f,
                $grid,
                &mut [$(&$arg as *const _ as *mut ::std::ffi::c_void),*],
            )
        }
    };
}
pub(crate) use launch;

impl Default for CudaContext {
    fn default() -> Self {
        Self::new(0).unwrap()
    }
}

impl crate::Context for CudaContext {
    fn nbatch(&self) -> usize {
        self.nbatch
    }
    fn clone_with_nbatch(&self, nbatch: usize) -> Result<Self, LaError> {
        self.clone_with_nbatch_inner(nbatch)
    }
    fn synchronize(&self) {
        self.stream
            .synchronize()
            .expect("Failed to synchronize stream");
    }
}

/// The device address of `buf`.
///
/// With event tracking off (see [`CudaContext::new`]), this records nothing.
pub(crate) fn device_ptr<T>(buf: &CudaSlice<T>) -> sys::CUdeviceptr {
    let (ptr, _sync) = buf.device_ptr(buf.stream());
    ptr
}

/// Element `offset` of `buf` as a device pointer, checked to have `len` elements of the
/// allocation behind it.
pub(crate) fn offset_ptr<T>(buf: &CudaSlice<T>, offset: usize, len: usize) -> sys::CUdeviceptr {
    assert!(
        offset + len <= buf.len(),
        "range {offset}..{} out of bounds for buffer of {}",
        offset + len,
        buf.len()
    );
    device_ptr(buf) + (offset * std::mem::size_of::<T>()) as u64
}

/// Copies `dst.len()` elements from element `offset` of `buf` to the host, and synchronizes
/// `stream` before it returns.
pub(crate) fn read_at<T>(
    stream: &CudaStream,
    buf: &CudaSlice<T>,
    offset: usize,
    dst: &mut [T],
) -> Result<(), DriverError> {
    stream.context().bind_to_thread()?;
    let src = offset_ptr(buf, offset, dst.len());
    // SAFETY: `src` has `dst.len()` elements of `buf` behind it, and the synchronize below
    // completes the copy before the caller reads `dst`.
    unsafe { result::memcpy_dtoh_async(dst, src, stream.cu_stream()) }?;
    stream.synchronize()
}

/// Copies `src` to `buf` from element `offset`, and synchronizes `stream` before it returns,
/// so the device cannot still read the borrowed host slice after the call.
pub(crate) fn write_at<T>(
    stream: &CudaStream,
    buf: &CudaSlice<T>,
    offset: usize,
    src: &[T],
) -> Result<(), DriverError> {
    stream.context().bind_to_thread()?;
    let dst = offset_ptr(buf, offset, src.len());
    // SAFETY: `dst` has `src.len()` elements of `buf` behind it, and the synchronize below keeps
    // `src` alive for the whole copy.
    unsafe { result::memcpy_htod_async(dst, src, stream.cu_stream()) }?;
    stream.synchronize()
}

/// Copies `len` elements from element `src_offset` of `src` to element `dst_offset` of `dst`,
/// enqueued on `stream`. The two ranges must not overlap.
pub(crate) fn copy_at<T>(
    stream: &CudaStream,
    dst: &CudaSlice<T>,
    dst_offset: usize,
    src: &CudaSlice<T>,
    src_offset: usize,
    len: usize,
) -> Result<(), DriverError> {
    if len == 0 {
        return Ok(());
    }
    stream.context().bind_to_thread()?;
    let dst = offset_ptr(dst, dst_offset, len);
    let src = offset_ptr(src, src_offset, len);
    // SAFETY: both ranges are inside their allocations, and the callers copy between two
    // distinct buffers.
    unsafe {
        result::memcpy_dtod_async(dst, src, len * std::mem::size_of::<T>(), stream.cu_stream())
    }
}
