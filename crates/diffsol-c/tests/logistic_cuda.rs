//! The logistic model `dy/dt = r y (1 - y)`, `y(0) = 0.1`, with the `cuda_dense` matrix type. The
//! C callbacks launch the CUDA kernels of `diffsol/src/ode_equations/test_models/logistic.cu`
//! (compiled with NVRTC) with cudarc, on the stream of their output view.
#![cfg(feature = "cuda")]

mod common;

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use common::{
    all_ode_solvers, assert_close, logistic_integral, logistic_integral_dr, logistic_state,
    logistic_state_dr, vector_tensor, LOGISTIC_X0,
};
use cudarc::driver::{
    result, CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr,
};
use diffsol_c::tensor::{Tensor, TensorView, TensorViewMut};
use diffsol_c::{
    CallbackScalar, LinearSolverType, MatrixType, OdeCallbacksDesc, OdeSolverType, OdeWrapper,
    Scalar, ScalarType,
};

type View<'a> = *const TensorView<'a>;
type ViewMut<'a> = *mut TensorViewMut<'a>;

static SRC: &str = include_str!("../../diffsol/src/ode_equations/test_models/logistic.cu");

/// The context of device 0, which diffsol uses, and the logistic kernels loaded in it.
struct Kernels {
    ctx: Arc<CudaContext>,
    module: Arc<CudaModule>,
    functions: Mutex<HashMap<String, CudaFunction>>,
}

fn kernels() -> &'static Kernels {
    static KERNELS: OnceLock<Kernels> = OnceLock::new();
    KERNELS.get_or_init(|| {
        let ctx = CudaContext::new(0).unwrap();
        let ptx = cudarc::nvrtc::compile_ptx(SRC).unwrap();
        let module = ctx.load_module(ptx).unwrap();
        let functions = Mutex::new(HashMap::new());
        Kernels {
            ctx,
            module,
            functions,
        }
    })
}

impl Kernels {
    /// The kernel `name`, loaded on its first use.
    fn function(&self, name: String) -> Option<CudaFunction> {
        let mut functions = self.functions.lock().unwrap();
        if let Some(f) = functions.get(&name) {
            return Some(f.clone());
        }
        let f = self.module.load_function(&name).ok()?;
        functions.insert(name, f.clone());
        Some(f)
    }
}

/// The kernel arguments of one operand: its device pointer, and its lane strides in elements.
struct Operand {
    ptr: u64,
    sk: u32,
    sb: u32,
}

impl Operand {
    fn new(ptr: *const u8, strides: &[usize], size: usize) -> Self {
        let stride = |axis: usize| strides.get(axis).map_or(0, |s| (s / size) as u32);
        Self {
            ptr: ptr as u64,
            sk: stride(1),
            sb: stride(2),
        }
    }
}

/// Launch the kernel `{name}_{f32|f64}` over the `[nk, nb]` lanes of `y`, with the operands
/// `inputs` and then `y`, on the stream of `y`. Returns 0 on success.
unsafe fn launch<T: Scalar>(name: &str, inputs: &[View<'_>], y: ViewMut<'_>) -> i32 {
    // SAFETY: the library passes a valid output view
    let y = unsafe { &mut *y };
    let Some((_, stream)) = y.device().as_cuda() else {
        return 1;
    };
    let size = std::mem::size_of::<T>();
    let suffix = if size == 4 { "f32" } else { "f64" };
    let kernels = kernels();
    let Some(f) = kernels.function(format!("{name}_{suffix}")) else {
        return 1;
    };
    let (nk, nb) = (y.shape()[1] as u32, y.shape()[2] as u32);
    let mut operands: Vec<Operand> = inputs
        .iter()
        .map(|&v| {
            // SAFETY: the library passes valid input views
            let v = unsafe { &*v };
            Operand::new(v.data_ptr(), v.strides(), size)
        })
        .collect();
    let ptr = y.data_ptr();
    operands.push(Operand::new(ptr, y.strides(), size));
    let mut params: Vec<*mut c_void> = vec![
        &nk as *const u32 as *mut c_void,
        &nb as *const u32 as *mut c_void,
    ];
    for op in &operands {
        params.push(&op.ptr as *const u64 as *mut c_void);
        params.push(&op.sk as *const u32 as *mut c_void);
        params.push(&op.sb as *const u32 as *mut c_void);
    }
    let block = 128;
    let grid = (nk * nb).div_ceil(block);
    if kernels.ctx.bind_to_thread().is_err() {
        return 1;
    }
    // SAFETY: the arguments match the kernel signature, and the operands are device memory of
    // the lanes `[nk, nb]`
    let launched = unsafe {
        result::launch_kernel(
            f.cu_function(),
            (grid, 1, 1),
            (block, 1, 1),
            0,
            stream,
            &mut params,
        )
    };
    launched.is_err() as i32
}

macro_rules! logistic_callbacks {
    ($t:ty, $m:ident) => {
        mod $m {
            use super::*;
            type T = $t;
            pub unsafe extern "C" fn rhs(
                x: View,
                p: View,
                _t: T,
                y: ViewMut,
                _: *mut c_void,
            ) -> i32 {
                // SAFETY: the library passes valid views on device 0
                unsafe { launch::<T>("logistic_rhs", &[x, p], y) }
            }
            macro_rules! mul_callback {
                ($name:ident) => {
                    pub unsafe extern "C" fn $name(
                        x: View,
                        p: View,
                        _t: T,
                        v: View,
                        y: ViewMut,
                        _: *mut c_void,
                    ) -> i32 {
                        let kernel = concat!("logistic_", stringify!($name));
                        // SAFETY: the library passes valid views on device 0
                        unsafe { launch::<T>(kernel, &[x, p, v], y) }
                    }
                };
            }
            mul_callback!(rhs_jac);
            mul_callback!(rhs_sens);
            mul_callback!(rhs_adjoint);
            mul_callback!(rhs_sens_adjoint);
            pub unsafe extern "C" fn init(p: View, _t: T, y: ViewMut, _: *mut c_void) -> i32 {
                // SAFETY: the library passes valid views on device 0
                unsafe { launch::<T>("logistic_init", &[p], y) }
            }
            pub unsafe extern "C" fn init_sens(
                p: View,
                _t: T,
                v: View,
                y: ViewMut,
                _: *mut c_void,
            ) -> i32 {
                // SAFETY: the library passes valid views on device 0
                unsafe { launch::<T>("logistic_init_sens", &[p, v], y) }
            }
        }
        impl Model for $t {
            fn desc() -> OdeCallbacksDesc<$t> {
                let mut desc = OdeCallbacksDesc::new(1, 1, $m::rhs, $m::init);
                desc.rhs_jac = Some($m::rhs_jac);
                desc.rhs_sens = Some($m::rhs_sens);
                desc.rhs_adjoint = Some($m::rhs_adjoint);
                desc.rhs_sens_adjoint = Some($m::rhs_sens_adjoint);
                desc.init_sens = Some($m::init_sens);
                desc.init_sens_adjoint = Some($m::init_sens);
                desc
            }
        }
    };
}

trait Model: CallbackScalar + Scalar + cudarc::driver::DeviceRepr {
    fn desc() -> OdeCallbacksDesc<Self>;
}

logistic_callbacks!(f64, f64_callbacks);
logistic_callbacks!(f32, f32_callbacks);

const RATES: [f64; 3] = [1.0, 2.0, 3.0];

fn make_ode<T: Model>(ode_solver: OdeSolverType, nbatch: usize) -> OdeWrapper {
    let tol = if T::scalar_type() == ScalarType::F32 {
        1e-5
    } else {
        1e-8
    };
    // SAFETY: the CUDA callbacks are valid for the logistic model, with no `user_data`
    let ode = unsafe {
        OdeWrapper::new_callbacks(
            T::desc(),
            MatrixType::CudaDense { device: 0 },
            LinearSolverType::Default,
            ode_solver,
            nbatch,
        )
    }
    .unwrap();
    ode.set_rtol(tol).unwrap();
    ode.set_atol(tol).unwrap();
    ode
}

/// Values (for example the params `r`) on device 0, and views of them.
struct DeviceValues<T> {
    data: CudaSlice<T>,
    stream: Arc<CudaStream>,
}

impl<T: Model> DeviceValues<T> {
    fn new(rates: &[f64]) -> Self {
        let stream = kernels().ctx.default_stream();
        let values: Vec<T> = rates.iter().map(|&r| T::from_f64(r).unwrap()).collect();
        let data = stream.clone_htod(&values).unwrap();
        stream.synchronize().unwrap();
        Self { data, stream }
    }
    fn view(&self) -> TensorView<'_> {
        self.view_with(&[1, self.data.len()])
    }
    /// A view of the values with the shape `shape`.
    fn view_with(&self, shape: &[usize]) -> TensorView<'_> {
        let (ptr, _) = self.data.device_ptr(&self.stream);
        // SAFETY: `data` holds `len` values on device 0, which stay valid while `self` is borrowed
        unsafe {
            TensorView::new_col_major(
                ptr as *const u8,
                shape,
                T::scalar_type(),
                MatrixType::CudaDense { device: 0 },
            )
        }
    }
}

/// The values of the device tensor `tensor` at each index `[i, j, b]`, copied to the host.
struct HostCopy {
    values: Vec<f64>,
    strides: Vec<usize>,
}

impl HostCopy {
    fn new(tensor: &Tensor) -> Self {
        let Some((_, stream)) = tensor.device().as_cuda() else {
            panic!("expected a CUDA tensor");
        };
        let size = match tensor.dtype() {
            ScalarType::F32 => 4,
            ScalarType::F64 => 8,
        };
        let nbytes = tensor
            .shape()
            .iter()
            .zip(tensor.strides())
            .map(|(&n, &s)| n.saturating_sub(1) * s)
            .sum::<usize>()
            + size;
        let mut bytes = vec![0u8; nbytes];
        // SAFETY: the tensor holds `nbytes` bytes of device memory from its data pointer
        unsafe { result::memcpy_dtoh_async(&mut bytes, tensor.data_ptr() as u64, stream) }.unwrap();
        // SAFETY: `stream` is the stream of the tensor
        unsafe { result::stream::synchronize(stream) }.unwrap();
        let values = bytes
            .chunks_exact(size)
            .map(|c| match tensor.dtype() {
                ScalarType::F32 => f32::from_ne_bytes(c.try_into().unwrap()) as f64,
                ScalarType::F64 => f64::from_ne_bytes(c.try_into().unwrap()),
            })
            .collect();
        let strides = tensor.strides().iter().map(|s| s / size).collect();
        Self { values, strides }
    }
    fn at(&self, index: &[usize]) -> f64 {
        let i: usize = index.iter().zip(&self.strides).map(|(i, s)| i * s).sum();
        self.values[i]
    }
}

fn check_dense<T: Model>(
    make_ode: impl Fn(OdeSolverType, usize) -> OdeWrapper,
    nbatch: usize,
    tol: f64,
) {
    let t_eval = [0.25, 0.5, 1.0];
    let rates = &RATES[..nbatch];
    for ode_solver in all_ode_solvers() {
        let label = format!("{ode_solver:?} nbatch {nbatch}");
        let ode = make_ode(ode_solver, nbatch);
        assert_eq!(
            ode.get_matrix_type().unwrap(),
            MatrixType::CudaDense { device: 0 }
        );
        let params = DeviceValues::<T>::new(rates);
        let solution = ode
            .solve_dense(params.view(), vector_tensor(&t_eval).view())
            .unwrap();
        let ys = solution.get_ys().unwrap();
        assert_eq!(ys.shape(), &[1, t_eval.len(), nbatch], "{label}");
        assert!(
            ys.column::<T>(&[0, 0]).is_err(),
            "a device tensor is not read on the host"
        );
        let ys = HostCopy::new(&ys);
        for (b, &r) in rates.iter().enumerate() {
            for (i, &t) in t_eval.iter().enumerate() {
                assert_close(
                    ys.at(&[0, i, b]),
                    logistic_state(LOGISTIC_X0, r, t),
                    tol,
                    &format!("{label} lane {b} y[{i}]"),
                );
            }
        }
    }
}

#[test]
fn dense_solution_matches_logistic_solution() {
    check_dense::<f64>(make_ode::<f64>, 1, 5e-4);
    check_dense::<f64>(make_ode::<f64>, RATES.len(), 5e-4);
}

#[test]
fn single_precision_dense_solution_matches_logistic_solution() {
    check_dense::<f32>(make_ode::<f32>, RATES.len(), 1e-3);
}

#[test]
fn forward_sensitivities_match_analytic_derivative() {
    let t_eval = [0.25, 0.5, 1.0];
    for ode_solver in all_ode_solvers() {
        let ode = make_ode::<f64>(ode_solver, RATES.len());
        let params = DeviceValues::<f64>::new(&RATES);
        let solution = ode
            .solve_fwd_sens(params.view(), vector_tensor(&t_eval).view(), None)
            .unwrap();
        let sens = solution.get_sens().unwrap();
        assert_eq!(sens.len(), 1);
        let sens = HostCopy::new(&sens[0]);
        for (b, &r) in RATES.iter().enumerate() {
            for (i, &t) in t_eval.iter().enumerate() {
                assert_close(
                    sens.at(&[0, i, b]),
                    logistic_state_dr(LOGISTIC_X0, r, t),
                    1e-4,
                    &format!("{ode_solver:?} lane {b} sensitivity[{i}]"),
                );
            }
        }
    }
}

#[test]
fn seeded_forward_sensitivities_match_analytic_derivative() {
    let t_eval = [0.25, 0.5, 1.0];
    let ndirections = 2;
    // a different scale for each batch lane and direction
    let seed: Vec<f64> = (0..RATES.len() * ndirections)
        .map(|l| 1.0 - 0.5 * l as f64)
        .collect();
    for ode_solver in all_ode_solvers() {
        let ode = make_ode::<f64>(ode_solver, RATES.len());
        ode.set_sens_rtol(Some(1e-6)).unwrap();
        ode.set_sens_atol(Some(1e-6)).unwrap();
        let params = DeviceValues::<f64>::new(&RATES);
        let device_seed = DeviceValues::<f64>::new(&seed);
        let solution = ode
            .solve_fwd_sens(
                params.view(),
                vector_tensor(&t_eval).view(),
                Some(device_seed.view()),
            )
            .unwrap();
        let sens = solution.get_sens().unwrap();
        assert_eq!(sens.len(), ndirections);
        for (k, sens) in sens.iter().enumerate() {
            let sens = HostCopy::new(sens);
            for (b, &r) in RATES.iter().enumerate() {
                for (i, &t) in t_eval.iter().enumerate() {
                    assert_close(
                        sens.at(&[0, i, b]),
                        seed[b * ndirections + k] * logistic_state_dr(LOGISTIC_X0, r, t),
                        3e-4,
                        &format!("{ode_solver:?} lane {b} direction {k} sensitivity[{i}]"),
                    );
                }
            }
        }
    }
}

#[test]
fn continuous_adjoint_matches_analytic_gradient() {
    let final_time = 1.0;
    for ode_solver in [OdeSolverType::Bdf, OdeSolverType::Tsit45] {
        let ode = make_ode::<f64>(ode_solver, RATES.len());
        let params = DeviceValues::<f64>::new(&RATES);
        let (integral, gradient) = ode
            .solve_continuous_adjoint(params.view(), final_time)
            .unwrap();
        let (integral, gradient) = (HostCopy::new(&integral), HostCopy::new(&gradient));
        for (b, &r) in RATES.iter().enumerate() {
            let label = format!("{ode_solver:?} lane {b}");
            let expect = logistic_integral(LOGISTIC_X0, r, final_time);
            assert_close(
                integral.at(&[0, b]),
                expect,
                5e-5,
                &format!("{label} integral"),
            );
            let expect = logistic_integral_dr(LOGISTIC_X0, r, final_time);
            assert_close(
                gradient.at(&[0, 0, b]),
                expect,
                5e-4,
                &format!("{label} gradient"),
            );
        }
    }
}

#[test]
fn host_params_are_rejected() {
    let ode = make_ode::<f64>(OdeSolverType::Bdf, 1);
    let err = ode
        .solve_dense(vector_tensor(&[2.0]).view(), vector_tensor(&[1.0]).view())
        .err()
        .expect("host params must be rejected");
    assert!(err.to_string().contains("CUDA device memory"), "{err}");
}

/// A `free_user_data` that counts its calls in the `AtomicUsize` at `ud`.
unsafe extern "C" fn count_free(ud: *mut c_void) {
    // SAFETY: `counted_desc` sets `ud` to a counter that outlives the ODE
    unsafe { &*(ud as *const AtomicUsize) }.fetch_add(1, Ordering::SeqCst);
}

/// The f64 callbacks, with a `user_data` that counts its frees in `frees`.
fn counted_desc(frees: &AtomicUsize) -> OdeCallbacksDesc<f64> {
    let mut desc = f64::desc();
    desc.user_data = frees as *const AtomicUsize as *mut c_void;
    desc.free_user_data = Some(count_free);
    desc
}

#[test]
fn device_times_give_the_same_solution() {
    let t_eval = [0.25, 0.5, 1.0];
    let ode = make_ode::<f64>(OdeSolverType::Bdf, 1);
    let params = DeviceValues::<f64>::new(&RATES[..1]);
    let times = DeviceValues::<f64>::new(&t_eval);
    let ys = ode
        .solve_dense(params.view(), times.view_with(&[t_eval.len()]))
        .unwrap()
        .get_ys()
        .unwrap();
    let ys = HostCopy::new(&ys);
    for (i, &t) in t_eval.iter().enumerate() {
        let expect = logistic_state(LOGISTIC_X0, RATES[0], t);
        assert_close(ys.at(&[0, i, 0]), expect, 1e-6, &format!("y[{i}]"));
    }
}

#[test]
fn an_invalid_device_fails_the_construction_and_frees_user_data() {
    let frees = AtomicUsize::new(0);
    // SAFETY: as in `make_ode`
    let result = unsafe {
        OdeWrapper::new_callbacks(
            counted_desc(&frees),
            MatrixType::CudaDense { device: 1000 },
            LinearSolverType::Default,
            OdeSolverType::Bdf,
            1,
        )
    };
    assert!(result.is_err());
    assert_eq!(frees.load(Ordering::SeqCst), 1);
}

#[test]
fn c_api_constructs_on_a_device() {
    use diffsol_c::linear_solver_type_c::DIFFSOL_LINEAR_SOLVER_TYPE_DEFAULT as LS;
    use diffsol_c::matrix_type_c::DIFFSOL_MATRIX_TYPE_CUDA_DENSE as CUDA;
    use diffsol_c::ode_c::{diffsol_ode_free, diffsol_ode_get_matrix_type};
    use diffsol_c::ode_callbacks_c::diffsol_ode_new_callbacks_f64;
    use diffsol_c::ode_solver_type_c::DIFFSOL_ODE_SOLVER_TYPE_BDF as BDF;
    let desc = f64::desc();
    // SAFETY: as in `make_ode`
    let ode = unsafe { diffsol_ode_new_callbacks_f64(&desc, CUDA, LS, BDF, 1, 0) };
    assert!(!ode.is_null());
    // SAFETY: `ode` is a valid ODE (not null)
    let ode_ref = unsafe { &*ode };
    assert_eq!(
        ode_ref.get_matrix_type().unwrap(),
        MatrixType::CudaDense { device: 0 }
    );
    // SAFETY: `ode` is a valid ODE
    assert_eq!(unsafe { diffsol_ode_get_matrix_type(ode) }, CUDA);
    check_c_views(ode);
    // SAFETY: `ode` is a valid ODE, freed once
    unsafe { diffsol_ode_free(ode) };
    for device in [1000, -1] {
        let frees = AtomicUsize::new(0);
        let desc = counted_desc(&frees);
        // SAFETY: as in `make_ode`
        let ode = unsafe { diffsol_ode_new_callbacks_f64(&desc, CUDA, LS, BDF, 1, device) };
        assert!(ode.is_null(), "device {device}");
        assert_eq!(frees.load(Ordering::SeqCst), 1, "device {device}");
    }
}

/// Make a device view of the params with `diffsol_tensor_view_col_major`, and pass the `y0` that
/// it gives back to `rhs` with `diffsol_tensor_view`.
fn check_c_views(ode: *mut OdeWrapper) {
    use diffsol_c::c_api_utils::{DIFFSOL_BAD_ARG, DIFFSOL_OK};
    use diffsol_c::matrix_type_c::DIFFSOL_MATRIX_TYPE_CUDA_DENSE as CUDA;
    use diffsol_c::ode_c::{diffsol_ode_rhs, diffsol_ode_y0};
    use diffsol_c::scalar_type_c::DIFFSOL_SCALAR_TYPE_F64 as F64;
    use diffsol_c::tensor_c::{
        diffsol_tensor_free, diffsol_tensor_view, diffsol_tensor_view_col_major,
    };
    use std::mem::MaybeUninit;

    let r = RATES[0];
    let params = DeviceValues::<f64>::new(&[r]);
    let (ptr, _) = params.data.device_ptr(&params.stream);
    let shape = [1usize, 1];
    let mut p = MaybeUninit::uninit();
    // SAFETY: `params` holds the value on device 0, and `out` is writable
    let view = |device, out| unsafe {
        diffsol_tensor_view_col_major(ptr as *const u8, F64, 2, shape.as_ptr(), CUDA, device, out)
    };
    assert_eq!(view(1000, p.as_mut_ptr()), DIFFSOL_BAD_ARG);
    assert_eq!(view(0, p.as_mut_ptr()), DIFFSOL_OK);
    // SAFETY: the call above succeeded, so it wrote the view
    let p = unsafe { p.assume_init() };
    assert!(p.device().as_cuda().is_some());

    let mut y0 = std::ptr::null_mut();
    // SAFETY: `ode` and `p` are valid
    assert_eq!(unsafe { diffsol_ode_y0(ode, &p, &mut y0) }, DIFFSOL_OK);
    let mut y = MaybeUninit::uninit();
    assert_eq!(
        // SAFETY: `y0` is a valid tensor, and `y` is writable
        unsafe { diffsol_tensor_view(y0, y.as_mut_ptr()) },
        DIFFSOL_OK
    );
    // SAFETY: the call above succeeded, so it wrote the view
    let y = unsafe { y.assume_init() };
    // SAFETY: `y0` is a valid tensor
    assert_eq!(y.device(), unsafe { &*y0 }.device());
    let mut rhs = std::ptr::null_mut();
    assert_eq!(
        // SAFETY: `ode`, `p` and `y` are valid
        unsafe { diffsol_ode_rhs(ode, &p, 0.0, &y, &mut rhs) },
        DIFFSOL_OK
    );
    // SAFETY: `rhs` is a valid tensor
    let value = HostCopy::new(unsafe { &*rhs }).at(&[0, 0]);
    assert_close(value, r * LOGISTIC_X0 * (1.0 - LOGISTIC_X0), 1e-12, "rhs");
    // SAFETY: `rhs` is a valid tensor, freed once
    unsafe { diffsol_tensor_free(rhs) };
    // SAFETY: `y0` is a valid tensor, freed once, after its view `y` is last used
    unsafe { diffsol_tensor_free(y0) };
}

/// The same model as DiffSL code, which the library compiles for the GPU.
#[cfg(feature = "diffsl-llvm")]
mod diffsl {
    use super::*;
    use common::{set_tolerances, LOGISTIC_CODE};
    use diffsol_c::JitBackendType;

    fn new_ode<T: Model>(code: &str, ode_solver: OdeSolverType, nbatch: usize) -> OdeWrapper {
        OdeWrapper::new_jit(
            code,
            JitBackendType::Llvm,
            T::scalar_type(),
            MatrixType::CudaDense { device: 0 },
            LinearSolverType::Default,
            ode_solver,
            false,
            nbatch,
        )
        .unwrap()
    }

    #[test]
    fn solutions_match_logistic_solution() {
        check_dense::<f64>(
            |s, n| new_ode::<f64>(LOGISTIC_CODE, s, n),
            RATES.len(),
            5e-4,
        );
        check_dense::<f32>(
            |s, n| new_ode::<f32>(LOGISTIC_CODE, s, n),
            RATES.len(),
            1e-3,
        );
    }

    #[test]
    fn continuous_adjoint_matches_analytic_gradient() {
        let ode = new_ode::<f64>(LOGISTIC_CODE, OdeSolverType::Bdf, RATES.len());
        set_tolerances(&ode, 1e-6, 1e-6, 1e-6);
        let params = DeviceValues::<f64>::new(&RATES);
        let (_, gradient) = ode.solve_continuous_adjoint(params.view(), 1.0).unwrap();
        let gradient = HostCopy::new(&gradient);
        for (b, &r) in RATES.iter().enumerate() {
            let expected = logistic_integral_dr(LOGISTIC_X0, r, 1.0);
            assert_close(gradient.at(&[0, 0, b]), expected, 5e-4, "gradient");
        }
    }

    #[test]
    fn lanes_reset_together() {
        let code = LOGISTIC_CODE.replace("in_i { r = 1 }", "in_i { r = 1, treset = 1 }")
            + "stop_i { t - treset } reset_i { 0.1 * r }";
        let nbatch = RATES.len();
        let ode = new_ode::<f64>(&code, OdeSolverType::Bdf, nbatch);
        set_tolerances(&ode, 1e-8, 1e-8, 1e-8);
        let solve = |t_reset: &dyn Fn(usize) -> f64| {
            let lanes = RATES.iter().enumerate();
            let params: Vec<f64> = lanes.flat_map(|(b, &r)| [r, t_reset(b)]).collect();
            let params = DeviceValues::<f64>::new(&params);
            ode.solve_dense(
                params.view_with(&[2, nbatch]),
                vector_tensor(&[0.25, 1.0]).view(),
            )
        };
        let ys = HostCopy::new(&solve(&|_| 0.5).unwrap().get_ys().unwrap());
        for (b, &r) in RATES.iter().enumerate() {
            let expected = [
                logistic_state(LOGISTIC_X0, r, 0.25),
                logistic_state(0.1 * r, r, 0.5),
            ];
            for (i, expected) in expected.into_iter().enumerate() {
                assert_close(ys.at(&[0, i, b]), expected, 1e-5, "reset");
            }
        }
        let err = common::err_string(solve(&|b| 0.5 + b as f64 * 0.1));
        assert!(err.contains("parameter 1"), "{err}");
    }

    #[test]
    fn serialized_model_runs_on_the_device() {
        let ode = new_ode::<f64>(LOGISTIC_CODE, OdeSolverType::Bdf, RATES.len());
        let encoded = serde_json::to_string(&ode).unwrap();
        let decoded: OdeWrapper = serde_json::from_str(&encoded).unwrap();
        assert_eq!(
            decoded.get_matrix_type().unwrap(),
            MatrixType::CudaDense { device: 0 }
        );
        assert_eq!(decoded.get_nbatch().unwrap(), RATES.len());
        // a loaded model can be saved again
        assert_eq!(serde_json::to_string(&decoded).unwrap(), encoded);

        let params = DeviceValues::<f64>::new(&RATES);
        let solve = |ode: &OdeWrapper| {
            let solution = ode
                .solve_dense(params.view(), vector_tensor(&[0.5, 1.0]).view())
                .unwrap();
            HostCopy::new(&solution.get_ys().unwrap())
        };
        let (expected, ys) = (solve(&ode), solve(&decoded));
        for b in 0..RATES.len() {
            for i in 0..2 {
                assert_eq!(ys.at(&[0, i, b]), expected.at(&[0, i, b]));
            }
        }
    }
}
