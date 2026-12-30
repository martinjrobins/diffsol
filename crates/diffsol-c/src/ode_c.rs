//! The functions here take an `OdeWrapper` pointer as a shared reference: `OdeWrapper` is `Sync`
//! and locks its own state, so calls from several threads never alias a `&mut`.
use crate::adjoint2_checkpoint::Adjoint2CheckpointWrapper;
use crate::adjoint_checkpoint::AdjointCheckpointWrapper;
use crate::c_api_utils::{DIFFSOL_BAD_ARG, DIFFSOL_ERR, DIFFSOL_OK};
use crate::error::DiffsolRtError;
use crate::linear_solver_type_c::{linear_solver_from_i32, linear_solver_to_i32};
use crate::matrix_type_c::matrix_type_to_i32;
use crate::matrix_type_c::matrix_type_with_device;
use crate::ode::OdeWrapper;
use crate::ode_solver_type_c::{ode_solver_from_i32, ode_solver_to_i32};
use crate::solution_wrapper::SolutionWrapper;
use crate::solution_wrapper_c::write_tensor_list;
use crate::tensor::{Tensor, TensorView};
use crate::vjp2_checkpoint::Vjp2CheckpointWrapper;
use crate::vjp_checkpoint::VjpCheckpointWrapper;
use crate::{c_error, c_invalid_arg};

/// Parse the enum values of an ODE constructor, see [matrix_type_with_device] for `device`.
pub(crate) fn parse_ode_new_common_args(
    matrix_type: i32,
    device: Option<i32>,
    linear_solver: i32,
    ode_solver: i32,
) -> Option<(
    crate::matrix_type::MatrixType,
    crate::linear_solver_type::LinearSolverType,
    crate::ode_solver_type::OdeSolverType,
)> {
    let matrix_type = matrix_type_with_device(matrix_type, device)?;
    let linear_solver = match linear_solver_from_i32(linear_solver) {
        Some(value) => value,
        None => {
            c_invalid_arg!("invalid linear_solver");
            return None;
        }
    };
    let ode_solver = match ode_solver_from_i32(ode_solver) {
        Some(value) => value,
        None => {
            c_invalid_arg!("invalid ode_solver");
            return None;
        }
    };
    Some((matrix_type, linear_solver, ode_solver))
}

/// Free a list of arrays previously returned by this library.
///
/// # Safety
/// `list` must be null, or a list that this library returned and that is not freed. `len` must be
/// the length that the library returned with the list, for example `out_sens_len` of
/// `diffsol_solution_wrapper_get_sens`. The library cannot check `len`: a different value is
/// undefined behaviour. This function frees only the list. Free each array in it with
/// `diffsol_tensor_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_tensor_list_free(list: *mut *mut Tensor, len: usize) {
    if list.is_null() {
        c_invalid_arg!("tensor list is null");
        return;
    }
    // SAFETY: `list` is not null (checked above). The `# Safety` contract says that this library
    // returned it for a list of length `len`, so it came from `Box::into_raw` of a boxed slice of
    // `len` pointers, and it was not freed before
    unsafe {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(list, len)));
    }
}

/// Free an ODE wrapper previously returned by this library.
///
/// # Safety
/// `ode` must be either null or a pointer returned by this library that has not
/// already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_free(ode: *mut OdeWrapper) {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return;
    }
    // SAFETY: `ode` is not null (checked above). The `# Safety` contract says that this library
    // returned it (from `Box::into_raw`), and that it was not freed before
    unsafe {
        drop(Box::from_raw(ode));
    }
}

/// Return a handle to the initial-condition solver options for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_options` must be null or valid and
/// writable, to receive ownership of the returned options object. The function rejects a null
/// pointer: it sets the last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_ic_options(
    ode: *const OdeWrapper,
    out_options: *mut *mut crate::initial_condition_options::InitialConditionSolverOptions,
) -> i32 {
    if ode.is_null() || out_options.is_null() {
        return c_invalid_arg!("invalid arguments to diffsol_ode_get_ic_options");
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    let options = ode.get_ic_options();
    let boxed = Box::new(options);
    // SAFETY: `out_options` is not null (checked above), and the `# Safety` contract says that
    // it is writable
    unsafe {
        *out_options = Box::into_raw(boxed);
    }
    DIFFSOL_OK
}

/// Return a handle to the ODE solver options for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_options` must be null or valid and
/// writable, to receive ownership of the returned options object. The function rejects a null
/// pointer: it sets the last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_options(
    ode: *const OdeWrapper,
    out_options: *mut *mut crate::ode_options::OdeSolverOptions,
) -> i32 {
    if ode.is_null() || out_options.is_null() {
        return c_invalid_arg!("invalid arguments to diffsol_ode_get_options");
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    let options = ode.get_options();
    let boxed = Box::new(options);
    // SAFETY: `out_options` is not null (checked above), and the `# Safety` contract says that
    // it is writable
    unsafe {
        *out_options = Box::into_raw(boxed);
    }
    DIFFSOL_OK
}

/// Read the input views `$view` that C code passed, or report the error and return
/// `DIFFSOL_BAD_ARG` from the calling function.
macro_rules! read_views {
    ($fn_name:literal, $($view:ident),+) => {
        $(
            // SAFETY: the C caller guarantees the view and its data during the call
            let $view = match unsafe { TensorView::from_c($view) } {
                Ok(view) => view,
                Err(err) => {
                    let arg = stringify!($view);
                    c_invalid_arg!(&format!("{}: invalid `{arg}`: {err}", $fn_name));
                    return DIFFSOL_BAD_ARG;
                }
            };
        )+
    };
}

/// As [read_views], for one view that can be null: gives `None` for a null pointer.
macro_rules! read_optional_view {
    ($fn_name:literal, $view:ident) => {
        if $view.is_null() {
            None
        } else {
            read_views!($fn_name, $view);
            Some($view)
        }
    };
}

/// Evaluate the initial condition for an ODE.
///
/// `params` is a `[nparams, nlanes]` array: lane `b` is the parameters of lane `b` of the ODE.
/// `nlanes` must be the number of lanes of the ODE (`diffsol_ode_get_nbatch`) or 1; one lane of
/// parameters is used for all the lanes. All the functions that take lanes of values use this
/// layout. `diffsol_tensor_view_col_major`, with the matrix type and device of the ODE, makes a
/// view.
///
/// For a CUDA ODE, the inputs must be in device memory with the scalar type of the ODE. diffsol
/// waits for the stream of each input view before it reads it: for a view from
/// `diffsol_tensor_view_col_major` this is the default stream, so synchronize any other stream
/// that wrote the data first. The results are device tensors that work on their stream
/// (`tensor->device.stream`) may still be writing: wait for that stream before reading them on
/// another stream.
///
/// The result is a `[nstates, nbatch]` array.
///
/// # Safety
/// `ode` must be a valid pointer created by this library that is not freed. More than one thread
/// can use the same `ode` at the same time. Each view must be valid, with
/// data that stays valid and unchanged during the call. `out_tensor` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_y0(
    ode: *mut OdeWrapper,
    params: *const TensorView,
    out_tensor: *mut *mut Tensor,
) -> i32 {
    if ode.is_null() || out_tensor.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_y0");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_y0", params);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    // SAFETY: the output is not null (checked above) and writable
    unsafe { write_boxed(ode.y0(params), out_tensor) }
}

/// Evaluate the ODE right-hand side at a given time and state.
///
/// `params` and `y` hold lanes of values, as for `diffsol_ode_y0`. The result is a
/// `[nstates, nbatch]` array.
///
/// # Safety
/// As for `diffsol_ode_y0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_rhs(
    ode: *mut OdeWrapper,
    params: *const TensorView,
    t: f64,
    y: *const TensorView,
    out_tensor: *mut *mut Tensor,
) -> i32 {
    if ode.is_null() || out_tensor.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_rhs");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_rhs", params, y);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    // SAFETY: the output is not null (checked above) and writable
    unsafe { write_boxed(ode.rhs(params, t, y), out_tensor) }
}

/// Evaluate the ODE Jacobian-vector product at a given time and state.
///
/// `params`, `y` and `v` hold lanes of values, as for `diffsol_ode_y0`. The result is a
/// `[nstates, nbatch]` array.
///
/// # Safety
/// As for `diffsol_ode_y0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_rhs_jac_mul(
    ode: *mut OdeWrapper,
    params: *const TensorView,
    t: f64,
    y: *const TensorView,
    v: *const TensorView,
    out_tensor: *mut *mut Tensor,
) -> i32 {
    if ode.is_null() || out_tensor.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_rhs_jac_mul");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_rhs_jac_mul", params, y, v);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    // SAFETY: the output is not null (checked above) and writable
    unsafe { write_boxed(ode.rhs_jac_mul(params, t, y, v), out_tensor) }
}

/// Solve an ODE up to a final time.
///
/// `params` holds lanes of parameters, as for `diffsol_ode_y0`.
///
/// # Safety
/// As for `diffsol_ode_y0`, with `out_solution` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve(
    ode: *mut OdeWrapper,
    params: *const TensorView,
    final_time: f64,
    out_solution: *mut *mut SolutionWrapper,
) -> i32 {
    if ode.is_null() || out_solution.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve", params);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    // SAFETY: the output is not null (checked above) and writable
    unsafe { write_boxed(ode.solve(params, final_time), out_solution) }
}

/// Solve an ODE and sample the solution at requested times.
///
/// `params` holds lanes of parameters, as for `diffsol_ode_y0`. `t_eval` is a `[nt]` array of
/// times in host or device memory, the same for all the lanes.
///
/// # Safety
/// As for `diffsol_ode_y0`, with `out_solution` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve_dense(
    ode: *mut OdeWrapper,
    params: *const TensorView,
    t_eval: *const TensorView,
    out_solution: *mut *mut SolutionWrapper,
) -> i32 {
    if ode.is_null() || out_solution.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve_dense");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve_dense", params, t_eval);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    // SAFETY: the output is not null (checked above) and writable
    unsafe { write_boxed(ode.solve_dense(params, t_eval), out_solution) }
}

/// Solve an ODE and sample forward sensitivities at requested times.
///
/// `params` and `t_eval` are as for `diffsol_ode_solve_dense`.
///
/// If `seed` is null, the solution has one sensitivity array for each parameter. If not, it has
/// one for each direction of `seed`. `seed` is a `[nparams, nlanes]` array.
/// `nlanes` is `ndirections * nbatch`: lane `b * ndirections + k` is direction `k` of batch lane `b`.
/// `nlanes` can also be 1, for one direction with the same values in all the batch lanes.
/// Read the sensitivities with `diffsol_solution_wrapper_get_sens`.
///
/// # Safety
/// As for `diffsol_ode_y0`, with `out_solution` writable. `seed` can be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve_fwd_sens(
    ode: *mut OdeWrapper,
    params: *const TensorView,
    t_eval: *const TensorView,
    seed: *const TensorView,
    out_solution: *mut *mut SolutionWrapper,
) -> i32 {
    if ode.is_null() || out_solution.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve_fwd_sens");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve_fwd_sens", params, t_eval);
    let seed = read_optional_view!("diffsol_ode_solve_fwd_sens", seed);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    // SAFETY: the output is not null (checked above) and writable
    unsafe { write_boxed(ode.solve_fwd_sens(params, t_eval, seed), out_solution) }
}

/// Solve for the integral of the model output from the initial time to `final_time`, and its
/// gradient with respect to the parameters, with the continuous adjoint.
///
/// `params` holds lanes of parameters, as for `diffsol_ode_y0`. On success, `out_integral`
/// receives a `[nout, nbatch]` array and `out_gradient` a `[nparams, nout, nbatch]` array (free
/// each with `diffsol_tensor_free`).
///
/// # Safety
/// As for `diffsol_ode_y0`, with `out_integral` and `out_gradient` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve_continuous_adjoint(
    ode: *mut OdeWrapper,
    params: *const TensorView,
    final_time: f64,
    out_integral: *mut *mut Tensor,
    out_gradient: *mut *mut Tensor,
) -> i32 {
    if ode.is_null() || out_integral.is_null() || out_gradient.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve_continuous_adjoint");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve_continuous_adjoint", params);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    let result = ode.solve_continuous_adjoint(params, final_time);
    // SAFETY: the outputs are not null (checked above) and writable
    unsafe { write_boxed_pair(result, out_integral, out_gradient) }
}

/// Solve an ODE at requested times, and keep the checkpoints for a later backward pass with
/// `diffsol_ode_solve_adjoint_bkwd`, for the gradient of a scalar objective.
///
/// `params` and `t_eval` are as for `diffsol_ode_solve_dense`. On success, `out_solution`
/// receives a solution (free it with `diffsol_solution_wrapper_free`) and `out_checkpoint` a
/// checkpoint (free it with `diffsol_adjoint_checkpoint_free`). The backward pass needs both.
///
/// If the solve stops at a root (and the model has no reset), the last time of the solution is the
/// stop time.
///
/// # Safety
/// As for `diffsol_ode_y0`, with `out_solution` and `out_checkpoint` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve_adjoint_fwd(
    ode: *mut OdeWrapper,
    params: *const TensorView,
    t_eval: *const TensorView,
    out_solution: *mut *mut SolutionWrapper,
    out_checkpoint: *mut *mut AdjointCheckpointWrapper,
) -> i32 {
    if ode.is_null() || out_solution.is_null() || out_checkpoint.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve_adjoint_fwd");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve_adjoint_fwd", params, t_eval);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    let result = ode.solve_adjoint_fwd(params, t_eval);
    // SAFETY: the outputs are not null (checked above) and writable
    unsafe { write_boxed_pair(result, out_solution, out_checkpoint) }
}

/// The backward pass for a forward pass of `diffsol_ode_solve_adjoint_fwd`: the gradient of a
/// scalar objective with respect to the parameters, with the adjoint equations.
///
/// `solution` and `checkpoint` are the outputs of the forward pass. The objective is a sum over
/// the `nt` times of `solution`. `dgdu` is a `[nout, nt, nlanes]` array, with column `j` the
/// gradient of the objective with respect to the output at time `j`, and `nlanes` equal to
/// `nbatch` or 1. On success, `out_tensor` receives a `[nparams, 1, nbatch]` gradient array (free
/// it with `diffsol_tensor_free`).
///
/// The backward pass uses the current method and linear solver of the ODE, which can be different
/// from those of the forward pass. The checkpoint does not change, so it can be used again.
///
/// # Safety
/// As for `diffsol_ode_y0`, with `out_tensor` writable, and `solution` and `checkpoint` must be
/// valid pointers returned by one call of `diffsol_ode_solve_adjoint_fwd` for this ODE.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve_adjoint_bkwd(
    ode: *mut OdeWrapper,
    solution: *const SolutionWrapper,
    checkpoint: *const AdjointCheckpointWrapper,
    dgdu: *const TensorView,
    out_tensor: *mut *mut Tensor,
) -> i32 {
    if ode.is_null() || solution.is_null() || checkpoint.is_null() || out_tensor.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve_adjoint_bkwd");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve_adjoint_bkwd", dgdu);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    // SAFETY: `solution` is not null (checked above), and the caller guarantees that it is valid
    let solution = unsafe { &*solution };
    // SAFETY: `checkpoint` is not null (checked above), and the caller guarantees that it is valid
    let checkpoint = unsafe { &*checkpoint };
    // SAFETY: the output is not null (checked above) and writable
    unsafe {
        write_boxed(
            ode.solve_adjoint_bkwd(solution, checkpoint, dgdu),
            out_tensor,
        )
    }
}

/// Solve an ODE at requested times, and keep the solver state after each step for a later
/// reverse-mode pass with `diffsol_ode_solve_vjp_bkwd`.
///
/// `params` and `t_eval` are as for `diffsol_ode_solve_dense`. On success, `out_solution`
/// receives a solution (free it with `diffsol_solution_wrapper_free`) and `out_checkpoint` a
/// checkpoint (free it with `diffsol_vjp_checkpoint_free`).
///
/// If the solve stops at a root (and the model has no reset), the last time of the solution is the
/// stop time, and the solution can have fewer times than `t_eval`.
///
/// # Safety
/// As for `diffsol_ode_y0`, with `out_solution` and `out_checkpoint` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve_vjp_fwd(
    ode: *mut OdeWrapper,
    params: *const TensorView,
    t_eval: *const TensorView,
    out_solution: *mut *mut SolutionWrapper,
    out_checkpoint: *mut *mut VjpCheckpointWrapper,
) -> i32 {
    if ode.is_null() || out_solution.is_null() || out_checkpoint.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve_vjp_fwd");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve_vjp_fwd", params, t_eval);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    let result = ode.solve_vjp_fwd(params, t_eval);
    // SAFETY: the outputs are not null (checked above) and writable
    unsafe { write_boxed_pair(result, out_solution, out_checkpoint) }
}

/// Pull the gradient of a scalar objective with respect to the model outputs back through the
/// steps of a forward pass of `diffsol_ode_solve_vjp_fwd`, to the parameters.
///
/// `dgdu` is a `[nout, nt, nlanes]` array, with `nt` the number of times of the solution of
/// the forward pass.
/// `nlanes` is `ndirections * nbatch`, for `ndirections` objectives (directions) in one backward
/// pass: lane `l = b * ndirections + d` is direction `d` of batch lane `b`. `nlanes` can also be
/// 1, for one direction with the same values in all the batch lanes. On success, `out_tensor`
/// receives a `[nparams, ndirections, nbatch]` gradient array (free it with
/// `diffsol_tensor_free`).
///
/// The backward pass uses the method and the linear solver of the forward pass. The checkpoint
/// does not change, so it can be used again.
///
/// # Safety
/// As for `diffsol_ode_y0`, and `checkpoint` must be a valid pointer returned by
/// `diffsol_ode_solve_vjp_fwd` for this ODE.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve_vjp_bkwd(
    ode: *mut OdeWrapper,
    checkpoint: *const VjpCheckpointWrapper,
    dgdu: *const TensorView,
    out_tensor: *mut *mut Tensor,
) -> i32 {
    if ode.is_null() || checkpoint.is_null() || out_tensor.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve_vjp_bkwd");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve_vjp_bkwd", dgdu);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    // SAFETY: `checkpoint` is not null (checked above), and the caller guarantees that it is valid
    let checkpoint = unsafe { &*checkpoint };
    // SAFETY: the output is not null (checked above) and writable
    unsafe { write_boxed(ode.solve_vjp_bkwd(checkpoint, dgdu), out_tensor) }
}

/// Solve an ODE and sample the first- and second-order forward sensitivities at requested times.
///
/// `params`, `t_eval` and `seed` are as for `diffsol_ode_solve_fwd_sens`. The second-order
/// sensitivities are `d²(out)/dp² [v_k, v_l]`, for pairs `(k, l)` of the directions of `seed` (or of
/// the parameters if `seed` is null). `pairs` holds `2 * npairs` indices `k0, l0, k1, l1, ..`. If
/// `pairs` is null, `npairs` must be 0 and the solve uses all the pairs with `k <= l`, in the order
/// `(0, 0), (0, 1), .., (1, 1), ..`. Read the sensitivities with
/// `diffsol_solution_wrapper_get_sens` and `diffsol_solution_wrapper_get_sens2`.
///
/// The ODE must have second derivatives: it is from `diffsol_ode_new_jit` with `second_order` set
/// to 1 and the LLVM backend, or from `diffsol_ode_new_callbacks_f64/f32` with the `*_hess*`
/// callbacks.
///
/// # Safety
/// As for `diffsol_ode_solve_fwd_sens`. `pairs` must be null or point to `2 * npairs` values that
/// stay valid and unchanged during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve_fwd_sens2(
    ode: *mut OdeWrapper,
    params: *const TensorView,
    t_eval: *const TensorView,
    seed: *const TensorView,
    pairs: *const usize,
    npairs: usize,
    out_solution: *mut *mut SolutionWrapper,
) -> i32 {
    if ode.is_null() || out_solution.is_null() || (pairs.is_null() && npairs > 0) {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve_fwd_sens2");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve_fwd_sens2", params, t_eval);
    let seed = read_optional_view!("diffsol_ode_solve_fwd_sens2", seed);
    let pairs: Option<Vec<(usize, usize)>> = if pairs.is_null() {
        None
    } else {
        let Some(len) = npairs.checked_mul(2) else {
            c_invalid_arg!("npairs is too large");
            return DIFFSOL_BAD_ARG;
        };
        // SAFETY: `pairs` is not null, and the caller guarantees that it points to `2 * npairs`
        // values that stay valid during the call
        let indices = unsafe { std::slice::from_raw_parts(pairs, len) };
        Some(
            (0..npairs)
                .map(|i| (indices[2 * i], indices[2 * i + 1]))
                .collect(),
        )
    };
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    let solution = ode.solve_fwd_sens2(params, t_eval, seed, pairs.as_deref());
    // SAFETY: the output is not null (checked above) and writable
    unsafe { write_boxed(solution, out_solution) }
}

/// Solve an ODE at requested times with its sensitivities, and keep the checkpoints for a later
/// backward pass with `diffsol_ode_solve_adjoint2_bkwd`, for the gradient and the Hessian-vector
/// products of a scalar objective.
///
/// `params` and `t_eval` are as for `diffsol_ode_solve_dense`. `seed` gives the directions of the
/// Hessian-vector products, as for `diffsol_ode_solve_fwd_sens`. If `seed` is null, the directions
/// are the parameters, so the products are the full Hessian. On success, `out_solution` receives a
/// solution (free it with `diffsol_solution_wrapper_free`) and `out_checkpoint` a checkpoint (free
/// it with `diffsol_adjoint2_checkpoint_free`).
///
/// If the solve stops at a root (and the model has no reset), the last time of the solution is the
/// stop time.
///
/// The ODE must have second derivatives: it is from `diffsol_ode_new_jit` with `second_order` set
/// to 1 and the LLVM backend, or from `diffsol_ode_new_callbacks_f64/f32` with the `*_hess*`
/// callbacks.
///
/// # Safety
/// As for `diffsol_ode_y0`, with `out_solution` and `out_checkpoint` writable. `seed` can be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve_adjoint2_fwd(
    ode: *mut OdeWrapper,
    params: *const TensorView,
    t_eval: *const TensorView,
    seed: *const TensorView,
    out_solution: *mut *mut SolutionWrapper,
    out_checkpoint: *mut *mut Adjoint2CheckpointWrapper,
) -> i32 {
    if ode.is_null() || out_solution.is_null() || out_checkpoint.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve_adjoint2_fwd");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve_adjoint2_fwd", params, t_eval);
    let seed = read_optional_view!("diffsol_ode_solve_adjoint2_fwd", seed);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    let result = ode.solve_adjoint2_fwd(params, t_eval, seed);
    // SAFETY: the outputs are not null (checked above) and writable
    unsafe { write_boxed_pair(result, out_solution, out_checkpoint) }
}

/// The backward pass for a forward pass of `diffsol_ode_solve_adjoint2_fwd`: the gradient of a
/// scalar objective with respect to the parameters, and the products of its Hessian with the
/// directions of the forward pass.
///
/// The objective is a sum over the `nt` times of the solution of the forward pass. `dgdu` is a
/// `[nout, nt, nlanes]` array, with column `j` the gradient of the objective with respect to the
/// output at time `j`. `d2gdu2` is a `[nout, nout * nt, nlanes]` array: columns `j * nout` to
/// `(j + 1) * nout` are the `[nout, nout]` Hessian of the objective with respect to the output at
/// time `j`. `nlanes` is `nbatch` or 1.
///
/// On success, `out_gradient` receives a `[nparams, 1, nbatch]` array and `out_products` a
/// `[nparams, ndirections, nbatch]` array (free each with `diffsol_tensor_free`).
///
/// The backward pass uses the method and the linear solver of the forward pass. The checkpoint
/// does not change, so it can be used again.
///
/// # Safety
/// As for `diffsol_ode_y0`, with `out_gradient` and `out_products` writable, and `checkpoint` must
/// be a valid pointer returned by `diffsol_ode_solve_adjoint2_fwd` for this ODE.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve_adjoint2_bkwd(
    ode: *mut OdeWrapper,
    checkpoint: *const Adjoint2CheckpointWrapper,
    dgdu: *const TensorView,
    d2gdu2: *const TensorView,
    out_gradient: *mut *mut Tensor,
    out_products: *mut *mut Tensor,
) -> i32 {
    if ode.is_null() || checkpoint.is_null() || out_gradient.is_null() || out_products.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve_adjoint2_bkwd");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve_adjoint2_bkwd", dgdu, d2gdu2);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    // SAFETY: `checkpoint` is not null (checked above), and the caller guarantees that it is valid
    let checkpoint = unsafe { &*checkpoint };
    let result = ode.solve_adjoint2_bkwd(checkpoint, dgdu, d2gdu2);
    // SAFETY: the outputs are not null (checked above) and writable
    unsafe { write_boxed_pair(result, out_gradient, out_products) }
}

/// The forward pass of `diffsol_ode_solve_adjoint2_fwd`, with the same arguments, for a later
/// second-order reverse-mode pass back through the steps with `diffsol_ode_solve_vjp2_bkwd`.
///
/// The reverse-mode pass differentiates the steps that the solver took, as
/// `diffsol_ode_solve_vjp_bkwd` does for the gradient alone. It is usually faster than
/// `diffsol_ode_solve_adjoint2_bkwd`, but the checkpoint holds the solver state after each step, so
/// it uses more memory. The integration of the output is not supported.
///
/// On success, `out_solution` receives a solution (free it with `diffsol_solution_wrapper_free`)
/// and `out_checkpoint` a checkpoint (free it with `diffsol_vjp2_checkpoint_free`).
///
/// # Safety
/// As for `diffsol_ode_y0`, with `out_solution` and `out_checkpoint` writable. `seed` can be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve_vjp2_fwd(
    ode: *mut OdeWrapper,
    params: *const TensorView,
    t_eval: *const TensorView,
    seed: *const TensorView,
    out_solution: *mut *mut SolutionWrapper,
    out_checkpoint: *mut *mut Vjp2CheckpointWrapper,
) -> i32 {
    if ode.is_null() || out_solution.is_null() || out_checkpoint.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve_vjp2_fwd");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve_vjp2_fwd", params, t_eval);
    let seed = read_optional_view!("diffsol_ode_solve_vjp2_fwd", seed);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    let result = ode.solve_vjp2_fwd(params, t_eval, seed);
    // SAFETY: the outputs are not null (checked above) and writable
    unsafe { write_boxed_pair(result, out_solution, out_checkpoint) }
}

/// The backward pass for a forward pass of `diffsol_ode_solve_vjp2_fwd`: the gradient of a scalar
/// objective, and the products of its Hessian with the directions of the forward pass.
///
/// `dgdu`, `d2gdu2` and the outputs are as for `diffsol_ode_solve_adjoint2_bkwd`. The backward pass
/// uses the method and the linear solver of the forward pass. The checkpoint does not change, so it
/// can be used again.
///
/// # Safety
/// As for `diffsol_ode_y0`, with `out_gradient` and `out_products` writable, and `checkpoint` must
/// be a valid pointer returned by `diffsol_ode_solve_vjp2_fwd` for this ODE.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve_vjp2_bkwd(
    ode: *mut OdeWrapper,
    checkpoint: *const Vjp2CheckpointWrapper,
    dgdu: *const TensorView,
    d2gdu2: *const TensorView,
    out_gradient: *mut *mut Tensor,
    out_products: *mut *mut Tensor,
) -> i32 {
    if ode.is_null() || checkpoint.is_null() || out_gradient.is_null() || out_products.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve_vjp2_bkwd");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve_vjp2_bkwd", dgdu, d2gdu2);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    // SAFETY: `checkpoint` is not null (checked above), and the caller guarantees that it is valid
    let checkpoint = unsafe { &*checkpoint };
    let result = ode.solve_vjp2_bkwd(checkpoint, dgdu, d2gdu2);
    // SAFETY: the outputs are not null (checked above) and writable
    unsafe { write_boxed_pair(result, out_gradient, out_products) }
}

/// Solve for the integral of the model output from the initial time to `final_time`, its gradient
/// with respect to the parameters, and the products of its Hessian with the directions of `seed`.
///
/// `params` holds lanes of parameters, as for `diffsol_ode_y0`. `seed` is as for
/// `diffsol_ode_solve_adjoint2_fwd`, and can be null. On success, `out_integral` receives a
/// `[nout, nbatch]` array and `out_gradient` a `[nparams, nout, nbatch]` array (free each with
/// `diffsol_tensor_free`). `out_products` receives a list of `[nparams, ndirections, nbatch]`
/// arrays, one for each output, and `out_products_len` its length (free the list with
/// `diffsol_tensor_list_free`).
///
/// The ODE must have second derivatives: it is from `diffsol_ode_new_jit` with `second_order` set
/// to 1 and the LLVM backend, or from `diffsol_ode_new_callbacks_f64/f32` with the `*_hess*`
/// callbacks.
///
/// # Safety
/// As for `diffsol_ode_y0`, with `out_integral`, `out_gradient`, `out_products` and
/// `out_products_len` writable. `seed` can be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_solve_continuous_adjoint2(
    ode: *mut OdeWrapper,
    params: *const TensorView,
    final_time: f64,
    seed: *const TensorView,
    out_integral: *mut *mut Tensor,
    out_gradient: *mut *mut Tensor,
    out_products: *mut *mut *mut Tensor,
    out_products_len: *mut usize,
) -> i32 {
    if ode.is_null()
        || out_integral.is_null()
        || out_gradient.is_null()
        || out_products.is_null()
        || out_products_len.is_null()
    {
        c_invalid_arg!("invalid arguments to diffsol_ode_solve_continuous_adjoint2");
        return DIFFSOL_BAD_ARG;
    }
    read_views!("diffsol_ode_solve_continuous_adjoint2", params);
    let seed = read_optional_view!("diffsol_ode_solve_continuous_adjoint2", seed);
    // SAFETY: `ode` is not null (checked above), and the caller guarantees that it is valid
    let ode = unsafe { &*ode };
    match ode.solve_continuous_adjoint2(params, final_time, seed) {
        Ok((integral, gradient, products)) => {
            // SAFETY: the output is not null (checked above) and writable
            unsafe { write_boxed(Ok(integral), out_integral) };
            // SAFETY: the output is not null (checked above) and writable
            unsafe { write_boxed(Ok(gradient), out_gradient) };
            // SAFETY: the outputs are not null (checked above) and writable
            unsafe { write_tensor_list(Ok(products), out_products, out_products_len) }
        }
        Err(err) => {
            c_error!(&format!("{}", err));
            DIFFSOL_ERR
        }
    }
}

/// Write the two values of `result` to `out_a` and `out_b` (owned by the caller), or set the error.
///
/// # Safety
/// `out_a` and `out_b` must be writable.
unsafe fn write_boxed_pair<A, B>(
    result: Result<(A, B), DiffsolRtError>,
    out_a: *mut *mut A,
    out_b: *mut *mut B,
) -> i32 {
    match result {
        Ok((a, b)) => {
            // SAFETY: the caller guarantees that `out_a` is writable
            unsafe { *out_a = Box::into_raw(Box::new(a)) };
            // SAFETY: the caller guarantees that `out_b` is writable
            unsafe { *out_b = Box::into_raw(Box::new(b)) };
            DIFFSOL_OK
        }
        Err(err) => {
            c_error!(&format!("{}", err));
            DIFFSOL_ERR
        }
    }
}

/// Write `result` to `out` (owned by the caller), or set the error.
///
/// # Safety
/// `out` must be writable.
unsafe fn write_boxed<T>(result: Result<T, DiffsolRtError>, out: *mut *mut T) -> i32 {
    match result {
        Ok(value) => {
            // SAFETY: the caller guarantees that `out` is writable
            unsafe { *out = Box::into_raw(Box::new(value)) };
            DIFFSOL_OK
        }
        Err(err) => {
            c_error!(&format!("{}", err));
            DIFFSOL_ERR
        }
    }
}

/// Return the number of lanes (independent copies of the system) of an ODE in `out_value`.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_value` must be null or valid and writable.
/// The function rejects a null pointer: it sets the last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_nbatch(
    ode: *const OdeWrapper,
    out_value: *mut usize,
) -> i32 {
    if ode.is_null() || out_value.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_get_nbatch");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_nbatch() {
        Ok(value) => {
            // SAFETY: `out_value` is not null (checked above), and the `# Safety` contract says
            // that it is writable
            unsafe {
                *out_value = value;
            }
            DIFFSOL_OK
        }
        Err(err) => {
            c_error!(&format!("{}", err));
            DIFFSOL_ERR
        }
    }
}

/// Return the matrix type configured for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_matrix_type(ode: *const OdeWrapper) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return -1;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_matrix_type() {
        Ok(value) => matrix_type_to_i32(value),
        Err(err) => {
            c_error!(&format!("{}", err));
            -1
        }
    }
}

/// Return the ODE solver enum configured for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_ode_solver(ode: *const OdeWrapper) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return -1;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_ode_solver() {
        Ok(value) => ode_solver_to_i32(value),
        Err(err) => {
            c_error!(&format!("{}", err));
            -1
        }
    }
}

/// Set the ODE solver enum for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_set_ode_solver(ode: *mut OdeWrapper, value: i32) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return DIFFSOL_BAD_ARG;
    }
    let value = match ode_solver_from_i32(value) {
        Some(v) => v,
        None => {
            c_invalid_arg!("invalid ode_solver");
            return DIFFSOL_BAD_ARG;
        }
    };
    // SAFETY: `ode` is not null (checked above) and, by the `# Safety` contract, came from this
    // library. A shared reference is enough (see the module docs).
    let ode = unsafe { &*ode };
    match ode.set_ode_solver(value) {
        Ok(()) => DIFFSOL_OK,
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Return the linear solver enum configured for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_linear_solver(ode: *const OdeWrapper) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return -1;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_linear_solver() {
        Ok(value) => linear_solver_to_i32(value),
        Err(err) => {
            c_error!(&format!("{}", err));
            -1
        }
    }
}

/// Set the linear solver enum for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_set_linear_solver(ode: *mut OdeWrapper, value: i32) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return DIFFSOL_BAD_ARG;
    }
    let value = match linear_solver_from_i32(value) {
        Some(v) => v,
        None => {
            c_invalid_arg!("invalid linear_solver");
            return DIFFSOL_BAD_ARG;
        }
    };
    // SAFETY: `ode` is not null (checked above) and, by the `# Safety` contract, came from this
    // library. A shared reference is enough (see the module docs).
    let ode = unsafe { &*ode };
    match ode.set_linear_solver(value) {
        Ok(()) => DIFFSOL_OK,
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Return the relative tolerance configured for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_value` must be null or valid and writable.
/// The function rejects a null pointer: it sets the last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_rtol(ode: *const OdeWrapper, out_value: *mut f64) -> i32 {
    if ode.is_null() || out_value.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_get_rtol");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_rtol() {
        Ok(value) => {
            // SAFETY: `out_value` is not null (checked above), and the `# Safety` contract says
            // that it is writable
            unsafe {
                *out_value = value;
            }
            DIFFSOL_OK
        }
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Set the relative tolerance for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_set_rtol(ode: *mut OdeWrapper, value: f64) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above) and, by the `# Safety` contract, came from this
    // library. A shared reference is enough (see the module docs).
    let ode = unsafe { &*ode };
    match ode.set_rtol(value) {
        Ok(()) => DIFFSOL_OK,
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Return the absolute tolerance configured for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_value` must be null or valid and writable.
/// The function rejects a null pointer: it sets the last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_atol(ode: *const OdeWrapper, out_value: *mut f64) -> i32 {
    if ode.is_null() || out_value.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_get_atol");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_atol() {
        Ok(value) => {
            // SAFETY: `out_value` is not null (checked above), and the `# Safety` contract says
            // that it is writable
            unsafe {
                *out_value = value;
            }
            DIFFSOL_OK
        }
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Set the absolute tolerance for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_set_atol(ode: *mut OdeWrapper, value: f64) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above) and, by the `# Safety` contract, came from this
    // library. A shared reference is enough (see the module docs).
    let ode = unsafe { &*ode };
    match ode.set_atol(value) {
        Ok(()) => DIFFSOL_OK,
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Return the initial time configured for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_value` must be null or valid and writable.
/// The function rejects a null pointer: it sets the last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_t0(ode: *const OdeWrapper, out_value: *mut f64) -> i32 {
    if ode.is_null() || out_value.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_get_t0");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_t0() {
        Ok(value) => {
            // SAFETY: `out_value` is not null (checked above), and the `# Safety` contract says
            // that it is writable
            unsafe {
                *out_value = value;
            }
            DIFFSOL_OK
        }
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Set the initial time for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_set_t0(ode: *mut OdeWrapper, value: f64) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above) and, by the `# Safety` contract, came from this
    // library. A shared reference is enough (see the module docs).
    let ode = unsafe { &*ode };
    match ode.set_t0(value) {
        Ok(()) => DIFFSOL_OK,
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Return the initial step size configured for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_value` must be null or valid and writable.
/// The function rejects a null pointer: it sets the last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_h0(ode: *const OdeWrapper, out_value: *mut f64) -> i32 {
    if ode.is_null() || out_value.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_get_h0");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_h0() {
        Ok(value) => {
            // SAFETY: `out_value` is not null (checked above), and the `# Safety` contract says
            // that it is writable
            unsafe {
                *out_value = value;
            }
            DIFFSOL_OK
        }
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Set the initial step size for an ODE.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_set_h0(ode: *mut OdeWrapper, value: f64) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above) and, by the `# Safety` contract, came from this
    // library. A shared reference is enough (see the module docs).
    let ode = unsafe { &*ode };
    match ode.set_h0(value) {
        Ok(()) => DIFFSOL_OK,
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Return whether output equations are integrated alongside state equations.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_value` must be null or valid and writable.
/// The function rejects a null pointer: it sets the last error and returns an error value. The
/// value is written as 0 for false and 1 for true.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_integrate_out(
    ode: *const OdeWrapper,
    out_value: *mut i32,
) -> i32 {
    if ode.is_null() || out_value.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_get_integrate_out");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_integrate_out() {
        Ok(value) => {
            // SAFETY: `out_value` is not null (checked above), and the `# Safety` contract says
            // that it is writable
            unsafe {
                *out_value = i32::from(value);
            }
            DIFFSOL_OK
        }
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Set whether output equations are integrated alongside state equations.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value. Any non-zero `value` is treated as true.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_set_integrate_out(ode: *mut OdeWrapper, value: i32) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above) and, by the `# Safety` contract, came from this
    // library. A shared reference is enough (see the module docs).
    let ode = unsafe { &*ode };
    match ode.set_integrate_out(value != 0) {
        Ok(()) => DIFFSOL_OK,
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Write `value` as a flag (0 or 1) to `out_is_some` and a value (0.0 for `None`) to `out_value`.
///
/// # Safety
/// `out_is_some` and `out_value` must be valid, writable pointers.
unsafe fn write_optional_f64(value: Option<f64>, out_is_some: *mut i32, out_value: *mut f64) {
    let (is_some, value) = match value {
        Some(value) => (1, value),
        None => (0, 0.0),
    };
    // SAFETY: the caller guarantees that `out_is_some` is valid and writable
    unsafe {
        *out_is_some = is_some;
    }
    // SAFETY: the caller guarantees that `out_value` is valid and writable
    unsafe {
        *out_value = value;
    }
}

/// Return the optional sensitivity relative tolerance.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_is_some` and `out_value` must each be null
/// or valid and writable. The function rejects a null pointer: it sets the last error and returns
/// an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_sens_rtol(
    ode: *const OdeWrapper,
    out_is_some: *mut i32,
    out_value: *mut f64,
) -> i32 {
    if ode.is_null() || out_is_some.is_null() || out_value.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_get_sens_rtol");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_sens_rtol() {
        Ok(value) => {
            // SAFETY: `out_is_some` and `out_value` are not null (checked above), and the
            // `# Safety` contract says that they are writable
            unsafe {
                write_optional_f64(value, out_is_some, out_value);
            }
            DIFFSOL_OK
        }
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Set the optional sensitivity relative tolerance.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_set_sens_rtol(
    ode: *mut OdeWrapper,
    value_is_some: i32,
    value: f64,
) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above) and, by the `# Safety` contract, came from this
    // library. A shared reference is enough (see the module docs).
    let ode = unsafe { &*ode };
    match ode.set_sens_rtol((value_is_some != 0).then_some(value)) {
        Ok(()) => DIFFSOL_OK,
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Return the optional sensitivity absolute tolerance.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_is_some` and `out_value` must each be null
/// or valid and writable. The function rejects a null pointer: it sets the last error and returns
/// an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_sens_atol(
    ode: *const OdeWrapper,
    out_is_some: *mut i32,
    out_value: *mut f64,
) -> i32 {
    if ode.is_null() || out_is_some.is_null() || out_value.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_get_sens_atol");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_sens_atol() {
        Ok(value) => {
            // SAFETY: `out_is_some` and `out_value` are not null (checked above), and the
            // `# Safety` contract says that they are writable
            unsafe {
                write_optional_f64(value, out_is_some, out_value);
            }
            DIFFSOL_OK
        }
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Set the optional sensitivity absolute tolerance.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_set_sens_atol(
    ode: *mut OdeWrapper,
    value_is_some: i32,
    value: f64,
) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above) and, by the `# Safety` contract, came from this
    // library. A shared reference is enough (see the module docs).
    let ode = unsafe { &*ode };
    match ode.set_sens_atol((value_is_some != 0).then_some(value)) {
        Ok(()) => DIFFSOL_OK,
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Return the optional output relative tolerance.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_is_some` and `out_value` must each be null
/// or valid and writable. The function rejects a null pointer: it sets the last error and returns
/// an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_out_rtol(
    ode: *const OdeWrapper,
    out_is_some: *mut i32,
    out_value: *mut f64,
) -> i32 {
    if ode.is_null() || out_is_some.is_null() || out_value.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_get_out_rtol");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_out_rtol() {
        Ok(value) => {
            // SAFETY: `out_is_some` and `out_value` are not null (checked above), and the
            // `# Safety` contract says that they are writable
            unsafe {
                write_optional_f64(value, out_is_some, out_value);
            }
            DIFFSOL_OK
        }
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Set the optional output relative tolerance.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_set_out_rtol(
    ode: *mut OdeWrapper,
    value_is_some: i32,
    value: f64,
) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above) and, by the `# Safety` contract, came from this
    // library. A shared reference is enough (see the module docs).
    let ode = unsafe { &*ode };
    match ode.set_out_rtol((value_is_some != 0).then_some(value)) {
        Ok(()) => DIFFSOL_OK,
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Return the optional output absolute tolerance.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_is_some` and `out_value` must each be null
/// or valid and writable. The function rejects a null pointer: it sets the last error and returns
/// an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_out_atol(
    ode: *const OdeWrapper,
    out_is_some: *mut i32,
    out_value: *mut f64,
) -> i32 {
    if ode.is_null() || out_is_some.is_null() || out_value.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_get_out_atol");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_out_atol() {
        Ok(value) => {
            // SAFETY: `out_is_some` and `out_value` are not null (checked above), and the
            // `# Safety` contract says that they are writable
            unsafe {
                write_optional_f64(value, out_is_some, out_value);
            }
            DIFFSOL_OK
        }
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Set the optional output absolute tolerance.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_set_out_atol(
    ode: *mut OdeWrapper,
    value_is_some: i32,
    value: f64,
) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above) and, by the `# Safety` contract, came from this
    // library. A shared reference is enough (see the module docs).
    let ode = unsafe { &*ode };
    match ode.set_out_atol((value_is_some != 0).then_some(value)) {
        Ok(()) => DIFFSOL_OK,
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Return the optional adjoint parameter relative tolerance.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_is_some` and `out_value` must each be null
/// or valid and writable. The function rejects a null pointer: it sets the last error and returns
/// an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_param_rtol(
    ode: *const OdeWrapper,
    out_is_some: *mut i32,
    out_value: *mut f64,
) -> i32 {
    if ode.is_null() || out_is_some.is_null() || out_value.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_get_param_rtol");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_param_rtol() {
        Ok(value) => {
            // SAFETY: `out_is_some` and `out_value` are not null (checked above), and the
            // `# Safety` contract says that they are writable
            unsafe {
                write_optional_f64(value, out_is_some, out_value);
            }
            DIFFSOL_OK
        }
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Set the optional adjoint parameter relative tolerance.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_set_param_rtol(
    ode: *mut OdeWrapper,
    value_is_some: i32,
    value: f64,
) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above) and, by the `# Safety` contract, came from this
    // library. A shared reference is enough (see the module docs).
    let ode = unsafe { &*ode };
    match ode.set_param_rtol((value_is_some != 0).then_some(value)) {
        Ok(()) => DIFFSOL_OK,
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Return the optional adjoint parameter absolute tolerance.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. `out_is_some` and `out_value` must each be null
/// or valid and writable. The function rejects a null pointer: it sets the last error and returns
/// an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_get_param_atol(
    ode: *const OdeWrapper,
    out_is_some: *mut i32,
    out_value: *mut f64,
) -> i32 {
    if ode.is_null() || out_is_some.is_null() || out_value.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_ode_get_param_atol");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above), and the `# Safety` contract says that it is a
    // valid pointer created by this library
    let ode = unsafe { &*ode };
    match ode.get_param_atol() {
        Ok(value) => {
            // SAFETY: `out_is_some` and `out_value` are not null (checked above), and the
            // `# Safety` contract says that they are writable
            unsafe {
                write_optional_f64(value, out_is_some, out_value);
            }
            DIFFSOL_OK
        }
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// Set the optional adjoint parameter absolute tolerance.
///
/// # Safety
/// `ode` must be null or a valid pointer created by this library that is not freed. More than one
/// thread can use the same `ode` at the same time. The function rejects a null pointer: it sets the
/// last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_set_param_atol(
    ode: *mut OdeWrapper,
    value_is_some: i32,
    value: f64,
) -> i32 {
    if ode.is_null() {
        c_invalid_arg!("ode is null");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `ode` is not null (checked above) and, by the `# Safety` contract, came from this
    // library. A shared reference is enough (see the module docs).
    let ode = unsafe { &*ode };
    match ode.set_param_atol((value_is_some != 0).then_some(value)) {
        Ok(()) => DIFFSOL_OK,
        Err(err) => c_error!(&format!("{}", err)),
    }
}

/// A one-lane `[len, 1]` view of `values`, for the tests.
#[cfg(test)]
fn lanes(values: &[f64]) -> TensorView<'_> {
    TensorView::from_slice(values, &[values.len(), 1])
}

#[cfg(test)]
mod tests {
    use std::ptr;

    #[cfg(feature = "diffsl-external-f64")]
    use crate::initial_condition_options::InitialConditionSolverOptions;
    #[cfg(feature = "diffsl-external-f64")]
    use crate::initial_condition_options_c::{
        diffsol_ic_options_free, diffsol_ic_options_get_max_linesearch_iterations,
        diffsol_ic_options_get_use_linesearch, diffsol_ic_options_set_max_linesearch_iterations,
        diffsol_ic_options_set_use_linesearch,
    };
    use crate::linear_solver_type::LinearSolverType;
    use crate::linear_solver_type_c::{
        diffsol_linear_solver_type_count, diffsol_linear_solver_type_is_valid,
        diffsol_linear_solver_type_name, linear_solver_to_i32,
    };
    use crate::matrix_type::MatrixType;
    use crate::matrix_type_c::{
        diffsol_matrix_type_count, diffsol_matrix_type_is_valid, diffsol_matrix_type_name,
        matrix_type_to_i32,
    };
    #[cfg(feature = "diffsl-external-f64")]
    use crate::ode_options::OdeSolverOptions;
    #[cfg(feature = "diffsl-external-f64")]
    use crate::ode_options_c::{
        diffsol_ode_options_free, diffsol_ode_options_get_max_nonlinear_solver_failures,
        diffsol_ode_options_get_max_nonlinear_solver_iterations,
        diffsol_ode_options_get_max_number_timesteps, diffsol_ode_options_get_min_timestep,
        diffsol_ode_options_set_max_nonlinear_solver_failures,
        diffsol_ode_options_set_max_nonlinear_solver_iterations,
        diffsol_ode_options_set_max_number_timesteps, diffsol_ode_options_set_min_timestep,
    };
    use crate::ode_solver_type::OdeSolverType;
    use crate::ode_solver_type_c::{
        diffsol_ode_solver_type_count, diffsol_ode_solver_type_is_valid,
        diffsol_ode_solver_type_name, ode_solver_to_i32,
    };
    use crate::scalar_type::ScalarType;
    use crate::scalar_type_c::{
        diffsol_scalar_type_count, diffsol_scalar_type_is_valid, diffsol_scalar_type_name,
        scalar_type_to_i32,
    };
    #[cfg(feature = "diffsl-external-f64")]
    use crate::solution_wrapper_c::{
        diffsol_solution_wrapper_get_sens, diffsol_solution_wrapper_get_ts,
        diffsol_solution_wrapper_get_ys,
    };
    #[cfg(feature = "diffsl-external-f64")]
    use crate::test_support::{
        assert_close, ffi_free_solution, ffi_read_tensor_1d, ffi_read_tensor_list_matrices,
        ffi_read_tensor_matrix, ffi_read_tensor_vector, find_time_window, logistic_state,
        logistic_state_dr, mass_state_deps, rhs_input_deps, rhs_state_deps, ASSERT_TOL,
        LOGISTIC_X0,
    };
    use crate::test_support::{assert_last_error_contains, c_string, clear_last_error};

    use super::*;
    #[cfg(any(
        feature = "external",
        feature = "diffsl-external-dynamic",
        feature = "diffsl-cranelift",
        feature = "diffsl-llvm",
    ))]
    #[allow(unused_imports)]
    use crate::ode_diffsl_c::*;

    #[cfg(feature = "diffsl-external-f64")]
    fn to_dep_pairs(values: &[(usize, usize)]) -> Vec<DiffsolDepPair> {
        values
            .iter()
            .map(|&(row, col)| DiffsolDepPair { row, col })
            .collect()
    }

    #[cfg(feature = "diffsl-external-f64")]
    unsafe fn make_ode_ptr(
        matrix_type: i32,
        linear_solver: i32,
        ode_solver: i32,
    ) -> *mut OdeWrapper {
        let rhs_state_deps = to_dep_pairs(&rhs_state_deps());
        let rhs_input_deps = to_dep_pairs(&rhs_input_deps());
        let mass_state_deps = to_dep_pairs(&mass_state_deps());
        unsafe {
            diffsol_ode_new_external(
                matrix_type,
                linear_solver,
                ode_solver,
                rhs_state_deps.as_ptr(),
                rhs_state_deps.len(),
                rhs_input_deps.as_ptr(),
                rhs_input_deps.len(),
                mass_state_deps.as_ptr(),
                mass_state_deps.len(),
            )
        }
    }

    #[test]
    fn c_api_reports_enum_metadata() {
        clear_last_error();
        unsafe {
            assert_eq!(diffsol_matrix_type_count(), 4);
            assert_eq!(diffsol_ode_solver_type_count(), 4);
            assert_eq!(diffsol_linear_solver_type_count(), 3);
            assert_eq!(diffsol_scalar_type_count(), 2);

            assert_eq!(
                c_string(diffsol_matrix_type_name(matrix_type_to_i32(
                    MatrixType::NalgebraDense
                ))),
                "nalgebra_dense"
            );
            assert_eq!(
                c_string(diffsol_ode_solver_type_name(ode_solver_to_i32(
                    OdeSolverType::Bdf
                ))),
                "bdf"
            );
            assert_eq!(
                c_string(diffsol_linear_solver_type_name(linear_solver_to_i32(
                    LinearSolverType::Default
                ))),
                "default"
            );
            assert_eq!(
                c_string(diffsol_scalar_type_name(scalar_type_to_i32(
                    ScalarType::F64
                ))),
                "f64"
            );
        }
    }

    #[test]
    fn c_api_invalid_enums_set_last_error() {
        clear_last_error();
        unsafe {
            assert_eq!(diffsol_matrix_type_is_valid(99), 0);
            assert_last_error_contains("invalid matrix_type");
            clear_last_error();

            assert_eq!(diffsol_ode_solver_type_is_valid(99), 0);
            assert_last_error_contains("invalid ode_solver_type");
            clear_last_error();

            assert_eq!(diffsol_linear_solver_type_is_valid(99), 0);
            assert_last_error_contains("invalid linear_solver_type");
            clear_last_error();

            assert_eq!(diffsol_scalar_type_is_valid(99), 0);
            assert_last_error_contains("invalid scalar_type");
        }
    }

    #[test]
    fn c_api_rejects_invalid_ode_arguments() {
        clear_last_error();
        unsafe {
            let mut out_tensor = ptr::null_mut();
            let status = diffsol_ode_y0(ptr::null_mut(), ptr::null(), &mut out_tensor);
            assert_eq!(status, DIFFSOL_BAD_ARG);
            assert!(out_tensor.is_null());
            assert_last_error_contains("invalid arguments to diffsol_ode_y0");
        }
    }

    #[cfg(feature = "diffsl-external-f64")]
    #[test]
    fn c_api_rejects_invalid_external_ode_arguments() {
        clear_last_error();
        unsafe {
            let ode = make_ode_ptr(
                99,
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
            );
            assert!(ode.is_null());
            assert_last_error_contains("invalid matrix_type");

            clear_last_error();
            let ode = diffsol_ode_new_external(
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
                ptr::null(),
                3,
                ptr::null(),
                0,
                ptr::null(),
                0,
            );
            assert!(ode.is_null());
            assert_last_error_contains("dependency pointer is null");
        }
    }

    #[cfg(feature = "diffsl-external-f64")]
    #[test]
    fn c_api_full_lifecycle_matches_external_logistic_model() {
        clear_last_error();
        unsafe {
            let ode = make_ode_ptr(
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
            );
            assert!(!ode.is_null());

            assert_eq!(
                diffsol_ode_get_matrix_type(ode),
                matrix_type_to_i32(MatrixType::NalgebraDense)
            );
            assert_eq!(
                diffsol_ode_get_ode_solver(ode),
                ode_solver_to_i32(OdeSolverType::Bdf)
            );
            assert_eq!(
                diffsol_ode_get_linear_solver(ode),
                linear_solver_to_i32(LinearSolverType::Default)
            );

            assert_eq!(
                diffsol_ode_set_ode_solver(ode, ode_solver_to_i32(OdeSolverType::Tsit45)),
                DIFFSOL_OK
            );
            assert_eq!(
                diffsol_ode_get_ode_solver(ode),
                ode_solver_to_i32(OdeSolverType::Tsit45)
            );
            assert_eq!(
                diffsol_ode_set_ode_solver(ode, ode_solver_to_i32(OdeSolverType::Bdf)),
                DIFFSOL_OK
            );

            let mut ic_options: *mut InitialConditionSolverOptions = ptr::null_mut();
            assert_eq!(diffsol_ode_get_ic_options(ode, &mut ic_options), DIFFSOL_OK);
            assert!(!ic_options.is_null());
            let mut use_linesearch = 0;
            let mut max_linesearch_iterations = 0usize;
            assert_eq!(
                diffsol_ic_options_get_use_linesearch(ic_options, &mut use_linesearch),
                DIFFSOL_OK
            );
            assert_eq!(
                diffsol_ic_options_set_use_linesearch(ic_options, 1),
                DIFFSOL_OK
            );
            assert_eq!(
                diffsol_ic_options_get_use_linesearch(ic_options, &mut use_linesearch),
                DIFFSOL_OK
            );
            assert_eq!(use_linesearch, 1);
            assert_eq!(
                diffsol_ic_options_set_max_linesearch_iterations(ic_options, 23),
                DIFFSOL_OK
            );
            assert_eq!(
                diffsol_ic_options_get_max_linesearch_iterations(
                    ic_options,
                    &mut max_linesearch_iterations
                ),
                DIFFSOL_OK
            );
            assert_eq!(max_linesearch_iterations, 23);
            diffsol_ic_options_free(ic_options);

            let mut ode_options: *mut OdeSolverOptions = ptr::null_mut();
            assert_eq!(diffsol_ode_get_options(ode, &mut ode_options), DIFFSOL_OK);
            assert!(!ode_options.is_null());
            let mut max_nonlinear_iterations = 0usize;
            let mut min_timestep = 0.0;
            assert_eq!(
                diffsol_ode_options_set_max_nonlinear_solver_iterations(ode_options, 17),
                DIFFSOL_OK
            );
            assert_eq!(
                diffsol_ode_options_get_max_nonlinear_solver_iterations(
                    ode_options,
                    &mut max_nonlinear_iterations
                ),
                DIFFSOL_OK
            );
            assert_eq!(max_nonlinear_iterations, 17);
            let mut max_nonlinear_failures = 0usize;
            assert_eq!(
                diffsol_ode_options_set_max_nonlinear_solver_failures(ode_options, 7),
                DIFFSOL_OK
            );
            assert_eq!(
                diffsol_ode_options_get_max_nonlinear_solver_failures(
                    ode_options,
                    &mut max_nonlinear_failures
                ),
                DIFFSOL_OK
            );
            assert_eq!(max_nonlinear_failures, 7);
            assert_eq!(
                diffsol_ode_options_set_min_timestep(ode_options, 1e-4),
                DIFFSOL_OK
            );
            assert_eq!(
                diffsol_ode_options_get_min_timestep(ode_options, &mut min_timestep),
                DIFFSOL_OK
            );
            assert_close(min_timestep, 1e-4, ASSERT_TOL, "min_timestep roundtrip");
            let mut max_number_timesteps = 0usize;
            assert_eq!(
                diffsol_ode_options_set_max_number_timesteps(ode_options, 12_000),
                DIFFSOL_OK
            );
            assert_eq!(
                diffsol_ode_options_get_max_number_timesteps(
                    ode_options,
                    &mut max_number_timesteps
                ),
                DIFFSOL_OK
            );
            assert_eq!(max_number_timesteps, 12_000);
            diffsol_ode_options_free(ode_options);

            let params = [2.0f64];
            let y = [0.25f64];
            let v = [3.0f64];

            let mut y0_ptr = ptr::null_mut();
            assert_eq!(
                diffsol_ode_y0(ode, &lanes(&params), &mut y0_ptr),
                DIFFSOL_OK
            );
            assert_eq!(ffi_read_tensor_vector(y0_ptr), vec![LOGISTIC_X0]);

            let mut rhs_ptr = ptr::null_mut();
            assert_eq!(
                diffsol_ode_rhs(ode, &lanes(&params), 0.0, &lanes(&y), &mut rhs_ptr,),
                DIFFSOL_OK
            );
            assert_close(
                ffi_read_tensor_vector(rhs_ptr)[0],
                0.375,
                ASSERT_TOL,
                "ffi rhs",
            );

            let mut rhs_jac_mul_ptr = ptr::null_mut();
            assert_eq!(
                diffsol_ode_rhs_jac_mul(
                    ode,
                    &lanes(&params),
                    0.0,
                    &lanes(&y),
                    &lanes(&v),
                    &mut rhs_jac_mul_ptr,
                ),
                DIFFSOL_OK
            );
            assert_close(
                ffi_read_tensor_vector(rhs_jac_mul_ptr)[0],
                3.0,
                ASSERT_TOL,
                "ffi rhs_jac_mul",
            );

            let mut solve_solution_ptr: *mut SolutionWrapper = ptr::null_mut();
            assert_eq!(
                diffsol_ode_solve(ode, &lanes(&params), 1e-9, &mut solve_solution_ptr),
                DIFFSOL_OK
            );
            assert!(!solve_solution_ptr.is_null());

            let mut solve_ys_ptr = ptr::null_mut();
            let mut solve_ts_ptr = ptr::null_mut();
            assert_eq!(
                diffsol_solution_wrapper_get_ys(solve_solution_ptr, &mut solve_ys_ptr),
                DIFFSOL_OK
            );
            assert_eq!(
                diffsol_solution_wrapper_get_ts(solve_solution_ptr, &mut solve_ts_ptr),
                DIFFSOL_OK
            );
            let (solve_rows, solve_cols, solve_ys) = ffi_read_tensor_matrix(solve_ys_ptr);
            let solve_ts = ffi_read_tensor_1d(solve_ts_ptr);
            assert_eq!(solve_rows, 1);
            assert_eq!(solve_cols, solve_ts.len());
            assert!(!solve_ts.is_empty());
            assert_close(
                *solve_ts.last().unwrap(),
                1e-9,
                ASSERT_TOL,
                "ffi solve final time",
            );
            assert_close(
                *solve_ys.last().unwrap(),
                logistic_state(LOGISTIC_X0, 2.0, 1e-9),
                ASSERT_TOL,
                "ffi solve final value",
            );
            ffi_free_solution(solve_solution_ptr);

            let mut solution_ptr: *mut SolutionWrapper = ptr::null_mut();
            assert_eq!(
                diffsol_ode_set_ode_solver(ode, ode_solver_to_i32(OdeSolverType::Tsit45)),
                DIFFSOL_OK
            );

            let t_eval = [0.25f64, 0.5f64, 1.0f64];
            assert_eq!(
                diffsol_ode_solve_dense(
                    ode,
                    &lanes(&params),
                    &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                    &mut solution_ptr,
                ),
                DIFFSOL_OK
            );
            let mut ys_ptr = ptr::null_mut();
            let mut ts_ptr = ptr::null_mut();
            assert_eq!(
                diffsol_solution_wrapper_get_ys(solution_ptr, &mut ys_ptr),
                DIFFSOL_OK
            );
            assert_eq!(
                diffsol_solution_wrapper_get_ts(solution_ptr, &mut ts_ptr),
                DIFFSOL_OK
            );
            let (rows, cols, ys) = ffi_read_tensor_matrix(ys_ptr);
            let ts = ffi_read_tensor_1d(ts_ptr);
            assert_eq!(rows, 1);
            assert_eq!(cols, ts.len());
            let start = find_time_window(&ts, &t_eval, ASSERT_TOL);
            for (i, &t) in t_eval.iter().enumerate() {
                assert_close(ts[start + i], t, ASSERT_TOL, "ffi solution time");
                assert_close(
                    ys[start + i],
                    logistic_state(0.1, 2.0, t),
                    5e-4,
                    "ffi solution value",
                );
            }
            assert_eq!(
                diffsol_ode_set_ode_solver(ode, ode_solver_to_i32(OdeSolverType::Bdf)),
                DIFFSOL_OK
            );

            let hybrid_t_eval = [0.5f64, 1.0, 1.25, 1.5, 2.0];
            let hybrid_ode = make_ode_ptr(
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
            );
            assert!(!hybrid_ode.is_null());
            let mut hybrid_solution_ptr: *mut SolutionWrapper = ptr::null_mut();
            assert_eq!(
                diffsol_ode_solve_dense(
                    hybrid_ode,
                    &lanes(&params),
                    &TensorView::from_slice(&hybrid_t_eval, &[hybrid_t_eval.len()]),
                    &mut hybrid_solution_ptr,
                ),
                DIFFSOL_OK
            );
            let mut hybrid_ys_ptr = ptr::null_mut();
            let mut hybrid_ts_ptr = ptr::null_mut();
            assert_eq!(
                diffsol_solution_wrapper_get_ys(hybrid_solution_ptr, &mut hybrid_ys_ptr),
                DIFFSOL_OK
            );
            assert_eq!(
                diffsol_solution_wrapper_get_ts(hybrid_solution_ptr, &mut hybrid_ts_ptr),
                DIFFSOL_OK
            );
            let (hybrid_rows, hybrid_cols, hybrid_ys) = ffi_read_tensor_matrix(hybrid_ys_ptr);
            let hybrid_ts = ffi_read_tensor_1d(hybrid_ts_ptr);
            assert_eq!(hybrid_rows, 1);
            assert_eq!(hybrid_cols, hybrid_t_eval.len());
            assert_eq!(hybrid_ts, hybrid_t_eval);
            assert_close(
                hybrid_ys[0],
                logistic_state(LOGISTIC_X0, 2.0, hybrid_t_eval[0]),
                5e-4,
                "ffi hybrid dense pre-root value",
            );
            assert_close(
                hybrid_ys[1],
                logistic_state(LOGISTIC_X0, 2.0, hybrid_t_eval[1]),
                5e-4,
                "ffi hybrid dense near-root value",
            );
            for (i, value) in hybrid_ys.iter().enumerate().skip(2) {
                assert_close(
                    *value,
                    1.0,
                    5e-4,
                    &format!("ffi hybrid dense post-root value[{i}]"),
                );
            }
            ffi_free_solution(hybrid_solution_ptr);
            diffsol_ode_free(hybrid_ode);

            let analysis_ode = make_ode_ptr(
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
            );
            assert!(!analysis_ode.is_null());

            assert_eq!(diffsol_ode_set_sens_rtol(analysis_ode, 1, 1e-6), DIFFSOL_OK);
            assert_eq!(diffsol_ode_set_sens_atol(analysis_ode, 1, 1e-6), DIFFSOL_OK);

            let mut sens_solution_ptr: *mut SolutionWrapper = ptr::null_mut();
            assert_eq!(
                diffsol_ode_solve_fwd_sens(
                    analysis_ode,
                    &lanes(&params),
                    &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                    ptr::null(),
                    &mut sens_solution_ptr,
                ),
                DIFFSOL_OK
            );
            let mut sens_list = ptr::null_mut();
            let mut sens_len = 0usize;
            assert_eq!(
                diffsol_solution_wrapper_get_sens(sens_solution_ptr, &mut sens_list, &mut sens_len),
                DIFFSOL_OK
            );
            let sens_values = ffi_read_tensor_list_matrices(sens_list, sens_len);
            assert_eq!(sens_values.len(), 1);
            assert_eq!(sens_values[0].0, 1);
            assert_eq!(sens_values[0].1, t_eval.len());
            for (i, (&value, &t)) in sens_values[0].2.iter().zip(t_eval.iter()).enumerate() {
                assert_close(
                    value,
                    logistic_state_dr(LOGISTIC_X0, 2.0, t),
                    ASSERT_TOL,
                    &format!("ffi sensitivity[{i}]"),
                );
            }

            // two directions: 2 and -1 times the derivative with respect to `r`
            let mut seeded_ptr: *mut SolutionWrapper = ptr::null_mut();
            assert_eq!(
                diffsol_ode_solve_fwd_sens(
                    analysis_ode,
                    &lanes(&params),
                    &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                    &TensorView::from_slice(&[2.0, -1.0], &[1, 2]),
                    &mut seeded_ptr,
                ),
                DIFFSOL_OK
            );
            let mut seeded_list = ptr::null_mut();
            let mut seeded_len = 0usize;
            assert_eq!(
                diffsol_solution_wrapper_get_sens(seeded_ptr, &mut seeded_list, &mut seeded_len),
                DIFFSOL_OK
            );
            let seeded_values = ffi_read_tensor_list_matrices(seeded_list, seeded_len);
            assert_eq!(seeded_values.len(), 2);
            for (values, scale) in seeded_values.iter().zip([2.0, -1.0]) {
                for (&value, &t) in values.2.iter().zip(t_eval.iter()) {
                    assert_close(
                        value,
                        scale * logistic_state_dr(LOGISTIC_X0, 2.0, t),
                        2.0 * ASSERT_TOL,
                        "ffi seeded sensitivity",
                    );
                }
            }
            ffi_free_solution(seeded_ptr);

            ffi_free_solution(sens_solution_ptr);
            diffsol_ode_free(analysis_ode);
            ffi_free_solution(solution_ptr);
            diffsol_ode_free(ode);
        }
    }
}

#[cfg(all(test, feature = "diffsl-external-dynamic"))]
mod external_dynamic_tests {
    use std::ffi::CString;
    use std::os::raw::c_char;
    use std::ptr;

    use crate::linear_solver_type::LinearSolverType;
    use crate::linear_solver_type_c::linear_solver_to_i32;
    use crate::matrix_type::MatrixType;
    use crate::matrix_type_c::matrix_type_to_i32;
    use crate::ode_solver_type::OdeSolverType;
    use crate::ode_solver_type_c::ode_solver_to_i32;
    use crate::test_support::{
        assert_last_error_contains, assert_last_error_set, clear_last_error,
        external_dynamic_fixture_path, ffi_read_tensor_vector, mass_state_deps, rhs_input_deps,
        rhs_state_deps, LOGISTIC_X0, NO_SECOND_ORDER_ERROR,
    };

    use super::*;
    use crate::ode_diffsl_c::*;

    fn to_dep_pairs(values: &[(usize, usize)]) -> Vec<DiffsolDepPair> {
        values
            .iter()
            .map(|&(row, col)| DiffsolDepPair { row, col })
            .collect()
    }

    unsafe fn make_ode_ptr(
        matrix_type: i32,
        linear_solver: i32,
        ode_solver: i32,
    ) -> *mut OdeWrapper {
        let path = CString::new(
            external_dynamic_fixture_path()
                .to_string_lossy()
                .into_owned(),
        )
        .unwrap();
        let rhs_state_deps = to_dep_pairs(&rhs_state_deps());
        let rhs_input_deps = to_dep_pairs(&rhs_input_deps());
        let mass_state_deps = to_dep_pairs(&mass_state_deps());
        unsafe {
            diffsol_ode_new_external_dynamic(
                path.as_ptr(),
                matrix_type,
                linear_solver,
                ode_solver,
                rhs_state_deps.as_ptr(),
                rhs_state_deps.len(),
                rhs_input_deps.as_ptr(),
                rhs_input_deps.len(),
                mass_state_deps.as_ptr(),
                mass_state_deps.len(),
            )
        }
    }

    #[test]
    fn c_api_constructs_dynamic_external_ode() {
        clear_last_error();
        unsafe {
            let ode = make_ode_ptr(
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
            );
            assert!(!ode.is_null());
            assert_eq!(
                diffsol_ode_get_matrix_type(ode),
                matrix_type_to_i32(MatrixType::NalgebraDense)
            );
            let params = [2.0_f64];
            let mut y0_ptr = ptr::null_mut();
            assert_eq!(
                diffsol_ode_y0(ode, &lanes(&params), &mut y0_ptr),
                DIFFSOL_OK
            );
            assert_eq!(ffi_read_tensor_vector(y0_ptr), vec![LOGISTIC_X0]);
            diffsol_ode_free(ode);
        }
    }

    #[test]
    fn c_api_second_order_is_not_supported_for_an_external_ode() {
        clear_last_error();
        unsafe {
            let ode = make_ode_ptr(
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
            );
            assert!(!ode.is_null());
            let (params, t_eval) = ([2.0_f64], [0.5_f64, 1.0]);
            let mut solution = ptr::null_mut();
            assert_eq!(
                diffsol_ode_solve_fwd_sens2(
                    ode,
                    &lanes(&params),
                    &TensorView::from_slice(&t_eval, &[2]),
                    ptr::null(),
                    ptr::null(),
                    0,
                    &mut solution,
                ),
                DIFFSOL_ERR
            );
            assert!(solution.is_null());
            assert_last_error_contains(NO_SECOND_ORDER_ERROR);
            diffsol_ode_free(ode);
        }
    }

    #[test]
    fn c_api_rejects_null_dynamic_library_path() {
        clear_last_error();
        unsafe {
            let ode = diffsol_ode_new_external_dynamic(
                ptr::null(),
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
                ptr::null(),
                0,
                ptr::null(),
                0,
                ptr::null(),
                0,
            );
            assert!(ode.is_null());
            assert_last_error_contains("path is null");
        }
    }

    #[test]
    fn c_api_rejects_non_utf8_dynamic_library_path() {
        clear_last_error();
        unsafe {
            let invalid_utf8 = [0xff_u8, 0];
            let ode = diffsol_ode_new_external_dynamic(
                invalid_utf8.as_ptr() as *const c_char,
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
                ptr::null(),
                0,
                ptr::null(),
                0,
                ptr::null(),
                0,
            );
            assert!(ode.is_null());
            assert_last_error_contains("path is not valid UTF-8");
        }
    }

    #[test]
    fn c_api_reports_missing_dynamic_library_path() {
        clear_last_error();
        unsafe {
            let missing_path = external_dynamic_fixture_path().with_file_name("does-not-exist");
            let missing_path = CString::new(missing_path.to_string_lossy().into_owned()).unwrap();
            let ode = diffsol_ode_new_external_dynamic(
                missing_path.as_ptr(),
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
                ptr::null(),
                0,
                ptr::null(),
                0,
                ptr::null(),
                0,
            );
            assert!(ode.is_null());
            assert_last_error_set();
        }
    }
}

#[cfg(all(test, any(feature = "diffsl-cranelift", feature = "diffsl-llvm")))]
mod jit_tests {
    use std::ffi::{CStr, CString};
    use std::ptr;

    use crate::error_c::{diffsol_error_code, diffsol_last_error_message};
    use crate::initial_condition_options_c::diffsol_ic_options_free;
    use crate::jit::JitBackendType;
    use crate::jit_c::jit_backend_to_i32;
    use crate::linear_solver_type::LinearSolverType;
    use crate::linear_solver_type_c::linear_solver_to_i32;
    use crate::matrix_type::MatrixType;
    use crate::matrix_type_c::matrix_type_to_i32;
    use crate::ode_options_c::diffsol_ode_options_free;
    use crate::ode_solver_type::OdeSolverType;
    use crate::ode_solver_type_c::ode_solver_to_i32;
    #[cfg(feature = "diffsl-llvm")]
    use crate::solution_wrapper_c::diffsol_solution_wrapper_get_sens;
    use crate::solution_wrapper_c::{
        diffsol_solution_wrapper_get_ts, diffsol_solution_wrapper_get_ys,
    };
    #[cfg(feature = "diffsl-llvm")]
    use crate::test_support::ffi_read_tensor_list_matrices;
    use crate::test_support::{
        assert_close, available_jit_backends, clear_last_error, ffi_free_solution,
        ffi_read_tensor_1d, ffi_read_tensor_matrix, ffi_read_tensor_vector, find_time_window,
        hybrid_logistic_diffsl_code, hybrid_logistic_state, logistic_diffsl_code_cstring,
        logistic_state, ASSERT_TOL, LOGISTIC_X0, NO_SECOND_ORDER_ERROR,
    };
    #[cfg(feature = "diffsl-llvm")]
    use crate::test_support::{hybrid_logistic_state_dr, logistic_state_dr};

    use super::*;
    use crate::ode_diffsl_c::*;

    unsafe fn make_ode_ptr(
        jit_backend: JitBackendType,
        matrix_type: i32,
        linear_solver: i32,
        ode_solver: i32,
    ) -> *mut OdeWrapper {
        let code = logistic_diffsl_code_cstring();
        unsafe {
            make_ode_ptr_with_code(
                jit_backend,
                code.as_ptr(),
                matrix_type,
                linear_solver,
                ode_solver,
            )
        }
    }

    unsafe fn make_ode_ptr_with_code(
        jit_backend: JitBackendType,
        code: *const std::os::raw::c_char,
        matrix_type: i32,
        linear_solver: i32,
        ode_solver: i32,
    ) -> *mut OdeWrapper {
        unsafe {
            diffsol_ode_new_jit(
                code,
                jit_backend_to_i32(jit_backend),
                matrix_type,
                linear_solver,
                ode_solver,
                0,
                1,
            )
        }
    }

    unsafe fn last_error_message() -> String {
        let ptr = unsafe { diffsol_last_error_message() };
        assert_eq!(unsafe { diffsol_error_code() }, 1);
        assert!(!ptr.is_null());
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned()
    }

    unsafe fn assert_optional_f64(
        getter: unsafe extern "C" fn(*const OdeWrapper, *mut i32, *mut f64) -> i32,
        ode: *const OdeWrapper,
        expected: Option<f64>,
        name: &str,
    ) {
        let mut is_some = -1;
        let mut value = -1.0;
        assert_eq!(unsafe { getter(ode, &mut is_some, &mut value) }, DIFFSOL_OK);
        match expected {
            Some(expected) => {
                assert_eq!(is_some, 1, "{name} is_some");
                assert_eq!(value, expected, "{name}");
            }
            None => {
                assert_eq!(is_some, 0, "{name} is_some");
                assert_eq!(value, 0.0, "{name}");
            }
        }
    }

    #[test]
    fn c_api_full_lifecycle_matches_jit_logistic_model() {
        clear_last_error();
        for jit_backend in available_jit_backends() {
            unsafe {
                let ode = make_ode_ptr(
                    jit_backend,
                    matrix_type_to_i32(MatrixType::NalgebraDense),
                    linear_solver_to_i32(LinearSolverType::Default),
                    ode_solver_to_i32(OdeSolverType::Bdf),
                );
                assert!(!ode.is_null());

                assert_eq!(
                    diffsol_ode_get_matrix_type(ode),
                    matrix_type_to_i32(MatrixType::NalgebraDense)
                );
                assert_eq!(
                    diffsol_ode_get_ode_solver(ode),
                    ode_solver_to_i32(OdeSolverType::Bdf)
                );
                assert_eq!(
                    diffsol_ode_get_linear_solver(ode),
                    linear_solver_to_i32(LinearSolverType::Default)
                );

                assert_eq!(diffsol_ode_set_rtol(ode, 1e-8), DIFFSOL_OK);
                assert_eq!(diffsol_ode_set_atol(ode, 1e-8), DIFFSOL_OK);
                let mut rtol = 0.0;
                let mut atol = 0.0;
                assert_eq!(diffsol_ode_get_rtol(ode, &mut rtol), DIFFSOL_OK);
                assert_eq!(diffsol_ode_get_atol(ode, &mut atol), DIFFSOL_OK);
                assert_close(rtol, 1e-8, ASSERT_TOL, "jit rtol roundtrip");
                assert_close(atol, 1e-8, ASSERT_TOL, "jit atol roundtrip");

                assert_eq!(diffsol_ode_set_t0(ode, 0.125), DIFFSOL_OK);
                assert_eq!(diffsol_ode_set_h0(ode, 0.25), DIFFSOL_OK);
                let mut t0 = 0.0;
                let mut h0 = 0.0;
                assert_eq!(diffsol_ode_get_t0(ode, &mut t0), DIFFSOL_OK);
                assert_eq!(diffsol_ode_get_h0(ode, &mut h0), DIFFSOL_OK);
                assert_close(t0, 0.125, ASSERT_TOL, "jit t0 roundtrip");
                assert_close(h0, 0.25, ASSERT_TOL, "jit h0 roundtrip");

                assert_eq!(diffsol_ode_set_integrate_out(ode, 1), DIFFSOL_OK);
                let mut integrate_out = 0;
                assert_eq!(
                    diffsol_ode_get_integrate_out(ode, &mut integrate_out),
                    DIFFSOL_OK
                );
                assert_eq!(integrate_out, 1);
                assert_eq!(diffsol_ode_set_integrate_out(ode, 0), DIFFSOL_OK);
                assert_eq!(
                    diffsol_ode_get_integrate_out(ode, &mut integrate_out),
                    DIFFSOL_OK
                );
                assert_eq!(integrate_out, 0);

                assert_eq!(diffsol_ode_set_sens_rtol(ode, 1, 1e-6), DIFFSOL_OK);
                assert_eq!(diffsol_ode_set_sens_atol(ode, 1, 1e-7), DIFFSOL_OK);
                assert_eq!(diffsol_ode_set_out_rtol(ode, 1, 2e-3), DIFFSOL_OK);
                assert_eq!(diffsol_ode_set_out_atol(ode, 1, 2e-4), DIFFSOL_OK);
                assert_eq!(diffsol_ode_set_param_rtol(ode, 1, 3e-3), DIFFSOL_OK);
                assert_eq!(diffsol_ode_set_param_atol(ode, 1, 3e-4), DIFFSOL_OK);
                assert_optional_f64(diffsol_ode_get_sens_rtol, ode, Some(1e-6), "jit sens rtol");
                assert_optional_f64(diffsol_ode_get_sens_atol, ode, Some(1e-7), "jit sens atol");
                assert_optional_f64(diffsol_ode_get_out_rtol, ode, Some(2e-3), "jit out rtol");
                assert_optional_f64(diffsol_ode_get_out_atol, ode, Some(2e-4), "jit out atol");
                assert_optional_f64(
                    diffsol_ode_get_param_rtol,
                    ode,
                    Some(3e-3),
                    "jit param rtol",
                );
                assert_optional_f64(
                    diffsol_ode_get_param_atol,
                    ode,
                    Some(3e-4),
                    "jit param atol",
                );

                assert_eq!(diffsol_ode_set_sens_rtol(ode, 0, 1e-3), DIFFSOL_OK);
                assert_eq!(diffsol_ode_set_sens_atol(ode, 0, 1e-4), DIFFSOL_OK);
                assert_eq!(diffsol_ode_set_out_rtol(ode, 0, 2e-3), DIFFSOL_OK);
                assert_eq!(diffsol_ode_set_out_atol(ode, 0, 2e-4), DIFFSOL_OK);
                assert_eq!(diffsol_ode_set_param_rtol(ode, 0, 3e-3), DIFFSOL_OK);
                assert_eq!(diffsol_ode_set_param_atol(ode, 0, 3e-4), DIFFSOL_OK);
                assert_optional_f64(diffsol_ode_get_sens_rtol, ode, None, "jit sens rtol none");
                assert_optional_f64(diffsol_ode_get_sens_atol, ode, None, "jit sens atol none");
                assert_optional_f64(diffsol_ode_get_out_rtol, ode, None, "jit out rtol none");
                assert_optional_f64(diffsol_ode_get_out_atol, ode, None, "jit out atol none");
                assert_optional_f64(diffsol_ode_get_param_rtol, ode, None, "jit param rtol none");
                assert_optional_f64(diffsol_ode_get_param_atol, ode, None, "jit param atol none");

                assert_eq!(diffsol_ode_set_t0(ode, 0.0), DIFFSOL_OK);
                assert_eq!(diffsol_ode_set_h0(ode, 1.0), DIFFSOL_OK);

                let params = [2.0f64];
                let y = [0.25f64];
                let v = [3.0f64];

                let mut y0_ptr = ptr::null_mut();
                assert_eq!(
                    diffsol_ode_y0(ode, &lanes(&params), &mut y0_ptr),
                    DIFFSOL_OK
                );
                assert_eq!(ffi_read_tensor_vector(y0_ptr), vec![LOGISTIC_X0]);

                let storage = [0.0f64; 2];
                let misaligned = (storage.as_ptr() as *const u8).wrapping_add(1) as *const f64;
                // a view that C filled with a misaligned pointer (the first field of the view)
                let mut bad_view = lanes(&params);
                // SAFETY: the view starts with its data pointer
                (&raw mut bad_view)
                    .cast::<*const u8>()
                    .write(misaligned as *const u8);
                let mut bad_ptr = ptr::null_mut();
                assert_eq!(
                    diffsol_ode_y0(ode, &bad_view, &mut bad_ptr),
                    DIFFSOL_BAD_ARG
                );
                assert!(bad_ptr.is_null());

                let mut rhs_ptr = ptr::null_mut();
                assert_eq!(
                    diffsol_ode_rhs(ode, &lanes(&params), 0.0, &lanes(&y), &mut rhs_ptr,),
                    DIFFSOL_OK
                );
                assert_close(
                    ffi_read_tensor_vector(rhs_ptr)[0],
                    0.375,
                    ASSERT_TOL,
                    "jit ffi rhs",
                );

                let mut rhs_jac_mul_ptr = ptr::null_mut();
                assert_eq!(
                    diffsol_ode_rhs_jac_mul(
                        ode,
                        &lanes(&params),
                        0.0,
                        &lanes(&y),
                        &lanes(&v),
                        &mut rhs_jac_mul_ptr,
                    ),
                    DIFFSOL_OK
                );
                assert_close(
                    ffi_read_tensor_vector(rhs_jac_mul_ptr)[0],
                    3.0,
                    ASSERT_TOL,
                    "jit ffi rhs_jac_mul",
                );

                let mut solution_ptr: *mut SolutionWrapper = ptr::null_mut();
                let t_eval = [0.25f64, 0.5f64, 1.0f64];
                assert_eq!(
                    diffsol_ode_set_ode_solver(ode, ode_solver_to_i32(OdeSolverType::Tsit45)),
                    DIFFSOL_OK
                );
                assert_eq!(
                    diffsol_ode_solve_dense(
                        ode,
                        &lanes(&params),
                        &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                        &mut solution_ptr,
                    ),
                    DIFFSOL_OK
                );
                let mut ys_ptr = ptr::null_mut();
                let mut ts_ptr = ptr::null_mut();
                assert_eq!(
                    diffsol_solution_wrapper_get_ys(solution_ptr, &mut ys_ptr),
                    DIFFSOL_OK
                );
                assert_eq!(
                    diffsol_solution_wrapper_get_ts(solution_ptr, &mut ts_ptr),
                    DIFFSOL_OK
                );
                let (rows, cols, ys) = ffi_read_tensor_matrix(ys_ptr);
                let ts = ffi_read_tensor_1d(ts_ptr);
                assert_eq!(rows, 1);
                assert_eq!(cols, ts.len());
                let start = find_time_window(&ts, &t_eval, ASSERT_TOL);
                for (i, &t) in t_eval.iter().enumerate() {
                    assert_close(ts[start + i], t, ASSERT_TOL, "jit ffi solution time");
                    assert_close(
                        ys[start + i],
                        logistic_state(LOGISTIC_X0, 2.0, t),
                        5e-4,
                        "jit ffi solution value",
                    );
                }
                assert_eq!(
                    diffsol_ode_set_ode_solver(ode, ode_solver_to_i32(OdeSolverType::Bdf)),
                    DIFFSOL_OK
                );

                #[cfg(feature = "diffsl-llvm")]
                {
                    let analysis_code = logistic_diffsl_code_cstring();
                    let analysis_ode = make_ode_ptr_with_code(
                        JitBackendType::Llvm,
                        analysis_code.as_ptr(),
                        matrix_type_to_i32(MatrixType::NalgebraDense),
                        linear_solver_to_i32(LinearSolverType::Default),
                        ode_solver_to_i32(OdeSolverType::Bdf),
                    );
                    assert!(!analysis_ode.is_null());

                    assert_eq!(diffsol_ode_set_sens_rtol(analysis_ode, 1, 1e-6), DIFFSOL_OK);
                    assert_eq!(diffsol_ode_set_sens_atol(analysis_ode, 1, 1e-6), DIFFSOL_OK);

                    let mut sens_solution_ptr: *mut SolutionWrapper = ptr::null_mut();
                    assert_eq!(
                        diffsol_ode_solve_fwd_sens(
                            analysis_ode,
                            &lanes(&params),
                            &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                            ptr::null(),
                            &mut sens_solution_ptr,
                        ),
                        DIFFSOL_OK
                    );
                    let mut sens_list = ptr::null_mut();
                    let mut sens_len = 0usize;
                    assert_eq!(
                        diffsol_solution_wrapper_get_sens(
                            sens_solution_ptr,
                            &mut sens_list,
                            &mut sens_len
                        ),
                        DIFFSOL_OK
                    );
                    let sens_values = ffi_read_tensor_list_matrices(sens_list, sens_len);
                    assert_eq!(sens_values.len(), 1);
                    assert_eq!(sens_values[0].0, 1);
                    assert_eq!(sens_values[0].1, t_eval.len());
                    for (i, (&value, &t)) in sens_values[0].2.iter().zip(t_eval.iter()).enumerate()
                    {
                        assert_close(
                            value,
                            logistic_state_dr(LOGISTIC_X0, 2.0, t),
                            ASSERT_TOL,
                            &format!("jit ffi sensitivity[{i}]"),
                        );
                    }

                    ffi_free_solution(sens_solution_ptr);
                    diffsol_ode_free(analysis_ode);
                }
                ffi_free_solution(solution_ptr);
                diffsol_ode_free(ode);
            }
        }
    }

    /// The second derivative of the logistic solution with respect to `r`.
    #[cfg(feature = "diffsl-llvm")]
    fn logistic_state_d2r(r: f64, t: f64) -> f64 {
        let y = logistic_state(LOGISTIC_X0, r, t);
        t * t * y * (1.0 - y) * (1.0 - 2.0 * y)
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn c_api_second_order_lifecycle_matches_the_logistic_model() {
        use crate::adjoint2_checkpoint_c::diffsol_adjoint2_checkpoint_free;
        use crate::solution_wrapper_c::diffsol_solution_wrapper_get_sens2;
        use crate::vjp2_checkpoint_c::diffsol_vjp2_checkpoint_free;
        clear_last_error();
        let r = 2.0;
        let (params, seed) = ([r], [3.0_f64]);
        let t_eval = [0.25_f64, 0.5, 1.0];
        let (params, seed) = (lanes(&params), lanes(&seed));
        let times = TensorView::from_slice(&t_eval, &[t_eval.len()]);
        let code = logistic_diffsl_code_cstring();
        unsafe {
            let ode = diffsol_ode_new_jit(
                code.as_ptr(),
                jit_backend_to_i32(JitBackendType::Llvm),
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
                1,
                1,
            );
            assert!(!ode.is_null());
            assert_eq!(diffsol_ode_set_rtol(ode, 1e-9), DIFFSOL_OK);
            assert_eq!(diffsol_ode_set_atol(ode, 1e-9), DIFFSOL_OK);

            // forward, with a seed and with a list of pairs
            let pairs = [0_usize, 0, 0, 0];
            for (pairs, npairs) in [(ptr::null(), 0), (pairs.as_ptr(), 2)] {
                let mut solution = ptr::null_mut();
                assert_eq!(
                    diffsol_ode_solve_fwd_sens2(
                        ode,
                        &params,
                        &times,
                        &seed,
                        pairs,
                        npairs,
                        &mut solution,
                    ),
                    DIFFSOL_OK
                );
                let (mut list, mut len) = (ptr::null_mut(), 0_usize);
                assert_eq!(
                    diffsol_solution_wrapper_get_sens2(solution, &mut list, &mut len),
                    DIFFSOL_OK
                );
                let sens2 = ffi_read_tensor_list_matrices(list, len);
                assert_eq!(sens2.len(), npairs.max(1));
                for (rows, cols, values) in sens2 {
                    assert_eq!((rows, cols), (1, t_eval.len()));
                    for (&value, &t) in values.iter().zip(&t_eval) {
                        let expected = 9.0 * logistic_state_d2r(r, t);
                        assert_close(value, expected, 1e-4, "ffi sens2");
                    }
                }
                ffi_free_solution(solution);
            }

            macro_rules! check_split {
                ($fwd:ident, $bkwd:ident, $free:ident) => {{
                    // the loss is the half sum of squares
                    let (mut solution, mut checkpoint) = (ptr::null_mut(), ptr::null_mut());
                    assert_eq!(
                        $fwd(ode, &params, &times, &seed, &mut solution, &mut checkpoint,),
                        DIFFSOL_OK
                    );
                    let mut ys = ptr::null_mut();
                    assert_eq!(
                        diffsol_solution_wrapper_get_ys(solution, &mut ys),
                        DIFFSOL_OK
                    );
                    let (_, _, ys) = ffi_read_tensor_matrix(ys);
                    let ones = [1.0_f64; 3];
                    let (mut gradient, mut products) = (ptr::null_mut(), ptr::null_mut());
                    assert_eq!(
                        $bkwd(
                            ode,
                            checkpoint,
                            &TensorView::from_slice(&ys, &[1, 3, 1]),
                            &TensorView::from_slice(&ones, &[1, 3, 1]),
                            &mut gradient,
                            &mut products,
                        ),
                        DIFFSOL_OK
                    );
                    let (mut expected_gradient, mut expected_hessian) = (0.0, 0.0);
                    for &t in &t_eval {
                        let y = logistic_state(LOGISTIC_X0, r, t);
                        let dy = logistic_state_dr(LOGISTIC_X0, r, t);
                        expected_gradient += y * dy;
                        expected_hessian += dy * dy + y * logistic_state_d2r(r, t);
                    }
                    let gradient = ffi_read_tensor_matrix(gradient);
                    assert_eq!((gradient.0, gradient.1), (1, 1));
                    assert_close(gradient.2[0], expected_gradient, 1e-4, "ffi gradient");
                    let products = ffi_read_tensor_matrix(products);
                    assert_eq!((products.0, products.1), (1, 1));
                    assert_close(products.2[0], 3.0 * expected_hessian, 1e-4, "ffi product");
                    $free(checkpoint);
                    ffi_free_solution(solution);
                }};
            }
            check_split!(
                diffsol_ode_solve_adjoint2_fwd,
                diffsol_ode_solve_adjoint2_bkwd,
                diffsol_adjoint2_checkpoint_free
            );
            check_split!(
                diffsol_ode_solve_vjp2_fwd,
                diffsol_ode_solve_vjp2_bkwd,
                diffsol_vjp2_checkpoint_free
            );

            // with no seed, the product is the second derivative of the integral
            let (mut integral, mut gradient) = (ptr::null_mut(), ptr::null_mut());
            let (mut list, mut len) = (ptr::null_mut(), 0_usize);
            assert_eq!(
                diffsol_ode_solve_continuous_adjoint2(
                    ode,
                    &params,
                    1.0,
                    ptr::null(),
                    &mut integral,
                    &mut gradient,
                    &mut list,
                    &mut len,
                ),
                DIFFSOL_OK
            );
            let exact = |r: f64| crate::test_support::logistic_integral(LOGISTIC_X0, r, 1.0);
            let h = 1e-3;
            assert_close(
                ffi_read_tensor_vector(integral)[0],
                exact(r),
                1e-5,
                "ffi integral",
            );
            assert_close(
                ffi_read_tensor_matrix(gradient).2[0],
                (exact(r + h) - exact(r - h)) / (2.0 * h),
                1e-4,
                "ffi integral gradient",
            );
            let products = ffi_read_tensor_list_matrices(list, len);
            assert_eq!(products.len(), 1);
            assert_close(
                products[0].2[0],
                (exact(r + h) - 2.0 * exact(r) + exact(r - h)) / (h * h),
                1e-4,
                "ffi integral product",
            );
            diffsol_ode_free(ode);
        }
    }

    #[test]
    fn c_api_second_order_rejects_bad_arguments() {
        use crate::adjoint2_checkpoint_c::diffsol_adjoint2_checkpoint_free;
        use crate::solution_wrapper_c::diffsol_solution_wrapper_get_sens2;
        use crate::vjp2_checkpoint_c::diffsol_vjp2_checkpoint_free;
        let code = logistic_diffsl_code_cstring();
        let values = [1.0_f64];
        let view = lanes(&values);
        unsafe {
            clear_last_error();
            assert!(diffsol_ode_new_jit(
                code.as_ptr(),
                jit_backend_to_i32(available_jit_backends()[0]),
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
                2,
                1,
            )
            .is_null());
            assert!(last_error_message().contains("second_order must be 0 or 1"));

            let ode = make_ode_ptr(
                available_jit_backends()[0],
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
            );
            let mut solution = ptr::null_mut();
            let mut checkpoint = ptr::null_mut();
            let mut vjp2_checkpoint = ptr::null_mut();
            let (mut a, mut b) = (ptr::null_mut(), ptr::null_mut());
            let (mut list, mut len) = (ptr::null_mut(), 0_usize);

            // a null ODE, null pairs with a length, and a null view
            for (ode, params, npairs) in [
                (ptr::null_mut(), &view as *const _, 0),
                (ode, &view as *const _, 1),
                (ode, ptr::null(), 0),
            ] {
                assert_eq!(
                    diffsol_ode_solve_fwd_sens2(
                        ode,
                        params,
                        &view,
                        ptr::null(),
                        ptr::null(),
                        npairs,
                        &mut solution,
                    ),
                    DIFFSOL_BAD_ARG
                );
            }
            assert_eq!(
                diffsol_ode_solve_adjoint2_fwd(
                    ode,
                    &view,
                    &view,
                    ptr::null(),
                    &mut solution,
                    ptr::null_mut(),
                ),
                DIFFSOL_BAD_ARG
            );
            assert_eq!(
                diffsol_ode_solve_adjoint2_bkwd(ode, ptr::null(), &view, &view, &mut a, &mut b),
                DIFFSOL_BAD_ARG
            );
            assert_eq!(
                diffsol_ode_solve_vjp2_fwd(
                    ode,
                    &view,
                    &view,
                    ptr::null(),
                    &mut solution,
                    ptr::null_mut(),
                ),
                DIFFSOL_BAD_ARG
            );
            assert_eq!(
                diffsol_ode_solve_vjp2_bkwd(ode, ptr::null(), &view, &view, &mut a, &mut b),
                DIFFSOL_BAD_ARG
            );
            assert_eq!(
                diffsol_ode_solve_continuous_adjoint2(
                    ode,
                    &view,
                    1.0,
                    ptr::null(),
                    &mut a,
                    &mut b,
                    &mut list,
                    ptr::null_mut(),
                ),
                DIFFSOL_BAD_ARG
            );
            assert_eq!(
                diffsol_solution_wrapper_get_sens2(ptr::null(), &mut list, &mut len),
                DIFFSOL_BAD_ARG
            );

            // the ODE has no second derivatives: no output is written
            clear_last_error();
            assert_eq!(
                diffsol_ode_solve_adjoint2_fwd(
                    ode,
                    &view,
                    &view,
                    ptr::null(),
                    &mut solution,
                    &mut checkpoint,
                ),
                DIFFSOL_ERR
            );
            assert!(last_error_message().contains(NO_SECOND_ORDER_ERROR));
            assert!(solution.is_null() && checkpoint.is_null());
            clear_last_error();
            assert_eq!(
                diffsol_ode_solve_vjp2_fwd(
                    ode,
                    &view,
                    &view,
                    ptr::null(),
                    &mut solution,
                    &mut vjp2_checkpoint,
                ),
                DIFFSOL_ERR
            );
            assert!(last_error_message().contains(NO_SECOND_ORDER_ERROR));
            assert!(solution.is_null() && vjp2_checkpoint.is_null());

            clear_last_error();
            diffsol_adjoint2_checkpoint_free(ptr::null_mut());
            assert!(last_error_message().contains("checkpoint is null"));
            clear_last_error();
            diffsol_vjp2_checkpoint_free(ptr::null_mut());
            assert!(last_error_message().contains("checkpoint is null"));
            diffsol_ode_free(ode);
        }
    }

    #[test]
    fn c_api_rejects_invalid_jit_arguments() {
        unsafe {
            clear_last_error();
            assert!(diffsol_ode_new_jit(
                ptr::null(),
                jit_backend_to_i32(available_jit_backends()[0]),
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
                0,
                1,
            )
            .is_null());
            assert!(last_error_message().contains("code is null"));

            clear_last_error();
            let invalid_utf8 = CString::from_vec_with_nul(vec![0xff, 0]).unwrap();
            assert!(diffsol_ode_new_jit(
                invalid_utf8.as_ptr(),
                jit_backend_to_i32(available_jit_backends()[0]),
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
                0,
                1,
            )
            .is_null());
            assert!(last_error_message().contains("valid UTF-8"));

            clear_last_error();
            let code = logistic_diffsl_code_cstring();
            assert!(diffsol_ode_new_jit(
                code.as_ptr(),
                99,
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
                0,
                1,
            )
            .is_null());
            assert!(last_error_message().contains("invalid jit_backend_type"));

            clear_last_error();
            assert!(diffsol_ode_new_jit(
                code.as_ptr(),
                jit_backend_to_i32(available_jit_backends()[0]),
                99,
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
                0,
                1,
            )
            .is_null());
            assert!(last_error_message().contains("invalid matrix_type"));

            clear_last_error();
            assert!(diffsol_ode_new_jit(
                code.as_ptr(),
                jit_backend_to_i32(available_jit_backends()[0]),
                matrix_type_to_i32(MatrixType::NalgebraDense),
                99,
                ode_solver_to_i32(OdeSolverType::Bdf),
                0,
                1,
            )
            .is_null());
            assert!(last_error_message().contains("invalid linear_solver"));

            clear_last_error();
            assert!(diffsol_ode_new_jit(
                code.as_ptr(),
                jit_backend_to_i32(available_jit_backends()[0]),
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                99,
                0,
                1,
            )
            .is_null());
            assert!(last_error_message().contains("invalid ode_solver"));

            clear_last_error();
            let invalid_code = CString::new("not valid diffsl").unwrap();
            assert!(diffsol_ode_new_jit(
                invalid_code.as_ptr(),
                jit_backend_to_i32(available_jit_backends()[0]),
                matrix_type_to_i32(MatrixType::NalgebraDense),
                linear_solver_to_i32(LinearSolverType::Default),
                ode_solver_to_i32(OdeSolverType::Bdf),
                0,
                1,
            )
            .is_null());
            assert!(diffsol_error_code() != 0);

            let mut ic_options = ptr::null_mut();
            assert_eq!(
                diffsol_ode_get_ic_options(ptr::null_mut(), &mut ic_options),
                DIFFSOL_BAD_ARG
            );
            let mut ode_options = ptr::null_mut();
            assert_eq!(
                diffsol_ode_get_options(ptr::null_mut(), &mut ode_options),
                DIFFSOL_BAD_ARG
            );

            let mut out_tensor = ptr::null_mut();
            assert_eq!(
                diffsol_ode_y0(ptr::null_mut(), ptr::null(), &mut out_tensor),
                DIFFSOL_BAD_ARG
            );
            assert_eq!(
                diffsol_ode_rhs(
                    ptr::null_mut(),
                    ptr::null(),
                    0.0,
                    ptr::null(),
                    &mut out_tensor,
                ),
                DIFFSOL_BAD_ARG
            );
            assert_eq!(
                diffsol_ode_rhs_jac_mul(
                    ptr::null_mut(),
                    ptr::null(),
                    0.0,
                    ptr::null(),
                    ptr::null(),
                    &mut out_tensor,
                ),
                DIFFSOL_BAD_ARG
            );

            clear_last_error();
            diffsol_ode_free(ptr::null_mut());
            assert!(last_error_message().contains("ode is null"));

            clear_last_error();
            diffsol_tensor_list_free(ptr::null_mut(), 0);
            assert!(last_error_message().contains("tensor list is null"));
        }
    }

    #[test]
    fn c_api_jit_wrapper_branches_cover_runtime_success_and_errors() {
        for jit_backend in available_jit_backends() {
            unsafe {
                let ode = make_ode_ptr(
                    jit_backend,
                    matrix_type_to_i32(MatrixType::NalgebraDense),
                    linear_solver_to_i32(LinearSolverType::Default),
                    ode_solver_to_i32(OdeSolverType::Bdf),
                );
                assert!(!ode.is_null());

                let mut ic_options = ptr::null_mut();
                let mut ode_options = ptr::null_mut();
                assert_eq!(diffsol_ode_get_ic_options(ode, &mut ic_options), DIFFSOL_OK);
                assert_eq!(diffsol_ode_get_options(ode, &mut ode_options), DIFFSOL_OK);
                diffsol_ic_options_free(ic_options);
                diffsol_ode_options_free(ode_options);

                let mut out_value = 0.0;
                assert_eq!(diffsol_ode_get_rtol(ode, &mut out_value), DIFFSOL_OK);
                assert_close(out_value, 1e-6, ASSERT_TOL, "jit ffi default rtol");
                assert_eq!(diffsol_ode_set_rtol(ode, 1e-4), DIFFSOL_OK);
                assert_eq!(diffsol_ode_get_rtol(ode, &mut out_value), DIFFSOL_OK);
                assert_close(out_value, 1e-4, ASSERT_TOL, "jit ffi updated rtol");

                assert_eq!(diffsol_ode_get_atol(ode, &mut out_value), DIFFSOL_OK);
                assert_close(out_value, 1e-6, ASSERT_TOL, "jit ffi default atol");
                assert_eq!(diffsol_ode_set_atol(ode, 1e-5), DIFFSOL_OK);
                assert_eq!(diffsol_ode_get_atol(ode, &mut out_value), DIFFSOL_OK);
                assert_close(out_value, 1e-5, ASSERT_TOL, "jit ffi updated atol");

                assert_eq!(
                    diffsol_ode_set_linear_solver(ode, linear_solver_to_i32(LinearSolverType::Lu)),
                    DIFFSOL_OK
                );
                assert_eq!(
                    diffsol_ode_get_linear_solver(ode),
                    linear_solver_to_i32(LinearSolverType::Lu)
                );
                assert_eq!(
                    diffsol_ode_set_ode_solver(ode, ode_solver_to_i32(OdeSolverType::Tsit45)),
                    DIFFSOL_OK
                );
                assert_eq!(
                    diffsol_ode_get_ode_solver(ode),
                    ode_solver_to_i32(OdeSolverType::Tsit45)
                );
                assert_eq!(
                    diffsol_ode_get_matrix_type(ode),
                    matrix_type_to_i32(MatrixType::NalgebraDense)
                );

                let params = [2.0f64];
                let mut solution_ptr: *mut SolutionWrapper = ptr::null_mut();
                assert_eq!(
                    diffsol_ode_solve(ode, &lanes(&params), 1.0, &mut solution_ptr),
                    DIFFSOL_OK
                );
                ffi_free_solution(solution_ptr);

                let t_eval = [0.25f64, 0.5f64, 1.0f64];
                let mut dense_solution_ptr: *mut SolutionWrapper = ptr::null_mut();
                assert_eq!(
                    diffsol_ode_solve_dense(
                        ode,
                        &lanes(&params),
                        &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                        &mut dense_solution_ptr,
                    ),
                    DIFFSOL_OK
                );
                ffi_free_solution(dense_solution_ptr);

                let no_params: [f64; 0] = [];
                let y = [0.25f64];
                let v = [3.0f64];
                let mut out_tensor = ptr::null_mut();
                assert_eq!(
                    diffsol_ode_y0(ode, &lanes(&no_params), &mut out_tensor),
                    DIFFSOL_ERR
                );
                assert_eq!(
                    diffsol_ode_rhs(ode, &lanes(&no_params), 0.0, &lanes(&y), &mut out_tensor,),
                    DIFFSOL_ERR
                );
                assert_eq!(
                    diffsol_ode_rhs_jac_mul(
                        ode,
                        &lanes(&no_params),
                        0.0,
                        &lanes(&y),
                        &lanes(&v),
                        &mut out_tensor,
                    ),
                    DIFFSOL_ERR
                );

                let mut err_solution_ptr: *mut SolutionWrapper = ptr::null_mut();
                assert_eq!(
                    diffsol_ode_solve(ode, &lanes(&no_params), 1.0, &mut err_solution_ptr,),
                    DIFFSOL_ERR
                );
                assert_eq!(
                    diffsol_ode_solve(ode, &lanes(&no_params), 1.0, &mut err_solution_ptr,),
                    DIFFSOL_ERR
                );
                assert_eq!(
                    diffsol_ode_solve_dense(
                        ode,
                        &lanes(&no_params),
                        &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                        &mut err_solution_ptr,
                    ),
                    DIFFSOL_ERR
                );
                assert_eq!(
                    diffsol_ode_solve_dense(
                        ode,
                        &lanes(&no_params),
                        &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                        &mut err_solution_ptr,
                    ),
                    DIFFSOL_ERR
                );

                #[cfg(feature = "diffsl-llvm")]
                if matches!(jit_backend, JitBackendType::Llvm) {
                    assert_eq!(
                        diffsol_ode_solve_fwd_sens(
                            ode,
                            &lanes(&no_params),
                            &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                            ptr::null(),
                            &mut err_solution_ptr,
                        ),
                        DIFFSOL_ERR
                    );
                    assert_eq!(
                        diffsol_ode_solve_fwd_sens(
                            ode,
                            &lanes(&no_params),
                            &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                            ptr::null(),
                            &mut err_solution_ptr,
                        ),
                        DIFFSOL_ERR
                    );
                }

                assert_eq!(diffsol_ode_get_matrix_type(ptr::null()), -1);
                assert_eq!(diffsol_ode_get_ode_solver(ptr::null()), -1);
                assert_eq!(diffsol_ode_get_linear_solver(ptr::null()), -1);
                assert_eq!(
                    diffsol_ode_set_ode_solver(ptr::null_mut(), 0),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_set_linear_solver(ptr::null_mut(), 0),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(diffsol_ode_set_ode_solver(ode, 99), DIFFSOL_BAD_ARG);
                assert_eq!(diffsol_ode_set_linear_solver(ode, 99), DIFFSOL_BAD_ARG);
                assert_eq!(
                    diffsol_ode_get_rtol(ptr::null(), &mut out_value),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(diffsol_ode_get_rtol(ode, ptr::null_mut()), DIFFSOL_BAD_ARG);
                assert_eq!(diffsol_ode_set_rtol(ptr::null_mut(), 1e-3), DIFFSOL_BAD_ARG);
                assert_eq!(
                    diffsol_ode_get_atol(ptr::null(), &mut out_value),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(diffsol_ode_get_atol(ode, ptr::null_mut()), DIFFSOL_BAD_ARG);
                assert_eq!(diffsol_ode_set_atol(ptr::null_mut(), 1e-3), DIFFSOL_BAD_ARG);
                assert_eq!(
                    diffsol_ode_get_t0(ptr::null(), &mut out_value),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(diffsol_ode_get_t0(ode, ptr::null_mut()), DIFFSOL_BAD_ARG);
                assert_eq!(diffsol_ode_set_t0(ptr::null_mut(), 0.0), DIFFSOL_BAD_ARG);
                assert_eq!(
                    diffsol_ode_get_h0(ptr::null(), &mut out_value),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(diffsol_ode_get_h0(ode, ptr::null_mut()), DIFFSOL_BAD_ARG);
                assert_eq!(diffsol_ode_set_h0(ptr::null_mut(), 1.0), DIFFSOL_BAD_ARG);
                let mut out_bool = 0;
                assert_eq!(
                    diffsol_ode_get_integrate_out(ptr::null(), &mut out_bool),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_get_integrate_out(ode, ptr::null_mut()),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_set_integrate_out(ptr::null_mut(), 1),
                    DIFFSOL_BAD_ARG
                );
                let mut out_is_some = 0;
                assert_eq!(
                    diffsol_ode_get_sens_rtol(ptr::null(), &mut out_is_some, &mut out_value),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_get_sens_rtol(ode, ptr::null_mut(), &mut out_value),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_get_sens_rtol(ode, &mut out_is_some, ptr::null_mut()),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_set_sens_rtol(ptr::null_mut(), 1, 1e-3),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_get_sens_atol(ptr::null(), &mut out_is_some, &mut out_value),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_set_sens_atol(ptr::null_mut(), 1, 1e-3),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_get_out_rtol(ptr::null(), &mut out_is_some, &mut out_value),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_set_out_rtol(ptr::null_mut(), 1, 1e-3),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_get_out_atol(ptr::null(), &mut out_is_some, &mut out_value),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_set_out_atol(ptr::null_mut(), 1, 1e-3),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_get_param_rtol(ptr::null(), &mut out_is_some, &mut out_value),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_set_param_rtol(ptr::null_mut(), 1, 1e-3),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_get_param_atol(ptr::null(), &mut out_is_some, &mut out_value),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_set_param_atol(ptr::null_mut(), 1, 1e-3),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_solve(ode, &lanes(&params), 1.0, ptr::null_mut()),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_solve(ode, &lanes(&params), 1.0, ptr::null_mut()),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_solve_dense(
                        ode,
                        &lanes(&params),
                        &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                        ptr::null_mut(),
                    ),
                    DIFFSOL_BAD_ARG
                );
                assert_eq!(
                    diffsol_ode_solve_dense(
                        ode,
                        &lanes(&params),
                        &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                        ptr::null_mut(),
                    ),
                    DIFFSOL_BAD_ARG
                );
                #[cfg(feature = "diffsl-llvm")]
                if matches!(jit_backend, JitBackendType::Llvm) {
                    assert_eq!(
                        diffsol_ode_solve_fwd_sens(
                            ode,
                            &lanes(&params),
                            &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                            ptr::null(),
                            ptr::null_mut(),
                        ),
                        DIFFSOL_BAD_ARG
                    );
                    assert_eq!(
                        diffsol_ode_solve_fwd_sens(
                            ode,
                            &lanes(&params),
                            &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                            ptr::null(),
                            ptr::null_mut(),
                        ),
                        DIFFSOL_BAD_ARG
                    );
                }

                diffsol_ode_free(ode);
            }
        }
    }

    #[test]
    fn c_api_hybrid_jit_solver_paths_match_expected_values() {
        for jit_backend in available_jit_backends() {
            unsafe {
                let code = CString::new(hybrid_logistic_diffsl_code()).unwrap();
                let ode = make_ode_ptr_with_code(
                    jit_backend,
                    code.as_ptr(),
                    matrix_type_to_i32(MatrixType::NalgebraDense),
                    linear_solver_to_i32(LinearSolverType::Default),
                    ode_solver_to_i32(OdeSolverType::Bdf),
                );
                assert!(!ode.is_null());

                let params = [2.0f64];
                let mut solution_ptr: *mut SolutionWrapper = ptr::null_mut();
                assert_eq!(
                    diffsol_ode_solve(ode, &lanes(&params), 2.0, &mut solution_ptr),
                    DIFFSOL_OK
                );
                let mut ys_ptr = ptr::null_mut();
                let mut ts_ptr = ptr::null_mut();
                assert_eq!(
                    diffsol_solution_wrapper_get_ys(solution_ptr, &mut ys_ptr),
                    DIFFSOL_OK
                );
                assert_eq!(
                    diffsol_solution_wrapper_get_ts(solution_ptr, &mut ts_ptr),
                    DIFFSOL_OK
                );
                let (_rows, cols, ys) = ffi_read_tensor_matrix(ys_ptr);
                let ts = ffi_read_tensor_1d(ts_ptr);
                assert!(cols >= 1);
                assert_close(*ts.last().unwrap(), 2.0, 5e-4, "jit hybrid solve time");
                assert_close(
                    *ys.last().unwrap(),
                    hybrid_logistic_state(2.0, 2.0),
                    5e-4,
                    "jit hybrid solve value",
                );
                ffi_free_solution(solution_ptr);

                #[cfg(feature = "diffsl-llvm")]
                if matches!(jit_backend, JitBackendType::Llvm) {
                    let t_eval = [0.25f64, 0.5f64, 1.0f64];
                    let mut sens_solution_ptr: *mut SolutionWrapper = ptr::null_mut();
                    assert_eq!(
                        diffsol_ode_solve_fwd_sens(
                            ode,
                            &lanes(&params),
                            &TensorView::from_slice(&t_eval, &[t_eval.len()]),
                            ptr::null(),
                            &mut sens_solution_ptr,
                        ),
                        DIFFSOL_OK
                    );
                    let mut sens_list = ptr::null_mut();
                    let mut sens_len = 0usize;
                    assert_eq!(
                        diffsol_solution_wrapper_get_sens(
                            sens_solution_ptr,
                            &mut sens_list,
                            &mut sens_len
                        ),
                        DIFFSOL_OK
                    );
                    let sens_values = ffi_read_tensor_list_matrices(sens_list, sens_len);
                    for (i, (&value, &t)) in sens_values[0].2.iter().zip(t_eval.iter()).enumerate()
                    {
                        assert_close(
                            value,
                            hybrid_logistic_state_dr(2.0, t),
                            5e-4,
                            &format!("jit hybrid sensitivity[{i}]"),
                        );
                    }
                    ffi_free_solution(sens_solution_ptr);
                }

                diffsol_ode_free(ode);
            }
        }
    }
}
