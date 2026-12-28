use crate::c_api_utils::{DIFFSOL_BAD_ARG, DIFFSOL_ERR, DIFFSOL_OK};
use crate::error::DiffsolRtError;
use crate::solution_wrapper::SolutionWrapper;
use crate::tensor::Tensor;
use crate::{c_error, c_invalid_arg};

fn boxed_tensor(tensor: Tensor) -> *mut Tensor {
    Box::into_raw(Box::new(tensor))
}

fn boxed_tensor_list(tensors: Vec<Tensor>) -> (*mut *mut Tensor, usize) {
    let boxed = tensors
        .into_iter()
        .map(boxed_tensor)
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut *mut Tensor;
    (ptr, len)
}

/// Write the list `result` to `out` and its length to `out_len` (the caller owns the list), or set
/// the error.
///
/// # Safety
/// `out` and `out_len` must be writable.
pub(crate) unsafe fn write_tensor_list(
    result: Result<Vec<Tensor>, DiffsolRtError>,
    out: *mut *mut *mut Tensor,
    out_len: *mut usize,
) -> i32 {
    match result {
        Ok(tensors) => {
            let (list, len) = boxed_tensor_list(tensors);
            // SAFETY: the caller guarantees that `out` is writable
            unsafe { *out = list };
            // SAFETY: the caller guarantees that `out_len` is writable
            unsafe { *out_len = len };
            DIFFSOL_OK
        }
        Err(err) => {
            c_error!(&format!("{}", err));
            DIFFSOL_ERR
        }
    }
}

/// Free a solution wrapper previously returned by this library.
///
/// # Safety
/// `solution` must be either null or a pointer returned by this library that
/// has not already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_solution_wrapper_free(solution: *mut SolutionWrapper) {
    if solution.is_null() {
        c_invalid_arg!("solution wrapper is null");
        return;
    }
    // SAFETY: `solution` is not null, and the caller guarantees it came from `Box::into_raw` in
    // this library and was not freed before
    unsafe {
        drop(Box::from_raw(solution));
    }
}

/// Return the recorded solution values as a array.
///
/// # Safety
/// `solution` must be null or a valid pointer created by this library that is not freed.
/// `out_tensor` must be null or valid and writable, to receive ownership of the returned array. The
/// function rejects a null pointer: it sets the last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_solution_wrapper_get_ys(
    solution: *const SolutionWrapper,
    out_tensor: *mut *mut Tensor,
) -> i32 {
    if solution.is_null() || out_tensor.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_solution_wrapper_get_ys");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `solution` is not null (checked above), and the caller guarantees it is a valid
    // pointer created by this library
    let solution = unsafe { &*solution };
    match solution.get_ys() {
        Ok(tensor) => {
            // SAFETY: `out_tensor` is not null (checked above), and the caller guarantees it is
            // valid and writable
            unsafe {
                *out_tensor = boxed_tensor(tensor);
            }
            DIFFSOL_OK
        }
        Err(err) => {
            c_error!(&format!("{}", err));
            DIFFSOL_ERR
        }
    }
}

/// Return the recorded solution times as a array.
///
/// # Safety
/// `solution` must be null or a valid pointer created by this library that is not freed.
/// `out_tensor` must be null or valid and writable, to receive ownership of the returned array. The
/// function rejects a null pointer: it sets the last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_solution_wrapper_get_ts(
    solution: *const SolutionWrapper,
    out_tensor: *mut *mut Tensor,
) -> i32 {
    if solution.is_null() || out_tensor.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_solution_wrapper_get_ts");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `solution` is not null (checked above), and the caller guarantees it is a valid
    // pointer created by this library
    let solution = unsafe { &*solution };
    match solution.get_ts() {
        Ok(tensor) => {
            // SAFETY: `out_tensor` is not null (checked above), and the caller guarantees it is
            // valid and writable
            unsafe {
                *out_tensor = boxed_tensor(tensor);
            }
            DIFFSOL_OK
        }
        Err(err) => {
            c_error!(&format!("{}", err));
            DIFFSOL_ERR
        }
    }
}

/// Return the recorded forward sensitivities as a list of arrays, one for each parameter, or for
/// each direction if the solve had a seed.
///
/// # Safety
/// `solution` must be null or a valid pointer created by this library that is not freed. `out_sens`
/// and `out_sens_len` must each be null or valid and writable. The function rejects a null pointer:
/// it sets the last error and returns an error value. Free the list with
/// `diffsol_tensor_list_free`, with the length from `out_sens_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_solution_wrapper_get_sens(
    solution: *const SolutionWrapper,
    out_sens: *mut *mut *mut Tensor,
    out_sens_len: *mut usize,
) -> i32 {
    if solution.is_null() || out_sens.is_null() || out_sens_len.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_solution_wrapper_get_sens");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `solution` is not null (checked above), and the caller guarantees it is a valid
    // pointer created by this library
    let solution = unsafe { &*solution };
    // SAFETY: the outputs are not null (checked above), and the caller guarantees that they are
    // valid and writable
    unsafe { write_tensor_list(solution.get_sens(), out_sens, out_sens_len) }
}

/// Return the recorded second-order forward sensitivities as a list of arrays, one for each pair
/// of directions of `diffsol_ode_solve_fwd_sens2`. The list is empty for the other solves.
///
/// # Safety
/// `solution` must be null or a valid pointer created by this library that is not freed. `out_sens`
/// and `out_sens_len` must each be null or valid and writable. The function rejects a null pointer:
/// it sets the last error and returns an error value. Free the list with
/// `diffsol_tensor_list_free`, with the length from `out_sens_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_solution_wrapper_get_sens2(
    solution: *const SolutionWrapper,
    out_sens: *mut *mut *mut Tensor,
    out_sens_len: *mut usize,
) -> i32 {
    if solution.is_null() || out_sens.is_null() || out_sens_len.is_null() {
        c_invalid_arg!("invalid arguments to diffsol_solution_wrapper_get_sens2");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `solution` is not null (checked above), and the caller guarantees it is a valid
    // pointer created by this library
    let solution = unsafe { &*solution };
    // SAFETY: the outputs are not null (checked above), and the caller guarantees that they are
    // valid and writable
    unsafe { write_tensor_list(solution.get_sens2(), out_sens, out_sens_len) }
}
