//! The C API constructors for DiffSL equations: JIT-compiled code, and external (static or
//! dynamic library) symbols.

#[cfg(any(
    feature = "diffsl-external-dynamic",
    feature = "diffsl-cranelift",
    feature = "diffsl-llvm",
))]
use std::ffi::CStr;
#[cfg(any(
    feature = "diffsl-external-dynamic",
    feature = "diffsl-cranelift",
    feature = "diffsl-llvm",
))]
use std::os::raw::c_char;
#[cfg(feature = "diffsl-external-dynamic")]
use std::path::PathBuf;
use std::ptr;

use crate::c_error;
#[cfg(any(
    feature = "external",
    feature = "diffsl-external-dynamic",
    feature = "diffsl-cranelift",
    feature = "diffsl-llvm",
))]
use crate::c_invalid_arg;
#[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
use crate::jit_c::jit_backend_from_i32;
use crate::ode::OdeWrapper;
use crate::ode_c::parse_ode_new_common_args;
use crate::scalar_type::ScalarType;

#[cfg(any(feature = "external", feature = "diffsl-external-dynamic"))]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
/// C-compatible dependency pair used by the FFI constructors.
///
/// Memory layout guarantees:
/// - `#[repr(C)]` preserves field order exactly as declared.
/// - The first machine word is `row`, followed by `col`.
/// - Each field is a `usize`, so size/alignment are target-dependent
///   (32-bit targets: 4 bytes, 64-bit targets: 8 bytes).
/// - Arrays of `DiffsolDepPair` are contiguous in memory and can be passed as
///   pointer/length (`*const DiffsolDepPair`, `usize`) to this API.
pub struct DiffsolDepPair {
    pub row: usize,
    pub col: usize,
}

/// Copy `deps_len` dependency pairs at `deps_ptr` into a `Vec`. A zero length gives an empty
/// `Vec`.
///
/// Return `None`, and set the last error, if `deps_ptr` is null with a length that is not zero,
/// if `deps_ptr` is not aligned for [`DiffsolDepPair`], or if `deps_len` pairs do not fit in
/// memory.
///
/// # Safety
/// If `deps_ptr` is not null and `deps_len` is not zero, `deps_ptr` must point to `deps_len`
/// valid [`DiffsolDepPair`] values.
#[cfg(any(feature = "external", feature = "diffsl-external-dynamic"))]
unsafe fn dependency_pairs_from_raw_parts(
    deps_ptr: *const DiffsolDepPair,
    deps_len: usize,
) -> Option<Vec<(usize, usize)>> {
    if deps_len == 0 {
        return Some(Vec::new());
    }
    if !crate::c_api_utils::valid_slice_ptr(deps_ptr, deps_len) {
        c_invalid_arg!("dependency pointer is null or not aligned, or the length is too large");
        return None;
    }
    // SAFETY: `deps_ptr` is not null, aligned, and `deps_len` pairs fit in memory (checked
    // above), so the caller guarantees `deps_len` valid values at `deps_ptr`
    let pairs = unsafe { std::slice::from_raw_parts(deps_ptr, deps_len) };
    Some(pairs.iter().map(|pair| (pair.row, pair.col)).collect())
}

/// Read the DiffSL code and the enum arguments of `diffsol_ode_new_jit`.
///
/// # Safety
/// `code` must be null or a valid, null-terminated string for the duration of this call.
#[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
unsafe fn parse_ode_new_jit_args(
    code: *const c_char,
    matrix_type: i32,
    linear_solver: i32,
    ode_solver: i32,
) -> Option<(
    String,
    crate::matrix_type::MatrixType,
    crate::linear_solver_type::LinearSolverType,
    crate::ode_solver_type::OdeSolverType,
)> {
    if code.is_null() {
        c_invalid_arg!("code is null");
        return None;
    }
    // SAFETY: `code` is not null (checked above), so the caller guarantees it is a valid,
    // null-terminated string
    let code = unsafe { CStr::from_ptr(code) };
    let code = match code.to_str() {
        Ok(value) => value.to_owned(),
        Err(_) => {
            c_error!("code is not valid UTF-8");
            return None;
        }
    };
    let (matrix_type, linear_solver, ode_solver) =
        parse_ode_new_common_args(matrix_type, None, linear_solver, ode_solver)?;
    Some((code, matrix_type, linear_solver, ode_solver))
}

/// Read the library path and the enum arguments of `diffsol_ode_new_external_dynamic`.
///
/// # Safety
/// `path` must be null or a valid, null-terminated string for the duration of this call.
#[cfg(feature = "diffsl-external-dynamic")]
unsafe fn parse_ode_new_external_dynamic_args(
    path: *const c_char,
    matrix_type: i32,
    linear_solver: i32,
    ode_solver: i32,
) -> Option<(
    PathBuf,
    crate::matrix_type::MatrixType,
    crate::linear_solver_type::LinearSolverType,
    crate::ode_solver_type::OdeSolverType,
)> {
    if path.is_null() {
        c_invalid_arg!("path is null");
        return None;
    }
    // SAFETY: `path` is not null (checked above), so the caller guarantees it is a valid,
    // null-terminated string
    let path = unsafe { CStr::from_ptr(path) };
    let path = match path.to_str() {
        Ok(value) => PathBuf::from(value),
        Err(_) => {
            c_error!("path is not valid UTF-8");
            return None;
        }
    };
    let (matrix_type, linear_solver, ode_solver) =
        parse_ode_new_common_args(matrix_type, None, linear_solver, ode_solver)?;
    Some((path, matrix_type, linear_solver, ode_solver))
}

#[cfg(feature = "external")]
/// Construct an external-backed ODE wrapper.
///
/// # Safety
/// Each dependency pointer must point to its number of readable [`DiffsolDepPair`] values during
/// this call. It can be null if its length is zero. The function rejects a null pointer with a
/// length that is not zero, and a pointer that is not aligned for [`DiffsolDepPair`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_new_external(
    matrix_type: i32,
    linear_solver: i32,
    ode_solver: i32,
    rhs_state_deps_ptr: *const DiffsolDepPair,
    rhs_state_deps_len: usize,
    rhs_input_deps_ptr: *const DiffsolDepPair,
    rhs_input_deps_len: usize,
    mass_state_deps_ptr: *const DiffsolDepPair,
    mass_state_deps_len: usize,
) -> *mut OdeWrapper {
    let Some((matrix_type, linear_solver, ode_solver)) =
        parse_ode_new_common_args(matrix_type, None, linear_solver, ode_solver)
    else {
        return ptr::null_mut();
    };

    // SAFETY: the caller guarantees that `rhs_state_deps_ptr` is null with length 0, or points to
    // `rhs_state_deps_len` valid values
    let Some(rhs_state_deps) =
        (unsafe { dependency_pairs_from_raw_parts(rhs_state_deps_ptr, rhs_state_deps_len) })
    else {
        return ptr::null_mut();
    };
    // SAFETY: the caller guarantees that `rhs_input_deps_ptr` is null with length 0, or points to
    // `rhs_input_deps_len` valid values
    let Some(rhs_input_deps) =
        (unsafe { dependency_pairs_from_raw_parts(rhs_input_deps_ptr, rhs_input_deps_len) })
    else {
        return ptr::null_mut();
    };
    // SAFETY: the caller guarantees that `mass_state_deps_ptr` is null with length 0, or points to
    // `mass_state_deps_len` valid values
    let Some(mass_state_deps) =
        (unsafe { dependency_pairs_from_raw_parts(mass_state_deps_ptr, mass_state_deps_len) })
    else {
        return ptr::null_mut();
    };

    let scalar_type = ScalarType::F64;
    match OdeWrapper::new_external(
        rhs_state_deps,
        rhs_input_deps,
        mass_state_deps,
        scalar_type,
        matrix_type,
        linear_solver,
        ode_solver,
    ) {
        Ok(ode) => Box::into_raw(Box::new(ode)),
        Err(err) => {
            c_error!(&format!("{}", err));
            ptr::null_mut()
        }
    }
}

#[cfg(feature = "diffsl-external-dynamic")]
/// Construct a dynamic-library-backed ODE wrapper.
///
/// # Safety
/// `path` must be null or a valid, null-terminated string during this call. The function rejects a
/// null `path`, or one that is not UTF-8. Each dependency pointer must point to its number of
/// readable [`DiffsolDepPair`] values during this call. It can be null if its length is zero. The
/// function rejects a null dependency pointer with a length that is not zero, and one that is not
/// aligned for [`DiffsolDepPair`].
///
/// `path` must name a trusted DiffSL model library that was compiled for this version of the
/// library. The function loads the library and runs its code. The function cannot check that the
/// library is safe, or that its symbols have the correct signatures: a different library is
/// undefined behaviour.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_new_external_dynamic(
    path: *const c_char,
    matrix_type: i32,
    linear_solver: i32,
    ode_solver: i32,
    rhs_state_deps_ptr: *const DiffsolDepPair,
    rhs_state_deps_len: usize,
    rhs_input_deps_ptr: *const DiffsolDepPair,
    rhs_input_deps_len: usize,
    mass_state_deps_ptr: *const DiffsolDepPair,
    mass_state_deps_len: usize,
) -> *mut OdeWrapper {
    // SAFETY: the caller guarantees that `path` is a valid, null-terminated string
    let args = unsafe {
        parse_ode_new_external_dynamic_args(path, matrix_type, linear_solver, ode_solver)
    };
    let Some((path, matrix_type, linear_solver, ode_solver)) = args else {
        return ptr::null_mut();
    };

    // SAFETY: the caller guarantees that `rhs_state_deps_ptr` is null with length 0, or points to
    // `rhs_state_deps_len` valid values
    let Some(rhs_state_deps) =
        (unsafe { dependency_pairs_from_raw_parts(rhs_state_deps_ptr, rhs_state_deps_len) })
    else {
        return ptr::null_mut();
    };
    // SAFETY: the caller guarantees that `rhs_input_deps_ptr` is null with length 0, or points to
    // `rhs_input_deps_len` valid values
    let Some(rhs_input_deps) =
        (unsafe { dependency_pairs_from_raw_parts(rhs_input_deps_ptr, rhs_input_deps_len) })
    else {
        return ptr::null_mut();
    };
    // SAFETY: the caller guarantees that `mass_state_deps_ptr` is null with length 0, or points to
    // `mass_state_deps_len` valid values
    let Some(mass_state_deps) =
        (unsafe { dependency_pairs_from_raw_parts(mass_state_deps_ptr, mass_state_deps_len) })
    else {
        return ptr::null_mut();
    };

    let scalar_type = ScalarType::F64;
    match OdeWrapper::new_external_dynamic(
        path,
        rhs_state_deps,
        rhs_input_deps,
        mass_state_deps,
        scalar_type,
        matrix_type,
        linear_solver,
        ode_solver,
    ) {
        Ok(ode) => Box::into_raw(Box::new(ode)),
        Err(err) => {
            c_error!(&format!("{}", err));
            ptr::null_mut()
        }
    }
}

#[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
/// Construct a JIT-backed ODE wrapper from DiffSL source code.
///
/// If `second_order` is 1, the second derivatives are also compiled, for
/// `diffsol_ode_solve_fwd_sens2`, `diffsol_ode_solve_adjoint2_fwd`,
/// `diffsol_ode_solve_continuous_adjoint2` and `diffsol_ode_solve_vjp2_fwd`. Only the LLVM backend supports it. If it is 0, these
/// functions return an error.
///
/// The ODE has `nbatch` lanes: independent copies of the system, each with its own parameters and
/// state, that the solver integrates together. `nbatch` must be at least 1. If it is more than 1,
/// all lanes must stop at the same times: the `stop` tensor of the code cannot depend on the state,
/// and the parameters that it depends on must be the same in every lane. The `reset` tensor can be
/// different in each lane.
///
/// With the CUDA matrix type, which needs the LLVM backend, the model also runs on the GPU.
///
/// # Safety
/// `code` must be null or a valid, null-terminated string during this call. The function rejects a
/// null `code`, code that is not UTF-8, and enum values that are not valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_ode_new_jit(
    code: *const c_char,
    jit_backend: i32,
    matrix_type: i32,
    linear_solver: i32,
    ode_solver: i32,
    second_order: i32,
    nbatch: usize,
) -> *mut OdeWrapper {
    // SAFETY: the caller guarantees that `code` is a valid, null-terminated string
    let args = unsafe { parse_ode_new_jit_args(code, matrix_type, linear_solver, ode_solver) };
    let Some((code, matrix_type, linear_solver, ode_solver)) = args else {
        return ptr::null_mut();
    };
    let jit_backend = match jit_backend_from_i32(jit_backend) {
        Some(value) => value,
        None => {
            c_invalid_arg!("invalid jit_backend_type");
            return ptr::null_mut();
        }
    };
    let second_order = match second_order {
        0 => false,
        1 => true,
        _ => {
            c_invalid_arg!("second_order must be 0 or 1");
            return ptr::null_mut();
        }
    };
    let scalar_type = ScalarType::F64;
    match OdeWrapper::new_jit(
        &code,
        jit_backend,
        scalar_type,
        matrix_type,
        linear_solver,
        ode_solver,
        second_order,
        nbatch,
    ) {
        Ok(ode) => Box::into_raw(Box::new(ode)),
        Err(err) => {
            c_error!(&format!("{}", err));
            ptr::null_mut()
        }
    }
}
