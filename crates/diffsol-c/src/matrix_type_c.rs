use std::os::raw::c_char;
use std::ptr;

use crate::c_invalid_arg;
use crate::matrix_type::MatrixType;

const MATRIX_TYPE_NALGEBRA: &[u8] = b"nalgebra_dense\0";
const MATRIX_TYPE_FAER: &[u8] = b"faer_dense\0";
const MATRIX_TYPE_FAER_SPARSE: &[u8] = b"faer_sparse\0";
const MATRIX_TYPE_CUDA_DENSE: &[u8] = b"cuda_dense\0";

/// The C value of `MatrixType::NalgebraDense`.
pub const DIFFSOL_MATRIX_TYPE_NALGEBRA_DENSE: i32 = 0;
/// The C value of `MatrixType::FaerDense`.
pub const DIFFSOL_MATRIX_TYPE_FAER_DENSE: i32 = 1;
/// The C value of `MatrixType::FaerSparse`.
pub const DIFFSOL_MATRIX_TYPE_FAER_SPARSE: i32 = 2;
/// The C value of `MatrixType::CudaDense`. It is valid in all builds, but an ODE with it can only
/// be made with the `cuda` feature.
pub const DIFFSOL_MATRIX_TYPE_CUDA_DENSE: i32 = 3;

/// The matrix type of the C value `value`, with device 0 for `CudaDense`.
pub(crate) fn matrix_type_from_i32(value: i32) -> Option<MatrixType> {
    match value {
        DIFFSOL_MATRIX_TYPE_NALGEBRA_DENSE => Some(MatrixType::NalgebraDense),
        DIFFSOL_MATRIX_TYPE_FAER_DENSE => Some(MatrixType::FaerDense),
        DIFFSOL_MATRIX_TYPE_FAER_SPARSE => Some(MatrixType::FaerSparse),
        DIFFSOL_MATRIX_TYPE_CUDA_DENSE => Some(MatrixType::CudaDense { device: 0 }),
        _ => None,
    }
}

/// The matrix type of the C value `matrix_type`. For `CudaDense`, this is on the CUDA device
/// `device`, which must exist; `None` (for a constructor that does not take a device) and builds
/// without the `cuda` feature leave the device unchecked, so that the constructor reports the
/// real reason that it cannot use `CudaDense`. Sets the error and returns `None` if an argument
/// is invalid.
pub(crate) fn matrix_type_with_device(matrix_type: i32, device: Option<i32>) -> Option<MatrixType> {
    let Some(matrix_type) = matrix_type_from_i32(matrix_type) else {
        c_invalid_arg!("invalid matrix_type");
        return None;
    };
    #[cfg(feature = "cuda")]
    if let (MatrixType::CudaDense { .. }, Some(device)) = (matrix_type, device) {
        let exists =
            |d: usize| cudarc::driver::CudaContext::device_count().is_ok_and(|n| d < n as usize);
        return match usize::try_from(device) {
            Ok(device) if exists(device) => Some(MatrixType::CudaDense { device }),
            _ => {
                c_invalid_arg!(&format!("invalid device {device}"));
                None
            }
        };
    }
    #[cfg(not(feature = "cuda"))]
    let _ = device;
    Some(matrix_type)
}

pub(crate) fn matrix_type_to_i32(value: MatrixType) -> i32 {
    match value {
        MatrixType::NalgebraDense => DIFFSOL_MATRIX_TYPE_NALGEBRA_DENSE,
        MatrixType::FaerDense => DIFFSOL_MATRIX_TYPE_FAER_DENSE,
        MatrixType::FaerSparse => DIFFSOL_MATRIX_TYPE_FAER_SPARSE,
        MatrixType::CudaDense { .. } => DIFFSOL_MATRIX_TYPE_CUDA_DENSE,
    }
}

/// Return the number of matrix type enum values.
///
/// # Safety
/// This function is safe to call from C. It does not dereference any
/// caller-provided pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_matrix_type_count() -> usize {
    4
}

/// Return whether a matrix type enum value is valid.
///
/// # Safety
/// This function is safe to call from C. It does not dereference any
/// caller-provided pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_matrix_type_is_valid(value: i32) -> i32 {
    if matrix_type_from_i32(value).is_some() {
        1
    } else {
        c_invalid_arg!("invalid matrix_type");
        0
    }
}

/// Return the name of a matrix type enum value.
///
/// # Safety
/// The returned pointer is borrowed from static storage owned by this library
/// and must not be freed or mutated by the caller.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_matrix_type_name(value: i32) -> *const c_char {
    match matrix_type_from_i32(value) {
        Some(MatrixType::NalgebraDense) => MATRIX_TYPE_NALGEBRA.as_ptr() as *const c_char,
        Some(MatrixType::FaerDense) => MATRIX_TYPE_FAER.as_ptr() as *const c_char,
        Some(MatrixType::FaerSparse) => MATRIX_TYPE_FAER_SPARSE.as_ptr() as *const c_char,
        Some(MatrixType::CudaDense { .. }) => MATRIX_TYPE_CUDA_DENSE.as_ptr() as *const c_char,
        None => {
            c_invalid_arg!("invalid matrix_type");
            ptr::null()
        }
    }
}
