use std::ptr;

use crate::c_api_utils::{DIFFSOL_BAD_ARG, DIFFSOL_OK};
use crate::c_invalid_arg;
use crate::matrix_type_c::matrix_type_with_device;
use crate::scalar_type_c::scalar_type_from_i32;
use crate::scalar_type_c::scalar_type_to_i32;
use crate::tensor::{Device, Tensor, TensorView, MAX_NDIM};

/// Free a array previously returned by this library.
///
/// # Safety
/// `tensor` must be either null or a pointer returned by this library that has
/// not already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_tensor_free(tensor: *mut Tensor) {
    if tensor.is_null() {
        c_invalid_arg!("tensor is null");
        return;
    }
    // SAFETY: `tensor` is not null, and the caller guarantees it came from `Box::into_raw` in
    // this library and was not freed before
    unsafe {
        drop(Box::from_raw(tensor));
    }
}

/// Return the raw data pointer stored by a array.
///
/// # Safety
/// `tensor` must be null or a valid pointer to an array created by this library that is not freed.
/// The function rejects a null pointer: it sets the last error and returns an error value. The
/// returned pointer is borrowed and remains owned by the array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_tensor_ptr(tensor: *const Tensor) -> *const u8 {
    if tensor.is_null() {
        c_invalid_arg!("tensor is null");
        return ptr::null();
    }
    // SAFETY: `tensor` is not null (checked above), and the caller guarantees it is a valid
    // array created by this library
    let tensor = unsafe { &*tensor };
    tensor.data_ptr()
}

/// Return the number of dimensions in a array.
///
/// # Safety
/// `tensor` must be null or a valid pointer to an array created by this library that is not freed.
/// The function rejects a null pointer: it sets the last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_tensor_ndim(tensor: *const Tensor) -> usize {
    if tensor.is_null() {
        c_invalid_arg!("tensor is null");
        return 0;
    }
    // SAFETY: `tensor` is not null (checked above), and the caller guarantees it is a valid
    // array created by this library
    let tensor = unsafe { &*tensor };
    tensor.shape().len()
}

/// Return the size of a single dimension in a array.
///
/// # Safety
/// `tensor` must be null or a valid pointer to an array created by this library that is not freed.
/// The function rejects a null pointer: it sets the last error and returns an error value. If
/// `index` is not less than the number of axes, the result is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_tensor_dim(tensor: *const Tensor, index: usize) -> usize {
    if tensor.is_null() {
        c_invalid_arg!("tensor is null");
        return 0;
    }
    // SAFETY: `tensor` is not null (checked above), and the caller guarantees it is a valid
    // array created by this library
    let tensor = unsafe { &*tensor };
    // an index out of range gives 0, because a panic must not cross the C boundary
    tensor.shape().get(index).copied().unwrap_or(0)
}

/// Return the stride, in bytes, for a single dimension in a array.
///
/// # Safety
/// `tensor` must be null or a valid pointer to an array created by this library that is not freed.
/// The function rejects a null pointer: it sets the last error and returns an error value. If
/// `index` is not less than the number of axes, the result is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_tensor_stride(tensor: *const Tensor, index: usize) -> usize {
    if tensor.is_null() {
        c_invalid_arg!("tensor is null");
        return 0;
    }
    // SAFETY: `tensor` is not null (checked above), and the caller guarantees it is a valid
    // array created by this library
    let tensor = unsafe { &*tensor };
    // an index out of range gives 0, because a panic must not cross the C boundary
    tensor.strides().get(index).copied().unwrap_or(0)
}

/// Return the scalar type enum stored by a array.
///
/// # Safety
/// `tensor` must be null or a valid pointer to an array created by this library that is not freed.
/// The function rejects a null pointer: it sets the last error and returns an error value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_tensor_dtype(tensor: *const Tensor) -> i32 {
    if tensor.is_null() {
        c_invalid_arg!("tensor is null");
        return -1;
    }
    // SAFETY: `tensor` is not null (checked above), and the caller guarantees it is a valid
    // array created by this library
    let tensor = unsafe { &*tensor };
    scalar_type_to_i32(tensor.dtype())
}

/// Write the memory that the data of an array is in to `out_device`.
///
/// Returns `DIFFSOL_OK`, or `DIFFSOL_BAD_ARG` if a pointer is null.
///
/// # Safety
/// `tensor` must be a valid pointer to an array created by this library, and `out_device` a
/// valid pointer to writable memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_tensor_device(
    tensor: *const Tensor,
    out_device: *mut Device,
) -> i32 {
    if tensor.is_null() || out_device.is_null() {
        c_invalid_arg!("tensor or out_device is null");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `tensor` is not null (checked above), and the caller guarantees that it is valid
    let device = unsafe { (*tensor).device() };
    // SAFETY: `out_device` is not null (checked above), and the caller guarantees that it is
    // writable
    unsafe { *out_device = device };
    DIFFSOL_OK
}

/// Write a view of `tensor` to `out_view`, with its layout and device. The view is valid while
/// `tensor` is.
///
/// Returns `DIFFSOL_OK`, or `DIFFSOL_BAD_ARG` if a pointer is null.
///
/// # Safety
/// `tensor` must be a valid pointer to an array created by this library, and `out_view` a valid
/// pointer to writable memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_tensor_view(
    tensor: *const Tensor,
    out_view: *mut TensorView<'static>,
) -> i32 {
    if tensor.is_null() || out_view.is_null() {
        c_invalid_arg!("tensor or out_view is null");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `tensor` is not null (checked above), the caller guarantees that it is valid, and
    // the C caller keeps it alive while it uses the view
    let tensor: &'static Tensor = unsafe { &*tensor };
    // SAFETY: `out_view` is not null (checked above), and the caller guarantees that it is
    // writable
    unsafe { *out_view = tensor.view() };
    DIFFSOL_OK
}

/// Make a view of data with the shape `shape` (`ndim` axes) in column-major order: the first
/// axis changes fastest. The data is in the memory of an ODE with the matrix type `matrix_type`:
/// host memory, or for `DIFFSOL_MATRIX_TYPE_CUDA_DENSE` the memory of the CUDA device `device`
/// (which the other matrix types ignore).
///
/// A CUDA view uses the legacy default stream of the device, which the solver also uses. Write
/// the data on that stream, or synchronize the stream that wrote it (for example a non-blocking
/// stream) before the view is used, else the solver can read the data before it is written.
///
/// Returns `DIFFSOL_OK`, or `DIFFSOL_BAD_ARG` if an argument is invalid (for example `ptr` is not
/// aligned for `dtype`).
///
/// # Safety
/// `shape` must point to `ndim` values, and `out_view` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_tensor_view_col_major(
    ptr: *const u8,
    dtype: i32,
    ndim: usize,
    shape: *const usize,
    matrix_type: i32,
    device: i32,
    out_view: *mut TensorView<'static>,
) -> i32 {
    let Some(dtype) = scalar_type_from_i32(dtype) else {
        c_invalid_arg!("invalid dtype");
        return DIFFSOL_BAD_ARG;
    };
    let Some(matrix_type) = matrix_type_with_device(matrix_type, Some(device)) else {
        return DIFFSOL_BAD_ARG;
    };
    if out_view.is_null() || shape.is_null() || ndim == 0 || ndim > MAX_NDIM {
        c_invalid_arg!("invalid arguments to diffsol_tensor_view_col_major");
        return DIFFSOL_BAD_ARG;
    }
    // SAFETY: `shape` is not null (checked above), and the caller guarantees `ndim` values
    let shape = unsafe { std::slice::from_raw_parts(shape, ndim) };
    // SAFETY: the caller guarantees the data at `ptr` while the view is used
    match unsafe { TensorView::try_col_major(ptr, shape, dtype, matrix_type) } {
        Ok(view) => {
            // SAFETY: `out_view` is not null (checked above), and the caller guarantees that it
            // is writable
            unsafe { *out_view = view };
            DIFFSOL_OK
        }
        Err(err) => {
            c_invalid_arg!(&err.to_string());
            DIFFSOL_BAD_ARG
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix_type_c::DIFFSOL_MATRIX_TYPE_NALGEBRA_DENSE;
    use crate::scalar_type_c::DIFFSOL_SCALAR_TYPE_F64;
    use std::mem::MaybeUninit;

    #[test]
    fn views_of_host_arrays_and_tensors() {
        let values = [1.0f64, 2.0, 3.0, 4.0];
        let shape = [2usize, 2];
        let mut view = MaybeUninit::uninit();
        let status = unsafe {
            diffsol_tensor_view_col_major(
                values.as_ptr() as *const u8,
                DIFFSOL_SCALAR_TYPE_F64,
                2,
                shape.as_ptr(),
                DIFFSOL_MATRIX_TYPE_NALGEBRA_DENSE,
                -1,
                view.as_mut_ptr(),
            )
        };
        assert_eq!(status, DIFFSOL_OK);
        let view = unsafe { view.assume_init() };
        assert_eq!(view.device(), Device::CPU);
        assert_eq!(view.column::<f64>(&[1]).unwrap(), &[3.0, 4.0]);

        let tensor = Tensor::from_vec(values.to_vec(), &[2, 2]);
        let mut view = MaybeUninit::uninit();
        assert_eq!(
            unsafe { diffsol_tensor_view(&tensor, view.as_mut_ptr()) },
            DIFFSOL_OK
        );
        let view = unsafe { view.assume_init() };
        assert_eq!(view.shape(), tensor.shape());
        assert_eq!(view.column::<f64>(&[1]).unwrap(), &[3.0, 4.0]);
        let mut out = MaybeUninit::uninit();
        assert_eq!(
            unsafe { diffsol_tensor_view(ptr::null(), out.as_mut_ptr()) },
            DIFFSOL_BAD_ARG
        );
    }

    #[test]
    fn the_device_of_a_tensor() {
        let tensor = Tensor::from_vec(vec![1.0f64], &[1]);
        let mut device = MaybeUninit::uninit();
        // SAFETY: `tensor` is valid, and `device` is writable
        let status = unsafe { diffsol_tensor_device(&tensor, device.as_mut_ptr()) };
        assert_eq!(status, DIFFSOL_OK);
        // SAFETY: the call succeeded, so it wrote the device
        assert_eq!(unsafe { device.assume_init() }, Device::CPU);
        // SAFETY: null pointers are rejected
        let status = unsafe { diffsol_tensor_device(ptr::null(), device.as_mut_ptr()) };
        assert_eq!(status, DIFFSOL_BAD_ARG);
    }

    #[test]
    fn invalid_col_major_views_are_rejected() {
        let values = [1.0f64, 2.0];
        let misaligned = (values.as_ptr() as *const u8).wrapping_add(1);
        let view_status = |ptr: *const u8, dtype: i32, ndim: usize, shape: *const usize| {
            let mut view = MaybeUninit::uninit();
            // SAFETY: `ptr` and `shape` are null or point to the arrays above, and `view` is
            // writable
            unsafe {
                diffsol_tensor_view_col_major(
                    ptr,
                    dtype,
                    ndim,
                    shape,
                    DIFFSOL_MATRIX_TYPE_NALGEBRA_DENSE,
                    -1,
                    view.as_mut_ptr(),
                )
            }
        };
        let ptr = values.as_ptr() as *const u8;
        let shape = [2usize];
        assert_eq!(view_status(ptr, 99, 1, shape.as_ptr()), DIFFSOL_BAD_ARG);
        assert_eq!(
            view_status(ptr, DIFFSOL_SCALAR_TYPE_F64, 1, ptr::null()),
            DIFFSOL_BAD_ARG
        );
        assert_eq!(
            view_status(ptr, DIFFSOL_SCALAR_TYPE_F64, 0, shape.as_ptr()),
            DIFFSOL_BAD_ARG
        );
        assert_eq!(
            view_status(misaligned, DIFFSOL_SCALAR_TYPE_F64, 1, shape.as_ptr()),
            DIFFSOL_BAD_ARG
        );
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn a_cuda_view_keeps_its_device_without_the_cuda_feature() {
        let values = [1.0f64];
        let shape = [1usize];
        let mut view = MaybeUninit::uninit();
        // SAFETY: `values` and `shape` are valid, and `view` is writable
        let status = unsafe {
            diffsol_tensor_view_col_major(
                values.as_ptr() as *const u8,
                DIFFSOL_SCALAR_TYPE_F64,
                1,
                shape.as_ptr(),
                crate::matrix_type_c::DIFFSOL_MATRIX_TYPE_CUDA_DENSE,
                1,
                view.as_mut_ptr(),
            )
        };
        assert_eq!(status, DIFFSOL_OK);
        // SAFETY: the call succeeded, so it wrote the view
        let view = unsafe { view.assume_init() };
        assert_eq!(view.device(), Device::cuda(1, ptr::null_mut()));
    }
}
