use crate::adjoint_checkpoint::AdjointCheckpointWrapper;
use crate::c_invalid_arg;

/// Free an adjoint checkpoint previously returned by `diffsol_ode_solve_adjoint_fwd`.
///
/// # Safety
/// `checkpoint` must be either null or a pointer returned by this library that has not
/// already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_adjoint_checkpoint_free(
    checkpoint: *mut AdjointCheckpointWrapper,
) {
    if checkpoint.is_null() {
        c_invalid_arg!("adjoint checkpoint is null");
        return;
    }
    // SAFETY: `checkpoint` is not null, and the caller guarantees it came from `Box::into_raw` in
    // this library and was not freed before
    unsafe {
        drop(Box::from_raw(checkpoint));
    }
}
