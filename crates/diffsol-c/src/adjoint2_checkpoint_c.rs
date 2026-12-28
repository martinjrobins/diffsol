use crate::adjoint2_checkpoint::Adjoint2CheckpointWrapper;
use crate::c_invalid_arg;

/// Free a second-order adjoint checkpoint previously returned by `diffsol_ode_solve_adjoint2_fwd`.
///
/// # Safety
/// `checkpoint` must be either null or a pointer returned by this library that has not
/// already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_adjoint2_checkpoint_free(
    checkpoint: *mut Adjoint2CheckpointWrapper,
) {
    if checkpoint.is_null() {
        c_invalid_arg!("second-order adjoint checkpoint is null");
        return;
    }
    // SAFETY: `checkpoint` is not null, and the caller guarantees it came from `Box::into_raw` in
    // this library and was not freed before
    unsafe {
        drop(Box::from_raw(checkpoint));
    }
}
