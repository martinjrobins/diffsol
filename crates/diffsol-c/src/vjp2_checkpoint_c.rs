use crate::c_invalid_arg;
use crate::vjp2_checkpoint::Vjp2CheckpointWrapper;

/// Free a second-order VJP checkpoint previously returned by `diffsol_ode_solve_vjp2_fwd`.
///
/// # Safety
/// `checkpoint` must be either null or a pointer returned by this library that has not
/// already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diffsol_vjp2_checkpoint_free(checkpoint: *mut Vjp2CheckpointWrapper) {
    if checkpoint.is_null() {
        c_invalid_arg!("second-order VJP checkpoint is null");
        return;
    }
    // SAFETY: `checkpoint` is not null, and the caller guarantees it came from `Box::into_raw` in
    // this library and was not freed before
    unsafe {
        drop(Box::from_raw(checkpoint));
    }
}
