use crate::checkpoint::SharedCheckpoint;

/// The checkpoint of a forward pass of [crate::OdeWrapper::solve_vjp_fwd], for one or more
/// backward passes with [crate::OdeWrapper::solve_vjp_bkwd]. It can be shared across
/// threads.
#[derive(Clone)]
pub struct VjpCheckpointWrapper(pub(crate) SharedCheckpoint);
