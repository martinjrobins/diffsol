use diffsol::{DefaultDenseMatrix, DenseVjpTape};

use crate::checkpoint::SharedCheckpoint;

/// The payload of the checkpoint of [crate::OdeWrapper::solve_vjp2_fwd].
pub(crate) struct Vjp2Payload<V: DefaultDenseMatrix, State> {
    /// the solver state, with the sensitivities, after each step
    pub(crate) tape: DenseVjpTape<V, State>,
    /// the directions of the Hessian-vector products (see [diffsol::OdeSolverProblem::sens_seed])
    pub(crate) seed: Option<V>,
    /// the derivatives of the output at the times of the solution, one matrix for each direction
    pub(crate) y_sens: Vec<<V as DefaultDenseMatrix>::M>,
}

/// The checkpoint of a forward pass of [crate::OdeWrapper::solve_vjp2_fwd], for one or more
/// backward passes with [crate::OdeWrapper::solve_vjp2_bkwd]. It can be shared across threads.
#[derive(Clone)]
pub struct Vjp2CheckpointWrapper(pub(crate) SharedCheckpoint);
