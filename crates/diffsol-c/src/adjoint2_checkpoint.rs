use diffsol::{CheckpointingPath, OdeEquations, OdeSolverState};

use crate::checkpoint::SharedCheckpoint;

/// The payload of the checkpoint of [crate::OdeWrapper::solve_adjoint2_fwd].
pub(crate) struct Adjoint2Payload<Eqn, State>
where
    Eqn: OdeEquations,
    State: OdeSolverState<Eqn::V>,
{
    /// the checkpoints of the solution and its sensitivities
    pub(crate) path: CheckpointingPath<Eqn, State>,
    /// the directions of the Hessian-vector products (see [diffsol::OdeSolverProblem::sens_seed])
    pub(crate) seed: Option<Eqn::V>,
    /// the times of the solution. If the solve stopped at a root, the last one is the stop time
    pub(crate) t_eval: Vec<Eqn::T>,
}

/// The checkpoint of a forward pass of [crate::OdeWrapper::solve_adjoint2_fwd], for one or more
/// backward passes with [crate::OdeWrapper::solve_adjoint2_bkwd]. It can be shared across
/// threads.
#[derive(Clone)]
pub struct Adjoint2CheckpointWrapper(pub(crate) SharedCheckpoint);
