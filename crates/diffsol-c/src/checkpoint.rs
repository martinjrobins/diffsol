//! The data that a forward pass keeps for its backward pass, with the concrete types erased.
//!
//! The public wrappers ([crate::AdjointCheckpointWrapper], [crate::VjpCheckpointWrapper],
//! [crate::Adjoint2CheckpointWrapper] and [crate::Vjp2CheckpointWrapper]) each hold a [SharedCheckpoint]. They differ only in the
//! payload of [CheckpointData].

use std::{
    any::Any,
    marker::PhantomData,
    sync::{Arc, Mutex, MutexGuard},
};

use diffsol::{DiffsolError, OdeEquations};

use crate::{
    error::DiffsolRtError, linear_solver_type::LinearSolverType, ode_solver_type::OdeSolverType,
};

/// The typed data of a [Checkpoint]. The equations and the solver tag of the forward pass are
/// part of the type, so only a backward pass with the same types can read it.
pub(crate) struct CheckpointData<Eqn: OdeEquations, Tag, P> {
    /// the parameters of all the lanes
    pub(crate) params: Eqn::V,
    pub(crate) payload: P,
    _types: PhantomData<fn() -> (Eqn, Tag)>,
}

/// The checkpoint of a forward pass.
pub(crate) struct Checkpoint {
    method: OdeSolverType,
    linear_solver: LinearSolverType,
    nt: usize,
    /// a [CheckpointData]
    data: Box<dyn Any + Send>,
}

impl Checkpoint {
    /// The checkpoint of a forward pass of the equations `Eqn` with the solver `Tag`, which is the
    /// solver for `method`. `nt` is the number of times of its solution.
    pub(crate) fn new<Eqn, Tag, P>(
        params: Eqn::V,
        payload: P,
        nt: usize,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
    ) -> Self
    where
        Eqn: OdeEquations<V: Send> + 'static,
        Tag: 'static,
        P: Send + 'static,
    {
        let data = CheckpointData::<Eqn, Tag, P> {
            params,
            payload,
            _types: PhantomData,
        };
        Self {
            method,
            linear_solver,
            nt,
            data: Box::new(data),
        }
    }

    /// The method of the forward pass.
    pub(crate) fn method(&self) -> OdeSolverType {
        self.method
    }

    /// The linear solver of the forward pass.
    pub(crate) fn linear_solver(&self) -> LinearSolverType {
        self.linear_solver
    }

    /// The number of times of the solution of the forward pass.
    pub(crate) fn nt(&self) -> usize {
        self.nt
    }

    /// The data, if the types are those of the forward pass.
    pub(crate) fn data<Eqn, Tag, P>(&self) -> Result<&CheckpointData<Eqn, Tag, P>, DiffsolError>
    where
        Eqn: OdeEquations + 'static,
        Tag: 'static,
        P: 'static,
    {
        self.data.downcast_ref().ok_or_else(|| {
            DiffsolError::Other("Checkpoint is incompatible with this ODE solver".to_string())
        })
    }
}

/// A [Checkpoint] that can be shared across threads.
///
/// The mutex is necessary because [diffsol::Checkpointing] uses interior mutability when it
/// interpolates.
#[derive(Clone)]
pub(crate) struct SharedCheckpoint(Arc<Mutex<Checkpoint>>);

impl SharedCheckpoint {
    pub(crate) fn new(checkpoint: Checkpoint) -> Self {
        Self(Arc::new(Mutex::new(checkpoint)))
    }

    pub(crate) fn guard(&self) -> Result<MutexGuard<'_, Checkpoint>, DiffsolRtError> {
        self.0
            .lock()
            .map_err(|_| DiffsolError::Other("Checkpoint mutex poisoned".to_string()).into())
    }
}
