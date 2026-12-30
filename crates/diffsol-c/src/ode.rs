use std::sync::{Arc, Mutex};

use serde::{de::Error as DeError, Deserialize, Deserializer, Serialize, Serializer};

use crate::jit::JitBackendType;
use crate::{
    adjoint2_checkpoint::Adjoint2CheckpointWrapper,
    adjoint_checkpoint::AdjointCheckpointWrapper,
    error::DiffsolRtError,
    initial_condition_options::{
        InitialConditionSolverOptions, InitialConditionSolverOptionsSnapshot,
    },
    linear_solver_type::LinearSolverType,
    matrix_type::MatrixType,
    ode_options::{OdeSolverOptions, OdeSolverOptionsSnapshot},
    ode_solver_type::OdeSolverType,
    scalar_type::ScalarType,
    solution_wrapper::SolutionWrapper,
    solve::Solve,
    tensor::{Tensor, TensorView},
    vjp2_checkpoint::Vjp2CheckpointWrapper,
    vjp_checkpoint::VjpCheckpointWrapper,
};

pub struct Ode {
    pub(crate) solve: Box<dyn Solve>,
    code: String,
    scalar_type: ScalarType,
    jit_backend: Option<JitBackendType>,
    linear_solver: LinearSolverType,
    ode_solver: OdeSolverType,
}

#[derive(Clone)]
pub struct OdeWrapper(Arc<Mutex<Ode>>);

// `OdeWrapper` must be `Send` and `Sync`
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<OdeWrapper>();
};

#[derive(Clone, Debug, Serialize, Deserialize)]
struct OdeWrapperSnapshot {
    code: String,
    equation: Vec<u8>,
    jit_backend: JitBackendType,
    scalar_type: ScalarType,
    matrix_type: MatrixType,
    // a snapshot from before this field has one lane
    #[serde(default = "one")]
    nbatch: usize,
    linear_solver: LinearSolverType,
    ode_solver: OdeSolverType,
    rtol: f64,
    atol: f64,
    t0: f64,
    h0: f64,
    integrate_out: bool,
    sens_rtol: Option<f64>,
    sens_atol: Option<f64>,
    out_rtol: Option<f64>,
    out_atol: Option<f64>,
    param_rtol: Option<f64>,
    param_atol: Option<f64>,
    ic_options: InitialConditionSolverOptionsSnapshot,
    ode_options: OdeSolverOptionsSnapshot,
}

fn one() -> usize {
    1
}

/// Check a new tolerance value before it is set. The value must be finite and not negative, and it
/// cannot be zero when the other tolerance of its pair (`partner`) is zero, because the error
/// weight of the solution would then be zero.
fn check_tolerance(name: &str, value: f64, partner: Option<f64>) -> Result<(), DiffsolRtError> {
    let message = if !value.is_finite() || value < 0.0 {
        format!("{name} must be finite and not negative, got {value}")
    } else if value == 0.0 && partner == Some(0.0) {
        format!("{name} cannot be zero when the matching relative or absolute tolerance is zero")
    } else {
        return Ok(());
    };
    Err(DiffsolRtError::from(diffsol::error::DiffsolError::Other(message)).named(name))
}

impl OdeWrapper {
    fn guard(&self) -> Result<std::sync::MutexGuard<'_, Ode>, DiffsolRtError> {
        self.0.lock().map_err(|_| {
            DiffsolRtError::from(diffsol::error::DiffsolError::Other(
                "Failed to acquire lock on ODE solver".to_string(),
            ))
        })
    }
}

impl OdeWrapper {
    fn snapshot(&self) -> Result<OdeWrapperSnapshot, DiffsolRtError> {
        let ode = self.guard()?;
        let jit_backend = ode.jit_backend.ok_or_else(|| {
            DiffsolRtError::from(diffsol::error::DiffsolError::Other(
                "OdeWrapper serialization is only supported for JIT-backed solvers".to_string(),
            ))
        })?;
        Ok(OdeWrapperSnapshot {
            code: ode.code.clone(),
            equation: ode.solve.serialized_diffsl()?,
            jit_backend,
            scalar_type: ode.scalar_type,
            matrix_type: ode.solve.matrix_type(),
            nbatch: ode.solve.nbatch(),
            linear_solver: ode.linear_solver,
            ode_solver: ode.ode_solver,
            rtol: ode.solve.rtol(),
            atol: ode.solve.atol(),
            t0: ode.solve.t0(),
            h0: ode.solve.h0(),
            integrate_out: ode.solve.integrate_out(),
            sens_rtol: ode.solve.sens_rtol(),
            sens_atol: ode.solve.sens_atol(),
            out_rtol: ode.solve.out_rtol(),
            out_atol: ode.solve.out_atol(),
            param_rtol: ode.solve.param_rtol(),
            param_atol: ode.solve.param_atol(),
            ic_options: InitialConditionSolverOptionsSnapshot::from_solve(ode.solve.as_ref()),
            ode_options: OdeSolverOptionsSnapshot::from_solve(ode.solve.as_ref()),
        })
    }

    pub(crate) fn build(
        code: String,
        scalar_type: ScalarType,
        solve: Box<dyn Solve>,
        jit_backend: Option<JitBackendType>,
        linear_solver: LinearSolverType,
        ode_solver: OdeSolverType,
    ) -> Result<Self, DiffsolRtError> {
        solve.check(linear_solver)?;
        Ok(OdeWrapper(Arc::new(Mutex::new(Ode {
            code,
            scalar_type,
            solve,
            jit_backend,
            linear_solver,
            ode_solver,
        }))))
    }

    fn from_snapshot(snapshot: OdeWrapperSnapshot) -> Result<Self, DiffsolRtError> {
        let solve = crate::ode_diffsl::solve_factory_from_serialized_diffsl(
            snapshot.equation.as_slice(),
            snapshot.matrix_type,
            snapshot.scalar_type,
            snapshot.nbatch,
        )?;
        let wrapper = Self::build(
            snapshot.code,
            snapshot.scalar_type,
            solve,
            Some(snapshot.jit_backend),
            snapshot.linear_solver,
            snapshot.ode_solver,
        )?;
        {
            let mut ode = wrapper.guard()?;
            ode.solve.set_rtol(snapshot.rtol);
            ode.solve.set_atol(snapshot.atol);
            ode.solve.set_t0(snapshot.t0);
            ode.solve.set_h0(snapshot.h0);
            ode.solve.set_integrate_out(snapshot.integrate_out);
            ode.solve.set_sens_rtol(snapshot.sens_rtol);
            ode.solve.set_sens_atol(snapshot.sens_atol);
            ode.solve.set_out_rtol(snapshot.out_rtol);
            ode.solve.set_out_atol(snapshot.out_atol);
            ode.solve.set_param_rtol(snapshot.param_rtol);
            ode.solve.set_param_atol(snapshot.param_atol);
            snapshot.ic_options.apply_to_solve(ode.solve.as_mut());
            snapshot.ode_options.apply_to_solve(ode.solve.as_mut());
        }
        Ok(wrapper)
    }

    /// Matrix type used in the ODE solver. This is fixed after construction.
    pub fn get_matrix_type(&self) -> Result<MatrixType, DiffsolRtError> {
        Ok(self.guard()?.solve.matrix_type())
    }

    pub fn get_nstates(&self) -> Result<usize, DiffsolRtError> {
        Ok(self.guard()?.solve.nstates())
    }

    pub fn get_nparams(&self) -> Result<usize, DiffsolRtError> {
        Ok(self.guard()?.solve.nparams())
    }

    pub fn get_nout(&self) -> Result<usize, DiffsolRtError> {
        Ok(self.guard()?.solve.nout())
    }

    /// The number of lanes (independent copies of the system) that the solver integrates
    /// together. This is fixed after construction.
    pub fn get_nbatch(&self) -> Result<usize, DiffsolRtError> {
        Ok(self.guard()?.solve.nbatch())
    }

    pub fn has_stop(&self) -> Result<bool, DiffsolRtError> {
        Ok(self.guard()?.solve.has_stop())
    }

    /// Ode solver method, default Bdf (backward differentiation formula).
    pub fn get_ode_solver(&self) -> Result<OdeSolverType, DiffsolRtError> {
        Ok(self.guard()?.ode_solver)
    }

    pub fn set_ode_solver(&self, value: OdeSolverType) -> Result<(), DiffsolRtError> {
        self.guard()?.ode_solver = value;
        Ok(())
    }

    /// Linear solver type used in the ODE solver. Set to default to use the
    /// solver's default choice, which is typically an LU solver.
    pub fn get_linear_solver(&self) -> Result<LinearSolverType, DiffsolRtError> {
        Ok(self.guard()?.linear_solver)
    }

    pub fn set_linear_solver(&self, value: LinearSolverType) -> Result<(), DiffsolRtError> {
        // one lock for the check and the change, so no other thread can come between them
        let mut guard = self.guard()?;
        guard.solve.check(value)?;
        guard.linear_solver = value;
        Ok(())
    }

    /// Relative tolerance for the solver, default 1e-6. Governs the error relative to the solution size.
    pub fn get_rtol(&self) -> Result<f64, DiffsolRtError> {
        Ok(self.guard()?.solve.rtol())
    }

    pub fn set_rtol(&self, value: f64) -> Result<(), DiffsolRtError> {
        let mut guard = self.guard()?;
        check_tolerance("rtol", value, Some(guard.solve.atol()))?;
        guard.solve.set_rtol(value);
        Ok(())
    }

    /// Absolute tolerance for the solver, default 1e-6. Governs the error as the solution goes to zero.
    pub fn get_atol(&self) -> Result<f64, DiffsolRtError> {
        Ok(self.guard()?.solve.atol())
    }

    pub fn set_atol(&self, value: f64) -> Result<(), DiffsolRtError> {
        let mut guard = self.guard()?;
        check_tolerance("atol", value, Some(guard.solve.rtol()))?;
        guard.solve.set_atol(value);
        Ok(())
    }

    /// Initial time for the ODE solve, default 0.0.
    pub fn get_t0(&self) -> Result<f64, DiffsolRtError> {
        Ok(self.guard()?.solve.t0())
    }

    pub fn set_t0(&self, value: f64) -> Result<(), DiffsolRtError> {
        self.guard()?.solve.set_t0(value);
        Ok(())
    }

    /// Initial step size for the ODE solver, default 1.0.
    pub fn get_h0(&self) -> Result<f64, DiffsolRtError> {
        Ok(self.guard()?.solve.h0())
    }

    pub fn set_h0(&self, value: f64) -> Result<(), DiffsolRtError> {
        self.guard()?.solve.set_h0(value);
        Ok(())
    }

    /// Whether to integrate output equations alongside state equations.
    pub fn get_integrate_out(&self) -> Result<bool, DiffsolRtError> {
        Ok(self.guard()?.solve.integrate_out())
    }

    pub fn set_integrate_out(&self, value: bool) -> Result<(), DiffsolRtError> {
        self.guard()?.solve.set_integrate_out(value);
        Ok(())
    }

    /// Relative tolerance for forward sensitivity or adjoint equations.
    pub fn get_sens_rtol(&self) -> Result<Option<f64>, DiffsolRtError> {
        Ok(self.guard()?.solve.sens_rtol())
    }

    pub fn set_sens_rtol(&self, value: Option<f64>) -> Result<(), DiffsolRtError> {
        let mut guard = self.guard()?;
        if let Some(value) = value {
            check_tolerance("sens_rtol", value, guard.solve.sens_atol())?;
        }
        guard.solve.set_sens_rtol(value);
        Ok(())
    }

    /// Absolute tolerance for forward sensitivity or adjoint equations.
    pub fn get_sens_atol(&self) -> Result<Option<f64>, DiffsolRtError> {
        Ok(self.guard()?.solve.sens_atol())
    }

    pub fn set_sens_atol(&self, value: Option<f64>) -> Result<(), DiffsolRtError> {
        let mut guard = self.guard()?;
        if let Some(value) = value {
            check_tolerance("sens_atol", value, guard.solve.sens_rtol())?;
        }
        guard.solve.set_sens_atol(value);
        Ok(())
    }

    /// Relative tolerance for integrated output equations.
    pub fn get_out_rtol(&self) -> Result<Option<f64>, DiffsolRtError> {
        Ok(self.guard()?.solve.out_rtol())
    }

    pub fn set_out_rtol(&self, value: Option<f64>) -> Result<(), DiffsolRtError> {
        let mut guard = self.guard()?;
        if let Some(value) = value {
            check_tolerance("out_rtol", value, guard.solve.out_atol())?;
        }
        guard.solve.set_out_rtol(value);
        Ok(())
    }

    /// Absolute tolerance for integrated output equations.
    pub fn get_out_atol(&self) -> Result<Option<f64>, DiffsolRtError> {
        Ok(self.guard()?.solve.out_atol())
    }

    pub fn set_out_atol(&self, value: Option<f64>) -> Result<(), DiffsolRtError> {
        let mut guard = self.guard()?;
        if let Some(value) = value {
            check_tolerance("out_atol", value, guard.solve.out_rtol())?;
        }
        guard.solve.set_out_atol(value);
        Ok(())
    }

    /// Relative tolerance for adjoint parameter gradient equations.
    pub fn get_param_rtol(&self) -> Result<Option<f64>, DiffsolRtError> {
        Ok(self.guard()?.solve.param_rtol())
    }

    pub fn set_param_rtol(&self, value: Option<f64>) -> Result<(), DiffsolRtError> {
        let mut guard = self.guard()?;
        if let Some(value) = value {
            check_tolerance("param_rtol", value, guard.solve.param_atol())?;
        }
        guard.solve.set_param_rtol(value);
        Ok(())
    }

    /// Absolute tolerance for adjoint parameter gradient equations.
    pub fn get_param_atol(&self) -> Result<Option<f64>, DiffsolRtError> {
        Ok(self.guard()?.solve.param_atol())
    }

    pub fn set_param_atol(&self, value: Option<f64>) -> Result<(), DiffsolRtError> {
        let mut guard = self.guard()?;
        if let Some(value) = value {
            check_tolerance("param_atol", value, guard.solve.param_rtol())?;
        }
        guard.solve.set_param_atol(value);
        Ok(())
    }

    pub fn get_code(&self) -> Result<String, DiffsolRtError> {
        Ok(self.guard()?.code.clone())
    }

    pub fn get_scalar_type(&self) -> Result<ScalarType, DiffsolRtError> {
        Ok(self.guard()?.scalar_type)
    }

    pub fn get_jit_backend(&self) -> Result<Option<JitBackendType>, DiffsolRtError> {
        Ok(self.guard()?.jit_backend)
    }

    pub fn get_ic_options(&self) -> InitialConditionSolverOptions {
        InitialConditionSolverOptions::new(self.0.clone())
    }

    pub fn get_options(&self) -> OdeSolverOptions {
        OdeSolverOptions::new(self.0.clone())
    }

    /// Get the initial condition `y0` as a `[nstates, nbatch]` array.
    ///
    /// `params` is a `[nparams, nlanes]` array, with `nlanes` equal to `nbatch` or 1. One lane
    /// of parameters is used for all the lanes. This is the same for all the functions that
    /// take `params`.
    pub fn y0(&self, params: TensorView<'_>) -> Result<Tensor, DiffsolRtError> {
        let mut self_guard = self.guard()?;
        self_guard.solve.y0(params)
    }

    /// Evaluate the right-hand side function at time `t` and state `y`.
    ///
    /// `y` is a `[nstates, nlanes]` array, with `nlanes` equal to `nbatch` or 1. The result is a
    /// `[nstates, nbatch]` array.
    pub fn rhs(
        &self,
        params: TensorView<'_>,
        t: f64,
        y: TensorView<'_>,
    ) -> Result<Tensor, DiffsolRtError> {
        let mut self_guard = self.guard()?;
        self_guard.solve.rhs(params, t, y)
    }

    /// Evaluate the right-hand side Jacobian-vector product `Jv` at time `t` and state `y`.
    ///
    /// `y` and `v` are `[nstates, nlanes]` arrays, with `nlanes` equal to `nbatch` or 1. The
    /// result is a `[nstates, nbatch]` array.
    pub fn rhs_jac_mul(
        &self,
        params: TensorView<'_>,
        t: f64,
        y: TensorView<'_>,
        v: TensorView<'_>,
    ) -> Result<Tensor, DiffsolRtError> {
        let mut self_guard = self.guard()?;
        self_guard.solve.rhs_jac_mul(params, t, y, v)
    }

    /// Using the provided state, solve the problem up to time `final_time`.
    ///
    /// The number of params must match the expected params in the diffsl code.
    /// If specified, the config can be used to override the solver method
    /// (Bdf by default) and SolverType (Lu by default) along with other solver
    /// params like `rtol`.
    ///
    /// :param params: `[nparams, nlanes]` array of solver parameters
    /// :type params: numpy.ndarray
    /// :param final_time: end time of solver
    /// :type final_time: float
    /// :return: `(ys, ts)` tuple where `ys` is a `[nout, nt, nbatch]` array of values at times
    ///     `ts` chosen by the solver
    /// :rtype: Tuple[numpy.ndarray, numpy.ndarray]
    ///
    /// Example:
    ///     >>> print(ode.solve(np.array([]), 0.5))
    #[allow(clippy::type_complexity)]
    pub fn solve(
        &self,
        params: TensorView<'_>,
        final_time: f64,
    ) -> Result<SolutionWrapper, DiffsolRtError> {
        let mut self_guard = self.guard()?;
        let linear_solver = self_guard.linear_solver;
        let method = self_guard.ode_solver;
        let solution = self_guard
            .solve
            .solve(method, linear_solver, params, final_time)?;
        Ok(SolutionWrapper::new(solution))
    }

    /// Using the provided state, solve the problem up to time
    /// `t_eval[t_eval.len()-1]`. Returns a `[nout, nt, nbatch]` array of solution values at
    /// timepoints given by `t_eval`.
    ///
    /// The number of params must match the expected params in the diffsl code.
    /// The config may be optionally specified to override solver settings.
    ///
    /// :param params: `[nparams, nlanes]` array of solver parameters
    /// :type params: numpy.ndarray
    /// :param t_eval: `[nt]` or `[nt, 1]` array of solver times
    /// :type params: numpy.ndarray
    /// :return: `[nout, nt, nbatch]` array of values at times `t_eval`
    /// :rtype: numpy.ndarray
    pub fn solve_dense(
        &self,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
    ) -> Result<SolutionWrapper, DiffsolRtError> {
        let mut self_guard = self.guard()?;
        let linear_solver = self_guard.linear_solver;
        let method = self_guard.ode_solver;
        let solution = self_guard
            .solve
            .solve_dense(method, linear_solver, params, t_eval)?;
        Ok(SolutionWrapper::new(solution))
    }

    /// Using the provided state, solve the problem up to time `t_eval[t_eval.len()-1]`.
    /// Returns a `[nout, nt, nbatch]` array of solution values at timepoints given by `t_eval`.
    /// Also returns a list of arrays of sensitivities, each `[nout, nt, nbatch]`, at the same
    /// timepoints as the solution. With no `seed` there is one array for each parameter.
    /// With a `seed` there is one array for each direction instead.
    ///
    /// `seed` is a `[nparams, nlanes]` array. `nlanes` is `ndirections * nbatch`: lane
    /// `b * ndirections + k` is direction `k` of batch lane `b`. `nlanes` can also be 1, for one
    /// direction with the same values in all the batch lanes. The seed is for this solve only.
    ///
    /// The number of params must match the expected params in the diffsl code.
    /// The config may be optionally specified to override solver settings.
    /// :param params: `[nparams, nlanes]` array of solver parameters
    /// :type params: numpy.ndarray
    /// :param t_eval: `[nt]` or `[nt, 1]` array of solver times
    /// :type params: numpy.ndarray
    /// :param seed: optional `[nparams, nlanes]` array of directions
    /// :type seed: Optional[numpy.ndarray]
    /// :return: `[nout, nt, nbatch]` array of values at times `t_eval` and a list of `[nout, nt, nbatch]` arrays of sensitivities at the same timepoints
    /// :rtype: (numpy.ndarray, List[numpy.ndarray])
    #[allow(clippy::type_complexity)]
    pub fn solve_fwd_sens(
        &self,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
    ) -> Result<SolutionWrapper, DiffsolRtError> {
        let mut self_guard = self.guard()?;
        let linear_solver = self_guard.linear_solver;
        let method = self_guard.ode_solver;
        let solution =
            self_guard
                .solve
                .solve_fwd_sens(method, linear_solver, params, t_eval, seed)?;
        Ok(SolutionWrapper::new(solution))
    }

    /// Solve the continuous adjoint problem for the integral of the model output
    /// from the initial time to `final_time`.
    ///
    /// Returns `(integral, gradient)`, where `integral` is a `[nout, nbatch]` array and
    /// `gradient` is a `[nparams, nout, nbatch]` array.
    pub fn solve_continuous_adjoint(
        &self,
        params: TensorView<'_>,
        final_time: f64,
    ) -> Result<(Tensor, Tensor), DiffsolRtError> {
        let mut self_guard = self.guard()?;
        let linear_solver = self_guard.linear_solver;
        let ode_solver = self_guard.ode_solver;
        self_guard
            .solve
            .solve_continuous_adjoint(ode_solver, linear_solver, params, final_time)
    }

    /// Solve the forward problem at `t_eval` and retain checkpoint data for a
    /// later discrete adjoint backward pass.
    pub fn solve_adjoint_fwd(
        &self,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
    ) -> Result<(SolutionWrapper, AdjointCheckpointWrapper), DiffsolRtError> {
        let mut self_guard = self.guard()?;
        let linear_solver = self_guard.linear_solver;
        let method = self_guard.ode_solver;
        let (solution, checkpoint) =
            self_guard
                .solve
                .solve_adjoint_fwd(method, linear_solver, params, t_eval)?;
        Ok((SolutionWrapper::new(solution), checkpoint))
    }

    /// Solve the discrete adjoint backward pass using a prior forward adjoint
    /// checkpoint and the gradient of a scalar objective with respect to model
    /// outputs at each saved evaluation time.
    ///
    /// `dgdu_eval` is a `[nout, nt, nlanes]` array, with `nlanes` equal to `nbatch` or 1.
    /// Returns a `[nparams, 1, nbatch]` gradient array.
    pub fn solve_adjoint_bkwd(
        &self,
        solution: &SolutionWrapper,
        checkpoint: &AdjointCheckpointWrapper,
        dgdu_eval: TensorView<'_>,
    ) -> Result<Tensor, DiffsolRtError> {
        let t_eval = solution.get_ts()?;
        let mut self_guard = self.guard()?;
        let linear_solver = self_guard.linear_solver;
        let method = self_guard.ode_solver;
        self_guard.solve.solve_adjoint_bkwd(
            method,
            linear_solver,
            checkpoint,
            t_eval.view(),
            dgdu_eval,
        )
    }

    /// Solve the forward problem at `t_eval` and keep the solver state after each step, for a
    /// later reverse-mode pass back through the steps with [Self::solve_vjp_bkwd].
    ///
    /// The reverse-mode pass differentiates the steps that the solver took
    /// ("discretise-then-optimise", see [`diffsol::StepVjp`]), with their step sizes and orders
    /// fixed. The continuous adjoint of [Self::solve_adjoint_fwd] solves the adjoint equations
    /// instead. The solution is the same as that of [Self::solve_dense].
    ///
    /// If the solve stops at a root (and the model has no reset), the last time of the solution is
    /// the stop time, and the solution can have fewer times than `t_eval`. The integration of the
    /// output is not supported.
    ///
    /// :param params: `[nparams, nlanes]` array of solver parameters
    /// :type params: numpy.ndarray
    /// :param t_eval: `[nt]` or `[nt, 1]` array of solver times
    /// :type params: numpy.ndarray
    /// :return: the solution (with a `[nout, nt, nbatch]` array of values at times `t_eval`) and
    ///     the checkpoint for the backward pass
    pub fn solve_vjp_fwd(
        &self,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
    ) -> Result<(SolutionWrapper, VjpCheckpointWrapper), DiffsolRtError> {
        let mut self_guard = self.guard()?;
        let linear_solver = self_guard.linear_solver;
        let method = self_guard.ode_solver;
        let (solution, checkpoint) =
            self_guard
                .solve
                .solve_vjp_fwd(method, linear_solver, params, t_eval)?;
        Ok((SolutionWrapper::new(solution), checkpoint))
    }

    /// Pull the gradient of a scalar objective with respect to the model outputs back through
    /// the steps of a forward pass of [Self::solve_vjp_fwd], to the parameters.
    ///
    /// `dgdu_eval` is a `[nout, nt, nlanes]` array, with column `i` the gradient with respect to
    /// the output at time `i` of the solution of the forward pass, and `nt` the number of these
    /// times. `nlanes` is `ndirections * nbatch`, for `ndirections` objectives (directions) in one
    /// backward pass: lane `b * ndirections + k` is direction `k` of batch lane `b`.
    /// `nlanes` can also be 1, for one direction with the same values in all the batch lanes.
    /// Returns a `[nparams, ndirections, nbatch]` gradient array.
    ///
    /// With `ndirections > 1`, the adjoint callbacks get `P = ndirections` (see the lanes in
    /// [crate::ode_callbacks]).
    ///
    /// The backward pass uses the method and the linear solver of the forward pass, not the
    /// current ones of this object. The checkpoint does not change, so it can be used again, for
    /// example for another objective.
    pub fn solve_vjp_bkwd(
        &self,
        checkpoint: &VjpCheckpointWrapper,
        dgdu_eval: TensorView<'_>,
    ) -> Result<Tensor, DiffsolRtError> {
        let mut self_guard = self.guard()?;
        self_guard.solve.solve_vjp_bkwd(checkpoint, dgdu_eval)
    }

    /// Solve as [Self::solve_fwd_sens], and also calculate the second-order sensitivities
    /// `d²(out)/dp² [v_k, v_l]` for pairs `(k, l)` of the sensitivity directions `v_k`. Read them
    /// with [SolutionWrapper::get_sens2]: one `[nout, nt, nbatch]` array for each pair.
    ///
    /// The directions are those of `seed` (see [Self::solve_fwd_sens]), or the parameters if there
    /// is no seed. `pairs` gives the indices of the directions of each pair. If it is `None`, the
    /// solve uses all the pairs with `k <= l`, in the order `(0, 0), (0, 1), .., (1, 1), ..`.
    ///
    /// The equations must have second derivatives: DiffSL code that `OdeWrapper::new_jit`
    /// compiled with `second_order` and the LLVM backend, or C callbacks with the `*_hess*`
    /// callbacks (see [crate::ode_callbacks]). This is also necessary for
    /// [Self::solve_adjoint2_fwd], [Self::solve_continuous_adjoint2] and [Self::solve_vjp2_fwd].
    ///
    /// If the solve stops at a root (and the model has no reset), the last column is at the stop
    /// time, and its sensitivities include the change of the stop time with the parameters.
    ///
    /// :param params: `[nparams, nlanes]` array of solver parameters
    /// :type params: numpy.ndarray
    /// :param t_eval: `[nt]` or `[nt, 1]` array of solver times
    /// :type params: numpy.ndarray
    /// :param seed: optional `[nparams, nlanes]` array of directions
    /// :type seed: Optional[numpy.ndarray]
    /// :param pairs: optional list of pairs of directions
    /// :type pairs: Optional[List[Tuple[int, int]]]
    pub fn solve_fwd_sens2(
        &self,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
        pairs: Option<&[(usize, usize)]>,
    ) -> Result<SolutionWrapper, DiffsolRtError> {
        let mut self_guard = self.guard()?;
        let linear_solver = self_guard.linear_solver;
        let method = self_guard.ode_solver;
        let solution =
            self_guard
                .solve
                .solve_fwd_sens2(method, linear_solver, params, t_eval, seed, pairs)?;
        Ok(SolutionWrapper::new(solution))
    }

    /// Solve the forward problem at `t_eval` with its sensitivities, and keep checkpoint data for
    /// a later backward pass with [Self::solve_adjoint2_bkwd], for the gradient and the
    /// Hessian-vector products of a scalar objective.
    ///
    /// `seed` gives the directions of the Hessian-vector products, as for
    /// [Self::solve_fwd_sens]. If there is no seed, the directions are the parameters, so the
    /// products are the full Hessian. The solution does not hold the sensitivities.
    ///
    /// If the solve stops at a root (and the model has no reset), the last time of the solution is
    /// the stop time.
    pub fn solve_adjoint2_fwd(
        &self,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
    ) -> Result<(SolutionWrapper, Adjoint2CheckpointWrapper), DiffsolRtError> {
        let mut self_guard = self.guard()?;
        let linear_solver = self_guard.linear_solver;
        let method = self_guard.ode_solver;
        let (solution, checkpoint) =
            self_guard
                .solve
                .solve_adjoint2_fwd(method, linear_solver, params, t_eval, seed)?;
        Ok((SolutionWrapper::new(solution), checkpoint))
    }

    /// The backward pass for a forward pass of [Self::solve_adjoint2_fwd]: the gradient of a
    /// scalar objective with respect to the parameters, and the products of its Hessian with the
    /// directions of the forward pass.
    ///
    /// The objective is a sum over the times of the solution of the forward pass (`nt` times).
    /// `dgdu_eval` is a `[nout, nt, nlanes]` array, with column `j` the gradient of the objective
    /// with respect to the output at time `j`. `d2gdu2_eval` is a `[nout, nout * nt, nlanes]`
    /// array: columns `j * nout` to `(j + 1) * nout` are the `[nout, nout]` Hessian of the
    /// objective with respect to the output at time `j`. `nlanes` is `nbatch` or 1.
    ///
    /// Returns `(gradient, products)`: a `[nparams, 1, nbatch]` array, and a
    /// `[nparams, ndirections, nbatch]` array.
    ///
    /// The backward pass uses the method and the linear solver of the forward pass, not the
    /// current ones of this object. The checkpoint does not change, so it can be used again.
    pub fn solve_adjoint2_bkwd(
        &self,
        checkpoint: &Adjoint2CheckpointWrapper,
        dgdu_eval: TensorView<'_>,
        d2gdu2_eval: TensorView<'_>,
    ) -> Result<(Tensor, Tensor), DiffsolRtError> {
        let mut self_guard = self.guard()?;
        self_guard
            .solve
            .solve_adjoint2_bkwd(checkpoint, dgdu_eval, d2gdu2_eval)
    }

    /// The forward pass of [Self::solve_adjoint2_fwd], with the same arguments, for a later
    /// second-order reverse-mode pass back through the steps with [Self::solve_vjp2_bkwd].
    ///
    /// The reverse-mode pass differentiates the steps that the solver took, as
    /// [Self::solve_vjp_bkwd] does for the gradient alone (see [`diffsol::StepVjp2`]). It is
    /// usually faster than the backward solve of [Self::solve_adjoint2_bkwd], but the checkpoint
    /// holds the solver state after each step, so it uses more memory. The integration of the
    /// output is not supported.
    pub fn solve_vjp2_fwd(
        &self,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
    ) -> Result<(SolutionWrapper, Vjp2CheckpointWrapper), DiffsolRtError> {
        let mut self_guard = self.guard()?;
        let linear_solver = self_guard.linear_solver;
        let method = self_guard.ode_solver;
        let (solution, checkpoint) =
            self_guard
                .solve
                .solve_vjp2_fwd(method, linear_solver, params, t_eval, seed)?;
        Ok((SolutionWrapper::new(solution), checkpoint))
    }

    /// The backward pass for a forward pass of [Self::solve_vjp2_fwd]: the gradient of a scalar
    /// objective, and the products of its Hessian with the directions of the forward pass. The
    /// arguments and the results are those of [Self::solve_adjoint2_bkwd].
    ///
    /// The backward pass uses the method and the linear solver of the forward pass, not the
    /// current ones of this object. The checkpoint does not change, so it can be used again.
    pub fn solve_vjp2_bkwd(
        &self,
        checkpoint: &Vjp2CheckpointWrapper,
        dgdu_eval: TensorView<'_>,
        d2gdu2_eval: TensorView<'_>,
    ) -> Result<(Tensor, Tensor), DiffsolRtError> {
        let mut self_guard = self.guard()?;
        self_guard
            .solve
            .solve_vjp2_bkwd(checkpoint, dgdu_eval, d2gdu2_eval)
    }

    /// Solve as [Self::solve_continuous_adjoint], and also calculate the products of the Hessian
    /// of the integral of each output with the directions of `seed` (or with the parameters if
    /// there is no seed, which gives the full Hessian).
    ///
    /// Returns `(integral, gradient, products)`: a `[nout, nbatch]` array, a
    /// `[nparams, nout, nbatch]` array, and one `[nparams, ndirections, nbatch]` array for each
    /// output.
    pub fn solve_continuous_adjoint2(
        &self,
        params: TensorView<'_>,
        final_time: f64,
        seed: Option<TensorView<'_>>,
    ) -> Result<(Tensor, Tensor, Vec<Tensor>), DiffsolRtError> {
        let mut self_guard = self.guard()?;
        let linear_solver = self_guard.linear_solver;
        let method = self_guard.ode_solver;
        self_guard
            .solve
            .solve_continuous_adjoint2(method, linear_solver, params, final_time, seed)
    }
}

impl Serialize for OdeWrapper {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.snapshot()
            .map_err(serde::ser::Error::custom)?
            .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for OdeWrapper {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let snapshot = OdeWrapperSnapshot::deserialize(deserializer)?;
        Self::from_snapshot(snapshot).map_err(DeError::custom)
    }
}

#[cfg(all(test, feature = "diffsl-external-f64"))]
mod tests {
    use super::*;
    use crate::linear_solver_type::LinearSolverType;
    use crate::scalar_type::ScalarType;
    use crate::test_support::{
        assert_close, assert_solution_tail, lane_f64, lane_matrix, logistic_state,
        logistic_state_dr, mass_state_deps, rhs_input_deps, rhs_state_deps, vector_tensor,
        ASSERT_TOL, LOGISTIC_X0,
    };

    fn all_ode_solvers() -> [OdeSolverType; 4] {
        [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ]
    }

    fn make_ode(matrix_type: MatrixType, ode_solver: OdeSolverType) -> OdeWrapper {
        OdeWrapper::new_external(
            rhs_state_deps(),
            rhs_input_deps(),
            mass_state_deps(),
            ScalarType::F64,
            matrix_type,
            LinearSolverType::Default,
            ode_solver,
        )
        .unwrap()
    }

    fn assert_runtime_dispatch(matrix_type: MatrixType) {
        let ode = make_ode(matrix_type, OdeSolverType::Bdf);
        assert_eq!(ode.get_matrix_type().unwrap(), matrix_type);
        assert_eq!(ode.get_nstates().unwrap(), 1);
        assert_eq!(ode.get_nparams().unwrap(), 1);
        assert_eq!(ode.get_nout().unwrap(), 1);
        assert!(ode.has_stop().unwrap());

        let y0 = ode.y0(vector_tensor(&[2.0]).view()).unwrap();
        assert_eq!(lane_f64(&y0, 0), vec![LOGISTIC_X0]);

        let rhs = ode
            .rhs(
                vector_tensor(&[2.0]).view(),
                0.0,
                vector_tensor(&[0.25]).view(),
            )
            .unwrap();
        assert_close(lane_f64(&rhs, 0)[0], 0.375, ASSERT_TOL, "rhs(0.25)");

        let rhs_jac_mul = ode
            .rhs_jac_mul(
                vector_tensor(&[2.0]).view(),
                0.0,
                vector_tensor(&[0.25]).view(),
                vector_tensor(&[3.0]).view(),
            )
            .unwrap();
        assert_close(
            lane_f64(&rhs_jac_mul, 0)[0],
            3.0,
            ASSERT_TOL,
            "rhs_jac_mul(0.25, 3.0)",
        );
    }

    fn assert_solver_dense_solution(matrix_type: MatrixType, ode_solver: OdeSolverType) {
        let ode = make_ode(matrix_type, ode_solver);
        ode.set_rtol(1e-8).unwrap();
        ode.set_atol(1e-8).unwrap();

        let t_eval = [0.25, 0.5, 1.0];
        let solution = ode
            .solve_dense(vector_tensor(&[2.0]).view(), vector_tensor(&t_eval).view())
            .unwrap();

        assert_solution_tail(&solution, &t_eval, LOGISTIC_X0, 2.0, 5e-4);
    }

    fn hybrid_root_time() -> f64 {
        0.5 * 9.0_f64.ln()
    }

    fn assert_hybrid_solution_applies_reset_after_root(ode_solver: OdeSolverType) {
        let ode = make_ode(MatrixType::NalgebraDense, ode_solver);
        ode.set_rtol(1e-8).unwrap();
        ode.set_atol(1e-8).unwrap();

        let final_time = 2.0;
        let solution = ode.solve(vector_tensor(&[2.0]).view(), final_time).unwrap();
        let ys = solution.get_ys().unwrap();
        let ys = lane_matrix(&ys, 0);
        let ts = lane_f64(&solution.get_ts().unwrap(), 0);
        let root_time = hybrid_root_time();

        assert_eq!(ys.nrows(), 1);
        assert_eq!(ys.ncols(), ts.len());
        assert!(!ts.is_empty(), "expected hybrid solve to produce output");
        assert_close(
            *ts.last().unwrap(),
            final_time,
            ASSERT_TOL,
            "hybrid final time",
        );
        assert_close(ys[(0, ys.ncols() - 1)], 1.0, 5e-4, "hybrid final value");
        assert!(
            ts.iter().any(|&t| t < root_time),
            "expected pre-root samples"
        );
        assert!(
            ts.iter().any(|&t| t > root_time),
            "expected post-root samples after reset"
        );
    }

    fn assert_hybrid_dense_solution_continues_after_reset(ode_solver: OdeSolverType) {
        let ode = make_ode(MatrixType::NalgebraDense, ode_solver);
        ode.set_rtol(1e-8).unwrap();
        ode.set_atol(1e-8).unwrap();

        let t_eval = [0.5, 1.0, 1.25, 1.5, 2.0];
        let solution = ode
            .solve_dense(vector_tensor(&[2.0]).view(), vector_tensor(&t_eval).view())
            .unwrap();
        let ys = solution.get_ys().unwrap();
        let ys = lane_matrix(&ys, 0);

        assert_eq!(ys.nrows(), 1);
        assert_eq!(ys.ncols(), t_eval.len());
        assert_close(
            ys[(0, 0)],
            logistic_state(LOGISTIC_X0, 2.0, t_eval[0]),
            5e-4,
            "hybrid dense pre-root value",
        );
        assert_close(
            ys[(0, 1)],
            logistic_state(LOGISTIC_X0, 2.0, t_eval[1]),
            5e-4,
            "hybrid dense near-root value",
        );
        for col in 2..t_eval.len() {
            assert_close(ys[(0, col)], 1.0, 5e-4, "hybrid dense post-root value");
        }
    }

    fn assert_hybrid_forward_sensitivities_complete_across_reset(ode_solver: OdeSolverType) {
        let ode = make_ode(MatrixType::NalgebraDense, ode_solver);
        ode.set_rtol(1e-8).unwrap();
        ode.set_atol(1e-8).unwrap();

        let t_eval = [0.5, 1.0, 1.25, 1.5, 2.0];
        let solution = ode
            .solve_fwd_sens(
                vector_tensor(&[2.0]).view(),
                vector_tensor(&t_eval).view(),
                None,
            )
            .unwrap();
        let ys = solution.get_ys().unwrap();
        let ys = lane_matrix(&ys, 0);
        let sens = solution.get_sens().unwrap();

        assert_eq!(ys.nrows(), 1);
        assert_eq!(ys.ncols(), t_eval.len());
        assert_eq!(sens.len(), 1);
        let sens_values = lane_matrix(&sens[0], 0);
        assert_eq!(sens_values.nrows(), 1);
        assert_eq!(sens_values.ncols(), t_eval.len());
        assert_close(
            ys[(0, 0)],
            logistic_state(LOGISTIC_X0, 2.0, t_eval[0]),
            5e-4,
            "hybrid sens pre-root value",
        );
        for col in 2..t_eval.len() {
            assert_close(ys[(0, col)], 1.0, 5e-4, "hybrid sens post-root value");
            assert!(
                sens_values[(0, col)].is_finite(),
                "expected finite post-root sensitivity at column {col}"
            );
        }
    }

    #[test]
    fn runtime_dispatch_matches_requested_matrix_type() {
        for matrix_type in [
            MatrixType::NalgebraDense,
            MatrixType::FaerDense,
            MatrixType::FaerSparse,
        ] {
            assert_runtime_dispatch(matrix_type);
        }
    }

    #[test]
    fn bdf_dense_solution_matches_logistic_solution() {
        let ode = make_ode(MatrixType::NalgebraDense, OdeSolverType::Bdf);
        ode.set_rtol(1e-8).unwrap();
        ode.set_atol(1e-8).unwrap();

        let t_eval = [0.25, 0.5, 1.0];
        let solution = ode
            .solve_dense(vector_tensor(&[2.0]).view(), vector_tensor(&t_eval).view())
            .unwrap();

        assert_solution_tail(&solution, &t_eval, LOGISTIC_X0, 2.0, 5e-4);
    }

    #[test]
    fn esdirk34_dense_solution_matches_logistic_solution() {
        assert_solver_dense_solution(MatrixType::FaerDense, OdeSolverType::Esdirk34);
    }

    #[test]
    fn tr_bdf2_sparse_solution_matches_logistic_solution() {
        assert_solver_dense_solution(MatrixType::FaerSparse, OdeSolverType::TrBdf2);
    }

    #[test]
    fn tsit45_dense_solution_matches_logistic_solution() {
        assert_solver_dense_solution(MatrixType::NalgebraDense, OdeSolverType::Tsit45);
    }

    #[test]
    fn bdf_forward_sensitivities_match_logistic_derivative() {
        let ode = make_ode(MatrixType::NalgebraDense, OdeSolverType::Bdf);
        ode.set_rtol(1e-8).unwrap();
        ode.set_atol(1e-8).unwrap();
        ode.set_sens_rtol(Some(1e-6)).unwrap();
        ode.set_sens_atol(Some(1e-6)).unwrap();

        let t_eval = [0.25, 0.5, 1.0];
        let solution = ode
            .solve_fwd_sens(
                vector_tensor(&[2.0]).view(),
                vector_tensor(&t_eval).view(),
                None,
            )
            .unwrap();

        assert_solution_tail(&solution, &t_eval, LOGISTIC_X0, 2.0, 5e-4);
        let sens = solution.get_sens().unwrap();
        assert_eq!(sens.len(), 1);
        let sens_values = lane_matrix(&sens[0], 0);
        assert_eq!(sens_values.nrows(), 1);
        assert_eq!(sens_values.ncols(), t_eval.len());
        for (i, &t) in t_eval.iter().enumerate() {
            assert_close(
                sens_values[(0, i)],
                logistic_state_dr(LOGISTIC_X0, 2.0, t),
                ASSERT_TOL,
                &format!("sensitivity[{i}]"),
            );
        }
    }

    #[test]
    fn hybrid_solution_applies_reset_after_root_for_all_solvers() {
        for ode_solver in all_ode_solvers() {
            assert_hybrid_solution_applies_reset_after_root(ode_solver);
        }
    }

    #[test]
    fn hybrid_dense_solution_continues_after_reset_for_all_solvers() {
        for ode_solver in all_ode_solvers() {
            assert_hybrid_dense_solution_continues_after_reset(ode_solver);
        }
    }

    #[test]
    fn hybrid_forward_sensitivities_complete_across_reset_for_all_solvers() {
        for ode_solver in all_ode_solvers() {
            assert_hybrid_forward_sensitivities_complete_across_reset(ode_solver);
        }
    }
}

#[cfg(all(test, feature = "diffsl-external-dynamic"))]
mod dynamic_tests {
    use crate::linear_solver_type::LinearSolverType;
    use crate::scalar_type::ScalarType;
    use crate::test_support::{
        assert_close, assert_solution_tail, external_dynamic_fixture_path, lane_f64,
        mass_state_deps, rhs_input_deps, rhs_state_deps, vector_tensor, ASSERT_TOL, LOGISTIC_X0,
    };

    use super::*;

    fn make_ode(matrix_type: MatrixType, ode_solver: OdeSolverType) -> OdeWrapper {
        OdeWrapper::new_external_dynamic(
            external_dynamic_fixture_path(),
            rhs_state_deps(),
            rhs_input_deps(),
            mass_state_deps(),
            ScalarType::F64,
            matrix_type,
            LinearSolverType::Default,
            ode_solver,
        )
        .unwrap()
    }

    #[test]
    fn tolerance_setters_reject_invalid_values() {
        let ode = make_ode(MatrixType::NalgebraDense, OdeSolverType::Bdf);
        ode.set_rtol(1e-6).unwrap();
        ode.set_atol(1e-6).unwrap();

        for bad in [f64::NAN, f64::INFINITY, -1.0] {
            assert!(ode.set_rtol(bad).is_err(), "rtol {bad} must be rejected");
            assert!(ode.set_atol(bad).is_err(), "atol {bad} must be rejected");
            assert!(ode.set_sens_rtol(Some(bad)).is_err());
            assert!(ode.set_sens_atol(Some(bad)).is_err());
            assert!(ode.set_out_rtol(Some(bad)).is_err());
            assert!(ode.set_out_atol(Some(bad)).is_err());
            assert!(ode.set_param_rtol(Some(bad)).is_err());
            assert!(ode.set_param_atol(Some(bad)).is_err());
        }
        // a rejected value does not change the tolerance
        assert_eq!(ode.get_rtol().unwrap(), 1e-6);
        assert_eq!(ode.get_atol().unwrap(), 1e-6);

        // one tolerance of a pair can be zero, but not both
        ode.set_rtol(0.0).unwrap();
        let err = ode.set_atol(0.0).unwrap_err();
        assert!(err.to_string().contains("atol"), "{err}");
        assert_eq!(ode.get_atol().unwrap(), 1e-6);
        ode.set_rtol(1e-6).unwrap();
        ode.set_atol(0.0).unwrap();
        assert!(ode.set_rtol(0.0).is_err());

        ode.set_sens_atol(Some(1e-6)).unwrap();
        ode.set_sens_rtol(Some(0.0)).unwrap();
        assert!(ode.set_sens_atol(Some(0.0)).is_err());
        assert_eq!(ode.get_sens_atol().unwrap(), Some(1e-6));
        // with no relative tolerance there is no pair to check
        ode.set_sens_rtol(None).unwrap();
        ode.set_sens_atol(Some(0.0)).unwrap();
    }

    #[test]
    fn runtime_dispatch_matches_requested_matrix_type() {
        for matrix_type in [
            MatrixType::NalgebraDense,
            MatrixType::FaerDense,
            MatrixType::FaerSparse,
        ] {
            let ode = make_ode(matrix_type, OdeSolverType::Bdf);
            assert_eq!(ode.get_matrix_type().unwrap(), matrix_type);
            assert_eq!(ode.get_code().unwrap(), "");
            assert_eq!(ode.get_jit_backend().unwrap(), None);
            assert_eq!(ode.get_nstates().unwrap(), 1);
            assert_eq!(ode.get_nparams().unwrap(), 1);
            assert_eq!(ode.get_nout().unwrap(), 1);
            assert!(ode.has_stop().unwrap());

            let y0 = ode.y0(vector_tensor(&[2.0]).view()).unwrap();
            assert_eq!(lane_f64(&y0, 0), vec![LOGISTIC_X0]);

            let rhs = ode
                .rhs(
                    vector_tensor(&[2.0]).view(),
                    0.0,
                    vector_tensor(&[0.25]).view(),
                )
                .unwrap();
            assert_close(lane_f64(&rhs, 0)[0], 0.375, ASSERT_TOL, "rhs(0.25)");

            let rhs_jac_mul = ode
                .rhs_jac_mul(
                    vector_tensor(&[2.0]).view(),
                    0.0,
                    vector_tensor(&[0.25]).view(),
                    vector_tensor(&[3.0]).view(),
                )
                .unwrap();
            assert_close(
                lane_f64(&rhs_jac_mul, 0)[0],
                3.0,
                ASSERT_TOL,
                "rhs_jac_mul(0.25, 3.0)",
            );
        }
    }

    #[test]
    fn dense_solution_matches_logistic_solution() {
        let ode = make_ode(MatrixType::NalgebraDense, OdeSolverType::Bdf);
        ode.set_rtol(1e-8).unwrap();
        ode.set_atol(1e-8).unwrap();

        let t_eval = [0.25, 0.5, 1.0];
        let solution = ode
            .solve_dense(vector_tensor(&[2.0]).view(), vector_tensor(&t_eval).view())
            .unwrap();

        assert_solution_tail(&solution, &t_eval, LOGISTIC_X0, 2.0, 5e-4);
    }

    #[test]
    fn non_jit_serialization_is_rejected() {
        let ode = make_ode(MatrixType::NalgebraDense, OdeSolverType::Bdf);
        let err = serde_json::to_string(&ode).unwrap_err().to_string();
        assert!(err.contains("JIT-backed"));
    }
}
