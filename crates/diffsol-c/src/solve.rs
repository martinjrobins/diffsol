// Delegate solver types selected at runtime in Host to concrete solver types
// in Rust.

use std::sync::Arc;

use crate::adjoint2_checkpoint::Adjoint2CheckpointWrapper;
use crate::adjoint_checkpoint::AdjointCheckpointWrapper;
use crate::checkpoint::{Checkpoint, SharedCheckpoint};
use crate::error::DiffsolRtError;
use crate::scalar_type::Scalar;
use crate::tensor::{host_values, FromTensor, Tensor, TensorLayout, TensorView, ToTensor};
use crate::vjp2_checkpoint::Vjp2CheckpointWrapper;
use crate::vjp_checkpoint::VjpCheckpointWrapper;
use crate::{
    generate_ic_option_accessors, generate_ode_option_accessors, generate_option_accessors,
    option_value_from_store, option_value_to_store,
};
use crate::{generate_trait_ic_option_accessors, generate_trait_ode_option_accessors};
use diffsol::OdeBuilder;
use diffsol::{
    error::DiffsolError,
    matrix::{Matrix, MatrixRef},
    ConstantOp, Context, DefaultDenseMatrix, DefaultSolver, NonLinearOp, NonLinearOpJacobian,
    OdeEquations, OdeEquationsImplicitSecondOrderAdjoint, OdeSolverProblem, Vector, VectorRef,
    VectorView,
};
use num_traits::{FromPrimitive, ToPrimitive}; // for from_f64 and to_f64
use paste::paste;

use crate::solve_eqn::{EqnRequirement, SolveEqn};
use crate::{
    linear_solver_type::LinearSolverType, matrix_type::MatrixType, ode_solver_type::OdeSolverType,
    ode_solver_type2,
};
use crate::{
    matrix_type::MatrixKind,
    valid_linear_solver::{validate_linear_solver, KluValidator, LuValidator},
};

// Each matrix type implements PySolve as bridge between diffsol and Host

use crate::solution::Solution;
pub(crate) type SolveResult = Result<Arc<dyn Solution>, DiffsolRtError>;

pub(crate) trait Solve: Send {
    fn matrix_type(&self) -> MatrixType;
    fn nstates(&self) -> usize;
    fn nparams(&self) -> usize;
    fn nout(&self) -> usize;
    fn has_stop(&self) -> bool;
    /// The number of lanes (independent copies of the system) that the solver integrates
    /// together.
    fn nbatch(&self) -> usize;

    fn rhs(
        &mut self,
        params: TensorView<'_>,
        t: f64,
        y: TensorView<'_>,
    ) -> Result<Tensor, DiffsolRtError>;

    fn rhs_jac_mul(
        &mut self,
        params: TensorView<'_>,
        t: f64,
        y: TensorView<'_>,
        v: TensorView<'_>,
    ) -> Result<Tensor, DiffsolRtError>;

    fn y0(&mut self, params: TensorView<'_>) -> Result<Tensor, DiffsolRtError>;

    fn check(&self, linear_solver: LinearSolverType) -> Result<(), DiffsolRtError>;
    fn set_rtol(&mut self, rtol: f64);
    fn rtol(&self) -> f64;
    fn set_atol(&mut self, atol: f64);
    fn atol(&self) -> f64;
    fn set_t0(&mut self, t0: f64);
    fn t0(&self) -> f64;
    fn set_h0(&mut self, h0: f64);
    fn h0(&self) -> f64;
    fn set_integrate_out(&mut self, integrate_out: bool);
    fn integrate_out(&self) -> bool;
    fn set_sens_rtol(&mut self, sens_rtol: Option<f64>);
    fn sens_rtol(&self) -> Option<f64>;
    fn set_sens_atol(&mut self, sens_atol: Option<f64>);
    fn sens_atol(&self) -> Option<f64>;
    fn set_out_rtol(&mut self, out_rtol: Option<f64>);
    fn out_rtol(&self) -> Option<f64>;
    fn set_out_atol(&mut self, out_atol: Option<f64>);
    fn out_atol(&self) -> Option<f64>;
    fn set_param_rtol(&mut self, param_rtol: Option<f64>);
    fn param_rtol(&self) -> Option<f64>;
    fn set_param_atol(&mut self, param_atol: Option<f64>);
    fn param_atol(&self) -> Option<f64>;
    fn serialized_diffsl(&self) -> Result<Vec<u8>, DiffsolRtError>;

    // New API: solution object support
    fn solve(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        final_time: f64,
    ) -> SolveResult;

    fn solve_dense(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
    ) -> SolveResult;

    fn solve_fwd_sens(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
    ) -> SolveResult;

    fn solve_continuous_adjoint(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        final_time: f64,
    ) -> Result<(Tensor, Tensor), DiffsolRtError>;

    fn solve_adjoint_fwd(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
    ) -> Result<(Arc<dyn Solution>, AdjointCheckpointWrapper), DiffsolRtError>;

    fn solve_adjoint_bkwd(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        checkpoint: &AdjointCheckpointWrapper,
        t_eval: TensorView<'_>,
        dgdu_eval: TensorView<'_>,
    ) -> Result<Tensor, DiffsolRtError>;

    fn solve_vjp_fwd(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
    ) -> Result<(Arc<dyn Solution>, VjpCheckpointWrapper), DiffsolRtError>;

    fn solve_vjp_bkwd(
        &mut self,
        checkpoint: &VjpCheckpointWrapper,
        dgdu_eval: TensorView<'_>,
    ) -> Result<Tensor, DiffsolRtError>;

    fn solve_fwd_sens2(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
        pairs: Option<&[(usize, usize)]>,
    ) -> SolveResult;

    fn solve_adjoint2_fwd(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
    ) -> Result<(Arc<dyn Solution>, Adjoint2CheckpointWrapper), DiffsolRtError>;

    fn solve_adjoint2_bkwd(
        &mut self,
        checkpoint: &Adjoint2CheckpointWrapper,
        dgdu_eval: TensorView<'_>,
        d2gdu2_eval: TensorView<'_>,
    ) -> Result<(Tensor, Tensor), DiffsolRtError>;

    fn solve_vjp2_fwd(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
    ) -> Result<(Arc<dyn Solution>, Vjp2CheckpointWrapper), DiffsolRtError>;

    fn solve_vjp2_bkwd(
        &mut self,
        checkpoint: &Vjp2CheckpointWrapper,
        dgdu_eval: TensorView<'_>,
        d2gdu2_eval: TensorView<'_>,
    ) -> Result<(Tensor, Tensor), DiffsolRtError>;

    fn solve_continuous_adjoint2(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        final_time: f64,
        seed: Option<TensorView<'_>>,
    ) -> Result<(Tensor, Tensor, Vec<Tensor>), DiffsolRtError>;

    generate_trait_ic_option_accessors! {
        use_linesearch: bool,
        max_linesearch_iterations: usize,
        max_newton_iterations: usize,
        max_linear_solver_setups: usize,
        step_reduction_factor: f64,
        armijo_constant: f64
    }
    generate_trait_ode_option_accessors! {
        max_number_timesteps: usize,
        max_nonlinear_solver_iterations: usize,
        max_error_test_failures: usize,
        max_nonlinear_solver_failures: usize,
        min_timestep: f64,
        update_jacobian_after_steps: usize,
        update_rhs_jacobian_after_steps: usize,
        threshold_to_update_jacobian: f64,
        threshold_to_update_rhs_jacobian: f64,
        derivative_solve_tolerance: f64,
        derivative_solve_max_iter: usize
    }
}
pub(crate) struct GenericSolve<M, Eqn>
where
    M: Matrix<T: Scalar>,
    M::V: Vector,
    Eqn: OdeEquations<M = M, T = M::T, V = M::V, C = M::C>,
{
    pub(crate) problem: OdeSolverProblem<Eqn>,
}

/// Read the times `t_eval` (in host or device memory) as `T` values. All the lanes use the same
/// times, so `t_eval` is a 1D `[nt]` array, or a 2D `[nt, 1]` array with one lane.
fn read_times<T: Scalar>(times: TensorView<'_>) -> Result<Vec<T>, DiffsolRtError> {
    match times.shape() {
        [_] | [_, 1] => host_values(times).map_err(|e| e.named("t_eval")),
        shape => {
            let message = format!("Expected an [nt] or an [nt, 1] array, got the shape {shape:?}");
            Err(DiffsolRtError::from(DiffsolError::Other(message)).named("t_eval"))
        }
    }
}

/// The first value of lane 0 of a tolerance vector, or `None` if it has no values.
///
/// This API sets all values of a tolerance vector to one value, in all lanes, so the first
/// value is the value that was set.
fn first_lane_value<V: Vector<T: Scalar>>(v: &V) -> Option<f64> {
    (v.len() > 0).then(|| v.get_batch(0).get_index(0).to_f64().unwrap())
}

impl<M, Eqn> GenericSolve<M, Eqn>
where
    M: Matrix<T: Scalar>,
    M::V: Vector + DefaultDenseMatrix,
    Eqn: OdeEquations<M = M, T = M::T, V = M::V, C = M::C> + SolveEqn,
{
    pub(crate) fn from_eqn(eqn: Eqn) -> Result<Self, DiffsolRtError> {
        // the builder needs one block of parameters for each lane
        let ctx = eqn.context().clone();
        let default_p = vec![0.0; eqn.nparams() * ctx.nbatch()];
        let problem = OdeBuilder::<M>::new()
            .context(ctx)
            .p(default_p)
            .build_from_eqn(eqn)?;
        Ok(GenericSolve { problem })
    }

    /// Finish a solve with `result`.
    ///
    /// If the solve succeeded, discard the errors that the equations recorded. The solver
    /// recovered from them, for example by rejecting a step.
    ///
    /// If the solve failed, return the error of the solver. If the equations recorded an error
    /// during the solve, add it to the message. It is often the cause of the failure, but it can
    /// also be an earlier failure that the solver recovered from.
    fn finish<R, E: Into<DiffsolRtError>>(
        &self,
        result: Result<R, E>,
    ) -> Result<R, DiffsolRtError> {
        let recorded = self.problem.eqn.take_error();
        result.map_err(|err| {
            let err = err.into();
            match recorded {
                Some(recorded) => DiffsolError::Other(format!(
                    "{err} (a callback failed during the solve: {recorded})"
                ))
                .into(),
                None => err,
            }
        })
    }

    /// Convert `tensor` (the argument `name`) to a diffsol value with the lanes of the problem.
    /// Each lane must have the shape `lane_shape`. The errors start with `name`.
    fn read_input<T: FromTensor<Context = M::C>>(
        &self,
        tensor: TensorView<'_>,
        lane_shape: &[usize],
        name: &str,
    ) -> Result<T, DiffsolRtError> {
        self.read_input_with_context(tensor, self.problem.context(), lane_shape, name)
    }

    /// As [Self::read_input], but with the lanes of `ctx`.
    fn read_input_with_context<T: FromTensor<Context = M::C>>(
        &self,
        tensor: TensorView<'_>,
        ctx: &M::C,
        lane_shape: &[usize],
        name: &str,
    ) -> Result<T, DiffsolRtError> {
        // the conversion checks the number of axes and the number of lanes
        let value = T::from_tensor(tensor, ctx).map_err(|e| e.named(name))?;
        // the last axis is the lane axis
        let got = &tensor.shape()[..tensor.shape().len() - 1];
        if got != lane_shape {
            let message = match (lane_shape, got) {
                ([n], [m]) => format!("Expected {n} values in each lane, got {m}"),
                ([r, c], [gr, gc]) => format!(
                    "Expected {r} rows and {c} columns in each lane, got {gr} rows and {gc} columns"
                ),
                _ => format!("Expected the shape {lane_shape:?} in each lane, got {got:?}"),
            };
            return Err(DiffsolRtError::from(DiffsolError::Other(message)).named(name));
        }
        Ok(value)
    }

    /// As [Self::read_input], but for one or more directions in each batch lane.
    ///
    /// `tensor` has `nbatch * ndirections` lanes, lane `b * ndirections + k` for direction `k` of
    /// batch lane `b`, or 1 lane for one direction with the same values in all the batch lanes.
    fn read_directions<T: FromTensor<Context = M::C>>(
        &self,
        tensor: TensorView<'_>,
        lane_shape: &[usize],
        name: &str,
    ) -> Result<T, DiffsolRtError> {
        let nbatch = self.problem.context().nbatch();
        let nlanes = tensor.shape().last().copied().unwrap_or(0);
        if nlanes == 1 || nlanes == nbatch {
            // the problem context reads (or broadcasts) these lanes
            return self.read_input(tensor, lane_shape, name);
        }
        if nlanes == 0 || !nlanes.is_multiple_of(nbatch) {
            return Err(DiffsolRtError::from(DiffsolError::Other(format!(
                "Expected 1 lane or a multiple of {nbatch} lanes (nbatch * ndirections), got {nlanes}"
            )))
            .named(name));
        }
        let ctx = self
            .problem
            .context()
            .clone_with_nbatch(nlanes)
            .map_err(DiffsolError::from)?;
        self.read_input_with_context(tensor, &ctx, lane_shape, name)
    }

    /// Convert an adjoint gradient to a Tensor with the shape `[nparams, nchannels, nbatch]`.
    ///
    /// The gradient has one lane for each (batch lane, output channel) pair, with lane
    /// `b * nchannels + j` for batch lane `b` and channel `j`.
    fn gradient_to_tensor(&self, gradient: M::V) -> Tensor
    where
        M::V: ToTensor,
    {
        // `[nparams, nbatch * nchannels]`, with the lane axis split into `[nchannels, nbatch]`
        let tensor = gradient.to_tensor();
        let nbatch = self.problem.context().nbatch();
        let nchannels = tensor.shape()[1] / nbatch;
        let shape = [tensor.shape()[0], nchannels, nbatch];
        let strides = [
            tensor.strides()[0],
            tensor.strides()[1],
            nchannels * tensor.strides()[1],
        ];
        tensor.with_layout(&shape, &strides)
    }

    /// Read the optional directions `seed` of a sensitivity or a second-order adjoint solve, see
    /// [OdeSolverProblem::sens_seed].
    fn read_seed(&self, seed: Option<TensorView<'_>>) -> Result<Option<M::V>, DiffsolRtError>
    where
        M::V: FromTensor<Context = M::C>,
    {
        let nparams = self.problem.eqn.nparams();
        seed.map(|seed| self.read_directions(seed, &[nparams], "seed"))
            .transpose()
    }

    /// Run `solve` with the directions `seed` (see [Self::read_seed]) in the problem. They are for
    /// this solve only.
    fn solve_with_seed<R>(
        &mut self,
        seed: Option<TensorView<'_>>,
        solve: impl FnOnce(&mut OdeSolverProblem<Eqn>) -> Result<R, DiffsolError>,
    ) -> Result<R, DiffsolRtError>
    where
        M::V: FromTensor<Context = M::C>,
    {
        self.problem.sens_seed = self.read_seed(seed)?;
        let result = solve(&mut self.problem);
        self.problem.sens_seed = None;
        self.finish(result)
    }

    /// The reverse-mode solves cannot integrate the output.
    fn check_no_integrate_out(&self) -> Result<(), DiffsolRtError> {
        if self.problem.integrate_out {
            return Err(DiffsolError::Other(
                "A VJP solve does not support integrating the output".to_string(),
            )
            .into());
        }
        Ok(())
    }

    /// Return the error recorded by the equations during the last evaluation, if any.
    fn take_eqn_error(&self) -> Result<(), DiffsolRtError> {
        match self.problem.eqn.take_error() {
            Some(message) => Err(DiffsolError::Other(message).into()),
            None => Ok(()),
        }
    }

    pub(crate) fn setup_problem(&mut self, params: TensorView<'_>) -> Result<(), DiffsolRtError>
    where
        M::V: FromTensor<Context = M::C>,
    {
        self.reset_eval_state();
        let nparams = self.problem.eqn.nparams();
        let params = self.read_input(params, &[nparams], "params")?;
        // a single lane of parameters broadcasts to all the lanes of the problem
        self.problem.eqn.set_params(&params);
        Ok(())
    }

    /// Discard any error left over from an earlier evaluation, and reset the model index to 0
    /// for hybrid solves.
    fn reset_eval_state(&mut self) {
        let _ = self.problem.eqn.take_error();
        self.problem.eqn.set_model_index(0);
    }
}

impl<M, Eqn> GenericSolve<M, Eqn>
where
    M: Matrix<T: Scalar> + DefaultSolver,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C> + SolveEqn,
    <M::V as DefaultDenseMatrix>::M: TensorLayout + FromTensor<Context = M::C>,
    M::V: TensorLayout + FromTensor<Context = M::C> + DefaultDenseMatrix + Send + Sync + 'static,
    <M::V as DefaultDenseMatrix>::M: Send + Sync,
{
    /// The forward pass of a second-order adjoint: run `solve(problem, t_eval)` with the parameters
    /// and the seed. The checkpoint keeps the seed for the backward pass.
    #[allow(clippy::type_complexity)]
    fn fwd2(
        &mut self,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
        solve: impl FnOnce(
            &mut OdeSolverProblem<Eqn>,
            &[M::T],
        ) -> Result<(diffsol::Solution<M::V>, Checkpoint), DiffsolError>,
    ) -> Result<(Arc<dyn Solution>, SharedCheckpoint), DiffsolRtError> {
        self.setup_problem(params)?;
        let t_eval: Vec<M::T> = read_times(t_eval)?;
        let (soln, checkpoint) = self.solve_with_seed(seed, |problem| solve(problem, &t_eval))?;
        Ok((Arc::new(soln), SharedCheckpoint::new(checkpoint)))
    }

    /// The backward pass of a second-order adjoint: run `solve(problem, checkpoint, dgdu_eval,
    /// d2gdu2_eval)`, which sets the parameters and the seed that the checkpoint holds.
    fn bkwd2(
        &mut self,
        checkpoint: &Checkpoint,
        dgdu_eval: TensorView<'_>,
        d2gdu2_eval: TensorView<'_>,
        solve: impl FnOnce(
            &mut OdeSolverProblem<Eqn>,
            &Checkpoint,
            &<M::V as DefaultDenseMatrix>::M,
            &<M::V as DefaultDenseMatrix>::M,
        ) -> Result<(M::V, M::V), DiffsolError>,
    ) -> Result<(Tensor, Tensor), DiffsolRtError> {
        self.reset_eval_state();

        let (nout, nt) = (self.problem.eqn.nout(), checkpoint.nt());
        let dgdu_eval = self.read_input(dgdu_eval, &[nout, nt], "dgdu_eval")?;
        let d2gdu2_eval = self.read_input(d2gdu2_eval, &[nout, nout * nt], "d2gdu2_eval")?;
        let result = solve(&mut self.problem, checkpoint, &dgdu_eval, &d2gdu2_eval);
        let (gradient, products) = self.finish(result)?;
        // there is one loss, so the lanes of the products are the directions
        Ok((
            self.gradient_to_tensor(gradient),
            self.gradient_to_tensor(products),
        ))
    }
}

impl<M, Eqn> Solve for GenericSolve<M, Eqn>
where
    M: Matrix<T: Scalar + ToPrimitive>
        + DefaultSolver
        + LuValidator<M>
        + KluValidator<M>
        + MatrixKind,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C>
        + SolveEqn
        + Send
        + 'static,
    <M::V as DefaultDenseMatrix>::M: TensorLayout + FromTensor<Context = M::C>,
    M::V: TensorLayout + FromTensor<Context = M::C>,
    M::V: DefaultDenseMatrix + Send + Sync + 'static,
    <M::V as DefaultDenseMatrix>::M: Send + Sync,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    fn matrix_type(&self) -> MatrixType {
        M::matrix_type(self.problem.context())
    }

    fn nstates(&self) -> usize {
        self.problem.eqn.nstates()
    }

    fn nparams(&self) -> usize {
        self.problem.eqn.nparams()
    }

    fn nout(&self) -> usize {
        self.problem.eqn.nout()
    }

    fn has_stop(&self) -> bool {
        self.problem.eqn.root().is_some()
    }

    fn nbatch(&self) -> usize {
        self.problem.context().nbatch()
    }

    fn check(&self, linear_solver: LinearSolverType) -> Result<(), DiffsolRtError> {
        validate_linear_solver::<M>(self.problem.context(), linear_solver)
    }

    fn set_atol(&mut self, atol: f64) {
        self.problem.atol.fill(M::T::from_f64(atol).unwrap());
    }

    fn atol(&self) -> f64 {
        first_lane_value(&self.problem.atol).expect("atol has no values")
    }

    fn serialized_diffsl(&self) -> Result<Vec<u8>, DiffsolRtError> {
        self.problem.eqn.serialized()
    }

    fn set_rtol(&mut self, rtol: f64) {
        self.problem.rtol = M::T::from_f64(rtol).unwrap();
    }

    fn rtol(&self) -> f64 {
        self.problem.rtol.to_f64().unwrap()
    }

    fn set_t0(&mut self, t0: f64) {
        self.problem.t0 = M::T::from_f64(t0).unwrap();
    }

    fn t0(&self) -> f64 {
        self.problem.t0.to_f64().unwrap()
    }

    fn set_h0(&mut self, h0: f64) {
        self.problem.h0 = M::T::from_f64(h0).unwrap();
    }

    fn h0(&self) -> f64 {
        self.problem.h0.to_f64().unwrap()
    }

    fn set_integrate_out(&mut self, integrate_out: bool) {
        self.problem.integrate_out = integrate_out;
    }

    fn integrate_out(&self) -> bool {
        self.problem.integrate_out
    }

    fn set_sens_rtol(&mut self, sens_rtol: Option<f64>) {
        self.problem.sens_rtol = sens_rtol.map(|value| M::T::from_f64(value).unwrap());
    }

    fn sens_rtol(&self) -> Option<f64> {
        self.problem.sens_rtol.map(|value| value.to_f64().unwrap())
    }

    fn set_sens_atol(&mut self, sens_atol: Option<f64>) {
        // one lane applies to every batch lane and sensitivity direction, so the tolerance does
        // not depend on the number of directions of a solve
        self.problem.sens_atol = sens_atol.map(|value| {
            let ctx = self
                .problem
                .context()
                .clone_with_nbatch(1)
                .expect("failed to create a context with one lane");
            M::V::from_element(
                self.problem.eqn.nstates(),
                M::T::from_f64(value).unwrap(),
                ctx,
            )
        });
    }

    fn sens_atol(&self) -> Option<f64> {
        self.problem.sens_atol.as_ref().and_then(first_lane_value)
    }

    fn set_out_rtol(&mut self, out_rtol: Option<f64>) {
        self.problem.out_rtol = out_rtol.map(|value| M::T::from_f64(value).unwrap());
    }

    fn out_rtol(&self) -> Option<f64> {
        self.problem.out_rtol.map(|value| value.to_f64().unwrap())
    }

    fn set_out_atol(&mut self, out_atol: Option<f64>) {
        self.problem.out_atol = out_atol.map(|value| {
            let len = if self.problem.eqn.out().is_some() {
                self.problem.eqn.nout()
            } else {
                self.problem.eqn.nstates()
            };
            M::V::from_element(
                len,
                M::T::from_f64(value).unwrap(),
                self.problem.context().clone(),
            )
        });
    }

    fn out_atol(&self) -> Option<f64> {
        self.problem.out_atol.as_ref().and_then(first_lane_value)
    }

    fn set_param_rtol(&mut self, param_rtol: Option<f64>) {
        self.problem.param_rtol = param_rtol.map(|value| M::T::from_f64(value).unwrap());
    }

    fn param_rtol(&self) -> Option<f64> {
        self.problem.param_rtol.map(|value| value.to_f64().unwrap())
    }

    fn set_param_atol(&mut self, param_atol: Option<f64>) {
        self.problem.param_atol = param_atol.map(|value| {
            M::V::from_element(
                self.problem.eqn.nparams(),
                M::T::from_f64(value).unwrap(),
                self.problem.context().clone(),
            )
        });
    }

    fn param_atol(&self) -> Option<f64> {
        self.problem.param_atol.as_ref().and_then(first_lane_value)
    }

    generate_ic_option_accessors! {
        use_linesearch: bool,
        max_linesearch_iterations: usize,
        max_newton_iterations: usize,
        max_linear_solver_setups: usize,
        step_reduction_factor: f64,
        armijo_constant: f64
    }

    generate_ode_option_accessors! {
        max_number_timesteps: usize,
        max_nonlinear_solver_iterations: usize,
        max_error_test_failures: usize,
        max_nonlinear_solver_failures: usize,
        min_timestep: f64,
        update_jacobian_after_steps: usize,
        update_rhs_jacobian_after_steps: usize,
        threshold_to_update_jacobian: f64,
        threshold_to_update_rhs_jacobian: f64,
        derivative_solve_tolerance: f64,
        derivative_solve_max_iter: usize
    }

    fn y0(&mut self, params: TensorView<'_>) -> Result<Tensor, DiffsolRtError> {
        self.setup_problem(params)?;
        let n = self.problem.eqn.nstates();
        let mut y0 = M::V::zeros(n, self.problem.context().clone());
        let t0 = self.problem.t0;
        self.problem.eqn.init().call_inplace(t0, &mut y0);
        self.take_eqn_error()?;
        Ok(y0.to_tensor())
    }

    fn rhs(
        &mut self,
        params: TensorView<'_>,
        t: f64,
        y: TensorView<'_>,
    ) -> Result<Tensor, DiffsolRtError> {
        let n = self.problem.eqn.nstates();
        let y = self.read_input(y, &[n], "y")?;
        self.setup_problem(params)?;
        let mut dydt = M::V::zeros(n, self.problem.context().clone());
        self.problem
            .eqn
            .rhs()
            .call_inplace(&y, M::T::from_f64(t).unwrap(), &mut dydt);
        self.take_eqn_error()?;
        Ok(dydt.to_tensor())
    }

    fn rhs_jac_mul(
        &mut self,
        params: TensorView<'_>,
        t: f64,
        y: TensorView<'_>,
        v: TensorView<'_>,
    ) -> Result<Tensor, DiffsolRtError> {
        let n = self.problem.eqn.nstates();
        let y = self.read_input(y, &[n], "y")?;
        let v = self.read_input(v, &[n], "v")?;
        self.setup_problem(params)?;
        let mut dydt = M::V::zeros(n, self.problem.context().clone());
        self.problem
            .eqn
            .rhs()
            .jac_mul_inplace(&y, M::T::from_f64(t).unwrap(), &v, &mut dydt);
        self.take_eqn_error()?;
        Ok(dydt.to_tensor())
    }

    fn solve(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        final_time: f64,
    ) -> SolveResult {
        self.problem
            .eqn
            .check_requirement(EqnRequirement::Solve(method))?;
        self.setup_problem(params)?;
        let final_time = M::T::from_f64(final_time).unwrap();
        let soln = match linear_solver {
            LinearSolverType::Default => {
                method.solve::<M, Eqn, <M as DefaultSolver>::LS>(&mut self.problem, final_time)
            }
            LinearSolverType::Lu => {
                method.solve::<M, Eqn, <M as LuValidator<M>>::LS>(&mut self.problem, final_time)
            }
            LinearSolverType::Klu => {
                method.solve::<M, Eqn, <M as KluValidator<M>>::LS>(&mut self.problem, final_time)
            }
        };
        Ok(Arc::new(self.finish(soln)?))
    }

    fn solve_dense(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
    ) -> SolveResult {
        self.problem
            .eqn
            .check_requirement(EqnRequirement::Solve(method))?;
        self.setup_problem(params)?;

        let t_eval: Vec<M::T> = read_times(t_eval)?;
        let soln =
            match linear_solver {
                LinearSolverType::Default => method
                    .solve_dense::<M, Eqn, <M as DefaultSolver>::LS>(&mut self.problem, &t_eval),
                LinearSolverType::Lu => method
                    .solve_dense::<M, Eqn, <M as LuValidator<M>>::LS>(&mut self.problem, &t_eval),
                LinearSolverType::Klu => method
                    .solve_dense::<M, Eqn, <M as KluValidator<M>>::LS>(&mut self.problem, &t_eval),
            };
        Ok(Arc::new(self.finish(soln)?))
    }

    fn solve_fwd_sens(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
    ) -> SolveResult {
        self.problem
            .eqn
            .check_requirement(EqnRequirement::FwdSens)?;
        self.setup_problem(params)?;

        let t_eval: Vec<M::T> = read_times(t_eval)?;
        let soln = self.solve_with_seed(seed, |problem| match linear_solver {
            LinearSolverType::Default => {
                method.solve_fwd_sens::<M, Eqn, <M as DefaultSolver>::LS>(problem, &t_eval)
            }
            LinearSolverType::Lu => {
                method.solve_fwd_sens::<M, Eqn, <M as LuValidator<M>>::LS>(problem, &t_eval)
            }
            LinearSolverType::Klu => {
                method.solve_fwd_sens::<M, Eqn, <M as KluValidator<M>>::LS>(problem, &t_eval)
            }
        })?;
        Ok(Arc::new(soln))
    }

    fn solve_continuous_adjoint(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        final_time: f64,
    ) -> Result<(Tensor, Tensor), DiffsolRtError> {
        self.problem
            .eqn
            .check_requirement(EqnRequirement::Adjoint(method))?;
        self.setup_problem(params)?;

        let final_time = M::T::from_f64(final_time).unwrap();
        let integrate_out = self.problem.integrate_out;
        self.problem.integrate_out = true;
        let result = match linear_solver {
            LinearSolverType::Default => method
                .solve_continuous_adjoint::<M, Eqn, <M as DefaultSolver>::LS>(
                    &mut self.problem,
                    final_time,
                ),
            LinearSolverType::Lu => method
                .solve_continuous_adjoint::<M, Eqn, <M as LuValidator<M>>::LS>(
                    &mut self.problem,
                    final_time,
                ),
            LinearSolverType::Klu => method
                .solve_continuous_adjoint::<M, Eqn, <M as KluValidator<M>>::LS>(
                    &mut self.problem,
                    final_time,
                ),
        };
        self.problem.integrate_out = integrate_out;
        let (integral, gradient) = self.finish(result)?;
        Ok((integral.to_tensor(), self.gradient_to_tensor(gradient)))
    }

    fn solve_adjoint_fwd(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
    ) -> Result<(Arc<dyn Solution>, AdjointCheckpointWrapper), DiffsolRtError> {
        self.problem
            .eqn
            .check_requirement(EqnRequirement::Adjoint(method))?;
        self.setup_problem(params)?;

        let t_eval: Vec<M::T> = read_times(t_eval)?;
        let result = match linear_solver {
            LinearSolverType::Default => method
                .solve_adjoint_fwd::<M, Eqn, <M as DefaultSolver>::LS>(
                    &mut self.problem,
                    &t_eval,
                    linear_solver,
                ),
            LinearSolverType::Lu => method.solve_adjoint_fwd::<M, Eqn, <M as LuValidator<M>>::LS>(
                &mut self.problem,
                &t_eval,
                linear_solver,
            ),
            LinearSolverType::Klu => method
                .solve_adjoint_fwd::<M, Eqn, <M as KluValidator<M>>::LS>(
                    &mut self.problem,
                    &t_eval,
                    linear_solver,
                ),
        };
        let (soln, checkpoint) = self.finish(result)?;
        Ok((
            Arc::new(soln),
            AdjointCheckpointWrapper(SharedCheckpoint::new(checkpoint)),
        ))
    }

    fn solve_adjoint_bkwd(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        checkpoint: &AdjointCheckpointWrapper,
        t_eval: TensorView<'_>,
        dgdu_eval: TensorView<'_>,
    ) -> Result<Tensor, DiffsolRtError> {
        self.problem
            .eqn
            .check_requirement(EqnRequirement::Adjoint(method))?;
        let checkpoint = checkpoint.0.guard()?;
        // the backward pass sets the parameters that the checkpoint holds
        self.reset_eval_state();

        let t_eval: Vec<M::T> = read_times(t_eval)?;
        let lane_shape = [self.problem.eqn.nout(), t_eval.len()];
        let dgdu_eval: <M::V as DefaultDenseMatrix>::M =
            self.read_input(dgdu_eval, &lane_shape, "dgdu_eval")?;

        let result = match linear_solver {
            LinearSolverType::Default => method
                .solve_adjoint_bkwd::<M, Eqn, <M as DefaultSolver>::LS>(
                    &mut self.problem,
                    &checkpoint,
                    &dgdu_eval,
                    &t_eval,
                ),
            LinearSolverType::Lu => method.solve_adjoint_bkwd::<M, Eqn, <M as LuValidator<M>>::LS>(
                &mut self.problem,
                &checkpoint,
                &dgdu_eval,
                &t_eval,
            ),
            LinearSolverType::Klu => method
                .solve_adjoint_bkwd::<M, Eqn, <M as KluValidator<M>>::LS>(
                    &mut self.problem,
                    &checkpoint,
                    &dgdu_eval,
                    &t_eval,
                ),
        };
        let gradient = self.finish(result)?;
        Ok(self.gradient_to_tensor(gradient))
    }

    fn solve_vjp_fwd(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
    ) -> Result<(Arc<dyn Solution>, VjpCheckpointWrapper), DiffsolRtError> {
        self.problem
            .eqn
            .check_requirement(EqnRequirement::Vjp(method))?;
        self.check_no_integrate_out()?;
        self.setup_problem(params)?;

        let t_eval: Vec<M::T> = read_times(t_eval)?;
        let result = match linear_solver {
            LinearSolverType::Default => method.solve_vjp_fwd::<M, Eqn, <M as DefaultSolver>::LS>(
                &mut self.problem,
                &t_eval,
                linear_solver,
            ),
            LinearSolverType::Lu => method.solve_vjp_fwd::<M, Eqn, <M as LuValidator<M>>::LS>(
                &mut self.problem,
                &t_eval,
                linear_solver,
            ),
            LinearSolverType::Klu => method.solve_vjp_fwd::<M, Eqn, <M as KluValidator<M>>::LS>(
                &mut self.problem,
                &t_eval,
                linear_solver,
            ),
        };
        let (soln, checkpoint) = self.finish(result)?;
        Ok((
            Arc::new(soln),
            VjpCheckpointWrapper(SharedCheckpoint::new(checkpoint)),
        ))
    }

    fn solve_vjp_bkwd(
        &mut self,
        checkpoint: &VjpCheckpointWrapper,
        dgdu_eval: TensorView<'_>,
    ) -> Result<Tensor, DiffsolRtError> {
        let checkpoint = checkpoint.0.guard()?;
        self.problem
            .eqn
            .check_requirement(EqnRequirement::Vjp(checkpoint.method()))?;
        // the backward pass sets the parameters that the checkpoint holds
        self.reset_eval_state();

        let lane_shape = [self.problem.eqn.nout(), checkpoint.nt()];
        let dgdu_eval: <M::V as DefaultDenseMatrix>::M =
            self.read_directions(dgdu_eval, &lane_shape, "dgdu_eval")?;
        let result =
            OdeSolverType::solve_vjp_bkwd::<M, Eqn>(&mut self.problem, &checkpoint, &dgdu_eval);
        let gradient = self.finish(result)?;
        Ok(self.gradient_to_tensor(gradient))
    }

    fn solve_fwd_sens2(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
        pairs: Option<&[(usize, usize)]>,
    ) -> SolveResult {
        self.problem
            .eqn
            .check_requirement(EqnRequirement::FwdSens2)?;
        self.setup_problem(params)?;

        let t_eval: Vec<M::T> = read_times(t_eval)?;
        let soln = self.solve_with_seed(seed, |problem| {
            // the pairs are for this solve only
            problem.sens_pairs = pairs.map(<[_]>::to_vec);
            let soln = ode_solver_type2::solve_fwd_sens2(problem, method, linear_solver, &t_eval);
            problem.sens_pairs = None;
            soln
        })?;
        Ok(Arc::new(soln))
    }

    fn solve_adjoint2_fwd(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
    ) -> Result<(Arc<dyn Solution>, Adjoint2CheckpointWrapper), DiffsolRtError> {
        self.problem
            .eqn
            .check_requirement(EqnRequirement::Adjoint2 {
                method,
                integrate_out: false,
            })?;
        let (soln, checkpoint) = self.fwd2(params, t_eval, seed, |problem, t_eval| {
            ode_solver_type2::solve_adjoint2_fwd(problem, method, linear_solver, t_eval)
        })?;
        Ok((soln, Adjoint2CheckpointWrapper(checkpoint)))
    }

    fn solve_adjoint2_bkwd(
        &mut self,
        checkpoint: &Adjoint2CheckpointWrapper,
        dgdu_eval: TensorView<'_>,
        d2gdu2_eval: TensorView<'_>,
    ) -> Result<(Tensor, Tensor), DiffsolRtError> {
        let checkpoint = checkpoint.0.guard()?;
        self.problem
            .eqn
            .check_requirement(EqnRequirement::Adjoint2 {
                method: checkpoint.method(),
                integrate_out: false,
            })?;
        self.bkwd2(
            &checkpoint,
            dgdu_eval,
            d2gdu2_eval,
            ode_solver_type2::solve_adjoint2_bkwd,
        )
    }

    fn solve_vjp2_fwd(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        t_eval: TensorView<'_>,
        seed: Option<TensorView<'_>>,
    ) -> Result<(Arc<dyn Solution>, Vjp2CheckpointWrapper), DiffsolRtError> {
        self.problem
            .eqn
            .check_requirement(EqnRequirement::Vjp2(method))?;
        self.check_no_integrate_out()?;
        let (soln, checkpoint) = self.fwd2(params, t_eval, seed, |problem, t_eval| {
            ode_solver_type2::solve_vjp2_fwd(problem, method, linear_solver, t_eval)
        })?;
        Ok((soln, Vjp2CheckpointWrapper(checkpoint)))
    }

    fn solve_vjp2_bkwd(
        &mut self,
        checkpoint: &Vjp2CheckpointWrapper,
        dgdu_eval: TensorView<'_>,
        d2gdu2_eval: TensorView<'_>,
    ) -> Result<(Tensor, Tensor), DiffsolRtError> {
        let checkpoint = checkpoint.0.guard()?;
        self.problem
            .eqn
            .check_requirement(EqnRequirement::Vjp2(checkpoint.method()))?;
        self.bkwd2(
            &checkpoint,
            dgdu_eval,
            d2gdu2_eval,
            ode_solver_type2::solve_vjp2_bkwd,
        )
    }

    fn solve_continuous_adjoint2(
        &mut self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        params: TensorView<'_>,
        final_time: f64,
        seed: Option<TensorView<'_>>,
    ) -> Result<(Tensor, Tensor, Vec<Tensor>), DiffsolRtError> {
        self.problem
            .eqn
            .check_requirement(EqnRequirement::Adjoint2 {
                method,
                integrate_out: true,
            })?;
        self.setup_problem(params)?;

        let final_time = M::T::from_f64(final_time).unwrap();
        let (ndirections, integral, gradient, products) =
            self.solve_with_seed(seed, |problem| {
                // the integration of the output is for this solve only
                let integrate_out = std::mem::replace(&mut problem.integrate_out, true);
                let result = ode_solver_type2::solve_continuous_adjoint2(
                    problem,
                    method,
                    linear_solver,
                    final_time,
                );
                problem.integrate_out = integrate_out;
                let (integral, gradient, products) = result?;
                Ok((problem.nsens_directions(), integral, gradient, products))
            })?;
        // the products have one lane for each (batch lane, output, direction)
        let nout = self.problem.eqn.nout();
        Ok((
            integral.to_tensor(),
            self.gradient_to_tensor(gradient),
            products.to_tensor().split_lanes(ndirections, nout),
        ))
    }
}
