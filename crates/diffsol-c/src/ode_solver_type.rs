// Solver method Python enum. This is used to select the overarching solver
// stragegy like bdf or esdirk34 in diffsol.

use diffsol::error::DiffsolError;
use diffsol::ode_equations::{OdeEquations, OdeEquationsImplicitSecondOrderAdjoint};
use diffsol::{
    matrix::MatrixRef, DefaultDenseMatrix, DenseMatrix, Matrix, OdeSolverProblem, OdeSolverState,
    VectorRef, VectorView,
};
use diffsol::{
    ode_solver_error, AdjointOdeSolverMethod, Checkpointing, CheckpointingPath, DefaultSolver,
    DenseVjpTape, OdeMethod, OdeMethodAdjoint2, OdeMethodSens2, OdeMethodVjp, OdeMethodVjp2,
    OdeSolverMethod, OdeSolverStopReason, SensitivitiesOdeSolverMethod, Solution, StateRef,
    StepVjp, VjpPass,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;

use crate::checkpoint::Checkpoint;
use crate::scalar_type::Scalar;
use crate::{
    linear_solver_type::LinearSolverType,
    valid_linear_solver::{KluValidator, LuValidator},
};
use diffsol::Vector;

/// Enumerates the possible ODE solver methods for diffsol. See the solver descriptions in the diffsol documentation (<https://github.com/martinjrobins/diffsol>) for more details.
///
/// :attr bdf: Backward Differentiation Formula (BDF) method for stiff ODEs and singular mass matrices
/// :attr esdirk34: Explicit Singly Diagonally Implicit Runge-Kutta (ESDIRK) method for moderately stiff ODEs and singular mass matrices.
/// :attr tr_bdf2: Trapezoidal Backward Differentiation Formula of order 2 (TR-BDF2) method for moderately stiff ODEs and singular mass matrices.
/// :attr tsit45: Tsitouras 4/5th order Explicit Runge-Kutta (TSIT45) method for non-stiff ODEs. This is an explicit method, it cannot handle singular mass matrices and does not require a linear solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OdeSolverType {
    Bdf,
    Esdirk34,
    TrBdf2,
    Tsit45,
}

/// Call the method `$call` of [Run] for the runtime values `$method` and `$linear_solver`, with
/// the type parameters `M` and `Eqn` of the caller.
macro_rules! dispatch {
    (@new Bdf, $ls:ty) => { diffsol::BdfMethod::<$ls>::new() };
    (@new Esdirk34, $ls:ty) => { diffsol::SdirkMethod::<$ls, _>::esdirk34() };
    (@new TrBdf2, $ls:ty) => { diffsol::SdirkMethod::<$ls, _>::tr_bdf2() };
    (@run $method:expr, $($call:tt)*) => { Run::<Eqn, _>::new($method).$($call)* };
    (@ls $name:ident, $linear_solver:expr, $($call:tt)*) => {
        match $linear_solver {
            LinearSolverType::Default => {
                dispatch!(@run dispatch!(@new $name, <M as DefaultSolver>::LS), $($call)*)
            }
            LinearSolverType::Lu => {
                dispatch!(@run dispatch!(@new $name, <M as LuValidator<M>>::LS), $($call)*)
            }
            LinearSolverType::Klu => {
                dispatch!(@run dispatch!(@new $name, <M as KluValidator<M>>::LS), $($call)*)
            }
        }
    };
    ($method:expr, $linear_solver:expr, $($call:tt)*) => {
        match $method {
            OdeSolverType::Bdf => dispatch!(@ls Bdf, $linear_solver, $($call)*),
            OdeSolverType::Esdirk34 => dispatch!(@ls Esdirk34, $linear_solver, $($call)*),
            OdeSolverType::TrBdf2 => dispatch!(@ls TrBdf2, $linear_solver, $($call)*),
            // the explicit solver does not use a linear solver
            OdeSolverType::Tsit45 => {
                dispatch!(@run diffsol::ExplicitRkMethod::tsit45(), $($call)*)
            }
        }
    };
}
pub(crate) use dispatch;

/// The capabilities that the solves need, which all the methods have.
pub(crate) trait AnyMethod<Eqn: OdeEquationsImplicitSecondOrderAdjoint>:
    OdeMethodSens2<Eqn, State: 'static>
    + OdeMethodAdjoint2<Eqn>
    + OdeMethodVjp<Eqn>
    + OdeMethodVjp2<Eqn>
{
}

impl<Eqn, Method> AnyMethod<Eqn> for Method
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Method: OdeMethodSens2<Eqn, State: 'static>
        + OdeMethodAdjoint2<Eqn>
        + OdeMethodVjp<Eqn>
        + OdeMethodVjp2<Eqn>,
{
}

/// The linear solver of `Method`, for the resets.
pub(crate) type Ls<Eqn, Method> =
    <<Method as OdeMethod<Eqn>>::Solver<'static> as OdeSolverMethod<'static, Eqn>>::LS;

/// The solves with one method. A struct, so that the methods share the bounds of the `impl` block.
pub(crate) struct Run<Eqn, Method>(pub(crate) Method, PhantomData<Eqn>);

impl<Eqn, Method> Run<Eqn, Method> {
    pub(crate) fn new(method: Method) -> Self {
        Self(method, PhantomData)
    }
}

/// The solves of a problem with the method and the linear solver chosen at runtime.
pub(crate) struct RuntimeSolve<'a, Eqn: OdeEquations>(pub(crate) &'a mut OdeSolverProblem<Eqn>);

/// The index of the root that stopped the solver before the end of the solve, if any.
pub(crate) fn pending_root<V: DefaultDenseMatrix>(soln: &Solution<V>) -> Option<usize> {
    match soln.stop_reason {
        Some(OdeSolverStopReason::RootFound(_, root_idx)) if !soln.is_complete() => Some(root_idx),
        _ => None,
    }
}

/// Handle the root at which a forward solve returned: change `problem` to the model after the reset,
/// or `truncate` the solution if the problem has none. Returns whether to continue the solve.
pub(crate) fn change_model<Eqn>(
    problem: &mut OdeSolverProblem<Eqn>,
    soln: &mut Solution<Eqn::V>,
    truncate: impl FnOnce(&OdeSolverProblem<Eqn>, &mut Solution<Eqn::V>) -> Result<(), DiffsolError>,
) -> Result<bool, DiffsolError>
where
    Eqn: OdeEquations<V: DefaultDenseMatrix>,
{
    let Some(root_idx) = pending_root(soln) else {
        return Ok(false);
    };
    if problem.eqn.reset().is_none() {
        truncate(problem, soln)?;
        return Ok(false);
    }
    problem.eqn.set_model_index(root_idx);
    Ok(true)
}

/// The parameters of all the lanes, which a forward pass keeps for its backward pass.
pub(crate) fn current_params<Eqn: OdeEquations>(problem: &OdeSolverProblem<Eqn>) -> Eqn::V {
    let mut params = Eqn::V::zeros(problem.eqn.nparams(), problem.context().clone());
    problem.eqn.get_params(&mut params);
    params
}

pub(crate) fn integral_from_soln<V>(soln: &Solution<V>) -> Result<V, DiffsolError>
where
    V: DefaultDenseMatrix,
{
    if soln.ts.is_empty() {
        return Err(ode_solver_error!(
            Other,
            "Continuous adjoint solve returned no integral samples"
        ));
    }
    Ok(soln.ys.column(soln.ts.len() - 1).into_owned())
}

/// The model index of the segment that comes after the segments `earlier`: the root index of the
/// reset at the end of the last one, or 0 for the first segment.
pub(crate) fn next_model_index<Eqn, State>(earlier: &[Checkpointing<Eqn, State>]) -> usize
where
    Eqn: diffsol::OdeEquations,
    State: OdeSolverState<Eqn::V>,
{
    earlier.last().map_or(0, |segment| {
        segment
            .terminal_reset_root_idx()
            .expect("Missing reset root index")
    })
}

/// The solver of the forward pass that recalculates the solution in `segment`, if it needs one. It sets
/// its own state, so the initial state is not calculated.
fn replay_solver<'a, Eqn, Method>(
    method: &Method,
    problem: &'a OdeSolverProblem<Eqn>,
    segment: &Checkpointing<Eqn, Method::State>,
) -> Result<Option<Method::Solver<'a>>, DiffsolError>
where
    Eqn: OdeEquations,
    Method: OdeMethod<Eqn>,
{
    if !segment.needs_solver() {
        return Ok(None);
    }
    let state = Method::State::new_without_initialise(problem)?;
    method.solver_from_state(problem, state).map(Some)
}

impl<M, Eqn, Method> Run<Eqn, Method>
where
    M: Matrix<T: Scalar> + DefaultSolver + LuValidator<M> + KluValidator<M> + 'static,
    M::V: DefaultDenseMatrix + Send,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C> + 'static,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
    Method: AnyMethod<Eqn>,
{
    /// Handle the root at which a forward solve returned `state`: apply the reset, or truncate `soln`
    /// if the problem has none. Returns whether to continue the solve from `state`.
    fn continue_after_root(
        problem: &mut OdeSolverProblem<Eqn>,
        soln: &mut Solution<M::V>,
        state: &mut Method::State,
    ) -> Result<bool, DiffsolError> {
        if !change_model(problem, soln, |p, soln| soln.truncate(p, state.as_ref()))? {
            return Ok(false);
        }
        // the reset is for the new model
        state
            .as_mut()
            .apply_reset_with_mass::<Ls<Eqn, Method>, _>(problem)?;
        Ok(true)
    }

    /// As [Self::continue_after_root], for a solve with sensitivities.
    #[allow(clippy::type_complexity)]
    pub(crate) fn continue_after_root_sens(
        problem: &mut OdeSolverProblem<Eqn>,
        soln: &mut Solution<M::V>,
        state: &mut Method::State,
        truncate: fn(
            &mut Solution<M::V>,
            &OdeSolverProblem<Eqn>,
            StateRef<'_, M::V>,
        ) -> Result<(), DiffsolError>,
    ) -> Result<bool, DiffsolError> {
        let Some(root_idx) = pending_root(soln) else {
            return Ok(false);
        };
        if problem.eqn.reset().is_none() {
            truncate(soln, problem, state.as_ref())?;
            return Ok(false);
        }
        // the root and f⁻ are for the model before the reset, and the reset is for the new model
        let event = state.as_mut().reset_event_sens(problem, root_idx)?;
        problem.eqn.set_model_index(root_idx);
        state
            .as_mut()
            .apply_reset_event_with_sens_mass::<Ls<Eqn, Method>, _>(problem, event)?;
        Ok(true)
    }

    fn solve(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        mut soln: Solution<M::V>,
    ) -> Result<Solution<M::V>, DiffsolError> {
        let mut solver = self.0.solver(problem)?;
        while !soln.is_complete() {
            let mut state = solver.solve_soln(&mut soln)?.into_state();
            if !Self::continue_after_root(problem, &mut soln, &mut state)? {
                break;
            }
            solver = self.0.solver_from_state(problem, state)?;
        }
        Ok(soln)
    }

    fn solve_fwd_sens(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        t_eval: &[M::T],
    ) -> Result<Solution<M::V>, DiffsolError> {
        let mut soln = Solution::new_dense(t_eval.to_vec())?;
        let mut solver = self.0.solver_sens(problem)?;
        while !soln.is_complete() {
            let mut state = solver.solve_soln_sensitivities(&mut soln)?.into_state();
            if !Self::continue_after_root_sens(
                problem,
                &mut soln,
                &mut state,
                Solution::truncate_sens,
            )? {
                break;
            }
            solver = self.0.solver_sens_from_state(problem, state)?;
        }
        Ok(soln)
    }

    #[allow(clippy::type_complexity)]
    fn solve_with_checkpointing(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        mut soln: Solution<M::V>,
    ) -> Result<(Solution<M::V>, CheckpointingPath<Eqn, Method::State>), DiffsolError> {
        let mut solver = self.0.solver(problem)?;
        let mut checkpointing = Vec::new();
        while !soln.is_complete() {
            let mut state = solver
                .solve_soln_with_checkpointing(&mut soln, &mut checkpointing, None)?
                .into_state();
            if !Self::continue_after_root(problem, &mut soln, &mut state)? {
                break;
            }
            solver = self.0.solver_from_state(problem, state)?;
        }
        Ok((soln, checkpointing))
    }

    fn solve_adjoint_fwd(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        t_eval: &[M::T],
        method_type: OdeSolverType,
        linear_solver: LinearSolverType,
    ) -> Result<(Solution<M::V>, Checkpoint), DiffsolError> {
        let params = current_params(problem);
        let soln = Solution::new_dense(t_eval.to_vec())?;
        let (soln, checkpointing) = self.solve_with_checkpointing(problem, soln)?;
        let checkpoint = Checkpoint::new::<Eqn, _>(
            params,
            checkpointing,
            soln.ts.len(),
            method_type,
            linear_solver,
        );
        Ok((soln, checkpoint))
    }

    fn solve_continuous_adjoint(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        final_time: M::T,
    ) -> Result<(M::V, M::V), DiffsolError> {
        let soln = Solution::new(final_time);
        let (soln, checkpointing) = self.solve_with_checkpointing(problem, soln)?;
        let integral = integral_from_soln(&soln)?;
        let sg = self.solve_adjoint_bkwds(&self.0, problem, &soln, checkpointing, &[], None)?;
        Ok((integral, sg))
    }

    /// The backward pass with its own method, for a `checkpoint` of this forward method.
    fn solve_adjoint_bkwd(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        checkpoint: &Checkpoint,
        backwards_method: OdeSolverType,
        backwards_linear_solver: LinearSolverType,
        dgdu_eval: &<M::V as DefaultDenseMatrix>::M,
        t_eval: &[M::T],
    ) -> Result<M::V, DiffsolError> {
        let data = checkpoint.data::<Eqn, CheckpointingPath<Eqn, Method::State>>()?;
        // use the parameters of the forward pass
        problem.eqn.set_params(&data.params);
        // TODO: can we avoid cloning here? Adjoint equations require ownership of the checkpointing segments so maybe not
        // unless we can change the adjoint equations to take references to the checkpointing segments instead
        let checkpointing = data.payload.clone();
        let soln = Solution::new_dense(t_eval.to_vec())?;

        // we will only consider a single output g for now, so nout_override is 1
        let dgdu_eval = [dgdu_eval];
        dispatch!(
            backwards_method,
            backwards_linear_solver,
            solve_adjoint_bkwds(&self.0, problem, &soln, checkpointing, &dgdu_eval, Some(1))
        )
    }

    /// The backward pass over the segments of `checkpointing`, from a forward pass of `fwd_method`.
    fn solve_adjoint_bkwds<FwdMethod: OdeMethod<Eqn>>(
        &self,
        fwd_method: &FwdMethod,
        problem: &mut OdeSolverProblem<Eqn>,
        soln: &Solution<M::V>,
        mut checkpointing: CheckpointingPath<Eqn, FwdMethod::State>,
        dgdu_eval: &[&<M::V as DefaultDenseMatrix>::M],
        nout_override: Option<usize>,
    ) -> Result<M::V, DiffsolError> {
        let t_eval = if dgdu_eval.is_empty() {
            &[]
        } else {
            soln.ts.as_slice()
        };

        let current_checkpointing = checkpointing.pop().ok_or_else(|| {
            ode_solver_error!(
                Other,
                "Adjoint backward pass requires at least one checkpointing segment"
            )
        })?;
        problem
            .eqn_mut()
            .set_model_index(next_model_index(&checkpointing));
        let fwd_solver = replay_solver(fwd_method, &*problem, &current_checkpointing)?;
        let mut adjoint = self.0.solver_adjoint(
            &*problem,
            vec![current_checkpointing],
            fwd_solver,
            nout_override,
        )?;
        loop {
            let (mut state, adjoint_checkpointing) =
                adjoint.solve_adjoint_backwards_pass(t_eval, dgdu_eval)?;
            let Some(previous_checkpointing) = checkpointing.pop() else {
                // the gradient has one lane for each (batch lane, output channel) pair
                return Ok(state.into_common().sg);
            };
            let model_index = next_model_index(&checkpointing);
            let fwd_state_minus = previous_checkpointing.last_checkpoint();
            let fwd_state_plus = adjoint_checkpointing
                .first()
                .ok_or_else(|| {
                    ode_solver_error!(Other, "Adjoint backward pass returned no checkpointing")
                })?
                .first_checkpoint();
            let root_idx = previous_checkpointing.terminal_reset_root_idx().unwrap();
            // the values after the reset, with the model of the later segment
            let plus = state.as_mut().adjoint_reset_plus(
                &*problem,
                &fwd_state_minus.as_ref(),
                &fwd_state_plus.as_ref(),
            )?;
            // TODO: remove clone here
            let fwd_state_minus = fwd_state_minus.clone();
            problem.eqn_mut().set_model_index(model_index);
            let fwd_solver = replay_solver(fwd_method, &*problem, &previous_checkpointing)?;
            let mut adjoint_eqn = problem.adjoint_equations(
                vec![previous_checkpointing],
                fwd_solver,
                nout_override,
            )?;
            // the rest of the jump, with the model of the previous segment. This also makes the adjoint
            // state consistent with the new adjoint equations
            self.0.set_consistent(&*problem, &mut state)?;
            state
                .as_mut()
                .apply_adjoint_reset_mass::<Ls<Eqn, Method>, _, _>(
                    &*problem,
                    &mut adjoint_eqn,
                    root_idx,
                    fwd_state_minus.as_ref(),
                    plus,
                )?;

            adjoint = self
                .0
                .solver_adjoint_from_state(&*problem, state, adjoint_eqn)?;
        }
    }

    fn solve_vjp_fwd(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        t_eval: &[M::T],
        method_type: OdeSolverType,
        linear_solver: LinearSolverType,
    ) -> Result<(Solution<M::V>, Checkpoint), DiffsolError> {
        let params = current_params(problem);
        let mut soln = Solution::new_dense(t_eval.to_vec())?;
        let mut solver = self.0.solver_vjp(problem)?;
        let mut tape = DenseVjpTape::new(&solver);
        while !soln.is_complete() {
            let state = solver.solve_soln_vjp(&mut soln, &mut tape)?.into_state();
            if !change_model(problem, &mut soln, |p, soln| {
                soln.truncate(p, state.as_ref())
            })? {
                break;
            }
            solver = self.0.solver_vjp_from_state(problem, state)?;
        }
        let checkpoint =
            Checkpoint::new::<Eqn, _>(params, tape, soln.ts.len(), method_type, linear_solver);
        Ok((soln, checkpoint))
    }

    fn solve_vjp_bkwd(
        &self,
        problem: &mut OdeSolverProblem<Eqn>,
        checkpoint: &Checkpoint,
        dgdu_eval: &<M::V as DefaultDenseMatrix>::M,
    ) -> Result<M::V, DiffsolError> {
        let data = checkpoint.data::<Eqn, DenseVjpTape<M::V, Method::State>>()?;
        // use the parameters of the forward pass
        problem.eqn.set_params(&data.params);
        let tape = &data.payload;
        let mut pass = VjpPass::new(problem, tape, dgdu_eval)?;
        while let Some(segment) = pass.next_segment() {
            // the model index is 0 before the first reset
            let model_index = tape.reset_root_idx(segment).unwrap_or(0);
            problem.eqn.set_model_index(model_index);
            // a solver at the end of the segment, where its backward pass starts, so that its Newton
            // matrix is a good preconditioner for the first transposed solves
            let state = tape.segment_end(segment).clone();
            let mut solver = self.0.solver_vjp_from_state(problem, state)?;
            solver.solve_dense_vjp_bkwd_segment(&mut pass)?;
        }
        pass.into_gradient()
    }
}

impl<M, Eqn> RuntimeSolve<'_, Eqn>
where
    M: Matrix<T: Scalar> + DefaultSolver + LuValidator<M> + KluValidator<M> + 'static,
    M::V: DefaultDenseMatrix + Send,
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<M = M, T = M::T, V = M::V, C = M::C> + 'static,
    for<'b> &'b M::V: VectorRef<M::V>,
    for<'b> &'b M: MatrixRef<M>,
{
    pub(crate) fn solve(
        self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        final_time: M::T,
    ) -> Result<Solution<M::V>, DiffsolError> {
        dispatch!(
            method,
            linear_solver,
            solve(self.0, Solution::new(final_time))
        )
    }

    pub(crate) fn solve_dense(
        self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        t_eval: &[M::T],
    ) -> Result<Solution<M::V>, DiffsolError> {
        dispatch!(
            method,
            linear_solver,
            solve(self.0, Solution::new_dense(t_eval.to_vec())?)
        )
    }

    pub(crate) fn solve_fwd_sens(
        self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        t_eval: &[M::T],
    ) -> Result<Solution<M::V>, DiffsolError> {
        dispatch!(method, linear_solver, solve_fwd_sens(self.0, t_eval))
    }

    pub(crate) fn solve_continuous_adjoint(
        self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        final_time: M::T,
    ) -> Result<(M::V, M::V), DiffsolError> {
        dispatch!(
            method,
            linear_solver,
            solve_continuous_adjoint(self.0, final_time)
        )
    }

    pub(crate) fn solve_adjoint_fwd(
        self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        t_eval: &[M::T],
    ) -> Result<(Solution<M::V>, Checkpoint), DiffsolError> {
        dispatch!(
            method,
            linear_solver,
            solve_adjoint_fwd(self.0, t_eval, method, linear_solver)
        )
    }

    /// The backward pass of the adjoint. `method` and `linear_solver` can be different from those of
    /// the forward pass that made `checkpoint`.
    pub(crate) fn solve_adjoint_bkwd(
        self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        checkpoint: &Checkpoint,
        dgdu_eval: &<M::V as DefaultDenseMatrix>::M,
        t_eval: &[M::T],
    ) -> Result<M::V, DiffsolError> {
        dispatch!(
            checkpoint.method(),
            checkpoint.linear_solver(),
            solve_adjoint_bkwd(self.0, checkpoint, method, linear_solver, dgdu_eval, t_eval)
        )
    }

    pub(crate) fn solve_vjp_fwd(
        self,
        method: OdeSolverType,
        linear_solver: LinearSolverType,
        t_eval: &[M::T],
    ) -> Result<(Solution<M::V>, Checkpoint), DiffsolError> {
        dispatch!(
            method,
            linear_solver,
            solve_vjp_fwd(self.0, t_eval, method, linear_solver)
        )
    }

    /// The backward pass of a VJP. It uses the method and the linear solver of the forward
    /// pass that made `checkpoint`, because the tape holds states of that solver.
    pub(crate) fn solve_vjp_bkwd(
        self,
        checkpoint: &Checkpoint,
        dgdu_eval: &<M::V as DefaultDenseMatrix>::M,
    ) -> Result<M::V, DiffsolError> {
        dispatch!(
            checkpoint.method(),
            checkpoint.linear_solver(),
            solve_vjp_bkwd(self.0, checkpoint, dgdu_eval)
        )
    }
}

#[cfg(all(test, any(feature = "diffsl-cranelift", feature = "diffsl-llvm")))]
mod tests {
    use diffsol::{
        CodegenModuleCompile, CodegenModuleJit, DenseMatrix, OdeBuilder, OdeSolverProblem,
    };
    #[cfg(feature = "diffsl-llvm")]
    use diffsol::{DefaultDenseMatrix, Matrix, MatrixCommon, Op, Vector};

    use crate::linear_solver_type::LinearSolverType;
    use crate::test_support::{
        assert_close, hybrid_logistic_diffsl_code, hybrid_logistic_state, logistic_diffsl_code,
        logistic_state, LOGISTIC_X0,
    };
    #[cfg(feature = "diffsl-llvm")]
    use crate::test_support::{hybrid_logistic_state_dr, logistic_state_dr};

    use super::{OdeSolverType, RuntimeSolve};

    type M = diffsol::NalgebraMat<f64>;

    fn build_problem<CG>(code: &str) -> OdeSolverProblem<diffsol::DiffSl<M, CG>>
    where
        CG: diffsol::CodegenModule + CodegenModuleJit + CodegenModuleCompile,
    {
        OdeBuilder::<M>::new()
            .p([2.0])
            .rtol(1e-6)
            .atol([1e-6])
            .sens_rtol(1e-6)
            .sens_atol([1e-6])
            .build_from_diffsl::<CG>(code)
            .unwrap()
    }

    fn assert_dense_solution_matches_expected(
        soln: &diffsol::Solution<diffsol::NalgebraVec<f64>>,
        t_eval: &[f64],
        expected: impl Fn(f64) -> f64,
    ) {
        assert_eq!(soln.ts, t_eval);
        for (i, &t) in t_eval.iter().enumerate() {
            assert_close(
                soln.ys.get_index(0, i),
                expected(t),
                5e-4,
                &format!("solution[{i}]"),
            );
        }
    }

    fn test_all_solver_variants<CG>()
    where
        CG: diffsol::CodegenModule + CodegenModuleJit + CodegenModuleCompile,
    {
        let t_eval = [0.25, 0.5, 1.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<CG>(logistic_diffsl_code());
            let soln = RuntimeSolve(&mut problem)
                .solve(method, LinearSolverType::Default, 1.0)
                .unwrap();
            assert_close(*soln.ts.last().unwrap(), 1.0, 5e-4, "solve final time");
            assert_close(
                soln.ys.get_index(0, soln.ts.len() - 1),
                logistic_state(LOGISTIC_X0, 2.0, 1.0),
                5e-4,
                "solve final value",
            );

            let mut problem = build_problem::<CG>(logistic_diffsl_code());
            let soln = RuntimeSolve(&mut problem)
                .solve_dense(method, LinearSolverType::Default, &t_eval)
                .unwrap();
            assert_dense_solution_matches_expected(&soln, &t_eval, |t| {
                logistic_state(LOGISTIC_X0, 2.0, t)
            });
        }
    }

    fn test_all_hybrid_solver_variants<CG>()
    where
        CG: diffsol::CodegenModule + CodegenModuleJit + CodegenModuleCompile,
    {
        let t_eval = [0.5, 1.0, 1.25, 1.5, 2.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<CG>(hybrid_logistic_diffsl_code());
            let soln = RuntimeSolve(&mut problem)
                .solve(method, LinearSolverType::Default, 2.0)
                .unwrap();
            assert_close(*soln.ts.last().unwrap(), 2.0, 5e-4, "hybrid final time");
            assert_close(
                soln.ys.get_index(0, soln.ts.len() - 1),
                hybrid_logistic_state(2.0, 2.0),
                5e-4,
                "hybrid final value",
            );

            let mut problem = build_problem::<CG>(hybrid_logistic_diffsl_code());
            let soln = RuntimeSolve(&mut problem)
                .solve_dense(method, LinearSolverType::Default, &t_eval)
                .unwrap();
            assert_dense_solution_matches_expected(&soln, &t_eval, |t| {
                hybrid_logistic_state(2.0, t)
            });
        }
    }

    fn test_all_solver_variants_with_lu<CG>()
    where
        CG: diffsol::CodegenModule + CodegenModuleJit + CodegenModuleCompile,
    {
        let t_eval = [0.25, 0.5, 1.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<CG>(logistic_diffsl_code());
            let soln = RuntimeSolve(&mut problem)
                .solve(method, LinearSolverType::Lu, 1.0)
                .unwrap();
            assert_close(*soln.ts.last().unwrap(), 1.0, 5e-4, "lu solve final time");

            let mut problem = build_problem::<CG>(logistic_diffsl_code());
            let soln = RuntimeSolve(&mut problem)
                .solve_dense(method, LinearSolverType::Lu, &t_eval)
                .unwrap();
            assert_dense_solution_matches_expected(&soln, &t_eval, |t| {
                logistic_state(LOGISTIC_X0, 2.0, t)
            });
        }
    }

    fn test_all_hybrid_solver_variants_with_lu<CG>()
    where
        CG: diffsol::CodegenModule + CodegenModuleJit + CodegenModuleCompile,
    {
        let t_eval = [0.5, 1.0, 1.25, 1.5, 2.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<CG>(hybrid_logistic_diffsl_code());
            let soln = RuntimeSolve(&mut problem)
                .solve(method, LinearSolverType::Lu, 2.0)
                .unwrap();
            assert_close(*soln.ts.last().unwrap(), 2.0, 5e-4, "lu hybrid final time");

            let mut problem = build_problem::<CG>(hybrid_logistic_diffsl_code());
            let soln = RuntimeSolve(&mut problem)
                .solve_dense(method, LinearSolverType::Lu, &t_eval)
                .unwrap();
            assert_dense_solution_matches_expected(&soln, &t_eval, |t| {
                hybrid_logistic_state(2.0, t)
            });
        }
    }

    fn assert_direct_hybrid_restart_path_for_method<CG>(method: OdeSolverType)
    where
        CG: diffsol::CodegenModule + CodegenModuleJit + CodegenModuleCompile,
    {
        let t_eval = [0.5, 1.0, 1.25, 1.5, 2.0];

        let mut problem = build_problem::<CG>(hybrid_logistic_diffsl_code());
        let soln = RuntimeSolve(&mut problem)
            .solve(method, LinearSolverType::Default, 2.0)
            .unwrap();
        assert_close(
            *soln.ts.last().unwrap(),
            2.0,
            5e-4,
            "direct hybrid restart final time",
        );
        assert_close(
            soln.ys.get_index(0, soln.ts.len() - 1),
            hybrid_logistic_state(2.0, 2.0),
            5e-4,
            "direct hybrid restart final value",
        );

        let mut problem = build_problem::<CG>(hybrid_logistic_diffsl_code());
        let soln = RuntimeSolve(&mut problem)
            .solve_dense(method, LinearSolverType::Default, &t_eval)
            .unwrap();
        assert_dense_solution_matches_expected(&soln, &t_eval, |t| hybrid_logistic_state(2.0, t));
    }

    #[cfg(feature = "diffsl-llvm")]
    fn test_all_sensitivity_solver_variants() {
        let t_eval = [0.25, 0.5, 1.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
            let soln = RuntimeSolve(&mut problem)
                .solve_fwd_sens(method, LinearSolverType::Default, &t_eval)
                .unwrap();
            for (i, &t) in t_eval.iter().enumerate() {
                assert_close(
                    soln.y_sens[0].get_index(0, i),
                    logistic_state_dr(LOGISTIC_X0, 2.0, t),
                    5e-4,
                    &format!("fwd_sens[{i}]"),
                );
            }

            let mut problem = build_problem::<diffsol::LlvmModule>(hybrid_logistic_diffsl_code());
            let soln = RuntimeSolve(&mut problem)
                .solve_fwd_sens(method, LinearSolverType::Default, &t_eval)
                .unwrap();
            for (i, &t) in t_eval.iter().enumerate() {
                assert_close(
                    soln.y_sens[0].get_index(0, i),
                    hybrid_logistic_state_dr(2.0, t),
                    5e-4,
                    &format!("hybrid_fwd_sens[{i}]"),
                );
            }
        }
    }

    #[cfg(feature = "diffsl-llvm")]
    fn test_lu_sensitivity_and_adjoint_solver_variants() {
        let t_eval = [0.25, 0.5, 1.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
            let soln = RuntimeSolve(&mut problem)
                .solve_fwd_sens(method, LinearSolverType::Lu, &t_eval)
                .unwrap();
            for (i, &t) in t_eval.iter().enumerate() {
                assert_close(
                    soln.y_sens[0].get_index(0, i),
                    logistic_state_dr(LOGISTIC_X0, 2.0, t),
                    5e-4,
                    &format!("lu fwd_sens[{i}]"),
                );
            }
        }

        let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
        let adjoint_t_eval = [0.0, 0.25, 0.5, 1.0];
        let (soln, checkpoint) = RuntimeSolve(&mut problem)
            .solve_adjoint_fwd(OdeSolverType::Bdf, LinearSolverType::Lu, &adjoint_t_eval)
            .unwrap();
        let dgdu = <<M as MatrixCommon>::V as DefaultDenseMatrix>::M::zeros(
            problem.eqn.nout(),
            soln.ts.len(),
            problem.context().to_owned(),
        );
        let gradient = RuntimeSolve(&mut problem)
            .solve_adjoint_bkwd(
                OdeSolverType::TrBdf2,
                LinearSolverType::Lu,
                &checkpoint,
                &dgdu,
                &soln.ts,
            )
            .unwrap();
        assert_eq!(gradient.len(), 1);
        assert!(gradient.get_index(0).is_finite());
    }

    #[cfg(feature = "diffsl-llvm")]
    fn test_direct_hybrid_sensitivity_restart_paths() {
        let t_eval = [0.5, 1.0, 2.5, 3.0, 4.5];
        for method in [
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            let mut problem = build_problem::<diffsol::LlvmModule>(hybrid_logistic_diffsl_code());
            let soln = RuntimeSolve(&mut problem)
                .solve_fwd_sens(method, LinearSolverType::Default, &t_eval)
                .unwrap();
            for (i, &t) in t_eval.iter().enumerate() {
                assert_close(
                    soln.ys.get_index(0, i),
                    hybrid_logistic_state(2.0, t),
                    5e-4,
                    &format!("direct hybrid value[{i}]"),
                );
                assert_close(
                    soln.y_sens[0].get_index(0, i),
                    hybrid_logistic_state_dr(2.0, t),
                    5e-4,
                    &format!("direct hybrid fwd sens[{i}]"),
                );
            }
        }
    }

    #[cfg(feature = "diffsl-llvm")]
    fn test_adjoint_backwards_methods_and_klu_branch() {
        for backwards_method in [OdeSolverType::Esdirk34, OdeSolverType::TrBdf2] {
            let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
            let t_eval = [0.0, 0.25, 0.5, 1.0];
            let (soln, checkpoint) = RuntimeSolve(&mut problem)
                .solve_adjoint_fwd(OdeSolverType::Bdf, LinearSolverType::Default, &t_eval)
                .unwrap();
            let dgdu = <<M as MatrixCommon>::V as DefaultDenseMatrix>::M::zeros(
                problem.eqn.nout(),
                soln.ts.len(),
                problem.context().to_owned(),
            );
            let gradient = RuntimeSolve(&mut problem)
                .solve_adjoint_bkwd(
                    backwards_method,
                    LinearSolverType::Klu,
                    &checkpoint,
                    &dgdu,
                    &soln.ts,
                )
                .unwrap();
            assert_eq!(gradient.len(), 1);
            assert!(gradient.get_index(0).is_finite());
        }

        let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
        let t_eval = [0.0, 0.25, 0.5, 1.0];
        let (soln, checkpoint) = RuntimeSolve(&mut problem)
            .solve_adjoint_fwd(OdeSolverType::Tsit45, LinearSolverType::Default, &t_eval)
            .unwrap();
        let dgdu = <<M as MatrixCommon>::V as DefaultDenseMatrix>::M::zeros(
            problem.eqn.nout(),
            soln.ts.len(),
            problem.context().to_owned(),
        );
        let gradient = RuntimeSolve(&mut problem)
            .solve_adjoint_bkwd(
                OdeSolverType::Bdf,
                LinearSolverType::Default,
                &checkpoint,
                &dgdu,
                &soln.ts,
            )
            .unwrap();
        assert_eq!(gradient.len(), 1);
        assert!(gradient.get_index(0).is_finite());
    }

    /// A VJP with `dg/du = 1` at each time gives `sum_i dy/dr(t_i)`, for each method and
    /// linear solver.
    #[cfg(feature = "diffsl-llvm")]
    fn test_all_vjp_solver_variants() {
        let t_eval = [0.0, 0.25, 0.5, 1.0];
        let expected: f64 = t_eval
            .iter()
            .map(|&t| logistic_state_dr(LOGISTIC_X0, 2.0, t))
            .sum();
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
            OdeSolverType::Tsit45,
        ] {
            for linear_solver in [LinearSolverType::Default, LinearSolverType::Lu] {
                let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
                let (soln, checkpoint) = RuntimeSolve(&mut problem)
                    .solve_vjp_fwd(method, linear_solver, &t_eval)
                    .unwrap();
                for (i, &t) in t_eval.iter().enumerate() {
                    assert_close(
                        soln.ys.get_index(0, i),
                        logistic_state(LOGISTIC_X0, 2.0, t),
                        5e-4,
                        &format!("{method:?}/{linear_solver:?} y[{i}]"),
                    );
                }
                let nout = problem.eqn.nout();
                let dgdu = <<M as MatrixCommon>::V as DefaultDenseMatrix>::M::from_vec(
                    nout,
                    t_eval.len(),
                    vec![1.0; nout * t_eval.len()],
                    problem.context().to_owned(),
                );
                let gradient = RuntimeSolve(&mut problem)
                    .solve_vjp_bkwd(&checkpoint, &dgdu)
                    .unwrap();
                assert_eq!(gradient.len(), 1);
                assert_close(
                    gradient.get_index(0),
                    expected,
                    5e-4,
                    &format!("{method:?}/{linear_solver:?} VJP gradient"),
                );
            }
        }
    }

    #[cfg(feature = "diffsl-llvm")]
    fn test_all_adjoint_solver_variants() {
        let t_eval = [0.0, 0.25, 0.5, 1.0];
        for method in [
            OdeSolverType::Bdf,
            OdeSolverType::Esdirk34,
            OdeSolverType::TrBdf2,
        ] {
            let mut problem = build_problem::<diffsol::LlvmModule>(logistic_diffsl_code());
            let (soln, checkpoint) = RuntimeSolve(&mut problem)
                .solve_adjoint_fwd(method, LinearSolverType::Default, &t_eval)
                .unwrap();
            let dgdu = <<M as MatrixCommon>::V as DefaultDenseMatrix>::M::zeros(
                problem.eqn.nout(),
                soln.ts.len(),
                problem.context().to_owned(),
            );
            let gradient = RuntimeSolve(&mut problem)
                .solve_adjoint_bkwd(
                    OdeSolverType::Bdf,
                    LinearSolverType::Default,
                    &checkpoint,
                    &dgdu,
                    &soln.ts,
                )
                .unwrap();
            assert_eq!(gradient.len(), 1);
            assert!(gradient.get_index(0).is_finite());
        }
    }

    #[cfg(feature = "diffsl-cranelift")]
    #[test]
    fn runtime_dispatch_solves_all_variants_for_cranelift() {
        test_all_solver_variants::<diffsol::CraneliftJitModule>();
        test_all_solver_variants_with_lu::<diffsol::CraneliftJitModule>();
    }

    #[cfg(feature = "diffsl-cranelift")]
    #[test]
    fn runtime_dispatch_solves_all_hybrid_variants_for_cranelift() {
        test_all_hybrid_solver_variants::<diffsol::CraneliftJitModule>();
        test_all_hybrid_solver_variants_with_lu::<diffsol::CraneliftJitModule>();
        assert_direct_hybrid_restart_path_for_method::<diffsol::CraneliftJitModule>(
            OdeSolverType::Esdirk34,
        );
        assert_direct_hybrid_restart_path_for_method::<diffsol::CraneliftJitModule>(
            OdeSolverType::TrBdf2,
        );
        assert_direct_hybrid_restart_path_for_method::<diffsol::CraneliftJitModule>(
            OdeSolverType::Tsit45,
        );
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn runtime_dispatch_solves_all_variants_for_llvm() {
        test_all_solver_variants::<diffsol::LlvmModule>();
        test_all_solver_variants_with_lu::<diffsol::LlvmModule>();
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn runtime_dispatch_solves_all_hybrid_variants_for_llvm() {
        test_all_hybrid_solver_variants::<diffsol::LlvmModule>();
        test_all_hybrid_solver_variants_with_lu::<diffsol::LlvmModule>();
        assert_direct_hybrid_restart_path_for_method::<diffsol::LlvmModule>(
            OdeSolverType::Esdirk34,
        );
        assert_direct_hybrid_restart_path_for_method::<diffsol::LlvmModule>(OdeSolverType::TrBdf2);
        assert_direct_hybrid_restart_path_for_method::<diffsol::LlvmModule>(OdeSolverType::Tsit45);
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn runtime_dispatch_solves_all_forward_sensitivity_variants_for_llvm() {
        test_all_sensitivity_solver_variants();
        test_lu_sensitivity_and_adjoint_solver_variants();
        test_direct_hybrid_sensitivity_restart_paths();
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn runtime_dispatch_solves_all_adjoint_variants_for_llvm() {
        test_all_adjoint_solver_variants();
        test_adjoint_backwards_methods_and_klu_branch();
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn runtime_dispatch_solves_all_vjp_variants_for_llvm() {
        test_all_vjp_solver_variants();
    }
}
