use log::{debug, info, trace};
use std::cell::Ref;

use crate::{
    error::{DiffsolError, OdeSolverError},
    AugmentedOdeEquations2, AugmentedOdeEquationsImplicit, Convergence, DefaultDenseMatrix,
    LinearSolver, NewtonNonlinearSolver, NoAug, NoLineSearch, StateRef, StateRefMut,
};

use num_traits::{abs, FromPrimitive, One, Signed, ToPrimitive, Zero};

use crate::ode_solver_error;
use crate::{
    matrix::MatrixRef, nonlinear_solver::root::RootFinder, op::bdf::BdfCallable,
    AugmentedOdeEquations, BdfState, DenseMatrix, JacobianUpdate, NonLinearOp, NonLinearSolver,
    OdeEquationsImplicit, OdeEquationsImplicitAdjoint, OdeEquationsImplicitSecondOrderAdjoint,
    OdeEquationsImplicitSens, OdeSolverMethod, OdeSolverProblem, OdeSolverState,
    OdeSolverStopReason, Op, Scalar, SensEquations, Vector, VectorRef, VectorView,
};

use super::adjoint::AdjointOdeSolverMethod;
use super::bdf_state::{BdfStepRecord, MAX_ORDER};
use crate::small::{SmallMat, SmallVec};

use super::config::BdfConfig;
use super::jacobian_update::solve_with_jacobian_updates;
use super::jacobian_update::SolverState;
use super::method::{
    at_stop_time, check_interpolate_bounds, check_interpolate_shape, check_interpolate_time,
    root_at_tstop, tstop_roundoff, AugmentedOdeSolverMethod,
};
use super::pi_controller::pi_controller_raw;
use super::sensitivities::SensitivitiesOdeSolverMethod;
use super::step_ad::{check_step_vjp_inputs, StepVjp};
use super::step_ad2::{check_step_vjp2_inputs, StepVjp2, Vjp2Work};
use super::OdeSolverStatistics;
use crate::{Scale, VectorViewMut};
use std::ops::MulAssign;

/// Length of a per-order BDF coefficient list — `gamma`, `alpha`, `error_const2`, the
/// interpolation weights.
const COEFFS_LEN: usize = MAX_ORDER + 1;

/// Capacity of a square per-order BDF coefficient block — the `R`, `U` and `R * U` matrices of
/// section 3.2 of [1].
const BLOCK_LEN: usize = COEFFS_LEN * COEFFS_LEN;

/// A per-order BDF coefficient list, sized once for the maximum order.
type BdfVec<T> = SmallVec<T, COEFFS_LEN>;

/// A square per-order BDF coefficient block, held at the current order.
type BdfMat<T> = SmallMat<T, BLOCK_LEN>;

impl<'a, M, Eqn, LS, AugEqn, Aug2Eqn> AugmentedOdeSolverMethod<'a, Eqn, AugEqn>
    for Bdf<'a, Eqn, LS, M, AugEqn, Aug2Eqn>
where
    Eqn: OdeEquationsImplicit,
    AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
    Aug2Eqn: AugmentedOdeEquationsImplicit<Eqn> + AugmentedOdeEquations2<Eqn>,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
    LS: LinearSolver<Eqn::M>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T>,
{
    fn into_state_and_eqn(mut self) -> (Self::State, Option<AugEqn>) {
        let callable = std::mem::take(&mut self.s_op);
        let state = self.into_state();
        (state, callable.map(|op| op.eqn))
    }
    fn augmented_eqn(&self) -> Option<&AugEqn> {
        self.s_op.as_ref().map(|op| op.eqn())
    }
    fn augmented_eqn_mut(&mut self) -> Option<&mut AugEqn> {
        self.s_op.as_mut().map(|op| &mut op.eqn)
    }
    fn state_and_augmented_eqn_mut(&mut self) -> Option<(StateRefMut<'_, Eqn::V>, &mut AugEqn)> {
        let state = self.state.as_mut();
        let augmented_eqn = self.s_op.as_mut().map(|op| &mut op.eqn)?;
        Some((state, augmented_eqn))
    }
}

impl<'a, M, Eqn, LS> SensitivitiesOdeSolverMethod<'a, Eqn>
    for Bdf<'a, Eqn, LS, M, SensEquations<'a, Eqn>>
where
    Eqn: OdeEquationsImplicitSens + 'a,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
    LS: LinearSolver<Eqn::M>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T>,
{
}

impl<'a, M, Eqn, LS, Solver, Aug2Eqn> AdjointOdeSolverMethod<'a, Eqn, Solver>
    for Bdf<'a, Eqn, LS, M, crate::AdjointEquations<'a, Eqn, Solver>, Aug2Eqn>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    Solver: OdeSolverMethod<'a, Eqn>,
    Aug2Eqn: AugmentedOdeEquationsImplicit<Eqn> + AugmentedOdeEquations2<Eqn>,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
    LS: LinearSolver<Eqn::M>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T>,
{
    fn set_adjoint_atol(&mut self, atol: Eqn::V) {
        // without a main equation, the nonlinear solves for the adjoint use `convergence`, and
        // those of the second augmented equations (if any) use `s2_convergence`, with the same
        // tolerance broadcast over their extra channels
        self.convergence.set_atol(atol.clone());
        self.s2_convergence.set_atol(atol.clone());
        self.augmented_eqn_mut().unwrap().set_atol(atol);
    }
}

// notes quadrature.
// ndf formula rearranged to [2]:
// (1 - kappa) * gamma_k * (y_{n+1} - y^0_{n+1}) + (\sum_{m=1}^k gamma_m * y^m_n) - h * F(t_{n+1}, y_{n+1}) = 0 (1)
// where d = y_{n+1} - y^0_{n+1}
// and y^0_{n+1} = \sum_{m=0}^k y^m_n
//
// 1. use (1) to calculate d explicitly
// 2. use d to update the differences matrix
// 3. use d to calculate the predicted solution y_{n+1}

/// Implements a Backward Difference formula (BDF) implicit multistep integrator.
///
/// The basic algorithm is derived in \[1\]. This
/// particular implementation follows that implemented in the Matlab routine ode15s
/// described in \[2\] and the SciPy implementation
/// /[3/], which features the NDF formulas for improved
/// stability with associated differences in the error constants, and calculates
/// the jacobian at J(t_{n+1}, y^0_{n+1}). This implementation was based on that
/// implemented in the SciPy library \[3\], which also mainly
/// follows \[2\] but uses the more standard Jacobian update.
///
/// # References
///
/// \[1\] Byrne, G. D., & Hindmarsh, A. C. (1975). A polyalgorithm for the numerical solution of ordinary differential equations. ACM Transactions on Mathematical Software (TOMS), 1(1), 71-96.
/// \[2\] Shampine, L. F., & Reichelt, M. W. (1997). The matlab ode suite. SIAM journal on scientific computing, 18(1), 1-22.
/// \[3\] Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., ... & Van Mulbregt, P. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. Nature methods, 17(3), 261-272.
pub struct Bdf<
    'a,
    Eqn: OdeEquationsImplicit,
    LS: LinearSolver<Eqn::M>,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C> = <<Eqn as Op>::V as DefaultDenseMatrix>::M,
    AugmentedEqn: AugmentedOdeEquationsImplicit<Eqn> = NoAug<Eqn>,
    Aug2Eqn: AugmentedOdeEquationsImplicit<Eqn> + AugmentedOdeEquations2<Eqn> = NoAug<Eqn>,
> where
    Eqn::V: DefaultDenseMatrix,
{
    nonlinear_solver: NewtonNonlinearSolver<Eqn::M, LS, NoLineSearch>,
    convergence: Convergence<'a, Eqn::V>,
    /// Convergence of the sensitivity/vjp solves alongside the main equations
    s_convergence: Convergence<'a, Eqn::V>,
    /// Convergence of the solves of the second augmented equations
    s2_convergence: Convergence<'a, Eqn::V>,
    vjp_convergence: Convergence<'a, Eqn::V>,
    /// The second-order terms of [StepVjp2::step_vjp2], for the last number of losses
    vjp2_work: Option<Vjp2Work<Eqn::V>>,
    ode_problem: &'a OdeSolverProblem<Eqn>,
    op: Option<BdfCallable<&'a Eqn>>,
    y_delta: Eqn::V,
    g_delta: Eqn::V,
    y_predict: Eqn::V,
    /// The corrector's iterate, which is the corrected solution `y_{n+1}` once the solve
    /// succeeds.
    y_new: Eqn::V,
    t_predict: Eqn::T,
    s_predict: Eqn::V,
    s_op: Option<BdfCallable<AugmentedEqn>>,
    /// step deltas of the augmented state, one channel per batch lane
    s_deltas: Eqn::V,
    sg_deltas: Eqn::V,
    /// The second augmented equations (see [AugmentedOdeEquations2]), solved after `s_op`
    s2_op: Option<BdfCallable<Aug2Eqn>>,
    s2_predict: Eqn::V,
    /// step deltas of the state of the second augmented equations
    s2_deltas: Eqn::V,
    /// step deltas of the output of the second augmented equations
    sg2_deltas: Eqn::V,
    /// The U matrix of section 3.2 of [1], `(order+1) x (order+1)` on the host.
    /// Rebuilt only when the order changes.
    u: BdfMat<Eqn::T>,
    alpha: BdfVec<Eqn::T>,
    /// The `gamma` coefficients of section 2 of [1].
    gamma: BdfVec<Eqn::T>,
    error_const2: BdfVec<Eqn::T>,
    statistics: OdeSolverStatistics,
    state: BdfState<Eqn::V, M>,
    tstop: Option<Eqn::T>,
    root_finder: Option<RootFinder<Eqn::V>>,
    jacobian_update: JacobianUpdate<Eqn::T>,
    /// the step ended at a root or tstop, so the caller may still change h before the next step
    jacobian_check_pending: bool,
    config: BdfConfig<Eqn::T>,
}

impl<M, Eqn, LS, AugmentedEqn, Aug2Eqn> Clone for Bdf<'_, Eqn, LS, M, AugmentedEqn, Aug2Eqn>
where
    Eqn: OdeEquationsImplicit,
    LS: LinearSolver<Eqn::M>,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    AugmentedEqn: AugmentedOdeEquationsImplicit<Eqn>,
    Aug2Eqn: AugmentedOdeEquationsImplicit<Eqn> + AugmentedOdeEquations2<Eqn>,
    Eqn::V: DefaultDenseMatrix,
{
    fn clone(&self) -> Self {
        let problem = self.ode_problem;
        let mut nonlinear_solver = NewtonNonlinearSolver::new(LS::default(), NoLineSearch);
        let op = if let Some(op) = self.op.as_ref() {
            let op = op.clone_state(&self.ode_problem.eqn);
            nonlinear_solver.set_problem(&op);
            Some(op)
        } else {
            None
        };
        let s_op = self.s_op.as_ref().map(|op| {
            let op = op.clone_state(op.eqn().clone());
            op
        });
        let mut convergence = self.convergence.clone();
        convergence.reset_eta();
        let s2_op = self
            .s2_op
            .as_ref()
            .map(|op| op.clone_state(op.eqn().clone()));
        let mut s_convergence = self.s_convergence.clone();
        s_convergence.reset_eta();
        let mut s2_convergence = self.s2_convergence.clone();
        s2_convergence.reset_eta();
        let mut vjp_convergence = self.vjp_convergence.clone();
        vjp_convergence.reset_eta();
        Self {
            s_convergence,
            s2_convergence,
            vjp_convergence,
            vjp2_work: None,
            s2_op,
            s2_predict: self.s2_predict.clone(),
            s2_deltas: self.s2_deltas.clone(),
            sg2_deltas: self.sg2_deltas.clone(),
            nonlinear_solver,
            ode_problem: problem,
            convergence,
            op,
            s_op,
            y_delta: self.y_delta.clone(),
            g_delta: self.g_delta.clone(),
            y_predict: self.y_predict.clone(),
            y_new: self.y_new.clone(),
            t_predict: self.t_predict,
            s_predict: self.s_predict.clone(),
            s_deltas: self.s_deltas.clone(),
            sg_deltas: self.sg_deltas.clone(),
            u: self.u,
            alpha: self.alpha,
            gamma: self.gamma,
            error_const2: self.error_const2,
            statistics: OdeSolverStatistics::default(),
            state: self.state.clone(),
            tstop: self.tstop,
            root_finder: self.root_finder.clone(),
            jacobian_update: self.jacobian_update.clone(),
            jacobian_check_pending: self.jacobian_check_pending,
            config: self.config.clone(),
        }
    }
}

impl<'a, M, Eqn, LS, AugmentedEqn, Aug2Eqn> Drop for Bdf<'a, Eqn, LS, M, AugmentedEqn, Aug2Eqn>
where
    Eqn: OdeEquationsImplicit,
    LS: LinearSolver<Eqn::M>,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    AugmentedEqn: AugmentedOdeEquationsImplicit<Eqn>,
    Aug2Eqn: AugmentedOdeEquationsImplicit<Eqn> + AugmentedOdeEquations2<Eqn>,
    Eqn::V: DefaultDenseMatrix,
{
    fn drop(&mut self) {
        info!("BDF Solver Statistics: {}", self.statistics);
    }
}

impl<'a, M, Eqn, LS, AugmentedEqn> Bdf<'a, Eqn, LS, M, AugmentedEqn>
where
    AugmentedEqn: AugmentedOdeEquations<Eqn> + OdeEquationsImplicit,
    Eqn: OdeEquationsImplicit,
    Eqn::V: DefaultDenseMatrix,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
    LS: LinearSolver<Eqn::M>,
{
    pub fn new(
        problem: &'a OdeSolverProblem<Eqn>,
        state: BdfState<Eqn::V, M>,
        linear_solver: LS,
    ) -> Result<Self, DiffsolError> {
        Self::_new(
            problem,
            state,
            linear_solver,
            true,
            BdfConfig::new(&problem.ode_options),
        )
    }

    pub fn new_augmented(
        state: BdfState<Eqn::V, M>,
        problem: &'a OdeSolverProblem<Eqn>,
        augmented_eqn: AugmentedEqn,
        linear_solver: LS,
    ) -> Result<Self, DiffsolError> {
        Self::new_augmented_with_config(
            state,
            problem,
            augmented_eqn,
            linear_solver,
            BdfConfig::new(&problem.ode_options),
        )
    }

    pub fn new_augmented_with_config(
        state: BdfState<Eqn::V, M>,
        problem: &'a OdeSolverProblem<Eqn>,
        augmented_eqn: AugmentedEqn,
        linear_solver: LS,
        config: BdfConfig<Eqn::T>,
    ) -> Result<Self, DiffsolError> {
        Self::_new_augmented(state, problem, augmented_eqn, None, linear_solver, config)
    }
}

impl<'a, M, Eqn, LS, AugmentedEqn, Aug2Eqn> Bdf<'a, Eqn, LS, M, AugmentedEqn, Aug2Eqn>
where
    AugmentedEqn: AugmentedOdeEquations<Eqn> + OdeEquationsImplicit,
    Aug2Eqn: AugmentedOdeEquations2<Eqn> + OdeEquationsImplicit,
    Eqn: OdeEquationsImplicit,
    Eqn::V: DefaultDenseMatrix,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
    LS: LinearSolver<Eqn::M>,
{
    /// The second augmented equations (see [AugmentedOdeEquations2]), if any.
    pub fn augmented2_eqn(&self) -> Option<&Aug2Eqn> {
        self.s2_op.as_ref().map(|op| op.eqn())
    }

    /// The state was changed after its differences were made (see [BdfState::as_mut]), so the
    /// next step makes the differences first order again.
    fn is_state_modified(&self) -> bool {
        !self.state.diff_initialised
    }

    /// The state, the augmented equations and the second augmented equations, to change the
    /// state with the equations (for example to make it consistent after a change), if the
    /// solver has both augmented equations.
    pub(crate) fn state_and_augmented_eqns_mut(
        &mut self,
    ) -> Option<(StateRefMut<'_, Eqn::V>, &mut AugmentedEqn, &mut Aug2Eqn)> {
        let augmented_eqn = self.s_op.as_mut().map(|op| &mut op.eqn)?;
        let aug2 = self.s2_op.as_mut().map(|op| &mut op.eqn)?;
        Some((self.state.as_mut(), augmented_eqn, aug2))
    }

    /// A solver for the main equations, the augmented equations `augmented_eqn`, and the second
    /// augmented equations `aug2` (see [AugmentedOdeEquations2]), which the solver solves after
    /// `augmented_eqn` at each step.
    ///
    /// # Errors
    /// Returns an error if `augmented_eqn` or `aug2` does not integrate the main equations, if
    /// `aug2` has an output or error control, or if the state does not hold the state of `aug2`.
    pub fn new_augmented2(
        state: BdfState<Eqn::V, M>,
        problem: &'a OdeSolverProblem<Eqn>,
        augmented_eqn: AugmentedEqn,
        aug2: Aug2Eqn,
        linear_solver: LS,
    ) -> Result<Self, DiffsolError> {
        Self::_new_augmented(
            state,
            problem,
            augmented_eqn,
            Some(aug2),
            linear_solver,
            BdfConfig::new(&problem.ode_options),
        )
    }

    fn _new(
        problem: &'a OdeSolverProblem<Eqn>,
        mut state: BdfState<Eqn::V, M>,
        linear_solver: LS,
        integrate_main_eqn: bool,
        config: BdfConfig<Eqn::T>,
    ) -> Result<Self, DiffsolError> {
        let mut nonlinear_solver = NewtonNonlinearSolver::new(linear_solver, NoLineSearch);
        // kappa values for difference orders, taken from Table 1 of [1]
        let kappa: [Eqn::T; 6] = [
            Eqn::T::zero(),
            <Eqn::T as FromPrimitive>::from_f64(-0.1850).unwrap(),
            -Eqn::T::one() / <Eqn::T as FromPrimitive>::from_f64(9.0).unwrap(),
            <Eqn::T as FromPrimitive>::from_f64(-0.0823).unwrap(),
            <Eqn::T as FromPrimitive>::from_f64(-0.0415).unwrap(),
            Eqn::T::zero(),
        ];

        let mut alpha = BdfVec::zeros(COEFFS_LEN);
        let mut gamma = BdfVec::zeros(COEFFS_LEN);
        let mut error_const2 = BdfVec::from_slice(&[Eqn::T::one(); COEFFS_LEN]);

        #[allow(clippy::needless_range_loop)]
        for i in 1..=MAX_ORDER {
            let i_t = <Eqn::T as FromPrimitive>::from_f64(i as f64).unwrap();
            let one_over_i = Eqn::T::one() / i_t;
            let one_over_i_plus_one = Eqn::T::one() / (i_t + Eqn::T::one());
            gamma[i] = gamma[i - 1] + one_over_i;
            alpha[i] = Eqn::T::one() / ((Eqn::T::one() - kappa[i]) * gamma[i]);
            let error_const2_i = kappa[i] * gamma[i] + one_over_i_plus_one;
            error_const2[i] = error_const2_i * error_const2_i;
        }

        state.check_consistent_with_problem(problem)?;

        // without the main equations this is an adjoint solve, whose state has tolerances of its own
        let (rtol, atol) = if integrate_main_eqn {
            (problem.rtol, &problem.atol)
        } else {
            (
                problem.adjoint_rtol.unwrap_or(problem.rtol),
                problem.adjoint_atol.as_ref().unwrap_or(&problem.atol),
            )
        };
        let mut convergence =
            Convergence::with_tolerance(rtol, atol, problem.ode_options.nonlinear_solver_tolerance);
        let options = &problem.ode_options;
        convergence.set_max_iter(options.max_nonlinear_solver_iterations);

        let mut derivative_convergence = convergence.clone();
        derivative_convergence.set_tolerance(options.derivative_solve_tolerance);
        derivative_convergence.set_max_iter(options.derivative_solve_max_iter);
        let s_convergence = derivative_convergence.clone();
        // in an adjoint solve, the second augmented equations (μ) are adjoint equations as the
        // first (λ), so they use the settings of the nonlinear solver, as λ does
        let s2_convergence = if integrate_main_eqn {
            derivative_convergence.clone()
        } else {
            convergence.clone()
        };

        // The first update of a transposed solve in StepVjp::step_vjp often
        // has an initial transient, so mark this
        let mut vjp_convergence = derivative_convergence;
        vjp_convergence.set_transient_updates(1);

        // this can change the order, which the Newton matrix depends on
        state.set_problem(problem)?;

        let op = if integrate_main_eqn {
            // setup linear solver for first step
            let mut bdf_callable = BdfCallable::new(&problem.eqn, problem.context().clone());
            bdf_callable.set_c(state.h, alpha[state.order]);
            nonlinear_solver.set_problem(&bdf_callable);
            nonlinear_solver.reset_jacobian(&bdf_callable, &state.y, state.t)?;
            Some(bdf_callable)
        } else {
            None
        };

        let ctx = problem.eqn.context();
        let root_finder = if integrate_main_eqn {
            problem.eqn.root().map(|root_fn| {
                let root_finder =
                    RootFinder::new(root_fn.nout(), problem.eqn.nstates(), ctx.clone());
                root_finder.init(&root_fn, &state.y, state.t);
                root_finder
            })
        } else {
            None
        };

        // (re)allocate internal state
        let nstates = problem.eqn.rhs().nstates();

        let y_delta = <Eqn::V as Vector>::zeros(nstates, ctx.clone());
        let y_predict = <Eqn::V as Vector>::zeros(nstates, ctx.clone());
        let y_new = <Eqn::V as Vector>::zeros(nstates, ctx.clone());

        let nout = if problem.integrate_out {
            problem.eqn.nout()
        } else {
            0
        };
        let g_delta = <Eqn::V as Vector>::zeros(nout, ctx.clone());

        // init U matrix (deps only on order so need to update whenever order changes)
        let u = Self::_compute_r(state.order, Eqn::T::one());

        // the first Newton matrix is for this step size, as after a checkpoint
        let mut jacobian_update = JacobianUpdate::new(options);
        jacobian_update.update_rhs_jacobian(state.h * alpha[state.order]);

        Ok(Self {
            convergence,
            s_convergence,
            s2_convergence,
            vjp_convergence,
            vjp2_work: None,
            s_op: None,
            s2_op: None,
            s2_predict: Eqn::V::zeros(0, ctx.clone()),
            s2_deltas: Eqn::V::zeros(0, ctx.clone()),
            sg2_deltas: Eqn::V::zeros(0, ctx.clone()),
            op,
            ode_problem: problem,
            nonlinear_solver,
            y_delta,
            y_predict,
            y_new,
            t_predict: Eqn::T::zero(),
            s_predict: Eqn::V::zeros(0, ctx.clone()),
            s_deltas: Eqn::V::zeros(0, ctx.clone()),
            sg_deltas: Eqn::V::zeros(0, ctx.clone()),
            g_delta,
            gamma,
            alpha,
            error_const2,
            u,
            statistics: OdeSolverStatistics {
                number_of_linear_solver_setups: if integrate_main_eqn { 1 } else { 0 },
                number_of_linear_solver_setups_from_checkpoint: if integrate_main_eqn {
                    1
                } else {
                    0
                },
                ..OdeSolverStatistics::default()
            },
            state,
            tstop: None,
            root_finder,
            jacobian_update,
            jacobian_check_pending: false,
            config,
        })
    }

    fn _new_augmented(
        state: BdfState<Eqn::V, M>,
        problem: &'a OdeSolverProblem<Eqn>,
        augmented_eqn: AugmentedEqn,
        aug2: Option<Aug2Eqn>,
        linear_solver: LS,
        config: BdfConfig<Eqn::T>,
    ) -> Result<Self, DiffsolError> {
        state.check_sens_consistent_with_problem(problem, &augmented_eqn)?;
        if let Some(aug2) = aug2.as_ref() {
            state.check_sens2_consistent_with_problem(problem, &augmented_eqn, aug2)?;
        }

        let integrate_main_eqn = augmented_eqn.integrate_main_eqn();
        let mut ret = Self::_new(problem, state, linear_solver, integrate_main_eqn, config)?;

        ret.state.set_augmented_problem(problem, &augmented_eqn)?;

        // allocate internal state for augmented equations (sensitivities or adjoints).
        // The augmented equations have B * C batches, where B is the number of batches
        // and C is the number of channels per batch (C = nparams for sensitivities, C = nout for adjoints).
        let nstates = problem.eqn.rhs().nstates();
        let aug_ctx = augmented_eqn.aug_context().clone();
        ret.s_op = if integrate_main_eqn {
            let mut bdf_callable = BdfCallable::new_no_jacobian(augmented_eqn, aug_ctx.clone());
            bdf_callable.set_c(ret.state.h, ret.alpha[ret.state.order]);
            Some(bdf_callable)
        } else {
            let mut bdf_callable = BdfCallable::new(augmented_eqn, aug_ctx.clone());
            bdf_callable.set_c(ret.state.h, ret.alpha[ret.state.order]);
            ret.nonlinear_solver.set_problem(&bdf_callable);
            ret.nonlinear_solver
                .reset_jacobian(&bdf_callable, &ret.state.s, ret.state.t)?;
            ret.statistics
                .record_linear_solver_setup(SolverState::Checkpoint);
            Some(bdf_callable)
        };

        ret.s_deltas = <Eqn::V as Vector>::zeros(nstates, aug_ctx.clone());
        ret.s_predict = <Eqn::V as Vector>::zeros(nstates, aug_ctx.clone());
        if let Some(out) = ret.s_op.as_ref().unwrap().eqn().out() {
            ret.sg_deltas = <Eqn::V as Vector>::zeros(out.nout(), aug_ctx);
        }
        if let Some(aug2) = aug2 {
            if !ret.state.s2diff_initialised {
                ret.state.initialise_s2diff_to_first_order();
            }
            let aug2_ctx = aug2.aug_context().clone();
            if let Some(out) = aug2.out() {
                if !ret.state.sg2diff_initialised {
                    ret.state.initialise_sg2diff_to_first_order();
                }
                ret.sg2_deltas = <Eqn::V as Vector>::zeros(out.nout(), aug2_ctx.clone());
            }
            let mut bdf_callable = BdfCallable::new_no_jacobian(aug2, aug2_ctx.clone());
            bdf_callable.set_c(ret.state.h, ret.alpha[ret.state.order]);
            ret.s2_op = Some(bdf_callable);
            ret.s2_deltas = <Eqn::V as Vector>::zeros(nstates, aug2_ctx.clone());
            ret.s2_predict = <Eqn::V as Vector>::zeros(nstates, aug2_ctx);
        }
        Ok(ret)
    }

    /// The `(order+1) x (order+1)` R matrix.
    ///
    /// Entries are given by the first equation on page 8 of [1]. This is used to update the
    /// differences matrix when step size h is varied according to `factor = h_{n+1} / h_n`.
    ///
    /// Note that the U matrix also defined in the same section can also be found using
    /// `factor = 1`, which corresponds to R with a constant step size.
    fn _compute_r(order: usize, factor: Eqn::T) -> BdfMat<Eqn::T> {
        let n = order + 1;
        let mut r = BdfMat::zeros(n, n);
        // one column at a time, so the recurrence walks a slice rather than assuming how the
        // block is packed
        for j in 0..n {
            let j_t = <Eqn::T as FromPrimitive>::from_f64(j as f64).unwrap();
            let col = r.as_col_slice_mut(j);

            // r[0, j] = 1
            col[0] = Eqn::T::one();

            // r[i, j] = r[i-1, j] * (i - 1 - factor * j) / i
            for i in 1..n {
                let i_t = <Eqn::T as FromPrimitive>::from_f64(i as f64).unwrap();
                col[i] = col[i - 1] * (i_t - Eqn::T::one() - factor * j_t) / i_t;
            }
        }
        r
    }

    /// The Newton matrix has changed, so forget the convergence rates measured with the old one.
    fn reset_etas(&mut self) {
        self.convergence.reset_eta();
        self.s_convergence.reset_eta();
        self.s2_convergence.reset_eta();
        self.vjp_convergence.reset_eta();
    }

    /// Record the step size the step ended with, once any rescale at its end is done.
    fn record_h_end(&mut self) {
        let h = self.state.h;
        if let Some(record) = self.state.last_step.as_mut() {
            record.h_end = h;
        }
    }

    /// Update the Newton matrix as the Jacobian update schedule says for `state`, with `c` the
    /// coefficient it is for. A refreshed Jacobian is evaluated at `at` (a state and time), or at
    /// the solver's state if `None`. Returns whether the matrix was updated.
    /// If the factorisation fails, the error is returned and the Jacobian is left unset, so
    /// that [Self::step] tries it again.
    fn _jacobian_updates_at(
        &mut self,
        c: Eqn::T,
        state: SolverState,
        at: Option<(&Eqn::V, Eqn::T)>,
    ) -> Result<bool, DiffsolError> {
        if self.jacobian_update.check_rhs_jacobian_update(c, &state) {
            return self.refresh_jacobian_at(c, state, at);
        }
        let (y, t) = at.unwrap_or((&self.state.y, self.state.t));
        let did_update = if self.jacobian_update.check_jacobian_update(c, &state) {
            let did_reset = if let Some(op) = self.op.as_mut() {
                self.nonlinear_solver.reset_jacobian(op, y, t)?;
                true
            } else if let Some(s_op) = self.s_op.as_mut() {
                self.nonlinear_solver
                    .reset_jacobian(s_op, &self.state.s, self.state.t)?;
                true
            } else {
                false
            };
            self.jacobian_update.update_jacobian(c);
            self.reset_etas();
            did_reset
        } else {
            false
        };

        if did_update {
            self.statistics.record_linear_solver_setup(state);
        }
        Ok(did_update)
    }

    /// Evaluate the rhs Jacobian at `at` (a state and time), or at the solver's state if `None`,
    /// and rebuild the Newton matrix from it for `c`, recorded as an update for `state`. Returns
    /// whether the matrix was updated.
    fn refresh_jacobian_at(
        &mut self,
        c: Eqn::T,
        state: SolverState,
        at: Option<(&Eqn::V, Eqn::T)>,
    ) -> Result<bool, DiffsolError> {
        let (y, t) = at.unwrap_or((&self.state.y, self.state.t));
        let did_update = if let Some(op) = self.op.as_mut() {
            op.set_jacobian_is_stale();
            self.nonlinear_solver.reset_jacobian(op, y, t)?;
            true
        } else if let Some(s_op) = self.s_op.as_mut() {
            s_op.set_jacobian_is_stale();
            self.nonlinear_solver
                .reset_jacobian(s_op, &self.state.s, self.state.t)?;
            true
        } else {
            false
        };
        self.jacobian_update.update_rhs_jacobian(c);
        self.jacobian_update.update_jacobian(c);
        self.reset_etas();
        if did_update {
            self.statistics.record_linear_solver_setup(state);
        }
        Ok(did_update)
    }

    /// Update the Newton matrix after a failed solve of the augmented equations: with the main
    /// equations, to the exact matrix of that solve, from the rhs Jacobian at the solution of the
    /// step's corrector.
    fn sens_jacobian_update(
        &mut self,
        c: Eqn::T,
        t_new: Eqn::T,
        state: SolverState,
    ) -> Result<bool, DiffsolError> {
        if self.op.is_none() {
            return self._jacobian_updates_at(c, state, None);
        }
        let y_new = self.y_new.clone();
        self.refresh_jacobian_at(c, state, Some((&y_new, t_new)))
    }

    fn _update_step_size(&mut self, factor: Eqn::T, order: usize) -> Result<Eqn::T, DiffsolError> {
        let new_h =
            super::config::limit_timestep(self.state.h, factor, self.config.maximum_timestep)?;
        let capped = new_h != factor * self.state.h;
        let order_changed = order != self.state.order;
        if order_changed {
            self.state.order = order;
            self.u = Self::_compute_r(order, Eqn::T::one());
        }
        if !capped || new_h != self.state.h || order_changed {
            // Preserve the original factor when the cap does not change the proposal.
            let factor = if capped { new_h / self.state.h } else { factor };
            self._rescale_step_size(factor, new_h);
        }
        // if step size too small, then fail
        if self.state.h.abs() < self.config.minimum_timestep {
            return Err(DiffsolError::from(OdeSolverError::StepSizeTooSmall {
                time: self.state.t.to_f64().unwrap(),
            }));
        }

        Ok(new_h)
    }

    fn _rescale_step_size(&mut self, factor: Eqn::T, new_h: Eqn::T) {
        //If step size h is changed then also need to update the terms in
        //the first equation of page 9 of [1]:
        //
        //- constant c = h / (1-kappa) gamma_k term
        //- lu factorisation of (M - c * J) used in newton iteration (same equation)

        self.state.n_equal_steps = 0;

        // update D using equations in section 3.2 of [1]
        let order = self.state.order;
        let ru = Self::_compute_r(order, factor).mat_mul(&self.u);
        {
            if self.op.is_some() {
                Self::_update_diff_for_step_size(&ru, &mut self.state.diff, order);
                if self.ode_problem.integrate_out {
                    Self::_update_diff_for_step_size(&ru, &mut self.state.gdiff, order);
                }
            }
            if self.s_op.is_some() {
                Self::_update_diff_for_step_size(&ru, &mut self.state.sdiff, order);
                // no output sensitivities to rescale when the augmented equations have no output
                if self.state.sgdiff.nrows() > 0 {
                    Self::_update_diff_for_step_size(&ru, &mut self.state.sgdiff, order);
                }
            }
            if self.s2_op.is_some() {
                Self::_update_diff_for_step_size(&ru, &mut self.state.s2diff, order);
                if self.state.sg2diff.nrows() > 0 {
                    Self::_update_diff_for_step_size(&ru, &mut self.state.sg2diff, order);
                }
            }
        }

        self.state.h = new_h;
        self._set_c();
    }

    /// Set the BDF coefficient `c` of the operators for the current step size and order, which
    /// changes the Newton matrix, so the convergence rate estimates are reset.
    fn _set_c(&mut self) {
        let (h, alpha) = (self.state.h, self.alpha[self.state.order]);
        if let Some(op) = self.op.as_mut() {
            op.set_c(h, alpha);
        }
        if let Some(s_op) = self.s_op.as_mut() {
            s_op.set_c(h, alpha);
        }
        if let Some(s2_op) = self.s2_op.as_mut() {
            s2_op.set_c(h, alpha);
        }
        self.convergence.reset_eta_timestep_change();
        self.s_convergence.reset_eta_timestep_change();
        self.s2_convergence.reset_eta_timestep_change();
    }

    // D[0:order+1] = D[0:order+1] * R * U
    fn _update_diff_for_step_size(ru: &BdfMat<Eqn::T>, diff: &mut M, order: usize) {
        diff.mul_cols_by(order + 1, ru.as_slice());
    }

    fn calculate_output_delta(&mut self) {
        // integrate output function
        let state = &mut self.state;
        // with no output function the output is the identity on the state
        match self.ode_problem.eqn.out() {
            Some(out) => out.call_inplace(&self.y_new, self.t_predict, &mut state.dg),
            None => state.dg.copy_from(&self.y_new),
        }
        self.op.as_ref().unwrap().integrate_out(
            &state.dg,
            &state.gdiff,
            &self.gamma.as_slice()[1..],
            self.alpha.as_slice(),
            state.order,
            &mut self.g_delta,
        );
    }

    /// As [Self::calculate_sens_output_delta], for the output of the second augmented equations.
    fn calculate_sens2_output_delta(&mut self) {
        let state = &mut self.state;
        let s2_op = self.s2_op.as_ref().unwrap();
        let out = s2_op.eqn().out().unwrap();
        out.call_inplace(&state.s2, self.t_predict, &mut state.dsg2);
        s2_op.integrate_out(
            &state.dsg2,
            &state.sg2diff,
            &self.gamma.as_slice()[1..],
            self.alpha.as_slice(),
            state.order,
            &mut self.sg2_deltas,
        );
    }

    fn calculate_sens_output_delta(&mut self) {
        let state = &mut self.state;
        let s_op = self.s_op.as_ref().unwrap();

        // integrate sensitivity output equations, all channels at once
        let out = s_op.eqn().out().unwrap();
        out.call_inplace(&state.s, self.t_predict, &mut state.dsg);

        s_op.integrate_out(
            &state.dsg,
            &state.sgdiff,
            &self.gamma.as_slice()[1..],
            self.alpha.as_slice(),
            state.order,
            &mut self.sg_deltas,
        );
    }

    fn update_differences_and_integrate_out(&mut self) {
        let order = self.state.order;
        let state = &mut self.state;

        // update differences
        Self::_update_diff(order, &self.y_delta, &mut state.diff);

        // integrate output function
        if self.ode_problem.integrate_out {
            Self::_predict_using_diff(&mut state.g, &state.gdiff, order);
            state.g.axpy(Eqn::T::one(), &self.g_delta, Eqn::T::one());

            // update output difference
            Self::_update_diff(order, &self.g_delta, &mut state.gdiff);
        }

        // do the same for sensitivities, every channel in one operation
        if let Some(s_op) = self.s_op.as_ref() {
            // update sensitivity differences
            Self::_update_diff(order, &self.s_deltas, &mut state.sdiff);

            // integrate sensitivity output equations
            if s_op.eqn().out().is_some() {
                Self::_predict_using_diff(&mut state.sg, &state.sgdiff, order);
                state.sg.axpy(Eqn::T::one(), &self.sg_deltas, Eqn::T::one());

                // update sensitivity output difference
                Self::_update_diff(order, &self.sg_deltas, &mut state.sgdiff);
            }
        }
        if let Some(s2_op) = self.s2_op.as_ref() {
            Self::_update_diff(order, &self.s2_deltas, &mut state.s2diff);
            if s2_op.eqn().out().is_some() {
                Self::_predict_using_diff(&mut state.sg2, &state.sg2diff, order);
                state
                    .sg2
                    .axpy(Eqn::T::one(), &self.sg2_deltas, Eqn::T::one());
                Self::_update_diff(order, &self.sg2_deltas, &mut state.sg2diff);
            }
        }
    }

    fn _update_diff(order: usize, d: &Eqn::V, diff: &mut M) {
        //update of difference equations can be done efficiently
        //by reusing d and D.
        //
        //From first equation on page 4 of [1]:
        //d = y_n - y^0_n = D^{k + 1} y_n
        //
        //Standard backwards difference gives
        //D^{j + 1} y_n = D^{j} y_n - D^{j} y_{n - 1}
        //
        //Combining these gives the following algorithm
        //(see DenseMatrix::update_backward_diff)
        diff.update_backward_diff(order, d);
    }

    // predict forward to new step (eq 2 in [1])
    //
    // This is a gemv over the columns [0..order] of diff
    fn _predict_using_diff(y_predict: &mut Eqn::V, diff: &M, order: usize) {
        let ones = [Eqn::T::one(); COEFFS_LEN];
        diff.gemv_cols(
            0,
            order + 1,
            Eqn::T::one(),
            &ones,
            Eqn::T::zero(),
            y_predict,
        );
    }

    fn _predict_forward(&mut self) {
        let state = &self.state;
        Self::_predict_using_diff(&mut self.y_predict, &state.diff, state.order);

        // update psi and c (h, D, y0 has changed)
        if let Some(op) = self.op.as_mut() {
            op.set_psi_and_y0(
                &state.diff,
                &self.gamma.as_slice()[1..],
                self.alpha.as_slice(),
                state.order,
                &self.y_predict,
            );
        }

        // update time
        let t_new = state.t + state.h;
        self.t_predict = t_new;
    }

    fn handle_tstop(
        &mut self,
        tstop: Eqn::T,
    ) -> Result<Option<OdeSolverStopReason<Eqn::T>>, DiffsolError> {
        let at_stop = at_stop_time(self.state.t, self.state.h, tstop);
        if !matches!(at_stop, Ok(false)) {
            self.tstop = None;
        }
        if at_stop? {
            self.state.t = tstop;
            return Ok(Some(OdeSolverStopReason::TstopReached));
        }
        // adjust the step size if the next step would overshoot tstop (next step adjusted to hit tstop),
        // or stop short of it with less than a step to go (distance to tstep split into two equal steps).
        let one = Eqn::T::one();
        let two = one + one;
        let state = &self.state;
        let troundoff = tstop_roundoff(tstop, state.h);
        // the distance to tstop in steps, and the time roundoff in steps
        let ratio = (tstop - state.t) / state.h;
        let ratio_roundoff = troundoff / abs(state.h);
        let factor = if ratio < one - ratio_roundoff {
            debug!(
                "Adjusting step size to hit tstop at t = {}",
                tstop.to_f64().unwrap()
            );
            Some(ratio)
        } else if ratio > one + ratio_roundoff && ratio < two - ratio_roundoff {
            debug!(
                "Balancing the last two steps to hit tstop at t = {}",
                tstop.to_f64().unwrap()
            );
            Some(ratio / two)
        } else {
            None
        };
        if let Some(factor) = factor {
            let n_equal_steps = self.state.n_equal_steps;
            self._rescale_step_size(factor, factor * self.state.h);
            // landing on tstop is not a controller decision, so keep the equal-step count
            self.state.n_equal_steps = n_equal_steps;
        }
        Ok(None)
    }

    fn initialise_to_first_order(&mut self) {
        // NOTE: tried this but did not give an improvement in perf.
        // keeping it for now just in case it is useful in the future.
        //
        // scale step size h to account for reduction in order at order n error is O(h^{n+2}))
        // error_b = C * h_old^{n+2}
        // error_a = C * h_new^{3}
        // set error_a = error_b
        // => h_new = h_old^{(n+2)/3}
        //let sign_h = if self.state.h >= Eqn::T::zero() {
        //    Eqn::T::one()
        //} else {
        //    -Eqn::T::one()
        //};
        //self.state.h = sign_h * self.state.h.abs().powf(M::T::from_f64((self.state.order + 2) as f64 / 3.0).unwrap());

        self.state.initialise_diff_to_first_order();

        if self.ode_problem.integrate_out {
            self.state.initialise_gdiff_to_first_order();
        }
        if let Some(s_op) = self.s_op.as_ref() {
            self.state.initialise_sdiff_to_first_order();
            if s_op.eqn().out().is_some() {
                self.state.initialise_sgdiff_to_first_order();
            }
        }
        if let Some(s2_op) = self.s2_op.as_ref() {
            self.state.initialise_s2diff_to_first_order();
            if s2_op.eqn().out().is_some() {
                self.state.initialise_sg2diff_to_first_order();
            }
        }

        self.u = Self::_compute_r(1, Eqn::T::one());
    }

    //interpolate solution at time values t* where t-h < t* < t
    //definition of the interpolating polynomial can be found on page 7 of [1]
    /// Interpolate the state `s` of augmented equations, with differences `diff`, at time `t`.
    fn interpolate_aug_inplace(
        &self,
        t: Eqn::T,
        s: &Eqn::V,
        diff: &M,
        ret: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        let state = &self.state;
        check_interpolate_shape(ret, s)?;
        // no augmented state to interpolate
        if s.len() == 0 {
            return Ok(());
        }
        if !check_interpolate_time(t, ret, s, state.t, state.h, None, self.is_state_modified())? {
            return Ok(());
        }
        Self::interpolate_from_diff(t, diff, state.t, state.h, state.order, ret);
        Ok(())
    }

    fn interpolate_from_diff(
        t: Eqn::T,
        diff: &M,
        t1: Eqn::T,
        h: Eqn::T,
        order: usize,
        y: &mut Eqn::V,
    ) {
        let weights = Self::interpolate_weights(t, t1, h, order);
        diff.gemv_cols(
            0,
            order + 1,
            Eqn::T::one(),
            weights.as_slice(),
            Eqn::T::zero(),
            y,
        );
    }

    /// The weights of the columns `0..=order` of `diff` in the value at `t` of the interpolating
    /// polynomial of a history `diff` at time `t1` and step size `h`.
    fn interpolate_weights(t: Eqn::T, t1: Eqn::T, h: Eqn::T, order: usize) -> BdfVec<Eqn::T> {
        // one weight per column `0..=order`, so the length says what `[..=order]` used to
        let mut weights = BdfVec::zeros(order + 1);
        let mut time_factor = Eqn::T::one();
        weights[0] = Eqn::T::one();
        for (i, weight) in weights.as_mut_slice().iter_mut().enumerate().skip(1) {
            let i_t = <Eqn::T as FromPrimitive>::from_f64((i - 1) as f64).unwrap();
            time_factor *= (t - (t1 - h * i_t)) / (h * (Eqn::T::one() + i_t));
            *weight = time_factor;
        }
        weights
    }

    /// The weights `1 / j` of the columns `j = 1..` of a history in the derivative of its
    /// polynomial at the end of the step, multiplied by `h`: as
    /// [Self::interpolate_derivative_from_diff] at `t1`.
    fn end_derivative_weights() -> [Eqn::T; MAX_ORDER] {
        std::array::from_fn(|i| Eqn::T::one() / Eqn::T::from_usize(i + 1).unwrap())
    }

    // Interpolate the time derivative dy/dt of the BDF polynomial at time t.
    // Uses the product-rule differentiation of the interpolating polynomial from page 7 of [1].
    // For each term pi_i(t) = prod_{j=0}^{i-1} (t - (t1 - j*h)) / ((j+1)*h),
    // we maintain pi (the product) and d_pi (its derivative) iteratively.
    fn interpolate_derivative_from_diff(
        t: Eqn::T,
        diff: &M,
        t1: Eqn::T,
        h: Eqn::T,
        order: usize,
        dy: &mut Eqn::V,
    ) {
        // weights[i] is the weight of column i + 1; column 0 is constant in t so it drops out
        let mut weights = BdfVec::zeros(order);
        let mut pi = Eqn::T::one();
        let mut d_pi = Eqn::T::zero();
        for (i, weight) in weights.as_mut_slice().iter_mut().enumerate() {
            let i_t = <Eqn::T as FromPrimitive>::from_f64(i as f64).unwrap();
            let denom = h * (Eqn::T::one() + i_t);
            let w = (t - (t1 - h * i_t)) / denom;
            let dw = Eqn::T::one() / denom;
            // d(pi_{i+1})/dt = d(pi_i)/dt * w + pi_i * dw
            let new_d_pi = d_pi * w + pi * dw;
            pi *= w;
            d_pi = new_d_pi;
            *weight = d_pi;
        }
        // an order of zero leaves an empty range, which zeroes dy
        diff.gemv_cols(
            1,
            order + 1,
            Eqn::T::one(),
            weights.as_slice(),
            Eqn::T::zero(),
            dy,
        );
    }

    /// The squared weighted norm of the local error estimate of the step just solved, combining
    /// eqs. 3, 4 and 6 of [1]: the error is `C_k h^{k+1} y^{(k+1)}`, and the correction
    /// `d = y_{n+1} - y_pred = D^{k+1} y_{n+1}` approximates `h^{k+1} y^{(k+1)}`, so the error is
    /// `C_k d`, with `error_const2[k] = C_k^2`.
    fn error_control(&self) -> Eqn::T {
        let state = &self.state;
        let order = state.order;
        let output_in_error_control = self.ode_problem.output_in_error_control();
        let integrate_sens = self.s_op.is_some();
        let sens_in_error_control =
            integrate_sens && self.s_op.as_ref().unwrap().eqn().include_in_error_control();
        let integrate_sens_out =
            integrate_sens && self.s_op.as_ref().unwrap().eqn().out().is_some();
        let sens_output_in_error_control = integrate_sens_out
            && self
                .s_op
                .as_ref()
                .unwrap()
                .eqn()
                .include_out_in_error_control();

        let mut error_norm = M::T::zero();
        if self.op.is_some() {
            let atol = &self.ode_problem.atol;
            let rtol = self.ode_problem.rtol;
            let err = self.y_delta.squared_norm(&state.y, atol, rtol) * self.error_const2[order];
            error_norm = error_norm.max(err);
            if output_in_error_control {
                let rtol = self.ode_problem.out_rtol.unwrap();
                let atol = self.ode_problem.out_atol.as_ref().unwrap();
                let err =
                    self.g_delta.squared_norm(&state.g, atol, rtol) * self.error_const2[order];
                error_norm = error_norm.max(err);
            }
        }
        // the batched norm already reduces by taking the maximum over the channel lanes
        if sens_in_error_control {
            let aug_eqn = self.s_op.as_ref().unwrap().eqn();
            let sens_rtol = aug_eqn.rtol().unwrap();
            let sens_atol = aug_eqn
                .atol()
                .expect("aug eqn in error control should always have an atol");
            let err = self.s_deltas.squared_norm(&state.s, sens_atol, sens_rtol)
                * self.error_const2[order];
            error_norm = error_norm.max(err);
        }
        if sens_output_in_error_control {
            let rtol = self.s_op.as_ref().unwrap().eqn().out_rtol().unwrap();
            let atol = self.s_op.as_ref().unwrap().eqn().out_atol().unwrap();
            let err = self.sg_deltas.squared_norm(&state.sg, atol, rtol) * self.error_const2[order];
            error_norm = error_norm.max(err);
        }
        error_norm
    }

    fn predict_error_control(&self, order: usize) -> Eqn::T {
        let state = &self.state;
        let output_in_error_control = self.ode_problem.output_in_error_control();
        let integrate_sens = self.s_op.is_some();
        let sens_in_error_control =
            integrate_sens && self.s_op.as_ref().unwrap().eqn().include_in_error_control();
        let integrate_sens_out =
            integrate_sens && self.s_op.as_ref().unwrap().eqn().out().is_some();
        let sens_output_in_error_control = integrate_sens_out
            && self
                .s_op
                .as_ref()
                .unwrap()
                .eqn()
                .include_out_in_error_control();

        let atol = &self.ode_problem.atol;
        let rtol = self.ode_problem.rtol;
        let mut error_norm = M::T::zero();
        if self.op.is_some() {
            let err = state
                .diff
                .column(order + 1)
                .squared_norm(&state.y, atol, rtol)
                * self.error_const2[order];
            error_norm = error_norm.max(err);
            if output_in_error_control {
                let rtol = self.ode_problem.out_rtol.unwrap();
                let atol = self.ode_problem.out_atol.as_ref().unwrap();
                let err = state
                    .gdiff
                    .column(order + 1)
                    .squared_norm(&state.g, atol, rtol)
                    * self.error_const2[order];
                error_norm = error_norm.max(err);
            }
        }
        if sens_in_error_control {
            let aug_eqn = self.s_op.as_ref().unwrap().eqn();
            let sens_rtol = aug_eqn.rtol().unwrap();
            let sens_atol = aug_eqn.atol().unwrap();
            let err = state
                .sdiff
                .column(order + 1)
                .squared_norm(&state.s, sens_atol, sens_rtol)
                * self.error_const2[order];
            error_norm = error_norm.max(err);
        }
        if sens_output_in_error_control {
            let rtol = self.s_op.as_ref().unwrap().eqn().out_rtol().unwrap();
            let atol = self.s_op.as_ref().unwrap().eqn().out_atol().unwrap();
            let err = state
                .sgdiff
                .column(order + 1)
                .squared_norm(&state.sg, atol, rtol)
                * self.error_const2[order];
            error_norm = error_norm.max(err);
        }
        error_norm
    }

    fn sensitivity_solve(&mut self, t_new: Eqn::T) -> Result<(), DiffsolError> {
        let order = self.state.order;

        // update for new state
        if let Some(op) = self.op.as_ref() {
            let s_op = self.s_op.as_mut().unwrap();
            let dy_new = op.tmp();
            s_op.eqn_mut()
                .update_rhs_out_state(&self.y_new, &dy_new, t_new);
        }

        // solve for the sensitivity equations discretised using BDF, every channel at once
        Self::_predict_aug(
            self.s_op.as_mut().unwrap(),
            &mut self.s_predict,
            &self.state.sdiff,
            self.gamma.as_slice(),
            self.alpha.as_slice(),
            order,
        );

        // solve every channel at once: the Jacobian is the one already factorised for the main
        // equations, shared by all channels, and the solution holds one channel per batch lane.
        // With the main equations, this is a linear solve with the Jacobian at the corrected
        // solution, the derivative of the step, converged to the derivative tolerance: if the
        // Newton matrix is too poor a preconditioner for that, the solve is retried with its
        // exact matrix, so that it does not cut the step. Without them (an adjoint solve
        // backwards) it is the step's own solve, and a failure fails the step attempt
        let retries: &[_] = if self.op.is_some() {
            &[SolverState::FirstConvergenceFail]
        } else {
            &[]
        };
        let c = self.state.h * self.alpha[order];
        solve_with_jacobian_updates(
            self,
            retries,
            |s| {
                let s_new = &mut s.state.s;
                s_new.copy_from(&s.s_predict);
                trace!("Solving sensitivity equations");
                let convergence = if s.op.is_some() {
                    &mut s.s_convergence
                } else {
                    &mut s.convergence
                };
                let result = s.nonlinear_solver.solve_in_place(
                    s.s_op.as_ref().unwrap(),
                    s_new,
                    t_new,
                    &s.s_predict,
                    convergence,
                );
                s.statistics.number_of_nonlinear_solver_iterations += convergence.niter();
                result
            },
            |s, state| s.sens_jacobian_update(c, t_new, state),
        )?;
        Self::_aug_deltas(&mut self.s_deltas, &self.state.s, &self.s_predict);

        if self.s_op.as_ref().unwrap().eqn().out().is_some() {
            self.calculate_sens_output_delta();
        }
        if self.s2_op.is_some() {
            self.sensitivity2_solve(t_new)?;
        }
        Ok(())
    }

    /// Solve the second augmented equations for the step, with the state of the main and the
    /// first augmented equations at the end of the step. As for the first augmented equations,
    /// if the Newton matrix is too poor a preconditioner, the solve is retried with its exact
    /// matrix.
    fn sensitivity2_solve(&mut self, t_new: Eqn::T) -> Result<(), DiffsolError> {
        let order = self.state.order;
        let s2_op = self.s2_op.as_mut().unwrap();
        {
            let eqn = s2_op.eqn_mut();
            // without the main equations (an adjoint solve) the second augmented equations get
            // the forward state from elsewhere, as the first do
            if let Some(op) = self.op.as_ref() {
                let dy_new = op.tmp();
                eqn.update_rhs_out_state(&self.y_new, &dy_new, t_new);
            }
            eqn.update_aug_state(&self.state.s, None);
        }
        Self::_predict_aug(
            s2_op,
            &mut self.s2_predict,
            &self.state.s2diff,
            self.gamma.as_slice(),
            self.alpha.as_slice(),
            order,
        );
        let c = self.state.h * self.alpha[order];
        solve_with_jacobian_updates(
            self,
            &[SolverState::FirstConvergenceFail],
            |s| {
                let s2_new = &mut s.state.s2;
                s2_new.copy_from(&s.s2_predict);
                trace!("Solving second augmented equations");
                let result = s.nonlinear_solver.solve_in_place(
                    s.s2_op.as_ref().unwrap(),
                    s2_new,
                    t_new,
                    &s.s2_predict,
                    &mut s.s2_convergence,
                );
                s.statistics.number_of_nonlinear_solver_iterations += s.s2_convergence.niter();
                result
            },
            |s, state| s.sens_jacobian_update(c, t_new, state),
        )?;
        Self::_aug_deltas(&mut self.s2_deltas, &self.state.s2, &self.s2_predict);
        if self.s2_op.as_ref().unwrap().eqn().out().is_some() {
            self.calculate_sens2_output_delta();
        }
        Ok(())
    }

    /// Predict the state of augmented equations at the new step from their differences `diff`,
    /// and set up their BDF callable for the solve.
    fn _predict_aug<A: OdeEquationsImplicit<T = Eqn::T, V = Eqn::V, M = Eqn::M, C = Eqn::C>>(
        op: &mut BdfCallable<A>,
        predict: &mut Eqn::V,
        diff: &M,
        gamma: &[Eqn::T],
        alpha: &[Eqn::T],
        order: usize,
    ) {
        Self::_predict_using_diff(predict, diff, order);
        op.set_psi_and_y0(diff, &gamma[1..], alpha, order, predict);
    }

    /// `deltas = new - predict`, on every lane.
    fn _aug_deltas(deltas: &mut Eqn::V, new: &Eqn::V, predict: &Eqn::V) {
        Eqn::V::for_each_elem_mut([deltas], [new, predict], |[d], [new, predict], _lane, i| {
            *d = new[i] - predict[i]
        });
    }
}

impl<'a, M, Eqn, LS, AugmentedEqn, Aug2Eqn> OdeSolverMethod<'a, Eqn>
    for Bdf<'a, Eqn, LS, M, AugmentedEqn, Aug2Eqn>
where
    Eqn: OdeEquationsImplicit,
    AugmentedEqn: AugmentedOdeEquations<Eqn> + OdeEquationsImplicit,
    Aug2Eqn: AugmentedOdeEquations2<Eqn> + OdeEquationsImplicit,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    Eqn::V: DefaultDenseMatrix,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    type State = BdfState<Eqn::V, M>;
    type Config = BdfConfig<Eqn::T>;
    type LS = LS;

    fn config(&self) -> &BdfConfig<Eqn::T> {
        &self.config
    }

    fn get_statistics(&self) -> &OdeSolverStatistics {
        &self.statistics
    }

    fn config_mut(&mut self) -> &mut BdfConfig<Eqn::T> {
        &mut self.config
    }

    fn order(&self) -> usize {
        self.state.order
    }

    fn apply_reset(&mut self) -> Result<(), DiffsolError> {
        let problem = self.problem();
        self.state_mut().apply_reset_with_mass::<LS, _>(problem)
    }

    fn jacobian(&self) -> Option<Ref<'_, <Eqn>::M>> {
        let t = self.state.t;
        if let Some(op) = self.op.as_ref() {
            let x = &self.state.y;
            Some(op.rhs_jac(x, t))
        } else {
            let x = &self.state.s;
            self.s_op.as_ref().map(|s_op| s_op.rhs_jac(x, t))
        }
    }

    fn mass(&self) -> Option<Ref<'_, <Eqn>::M>> {
        let t = self.state.t;
        if let Some(op) = self.op.as_ref() {
            Some(op.mass(t))
        } else {
            self.s_op.as_ref().map(|s_op| s_op.mass(t))
        }
    }

    fn set_state(&mut self, state: Self::State) {
        debug!(
            "Manually setting BDF state, step size = {}, order = {}, time = {}",
            state.h, state.order, state.t
        );
        let old_order = self.state.order;
        // a state that was changed (for example by a reset) after its differences were made
        // has differences that do not agree with it (see [BdfState::as_mut]): the next step
        // makes them first order, as after a change through [OdeSolverMethod::state_mut]
        self.state = state;

        if let Some(op) = self.op.as_mut() {
            op.set_c(self.state.h, self.alpha[self.state.order]);
        }
        if let Some(s_op) = self.s_op.as_mut() {
            s_op.set_c(self.state.h, self.alpha[self.state.order]);
        }
        if let Some(s2_op) = self.s2_op.as_mut() {
            s2_op.set_c(self.state.h, self.alpha[self.state.order]);
        }

        // order might have changed
        if self.state.order != old_order {
            self.u = Self::_compute_r(self.state.order, Eqn::T::one());
        }

        // the root finder must start from the new state, not from the last step of the solver
        // (for example when a replay solver moves to a checkpoint)
        if let (Some(root_fn), Some(root_finder)) =
            (self.ode_problem.eqn.root(), self.root_finder.as_ref())
        {
            root_finder.init(&root_fn, &self.state.y, self.state.t);
        }

        // reinitialise jacobian updates as if a checkpoint was taken; a failure resurfaces in
        // the next step
        let _ = self._jacobian_updates_at(
            self.state.h * self.alpha[self.state.order],
            SolverState::Checkpoint,
            None,
        );
    }

    fn interpolate_inplace(&self, t: Eqn::T, y: &mut Eqn::V) -> Result<(), DiffsolError> {
        let state = &self.state;
        check_interpolate_shape(y, &state.y)?;
        if !check_interpolate_time(
            t,
            y,
            &state.y,
            state.t,
            state.h,
            None,
            self.is_state_modified(),
        )? {
            return Ok(());
        }
        Self::interpolate_from_diff(t, &state.diff, state.t, state.h, state.order, y);
        Ok(())
    }

    fn interpolate_dy_inplace(&self, t: Eqn::T, dy: &mut Eqn::V) -> Result<(), DiffsolError> {
        let state = &self.state;
        check_interpolate_shape(dy, &state.y)?;
        if !check_interpolate_time(
            t,
            dy,
            &state.dy,
            state.t,
            state.h,
            None,
            self.is_state_modified(),
        )? {
            return Ok(());
        }
        Self::interpolate_derivative_from_diff(t, &state.diff, state.t, state.h, state.order, dy);
        Ok(())
    }

    fn interpolate_out_inplace(&self, t: Eqn::T, g: &mut Eqn::V) -> Result<(), DiffsolError> {
        let state = &self.state;
        check_interpolate_shape(g, &state.g)?;
        if !check_interpolate_time(
            t,
            g,
            &state.g,
            state.t,
            state.h,
            None,
            self.is_state_modified(),
        )? {
            return Ok(());
        }
        Self::interpolate_from_diff(t, &state.gdiff, state.t, state.h, state.order, g);
        Ok(())
    }

    fn interpolate_sens_inplace(
        &self,
        t: <Eqn as Op>::T,
        sens: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        self.interpolate_aug_inplace(t, &self.state.s, &self.state.sdiff, sens)
    }

    fn interpolate_sens2_inplace(
        &self,
        t: <Eqn as Op>::T,
        sens2: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        self.interpolate_aug_inplace(t, &self.state.s2, &self.state.s2diff, sens2)
    }

    fn problem(&self) -> &'a OdeSolverProblem<Eqn> {
        self.ode_problem
    }

    fn state(&self) -> StateRef<'_, Eqn::V> {
        self.state.as_ref()
    }

    fn into_state(mut self) -> BdfState<Eqn::V, M> {
        let ctx = self.problem().eqn.context().clone();
        std::mem::replace(&mut self.state, BdfState::new_empty(ctx))
    }

    fn state_mut(&mut self) -> StateRefMut<'_, Eqn::V> {
        self.state.as_mut()
    }

    fn state_mut_back(&mut self, t: Eqn::T) -> Result<(), DiffsolError> {
        if self.is_state_modified() {
            if t != self.state.t {
                return Err(ode_solver_error!(InterpolationTimeOutsideCurrentStep));
            }
            // already at the requested time, nothing to do
            return Ok(());
        }
        let state = &mut self.state;
        let is_forward = state.h > Eqn::T::zero();
        if (is_forward && t > state.t) || (!is_forward && t < state.t) {
            return Err(ode_solver_error!(InterpolationTimeAfterCurrentTime));
        }
        let current_t = state.t;
        let current_h = state.h;
        let order = state.order;
        // a value and its time derivative, from the differences of the step
        let back = |diff: &M, x: &mut Eqn::V, dx: &mut Eqn::V| {
            Self::interpolate_from_diff(t, diff, current_t, current_h, order, x);
            Self::interpolate_derivative_from_diff(t, diff, current_t, current_h, order, dx);
        };
        back(&state.diff, &mut state.y, &mut state.dy);
        if self.ode_problem.integrate_out {
            back(&state.gdiff, &mut state.g, &mut state.dg);
        }
        if let Some(s_op) = self.s_op.as_ref() {
            back(&state.sdiff, &mut state.s, &mut state.ds);
            if s_op.eqn().out().is_some() {
                back(&state.sgdiff, &mut state.sg, &mut state.dsg);
            }
        }
        if let Some(s2_op) = self.s2_op.as_ref() {
            back(&state.s2diff, &mut state.s2, &mut state.ds2);
            if s2_op.eqn().out().is_some() {
                back(&state.sg2diff, &mut state.sg2, &mut state.dsg2);
            }
        }
        state.t = t;
        // the differences are for the old step, and the state is no longer the end of the
        // recorded step
        state.invalidate_diffs();
        // the interpolated derivatives are less accurate than the values, and the interpolated
        // algebraic states do not satisfy the constraints exactly: the solver restarts from
        // here (and a reset or a stop reads this state), so make it consistent
        if self.op.is_some() {
            let problem = self.ode_problem;
            let mut state = self.state.as_mut();
            state.set_consistent::<LS, _>(problem)?;
            if let Some(s_op) = self.s_op.as_mut() {
                state.set_consistent_augmented::<LS, _, _>(problem, s_op.eqn_mut())?;
            }
            if let Some(s2_op) = self.s2_op.as_mut() {
                state.set_consistent_augmented2::<LS, _, _>(problem, s2_op.eqn_mut())?;
            }
        }
        Ok(())
    }

    fn checkpoint(&mut self) -> Self::State {
        debug!("Taking checkpoint");
        // a failure resurfaces in the next step
        let _ = self._jacobian_updates_at(
            self.state.h * self.alpha[self.state.order],
            SolverState::Checkpoint,
            None,
        );
        self.state.clone()
    }

    fn state_clone(&self) -> Self::State {
        self.state.clone()
    }

    fn step(&mut self) -> Result<OdeSolverStopReason<Eqn::T>, DiffsolError> {
        if self.statistics.number_of_steps >= self.config.maximum_number_timesteps {
            return Err(OdeSolverError::TooManyTimesteps {
                time: self.state.t.to_f64().unwrap(),
                num_steps: self.statistics.number_of_steps,
            }
            .into());
        }
        debug!(
            "Taking BDF step at time {} with step size {} and order {}",
            self.state.t, self.state.h, self.state.order
        );
        let fixed_step = self.ode_problem.ode_options.fixed_step;
        let mut safety: Eqn::T;
        let mut error_norm: Eqn::T;
        let problem = self.ode_problem;
        let integrate_out = problem.integrate_out;
        let integrate_sens = self.s_op.is_some();
        let old_num_error_test_failures = self.statistics.number_of_error_test_failures;

        let mut convergence_fail = false;
        let mut nonlinear_failures = 0;

        // a root found on the previous step might have hidden a tstop, so check here
        if let (true, Some(tstop)) = (self.jacobian_check_pending, self.tstop) {
            if let Some(reason) = self.handle_tstop(tstop)? {
                return Ok(reason);
            }
        }

        if self.is_state_modified() {
            // reinitalise root finder if needed
            if let (Some(root_fn), Some(root_finder)) =
                (problem.eqn.root(), self.root_finder.as_ref())
            {
                let state = &self.state;
                root_finder.init(&root_fn, &state.y, state.t);
            }
            // reinitialise diff matrix
            self.initialise_to_first_order();
            let c = self.state.h * self.alpha[self.state.order];
            if let Some(op) = self.op.as_mut() {
                op.set_c(self.state.h, self.alpha[self.state.order]);
            }
            if let Some(s_op) = self.s_op.as_mut() {
                s_op.set_c(self.state.h, self.alpha[self.state.order]);
            }
            if let Some(s2_op) = self.s2_op.as_mut() {
                s2_op.set_c(self.state.h, self.alpha[self.state.order]);
            }
            self._jacobian_updates_at(c, SolverState::StepSuccess, None)?;

            // reinitialise tstop if needed
            if let Some(t_stop) = self.tstop {
                self.set_stop_time(t_stop)?;
            }
            debug!(
                "State was modified, reinitialised to first order with h = {}",
                self.state.h
            );
        }

        // if root or tstop occured in the last step, this check was skipped.
        // do the check now that h is known
        if std::mem::take(&mut self.jacobian_check_pending) {
            let c = self.state.h * self.alpha[self.state.order];
            self._jacobian_updates_at(c, SolverState::StepSuccess, None)?;
        }

        // failed factorisations can be deferred (e.g. end of step or in set_state)
        // this raises their errors here instead. Also guards against the jacobian
        // not being set.
        if !self.nonlinear_solver.is_jacobian_set() {
            let c = self.state.h * self.alpha[self.state.order];
            self._jacobian_updates_at(c, SolverState::Checkpoint, None)?;
        }

        self._predict_forward();

        // loop until step is accepted
        loop {
            let order = self.state.order;
            self.y_new.copy_from(&self.y_predict);

            // solve BDF equation using y0 as starting point
            let mut solve_result = Ok(());
            if let Some(op) = self.op.as_ref() {
                solve_result = self.nonlinear_solver.solve_in_place(
                    op,
                    &mut self.y_new,
                    self.t_predict,
                    &self.y_predict,
                    &mut self.convergence,
                );
                // update statistics
                self.statistics.number_of_nonlinear_solver_iterations += self.convergence.niter();

                if solve_result.is_ok() {
                    // the correction d = y_{n+1} - y_pred, used for the error estimate and to
                    // update the differences
                    Eqn::V::for_each_elem_mut(
                        [&mut self.y_delta],
                        [&self.y_new, &self.y_predict],
                        |[d], [y_new, y_predict], _lane, i| *d = y_new[i] - y_predict[i],
                    );

                    // deal with output equations
                    if integrate_out {
                        self.calculate_output_delta();
                    }
                }
            }

            // only calculate sensitivities if solve was successful
            if solve_result.is_ok()
                && integrate_sens
                && self.sensitivity_solve(self.t_predict).is_err()
            {
                solve_result = Err(ode_solver_error!(SensitivitySolveFailed));
                // with the main equations, the sensitivity solve has already updated the Newton
                // matrix, and retried: cut the step
                if self.op.is_some() {
                    convergence_fail = true;
                }
            }

            // handle case where either nonlinear solve failed
            if solve_result.is_err() {
                self.statistics.number_of_nonlinear_solver_fails += 1;
                nonlinear_failures += 1;
                // with a fixed step size, the step is not reduced after a second failure
                if nonlinear_failures > self.config.maximum_newton_fails
                    || (convergence_fail && fixed_step)
                {
                    return Err(DiffsolError::from(
                        OdeSolverError::TooManyNonlinearSolverFailures {
                            time: self.state.t.to_f64().unwrap(),
                            num_failures: nonlinear_failures,
                        },
                    ));
                }
                if convergence_fail {
                    // newton iteration did not converge, but jacobian has already been
                    // evaluated so reduce step size by 0.3 (as per [1]) and try again
                    self.state.prev_error_norm = None;
                    let new_h = self._update_step_size(
                        <Eqn::T as FromPrimitive>::from_f64(0.3).unwrap(),
                        order,
                    )?;
                    debug!(
                        "Second convergence failure, reducing step size to {:.3e} and trying again",
                        new_h.to_f64().unwrap()
                    );
                    self._jacobian_updates_at(
                        new_h * self.alpha[order],
                        SolverState::SecondConvergenceFail,
                        None,
                    )?;

                    // new prediction
                    self._predict_forward();

                    // update statistics
                } else {
                    // newton iteration did not converge, so update jacobian and try again
                    debug!("First convergence failure, updating Jacobian and trying again",);
                    self.state.prev_error_norm = None;
                    self._jacobian_updates_at(
                        self.state.h * self.alpha[order],
                        SolverState::FirstConvergenceFail,
                        None,
                    )?;
                    convergence_fail = true;
                    // same prediction as last time
                }
                continue;
            }

            if fixed_step {
                // no error control: accept the step
                error_norm = Eqn::T::zero();
                safety = Eqn::T::one();
                break;
            }

            error_norm = self.error_control();

            // need to caulate safety even if step is accepted
            let maxiter = self.convergence.max_iter() as f64;
            let niter = self.convergence.niter() as f64;
            safety = <Eqn::T as FromPrimitive>::from_f64(
                0.9 * (2.0 * maxiter + 1.0) / (2.0 * maxiter + niter),
            )
            .unwrap();

            // do the error test
            if error_norm <= Eqn::T::one() {
                // step is accepted
                debug!(
                    "Step accepted with error norm {:.3e}",
                    error_norm.to_f64().unwrap()
                );
                break;
            } else {
                // step is rejected
                // calculate optimal step size factor using PI controller
                // and reduce step size and try again
                let mut factor = safety
                    * pi_controller_raw(
                        error_norm,
                        self.state.prev_error_norm,
                        self.ode_problem.ode_options.pi_control_integral,
                        self.ode_problem.ode_options.pi_control_proportional,
                        order + 1,
                    );
                self.state.prev_error_norm = None;
                if factor < self.config.minimum_timestep_shrink {
                    factor = self.config.minimum_timestep_shrink;
                }
                debug!(
                    "Step rejected with error norm {:.3e}, reducing step size by factor {:.3e}",
                    error_norm.to_f64().unwrap(),
                    factor.to_f64().unwrap()
                );
                let new_h = self._update_step_size(factor, order)?;
                self._jacobian_updates_at(
                    new_h * self.alpha[order],
                    SolverState::ErrorTestFail,
                    None,
                )?;

                // new prediction
                self._predict_forward();

                // update statistics
                self.statistics.number_of_error_test_failures += 1;
                let num_failures =
                    self.statistics.number_of_error_test_failures - old_num_error_test_failures;
                if num_failures >= self.config.maximum_error_test_failures {
                    return Err(DiffsolError::from(
                        OdeSolverError::TooManyErrorTestFailures {
                            time: self.state.t.to_f64().unwrap(),
                            num_failures,
                        },
                    ));
                }
            }
        }

        // record the accepted attempt and the history it started from, so that `step_vjp` can
        // replay it: h_init and the previous record still describe that history. Without either (a state built some other way) assume no rescale.
        let h_ref = match (self.state.h_init, self.state.last_step) {
            (Some(h_init), _) => h_init,
            (None, Some(previous)) => previous.h_end,
            (None, None) => self.state.h,
        };
        self.state.last_step = Some(BdfStepRecord {
            h_ref,
            h: self.state.h,
            order: self.state.order,
            from_init: self.state.h_init.is_some(),
            with_aug: self.s_op.is_some(),
            h_end: self.state.h,
        });
        self.state.h_init = None;

        // take the accepted step
        self.update_differences_and_integrate_out();

        {
            let state = &mut self.state;
            // without main equations there is no corrector solve, so y stays at the prediction
            if self.op.is_some() {
                state.y.copy_from(&self.y_new);
            } else {
                state.y.copy_from(&self.y_predict);
            }
            state.t = self.t_predict;
            // the derivative at the end of the step of the polynomial of the history
            let (order, inv_h) = (state.order, Eqn::T::one() / state.h);
            let derivative = |diff: &M, dx: &mut Eqn::V| {
                let weights = Self::end_derivative_weights();
                diff.gemv_cols(1, order + 1, inv_h, &weights[..order], Eqn::T::zero(), dx);
            };
            derivative(&state.diff, &mut state.dy);
            // s is already the corrector's
            if self.s_op.is_some() {
                derivative(&state.sdiff, &mut state.ds);
            }
            if self.s2_op.is_some() {
                derivative(&state.s2diff, &mut state.ds2);
            }
        }

        // update statistics
        self.statistics.number_of_steps += 1;
        self.state.prev_error_norm = Some(error_norm);

        // a change in order is only done after running at order k for k + 1 steps
        // (see page 83 of [2])
        self.state.n_equal_steps += 1;

        if fixed_step {
            // with no error estimates, increase the order up to the maximum, with the same step
            // size (the same as the order increase below, with a factor of one)
            let order = self.state.order;
            let max_order = self
                .ode_problem
                .ode_options
                .fixed_step_max_order
                .clamp(1, MAX_ORDER);
            if self.state.n_equal_steps > order && order < max_order {
                let new_order = order + 1;
                self.state.order = new_order;
                self.u = Self::_compute_r(new_order, Eqn::T::one());
                self.state.n_equal_steps = 0;
                // the BDF coefficient changes with the order. Not `_update_step_size(1)`, which
                // also fails for a step size below the minimum, which a fixed step can be
                self._set_c();
                debug!("Changing order to {}", order + 1);
            }
        } else if self.state.n_equal_steps > self.state.order {
            let order = self.state.order;
            // similar to the optimal step size factor we calculated above for the current
            // order k, we need to calculate the optimal step size factors for orders
            // k-1 and k+1. To do this, we note that the error = C_k * D^{k+1} y_n
            let error_m_norm = if order > 1 {
                self.predict_error_control(order - 1)
            } else {
                Eqn::T::INFINITY
            };
            let error_p_norm = if order < MAX_ORDER {
                self.predict_error_control(order + 1)
            } else {
                Eqn::T::INFINITY
            };

            let prev_error = self.state.prev_error_norm;
            let pi_i = self.ode_problem.ode_options.pi_control_integral;
            let pi_p = self.ode_problem.ode_options.pi_control_proportional;
            let factors: [Eqn::T; 3] = [
                pi_controller_raw(error_m_norm, prev_error, pi_i, pi_p, order),
                pi_controller_raw(error_norm, prev_error, pi_i, pi_p, order + 1),
                pi_controller_raw(error_p_norm, prev_error, pi_i, pi_p, order + 2),
            ];

            // now we have the three factors for orders k-1, k and k+1, pick the maximum in
            // order to maximise the resultant step size
            let max_index = factors
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .unwrap()
                .0;

            let order = match max_index {
                0 => self.state.order - 1,
                1 => self.state.order,
                2 => self.state.order + 1,
                _ => unreachable!(),
            };

            let mut factor = safety * factors[max_index];
            if factor > self.config.maximum_timestep_growth {
                factor = self.config.maximum_timestep_growth;
            }
            if factor < self.config.minimum_timestep_shrink {
                factor = self.config.minimum_timestep_shrink;
            }
            if factor >= self.config.minimum_timestep_growth
                || factor <= self.config.maximum_timestep_shrink
                || max_index == 0
                || max_index == 2
            {
                // the rescale is done even if the new step size is too small, so the step record
                // must still end with it
                let new_h = self
                    ._update_step_size(factor, order)
                    .inspect_err(|_| self.record_h_end())?;
                debug!(
                    "Changing step size to {:.6} and order to {}",
                    new_h.to_f64().unwrap(),
                    order
                );
            }
        }

        self.record_h_end();

        // check for root within accepted step
        let mut reason = None;
        if let (Some(root_fn), Some(root_finder)) =
            (self.ode_problem.eqn.root(), self.root_finder.as_ref())
        {
            let ret = root_finder.check_root(
                &|t: <Eqn as Op>::T, y: &mut <Eqn as Op>::V| self.interpolate_inplace(t, y),
                &root_fn,
                self.state.as_ref().y,
                self.state.as_ref().t,
            )?;
            if let Some((mut root, root_idx)) = ret {
                debug!("Root found at time {}", root);
                if let Some(tstop) = root_at_tstop(root, self.tstop, self.state.h) {
                    self.state.t = tstop;
                    root = tstop;
                }
                reason = Some(OdeSolverStopReason::RootFound(root, root_idx));
            }
        }

        if let (None, Some(tstop)) = (&reason, self.tstop) {
            reason = self.handle_tstop(tstop)?;
            // the step may have been shortened to hit tstop next time
            self.record_h_end();
        }

        // update the Jacobian for the next step if due, on the h it will use, then advance the
        // schedule. At a root or tstop the caller may still change h, so check at the next step
        if reason.is_some() {
            self.jacobian_check_pending = true;
        } else {
            let c = self.state.h * self.alpha[self.state.order];
            // the step is accepted, so do not return an error here: a failure leaves the
            // Jacobian unset, and the start of the next step returns it
            let _ = self._jacobian_updates_at(c, SolverState::StepSuccess, None);
        }
        self.jacobian_update.step();

        Ok(reason.unwrap_or(OdeSolverStopReason::InternalTimestep))
    }

    fn set_stop_time(&mut self, tstop: <Eqn as Op>::T) -> Result<(), DiffsolError> {
        if self.ode_problem.ode_options.fixed_step {
            return Err(DiffsolError::from(OdeSolverError::StopTimeWithFixedStep));
        }
        self.tstop = Some(tstop);
        if let Some(OdeSolverStopReason::TstopReached) = self.handle_tstop(tstop)? {
            return Err(DiffsolError::from(OdeSolverError::StopTimeAtCurrentTime));
        }
        Ok(())
    }
}

impl<'a, M, Eqn, LS, AugmentedEqn> Bdf<'a, Eqn, LS, M, AugmentedEqn>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    AugmentedEqn: AugmentedOdeEquations<Eqn> + OdeEquationsImplicit,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    Eqn::V: DefaultDenseMatrix,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    /// Rescale the first `order + 1` columns of `diff` from step size `from` to `to`, as
    /// `_update_step_size` does, or apply the transpose of that rescale.
    fn ad_rescale(diff: &mut M, order: usize, from: Eqn::T, to: Eqn::T, transpose: bool) {
        if from == to {
            return;
        }
        let ru =
            Self::_compute_r(order, to / from).mat_mul(&Self::_compute_r(order, Eqn::T::one()));
        if transpose {
            diff.mul_cols_by_transpose(order + 1, ru.as_slice());
        } else {
            diff.mul_cols_by(order + 1, ru.as_slice());
        }
    }

    /// Check the inputs of [StepVjp::step_vjp], and return the record of the step that ended at
    /// `end`: the solver integrates the main equations, `end` is the end of a step, the
    /// cotangent has the sizes of `end` and `p_bar` has `nparams` elements, the cotangent's
    /// lanes are a whole number of directions for each lane of `end`, and `p_bar` has exactly
    /// as many.
    fn vjp_check_inputs(
        &self,
        end: &BdfState<Eqn::V, M>,
        cotangent: &BdfState<Eqn::V, M>,
        p_bar: &Eqn::V,
    ) -> Result<BdfStepRecord<Eqn::T>, DiffsolError> {
        if self.op.is_none() {
            return Err(ode_solver_error!(StepDifferentiationNotSupported));
        }
        let step = end
            .last_step
            .ok_or(ode_solver_error!(NoStepToDifferentiate))?;
        check_step_vjp_inputs(
            (&end.y, &end.dy, &end.diff),
            MAX_ORDER + 3,
            (&cotangent.y, &cotangent.dy, &cotangent.diff),
            (
                "the parameter cotangent",
                p_bar,
                self.ode_problem.eqn.rhs().nparams(),
            ),
        )?;
        Ok(step)
    }

    /// Pull the cotangent `c` back through the step `step` that ended at `end`.
    fn ad_vjp(
        &mut self,
        step: BdfStepRecord<Eqn::T>,
        end: &BdfState<Eqn::V, M>,
        c: &mut BdfState<Eqn::V, M>,
        p_bar: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        self.vjp_fold_in(step, end, c);
        let mut rhs_jacobian_at_end = self.vjp_start_jacobian(step, end)?;
        self.vjp_corrector_solve(end, &c.y, &mut c.dy, &mut rhs_jacobian_at_end)?;
        self.vjp_inputs(step, end, c, p_bar);
        Ok(())
    }

    /// Fold the cotangents of the step's outputs into the right-hand side of the corrector's
    /// transposed solve, in `c.y`.
    fn vjp_fold_in(
        &self,
        step: BdfStepRecord<Eqn::T>,
        end: &BdfState<Eqn::V, M>,
        c: &mut BdfState<Eqn::V, M>,
    ) {
        let one = Eqn::T::one();
        // fold in the readouts: y = diff[:, 0] at the end, and dy = Σ_j diff[:, j] / (j h) before
        // the rescale at the end of the step
        c.diff.column_mut(0).axpy(one, &c.y, one);
        Self::ad_rescale(&mut c.diff, end.order, step.h, step.h_end, true);
        let weights = Self::end_derivative_weights();
        let weights = &weights[..step.order];
        (c.diff).ger_cols(1, step.order + 1, one / step.h, weights, &c.dy);

        // c.y and c.dy are now folded in, so until the readouts at the end they hold the
        // corrector's right-hand side d_bar and its solution w
        c.diff.update_backward_diff_transpose(step.order, &mut c.y);
    }

    /// Set the operator up for the step `step`, and update the Newton matrix at the start of
    /// pulling the step back. Returns whether the rhs Jacobian was evaluated at the end of the
    /// step.
    fn vjp_start_jacobian(
        &mut self,
        step: BdfStepRecord<Eqn::T>,
        end: &BdfState<Eqn::V, M>,
    ) -> Result<bool, DiffsolError> {
        // differentiate with the step's own c, which step_vjp restores afterwards
        let op = self.op.as_mut().unwrap();
        op.set_c(step.h, self.alpha[step.order]);
        let step_c = op.c;

        // The solve uses the current Newton matrix as a preconditioner.
        // The matrix updates mirror the forward pass, except that the
        // backwards vjp steps cannot change the step size h. Once the rhs Jacobian has been
        // evaluated at the end of this step, the matrix is the solve's exact one, which no
        // update can change, so the retries after a failure are skipped.
        let mut rhs_jacobian_at_end = !self.nonlinear_solver.is_jacobian_set();
        if rhs_jacobian_at_end {
            self._jacobian_updates_at(step_c, SolverState::Checkpoint, Some((&end.y, end.t)))?;
        }
        // the schedule's update at the end of a forward step, in reverse: at the start of the
        // step's pull back, update the matrix if due, and advance the schedule
        rhs_jacobian_at_end |= self
            .jacobian_update
            .check_rhs_jacobian_update(step_c, &SolverState::StepSuccess);
        self._jacobian_updates_at(step_c, SolverState::StepSuccess, Some((&end.y, end.t)))?;
        self.jacobian_update.step();
        Ok(rhs_jacobian_at_end)
    }

    /// Solve the corrector's transposed equation `(M - c J)^T w = rhs` for `w`.
    fn vjp_corrector_solve(
        &mut self,
        end: &BdfState<Eqn::V, M>,
        rhs: &Eqn::V,
        w: &mut Eqn::V,
        rhs_jacobian_at_end: &mut bool,
    ) -> Result<(), DiffsolError> {
        let step_c = self.op.as_ref().unwrap().c;
        solve_with_jacobian_updates(
            self,
            &[
                SolverState::FirstConvergenceFail,
                SolverState::SecondConvergenceFail,
            ],
            |s| {
                s.nonlinear_solver.solve_jacobian_transpose_in_place(
                    s.op.as_ref().unwrap(),
                    &end.y,
                    end.t,
                    rhs,
                    w,
                    &mut s.vjp_convergence,
                )
            },
            |s, state| {
                if *rhs_jacobian_at_end {
                    return Ok(false);
                }
                *rhs_jacobian_at_end = s.jacobian_update.check_rhs_jacobian_update(step_c, &state);
                s._jacobian_updates_at(step_c, state, Some((&end.y, end.t)))
            },
        )
    }

    /// Pull the solution of [Self::vjp_corrector_solve] back to the start of the step and the
    /// parameters.
    fn vjp_inputs(
        &self,
        step: BdfStepRecord<Eqn::T>,
        end: &BdfState<Eqn::V, M>,
        c: &mut BdfState<Eqn::V, M>,
        p_bar: &mut Eqn::V,
    ) {
        let BdfStepRecord {
            h_ref,
            h,
            order,
            from_init,
            ..
        } = step;
        let one = Eqn::T::one();
        let zero = Eqn::T::zero();

        // the operator's inputs: the history (through psi), the prediction and the parameters;
        // the prediction also enters through d = y - y_pred, so its cotangent starts at -d_bar
        c.y.mul_assign(Scale(-one));
        self.op.as_ref().unwrap().adjoint_inputs(
            &end.y,
            end.t,
            &c.dy,
            &self.gamma.as_slice()[1..],
            self.alpha.as_slice(),
            order,
            &mut c.diff,
            &mut c.y,
            p_bar,
        );
        // the prediction sums columns 0..=order (_predict_using_diff), so its cotangent is
        // added to each of them
        let ones = [one; COEFFS_LEN];
        c.diff.ger_cols(0, order + 1, one, &ones, &c.y);

        // the rescale before the accepted attempt, then the initialisation of the history
        Self::ad_rescale(&mut c.diff, order, h_ref, h, true);
        if from_init {
            c.y.copy_from_view(&c.diff.column(0));
            c.dy.copy_from_view(&c.diff.column(1));
            c.dy.mul_assign(Scale(h_ref));
            c.diff.fill(zero);
        } else {
            c.y.fill(zero);
            c.dy.fill(zero);
        }

        // the cotangent now sits at the start of the step
        c.t = end.t - h;
        c.h = h_ref;
        c.order = order;
        c.last_step = None;
        c.h_init = from_init.then_some(h_ref);
        c.diff_initialised = !from_init;
    }
}

impl<'a, M, Eqn, LS, AugmentedEqn> StepVjp2<'a, Eqn> for Bdf<'a, Eqn, LS, M, AugmentedEqn>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint + 'a,
    AugmentedEqn: AugmentedOdeEquations<Eqn> + OdeEquationsImplicit,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    Eqn::V: DefaultDenseMatrix,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    fn solves_augmented(&self) -> bool {
        self.s_op.is_some()
    }

    /// The cotangents are as for [StepVjp::step_vjp].
    fn step_vjp2(
        &mut self,
        end: &Self::State,
        lambda: &mut Self::State,
        mu: &mut Self::State,
        p_bar: &mut Eqn::V,
        p_bar2: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        let step = self.vjp_check_inputs(end, lambda, p_bar)?;
        self.vjp_check_inputs(end, mu, p_bar2)?;
        check_step_vjp2_inputs(self.ode_problem, &end.s, step.with_aug, &lambda.y, &mu.y)?;
        let mut work = Vjp2Work::take(&mut self.vjp2_work, self.ode_problem, &lambda.y)?;
        work.sens_mut().copy_from(&end.s);

        // as for step_vjp, c is put back also after an error
        let result = (|| -> Result<(), DiffsolError> {
            self.vjp_fold_in(step, end, lambda);
            self.vjp_fold_in(step, end, mu);
            let mut at_end = self.vjp_start_jacobian(step, end)?;
            self.vjp_corrector_solve(end, &lambda.y, &mut lambda.dy, &mut at_end)?;

            // The sensitivities' corrector depends on y through its Jacobian and f_p, which adds
            // to the cotangent of y. This is not a cotangent of the correction d, so it goes
            // into the right-hand side of the solve, but not into mu.y
            work.update(&self.ode_problem.eqn.rhs(), &end.y, end.t, &lambda.dy);
            let step_c = self.op.as_ref().unwrap().c;
            let one = Eqn::T::one();
            p_bar2.axpy(-step_c, work.p_term(), one);
            let rhs = work.y_term_mut();
            rhs.axpy(one, &mu.y, -step_c);
            self.vjp_corrector_solve(end, rhs, &mut mu.dy, &mut at_end)?;

            self.vjp_inputs(step, end, lambda, p_bar);
            self.vjp_inputs(step, end, mu, p_bar2);
            Ok(())
        })();
        let alpha = self.alpha[self.state.order];
        self.op.as_mut().unwrap().set_c(self.state.h, alpha);
        self.vjp2_work = Some(work);
        result
    }
}

impl<'a, M, Eqn, LS, AugmentedEqn> StepVjp<'a, Eqn> for Bdf<'a, Eqn, LS, M, AugmentedEqn>
where
    Eqn: OdeEquationsImplicitAdjoint + 'a,
    AugmentedEqn: AugmentedOdeEquations<Eqn> + OdeEquationsImplicit,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    Eqn::V: DefaultDenseMatrix,
    LS: LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    /// The cotangent is a [BdfState] whose `diff`, `y` and `dy` are all read, as cotangents of
    /// the history and of its `y` and `dy` readouts. On return, if the step started from a
    /// first-order initialisation of the history, the cotangent is carried by `y` and `dy`
    /// alone (`diff` is zero); otherwise by `diff` alone (`y` and `dy` are zero).
    fn step_vjp(
        &mut self,
        end: &Self::State,
        cotangent: &mut Self::State,
        p_bar: &mut Eqn::V,
    ) -> Result<(), DiffsolError> {
        let step = self.vjp_check_inputs(end, cotangent, p_bar)?;
        let result = self.ad_vjp(step, end, cotangent, p_bar);
        // the derivative used the replayed step's c: put back the one of the solver's own state,
        // which the forward solve and its Jacobian schedule expect
        let alpha = self.alpha[self.state.order];
        self.op.as_mut().unwrap().set_c(self.state.h, alpha);
        result
    }

    /// The interpolant is the polynomial of `end`'s history, so this adds to the cotangent's
    /// `diff` alone.
    fn interpolate_vjp(
        &self,
        end: &Self::State,
        t: Eqn::T,
        y_bar: &Eqn::V,
        cotangent: &mut Self::State,
    ) -> Result<(), DiffsolError> {
        let step = end
            .last_step
            .ok_or(ode_solver_error!(NoStepToDifferentiate))?;
        // the history must be the one the step ended with, which step_vjp differentiates
        if end.h != step.h_end {
            return Err(ode_solver_error!(NoStepToDifferentiate));
        }
        check_step_vjp_inputs(
            (&end.y, &end.dy, &end.diff),
            MAX_ORDER + 3,
            (&cotangent.y, &cotangent.dy, &cotangent.diff),
            (
                "the cotangent of the interpolated value",
                y_bar,
                end.y.len(),
            ),
        )?;
        // the bounds of the forward interpolation straight after the step
        check_interpolate_bounds(t, end.t, end.h, None)?;
        let weights = Self::interpolate_weights(t, end.t, end.h, end.order);
        cotangent
            .diff
            .ger_cols(0, end.order + 1, Eqn::T::one(), weights.as_slice(), y_bar);
        Ok(())
    }
}

#[cfg(test)]
mod test {
    use crate::ode_equations::test_models::ad_test_model::ad_test_problem_for_sens;
    use crate::{
        matrix::dense_nalgebra_serial::NalgebraMat,
        ode_equations::test_models::exponential_decay::{
            exponential_decay_problem, exponential_decay_problem_adjoint,
            exponential_decay_problem_sens,
        },
        AdjointOdeSolverMethod, MatrixCommon, NalgebraLU, OdeBuilder, OdeEquations,
        OdeSolverConfig, OdeSolverMethod, OdeSolverState, OdeSolverStopReason, Vector,
    };

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;

    #[test]
    fn bdf_replay_timestep_budget() {
        let (problem, _) = exponential_decay_problem_adjoint::<M>(1, true, true);
        let mut solver = problem.bdf::<LS>().unwrap();
        let (checkpoints, _, _, _) = solver.solve_with_checkpointing(10.0, Some(2)).unwrap();
        *solver.config_mut().as_base_mut().maximum_number_timesteps =
            solver.get_statistics().number_of_steps;
        let adjoint = problem
            .bdf_solver_adjoint::<LS, _>(checkpoints, Some(solver), None)
            .unwrap();
        adjoint.solve_adjoint_backwards_pass(&[], &[]).unwrap();
    }

    /// Rescaling by `a` then by `b` is rescaling by `a * b`: each `R(f) U` resamples the same
    /// interpolating polynomial. The step derivatives rely on this to replay all the rescales of
    /// a step's attempts as one.
    #[test]
    fn bdf_rescales_compose() {
        type B<'a> =
            super::Bdf<'a, crate::ode_equations::test_models::ad_test_model::AdTestEqn<M>, LS>;
        for order in 1..=5 {
            let ru = |f: f64| B::_compute_r(order, f).mat_mul(&B::_compute_r(order, 1.0));
            for (a, b) in [(0.5, 0.3), (2.0, 0.7), (1.3, 1.9)] {
                let lhs = ru(a).mat_mul(&ru(b));
                let rhs = ru(a * b);
                for (x, y) in lhs.as_slice().iter().zip(rhs.as_slice()) {
                    assert!(
                        (x - y).abs() < 1e-12 * (1.0 + y.abs()),
                        "order {order}: {x} != {y}"
                    );
                }
            }
            // U is its own inverse, so a factor of one changes nothing
            for (i, x) in ru(1.0).as_slice().iter().enumerate() {
                let expected = if i % (order + 2) == 0 { 1.0 } else { 0.0 };
                assert!(
                    (x - expected).abs() < 1e-12,
                    "order {order}: RU(1) is not I"
                );
            }
        }
    }

    /// The BDF solver with forward sensitivities on `problem`, stepped to `t = 5`. Returns the
    /// solver, and the time after each step.
    fn sens_run_on_ad_test_model(
        problem: &crate::OdeSolverProblem<
            crate::ode_equations::test_models::ad_test_model::AdTestEqn<M>,
        >,
    ) -> (
        impl OdeSolverMethod<'_, crate::ode_equations::test_models::ad_test_model::AdTestEqn<M>>,
        Vec<f64>,
    ) {
        let mut solver = problem.bdf_sens::<LS>().unwrap();
        solver.set_stop_time(5.0).unwrap();
        let mut times = Vec::new();
        while !matches!(solver.step().unwrap(), OdeSolverStopReason::TstopReached) {
            times.push(solver.state().t);
        }
        times.push(solver.state().t);
        (solver, times)
    }

    /// A sensitivity solve that the Newton matrix is too poor a preconditioner for (forced with
    /// a small iteration limit) is retried with its exact matrix, which converges in two
    /// iterations, so no step attempt fails, and the run reaches the same sensitivities.
    #[test]
    fn bdf_sens_solve_failure_updates_jacobian() {
        for dae in [false, true] {
            let plain_problem = ad_test_problem_for_sens::<M>(dae, None);
            let (plain, _) = sens_run_on_ad_test_model(&plain_problem);
            let tol = <M as MatrixCommon>::V::from_element(3, 1e-6, Default::default());

            let problem = ad_test_problem_for_sens::<M>(dae, Some(2));
            let (solver, _) = sens_run_on_ad_test_model(&problem);
            let stats = solver.get_statistics();
            assert!(
                stats.number_of_linear_solver_setups_from_first_convergence_fail > 0,
                "no sensitivity solve failed"
            );
            assert_eq!(stats.number_of_nonlinear_solver_fails, 0);
            solver
                .state()
                .s
                .assert_eq_norm(plain.state().s, &tol, 1e-6, 1.0);
        }
    }

    /// A new solver from a changed state (for example after a reset) makes the same steps as a
    /// replay from its first checkpoint, so its first Newton matrix is for order one, and not for
    /// the order before the change.
    #[test]
    fn bdf_new_solver_from_changed_state_steps_as_replay() {
        for tol in [1e-4, 1e-6, 1e-8, 1e-10] {
            let mut problem = ad_test_problem_for_sens::<M>(true, None);
            problem.rtol = tol;
            problem.atol.fill(tol);
            let mut solver = problem.bdf_sens::<LS>().unwrap();
            while solver.order() < 3 {
                solver.step().unwrap();
            }
            let mut state = solver.into_state();
            // this marks the differences as out of date. The step size is small, so that the first
            // step is accepted: a failed one makes a new Newton matrix
            *state.as_mut().h *= 1e-3;
            let mut solver = problem.bdf_solver_sens::<LS>(state).unwrap();
            let mut replay = problem.bdf_sens::<LS>().unwrap();
            replay.set_state(solver.state_clone());
            for step in 0..20 {
                solver.step().unwrap();
                replay.step().unwrap();
                let (a, b) = (solver.state(), replay.state());
                let what = format!("step {step}, tolerance {tol}");
                assert_eq!(a.t, b.t, "{what}");
                assert_eq!(a.y.clone_as_vec(), b.y.clone_as_vec(), "{what}");
                assert_eq!(a.s.clone_as_vec(), b.s.clone_as_vec(), "{what}");
            }
            assert_eq!(solver.get_statistics().number_of_nonlinear_solver_fails, 0);
        }
    }

    #[test]
    fn bdf_restarts_cleanly_after_repeated_state_jumps() {
        let problem = OdeBuilder::<M>::new()
            .rtol(1e-4)
            .atol([1e-4])
            .rhs_implicit(
                |y, _p, _t, dy| dy[0] = -1000.0 * y[0],
                |_y, _p, _t, v, jv| jv[0] = -1000.0 * v[0],
            )
            .init(|_p, _t, y| y[0] = 0.0, 1)
            .build()
            .unwrap();
        let mut solver = problem.bdf::<LS>().unwrap();

        {
            let state = solver.state_mut();
            state.y[0] = 1.0;
            state.dy[0] = -1000.0;
        }

        for event_index in 1..=60 {
            solver.set_stop_time(event_index as f64 * 0.1).unwrap();
            loop {
                if matches!(solver.step().unwrap(), OdeSolverStopReason::TstopReached) {
                    break;
                }
            }
            let state = solver.state_mut();
            state.y[0] += 1.0;
            state.dy[0] = -1000.0 * state.y[0];
        }

        assert_eq!(solver.get_statistics().number_of_nonlinear_solver_fails, 0);
    }

    /// A stop time within the next step shortens it to reach it, and one within the next two
    /// steps, however close to the first, splits the distance into two equal steps.
    #[test]
    fn bdf_steps_to_a_stop_time_within_two_steps() {
        let (problem, _soln) = exponential_decay_problem::<M>(1);
        for (steps_to_stop, nsteps) in [(0.5, 1), (1.005, 2), (1.5, 2)] {
            let mut solver = problem.bdf::<LS>().unwrap();
            for _ in 0..10 {
                solver.step().unwrap();
            }
            let (t, h) = (solver.state().t, solver.state().h);
            let tstop = t + steps_to_stop * h;
            solver.set_stop_time(tstop).unwrap();
            let step = (tstop - t) / nsteps as f64;
            assert!((solver.state().h - step).abs() <= 1e-14 * step);
            for _ in 1..nsteps {
                assert_eq!(
                    solver.step().unwrap(),
                    OdeSolverStopReason::InternalTimestep
                );
            }
            assert_eq!(solver.step().unwrap(), OdeSolverStopReason::TstopReached);
            assert_eq!(solver.state().t, tstop);
        }
    }

    /// Frequent stop times must not lock the step size and order (the clamp keeps the
    /// equal-step count) or refresh the Newton matrix every step (the refresh is decided on the
    /// clamped step size).
    #[test]
    fn bdf_frequent_stop_times_stay_efficient() {
        let problem = OdeBuilder::<M>::new()
            .rtol(1e-5)
            .atol([1e-7])
            .rhs_implicit(
                |y, _, _, dy| dy[0] = -0.01 * y[0],
                |_, _, _, v, jv| jv[0] = -0.01 * v[0],
            )
            .init(|_, _, y| y[0] = 1.0, 1)
            .build()
            .unwrap();
        // (interval, max steps, max linear solver setups) over t in [0, 100]
        for (interval, max_steps, max_setups) in [(1.0, 200, 60), (0.1, 1100, 200)] {
            let mut solver = problem.bdf::<LS>().unwrap();
            let nstops = (100.0 / interval) as usize;
            for i in 1..=nstops {
                solver.set_stop_time(i as f64 * interval).unwrap();
                while solver.step().unwrap() != OdeSolverStopReason::TstopReached {}
            }
            let stats = solver.get_statistics();
            assert!(
                stats.number_of_steps <= max_steps
                    && stats.number_of_linear_solver_setups <= max_setups,
                "interval {interval}: {} steps, {} setups",
                stats.number_of_steps,
                stats.number_of_linear_solver_setups
            );
        }
    }

    #[test]
    fn bdf_fixed_step_increases_the_order() {
        let (mut problem, _soln) = exponential_decay_problem::<M>(1);
        problem.h0 = 0.1;
        problem.ode_options.fixed_step = true;
        let mut solver = problem.bdf::<LS>().unwrap();
        solver.step().unwrap();
        assert_eq!(solver.order(), 1);
        solver.step().unwrap();
        assert_eq!(solver.order(), 2);
    }

    /// `set_state` cannot return the error of a Newton matrix that is singular: the next step does.
    #[test]
    fn bdf_step_returns_the_error_of_set_state() {
        // the Jacobian of the algebraic equation is zero at t = 10
        let problem = OdeBuilder::<M>::new()
            .rhs_implicit(
                |y, _p, t, dy| (dy[0], dy[1]) = (-y[0], (10.0 - t) * y[1]),
                |_y, _p, t, v, jv| (jv[0], jv[1]) = (-v[0], (10.0 - t) * v[1]),
            )
            .mass(|v, _p, _t, beta, y| (y[0], y[1]) = (v[0] + beta * y[0], beta * y[1]))
            .init(|_p, _t, y| (y[0], y[1]) = (1.0, 0.0), 2)
            .build()
            .unwrap();
        let mut solver = problem.bdf::<LS>().unwrap();
        solver.step().unwrap();
        let good = solver.state_clone();
        let mut singular = good.clone();
        singular.t = 10.0;
        solver.set_state(singular);
        assert!(solver.step().is_err());
        solver.set_state(good);
        solver.step().unwrap();
    }

    #[test]
    fn bdf_clone_resets_statistics_and_preserves_operator_presence() {
        let (problem, _soln) = exponential_decay_problem::<M>(1);
        let mut solver = problem.bdf::<LS>().unwrap();
        solver.step().unwrap();
        assert!(solver.get_statistics().number_of_steps > 0);
        assert!(solver.op.is_some());
        assert!(solver.s_op.is_none());

        let cloned = solver.clone();
        assert!(cloned.op.is_some());
        assert!(cloned.s_op.is_none());
        assert_eq!(cloned.get_statistics().number_of_steps, 0);
        assert_eq!(cloned.state().t, solver.state().t);
    }

    #[test]
    fn bdf_clone_preserves_sensitivity_operator_and_resets_statistics() {
        let (problem, _soln) = exponential_decay_problem_sens::<M>(1, false);
        let mut solver = problem.bdf_sens::<LS>().unwrap();
        solver.step().unwrap();
        assert!(solver.get_statistics().number_of_steps > 0);
        assert!(solver.op.is_some());
        assert!(solver.s_op.is_some());

        let cloned = solver.clone();
        assert!(cloned.op.is_some());
        assert!(cloned.s_op.is_some());
        assert_eq!(cloned.get_statistics().number_of_steps, 0);
        assert_eq!(cloned.state().s.len(), solver.state().s.len());
    }

    /// `state_mut_back` moves the integrated output `sg` of the augmented equations back with
    /// the state.
    #[test]
    fn bdf_state_mut_back_interpolates_sens_output() {
        let (problem, _) = exponential_decay_problem_adjoint::<M>(1, true, true);
        let mut forward = problem.bdf::<LS>().unwrap();
        let (checkpoints, _, _, _) = forward.solve_with_checkpointing(10.0, None).unwrap();
        let mut solver = problem
            .bdf_solver_adjoint::<LS, _>(checkpoints, Some(forward), None)
            .unwrap();
        for _ in 0..3 {
            solver.step().unwrap();
        }
        let state = &solver.state;
        assert!(solver.s_op.as_ref().unwrap().eqn().out().is_some());
        let t_mid = state.t - 0.5 * state.h;
        let mut expect = state.sg.clone();
        solver
            .interpolate_aug_inplace(t_mid, &state.sg, &state.sgdiff, &mut expect)
            .unwrap();
        let sg_end = state.sg.clone();
        solver.state_mut_back(t_mid).unwrap();
        assert_eq!(solver.state().t, t_mid);
        assert!((solver.state().sg.clone() - &sg_end).norm(2) > 1e-6);
        solver.state().sg.assert_eq_st(&expect, 1e-12);
    }
}
