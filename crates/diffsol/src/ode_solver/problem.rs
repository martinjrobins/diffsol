use num_traits::FromPrimitive;
use std::{cell::RefCell, rc::Rc};

use crate::{
    error::DiffsolError, vector::Vector, Adjoint2Equations, AdjointContext, AdjointEquations,
    BacktrackingLineSearch, Bdf, BdfMethod, BdfState, CheckpointingPath, Context,
    DefaultDenseMatrix, ExplicitRk, ExplicitRkMethod, LinearSolver, MatrixRef, OdeEquations,
    OdeEquationsAdjoint, OdeEquationsImplicit, OdeEquationsImplicitAdjoint,
    OdeEquationsImplicitHessian, OdeEquationsImplicitSecondOrderAdjoint, OdeEquationsImplicitSens,
    OdeMethod, OdeMethodAdjoint, OdeMethodAdjoint2, OdeMethodSens, OdeMethodSens2, OdeSolverMethod,
    Op, RkState, Scalar, Sdirk, SdirkMethod, Sens2Equations, SensEquations, Tableau, VectorRef,
};

/// Options for the initial condition solver used to find consistent initial conditions
/// (i.e. when a mass matrix with zeros on the diagonal is present)
pub struct InitialConditionSolverOptions<T: Scalar> {
    /// use a backtracking linesearch in the Newton solver (default: true)
    pub use_linesearch: bool,
    /// maximum number of iterations of the linesearch (default: 10)
    pub max_linesearch_iterations: usize,
    /// maximum number of Newton iterations for the initial condition solve (default: 10)
    pub max_newton_iterations: usize,
    /// maximum number of linear solver setups during the initial condition solve (default: 4)
    /// This compounds with the max_newton_iterations to limit the total number of newton
    /// iterations (i.e. max_newton_iterations * max_linear_solver_setups)
    pub max_linear_solver_setups: usize,
    /// factor to reduce the step size during the linesearch (default: 0.5)
    pub step_reduction_factor: T,
    /// Armijo constant for the linesearch (default: 1e-4)
    pub armijo_constant: T,
}

impl<T: Scalar> Default for InitialConditionSolverOptions<T> {
    fn default() -> Self {
        Self {
            use_linesearch: true,
            max_linesearch_iterations: 10,
            max_linear_solver_setups: 4,
            max_newton_iterations: 10,
            step_reduction_factor: T::from_f64(0.5).unwrap(),
            armijo_constant: T::from_f64(1e-4).unwrap(),
        }
    }
}

impl<T: Scalar> InitialConditionSolverOptions<T> {
    /// Make a [BacktrackingLineSearch] from these options.
    ///
    /// The initial condition solver uses this line search.
    pub fn line_search<V: Vector<T = T>>(&self) -> BacktrackingLineSearch<V> {
        let mut ls = BacktrackingLineSearch::default();
        ls.c = self.armijo_constant;
        ls.max_iter = self.max_linesearch_iterations;
        ls.tau = self.step_reduction_factor;
        ls
    }
}

/// Options for the ODE solver. These options control various aspects of the solver's behavior,
/// including adaptive step-size control, nonlinear solver convergence, and Jacobian updates.
///
/// ## Step-Size Control
///
/// The step-size controller adapts the time step `h` at each step based on the local error
/// estimate. A PI (Proportional-Integral) controller (Gustafsson, 1991) uses the error norm
/// from the current step `err_n` and the previous accepted step `err_{n-1}`:
///
/// ```text
/// h_{n+1} = h_n * safety * err_n^{-kI - kP} * err_{n-1}^{kP}
/// ```
///
/// where `kI = pi_control_integral / (order + 1)` and
/// `kP = pi_control_proportional / (order + 1)`. On the first step or after a rejected step,
/// the controller falls back to P-only mode (`kP = 0`).
///
/// The default gains `kI = 0.5` and `kP = 0.0` produce a standard P controller (dead-beat),
/// as this was found to be faster for the existing benchmark suite. To enable true PI control, set
/// `pi_control_proportional` to a non-zero value (e.g. `0.4`), following Gustafsson (1991).
///
/// The computed factor is clamped by `[min_timestep_shrink, max_timestep_growth]`, with a
/// dead-zone `[max_timestep_shrink, min_timestep_growth]` where the step size is left unchanged.
/// For implicit methods (BDF, SDIRK) the safety factor also incorporates the Newton iteration
/// count: `(2*maxiter+1) / (2*maxiter+niter)`, penalising steps that require many iterations.
///
/// ## Fixed Step Size
///
/// Set `fixed_step` to turn off the error control and take steps of a constant size `h`. See
/// the field for the full behaviour.
///
/// ## Solver Limits
///
/// The solver aborts with an error when:
/// - The step size falls below `min_timestep`.
/// - The number of consecutive error test failures exceeds `max_error_test_failures`.
/// - The number of nonlinear solver failures within a step exceeds `max_nonlinear_solver_failures`
///   (implicit methods only).
///
/// ## Nonlinear Solver (Implicit Methods)
///
/// Each implicit stage is solved by a Newton iteration. `max_nonlinear_solver_iterations`
/// limits the number of Newton steps per stage. `nonlinear_solver_tolerance` is a scaling
/// factor in the convergence test (smaller values produce a tighter tolerance).
///
/// ## Derivative Solves (BDF and SDIRK)
///
/// The forward sensitivities solved alongside the main equations, and the solves of
/// [crate::StepVjp], are linear solves preconditioned by the Newton matrix, with their own
/// `derivative_solve_tolerance` and `derivative_solve_max_iter`. Both differentiate the steps the
/// solver takes, exactly up to that tolerance; see the fields for how to choose it. An adjoint
/// solve backwards is not one of these: the adjoint equations are what that solver integrates,
/// so their solves use `nonlinear_solver_tolerance` and `max_nonlinear_solver_iterations`, scaled
/// to the error control of the adjoint like any Newton solve.
///
/// ## Jacobian Updates (Implicit Methods)
///
/// The Jacobian matrix is updated when:
/// - `update_jacobian_after_steps` steps have elapsed (linear solver setup only),
/// - `update_rhs_jacobian_after_steps` steps have elapsed (full RHS Jacobian re-evaluation),
/// - The relative step-size change `|dt_new/dt_old - 1|` exceeds `threshold_to_update_jacobian`
///   or `threshold_to_update_rhs_jacobian`.
///
/// ## Reference
///
/// Gustafsson, K. (1991). Control theoretic techniques for stepsize selection
/// in explicit Runge–Kutta methods. *ACM Transactions on Mathematical Software*,
/// 17(4), 533–554.
pub struct OdeSolverOptions<T: Scalar> {
    /// Maximum number of completed timesteps (default: 5000).
    ///
    /// `step()` fails at the limit; successive `solve*` calls share the budget.
    /// Zero prevents stepping. Adjoint checkpoint replay receives a fresh budget.
    pub max_number_timesteps: usize,
    /// Maximum number of nonlinear solver iterations per solve (default: 10).
    pub max_nonlinear_solver_iterations: usize,
    /// Maximum number of consecutive step rejections per step before aborting (default: 40).
    pub max_error_test_failures: usize,
    /// Maximum number of nonlinear solver convergence failures allowed per step (default: 10).
    ///
    /// Failures are counted across all retries and stages within one call to `step()`.
    /// Exceeding this limit aborts that step; zero aborts on the first failure.
    /// The cumulative failure count in [`OdeSolverStatistics`](crate::ode_solver::OdeSolverStatistics)
    /// is not reset.
    pub max_nonlinear_solver_failures: usize,
    /// Newton convergence test scaling factor (default: 0.2).
    pub nonlinear_solver_tolerance: T,
    /// Derivative convergence test scaling factor, used for the forward sensitivities and
    /// [crate::StepVjp] (default 0.2).
    pub derivative_solve_tolerance: T,
    /// Maximum number of iterations per derivative solve, used for the forward sensitivities and
    /// [crate::StepVjp] (default: 10).
    pub derivative_solve_max_iter: usize,
    /// Minimum allowed step size (absolute value, default: [`Scalar::EPSILON`] for `T`).
    ///
    /// Must be greater than or equal to `Scalar::EPSILON` so that each step advances `t`.
    pub min_timestep: T,
    /// Maximum adaptive step size (absolute value, default: infinity, meaning no limit).
    ///
    /// Must be positive. It does not constrain fixed steps or stop-time adjustments.
    pub max_timestep: T,
    /// Upper bound on step-size growth `h_new/h_old` (default: solver-specific when `None`).
    pub max_timestep_growth: Option<T>,
    /// Lower bound for step-size growth dead-zone (default: solver-specific when `None`).
    pub min_timestep_growth: Option<T>,
    /// Upper bound for step-size shrink dead-zone (default: solver-specific when `None`).
    pub max_timestep_shrink: Option<T>,
    /// Absolute lower bound on step-size reduction `h_new/h_old` (default: 0.5 when `None`).
    pub min_timestep_shrink: Option<T>,
    /// Max steps between Jacobian updates (linear solver setup only, default: 20).
    pub update_jacobian_after_steps: usize,
    /// Max steps between full RHS Jacobian re-evaluations (default: 50).
    pub update_rhs_jacobian_after_steps: usize,
    /// Step-size change |dt_new / dt_old - 1| threshold for Jacobian update (default: 0.3).
    pub threshold_to_update_jacobian: T,
    /// Step-size change |dt_new / dt_old - 1| threshold for RHS Jacobian update (default: 0.2).
    pub threshold_to_update_rhs_jacobian: T,
    /// PI controller proportional gain `kP` (default: 0.0). Exponent is `kP / (order + 1)`.
    /// Set to a non-zero value (e.g. 0.4) to enable true PI control.
    pub pi_control_proportional: T,
    /// PI controller integral gain `kI` (default: 0.5). Exponent is `kI / (order + 1)`.
    pub pi_control_integral: T,
    /// Turn off all error control and take steps of constant size (default: false).
    ///
    /// This mode is for manual stepping with [OdeSolverMethod::step]
    /// only. A stop time cannot be set.
    pub fixed_step: bool,
    /// Maximum BDF order when `fixed_step` is true (default: 2).
    ///
    /// The BDF order starts at 1 and increases by one after `order + 1` steps, up to this
    /// value (clamped to `1..=5`). Other methods ignore it.
    pub fixed_step_max_order: usize,
}

impl<T: Scalar> Default for OdeSolverOptions<T> {
    fn default() -> Self {
        Self {
            max_number_timesteps: 5000,
            max_nonlinear_solver_iterations: 10,
            max_error_test_failures: 40,
            max_nonlinear_solver_failures: 10,
            nonlinear_solver_tolerance: T::from_f64(0.2).unwrap(),
            derivative_solve_tolerance: T::from_f64(0.2).unwrap(),
            derivative_solve_max_iter: 10,
            min_timestep: T::EPSILON,
            max_timestep: T::INFINITY,
            max_timestep_growth: None,
            min_timestep_growth: None,
            max_timestep_shrink: None,
            min_timestep_shrink: None,
            update_jacobian_after_steps: 20,
            update_rhs_jacobian_after_steps: 50,
            threshold_to_update_jacobian: T::from_f64(0.3).unwrap(),
            threshold_to_update_rhs_jacobian: T::from_f64(0.2).unwrap(),
            pi_control_proportional: T::from_f64(0.0).unwrap(),
            pi_control_integral: T::from_f64(0.5).unwrap(),
            fixed_step: false,
            fixed_step_max_order: 2,
        }
    }
}

/// Struct representing an ODE solver problem, encapsulating the equations,
/// tolerances, initial conditions, and solver options. This struct can be used
/// to create individual solvers for different methods (e.g., BDF, Runge-Kutta),
/// solving the same underlying problem with consistent settings.
///
/// This struct is normally generated via the `OdeBuilder` API, which provides
/// a more user-friendly interface for constructing ODE solver problems.
pub struct OdeSolverProblem<Eqn>
where
    Eqn: OdeEquations,
{
    /// The ODE equations to be solved, which satisfy the `OdeEquations` trait.
    pub eqn: Eqn,
    /// Relative tolerance for the solver. The state equations are solved to this and the absolute tolerance, given by the norm `sum_i(y_i / (atol_i + rtol * |y0_i|)) < 1`.
    pub rtol: Eqn::T,
    /// Absolute tolerance for the solver. The state equations are solved to this and the relative tolerance, given by the norm `sum_i(y_i / (atol_i + rtol * |y0_i|)) < 1`.
    pub atol: Eqn::V,
    /// Initial time for the ODE solve.
    pub t0: Eqn::T,
    /// Initial step size for the ODE solver.
    pub h0: Eqn::T,
    /// Whether to integrate the output equations alongside the state equations.
    pub integrate_out: bool,
    /// Relative tolerance for the forward sensitivity equations. If `None`, sensitivities are not included in error control.
    pub sens_rtol: Option<Eqn::T>,
    /// Absolute tolerances for the forward sensitivities, one batch lane per (problem batch,
    /// parameter): batch index `b * nparams + p` holds parameter `p`'s tolerance for problem batch `b`, matching the layout of
    /// the augmented state (see [`crate::AugmentedOdeEquations`]). With a [`Self::sens_seed`], there is one lane per
    /// (problem batch, direction) instead. Lanes for the problem batches alone apply to every parameter or direction,
    /// and a single lane applies to every problem batch too.
    pub sens_atol: Option<Eqn::V>,
    /// Directions in parameter space in which to calculate the forward sensitivities, of length `nparams` and with one
    /// batch lane per (problem batch, direction): batch index `b * ndirections + k` holds direction `k` for problem batch `b`.
    /// If `None`, the sensitivities are with respect to each parameter, as for an identity matrix (see [`SensEquations`]).
    /// If you change the number of directions, also change the lanes of [`Self::sens_atol`].
    pub sens_seed: Option<Eqn::V>,
    /// Pairs `(k, l)` of sensitivity directions for which to calculate the second-order forward
    /// sensitivities `d²y/dp² [v_k, v_l]` (see [`crate::Sens2Equations`]). The indices are into the directions of
    /// [`Self::sens_seed`], or into the parameters if there is no seed. If `None`, every pair with `k <= l` is used.
    pub sens_pairs: Option<Vec<(usize, usize)>>,
    /// Relative tolerance for output equations, if outputs are being integrated and used in error control.
    pub out_rtol: Option<Eqn::T>,
    /// Absolute tolerance for output equations, if outputs are being integrated and used in error control.
    pub out_atol: Option<Eqn::V>,
    /// Relative tolerance for the adjoint gradient wrt each parameter, if adjoint sensitivities are being computed and used in error control.
    pub param_rtol: Option<Eqn::T>,
    /// Absolute tolerance for the adjoint gradient wrt each parameter, if adjoint sensitivities are being computed and used in error control.
    pub param_atol: Option<Eqn::V>,
    /// Relative tolerance for the adjoint equations during adjoint backward passes. If `None`, [`Self::rtol`] is used.
    pub adjoint_rtol: Option<Eqn::T>,
    /// Absolute tolerance for the adjoint equations during adjoint backward passes. If `None`, [`Self::atol`] is used,
    /// multiplied by the largest magnitude of each loss's cost gradients when the pass is given them.
    pub adjoint_atol: Option<Eqn::V>,
    /// Options for the initial condition solver.
    pub ic_options: InitialConditionSolverOptions<Eqn::T>,
    /// Options for the ODE solver.
    pub ode_options: OdeSolverOptions<Eqn::T>,
}

macro_rules! sdirk_solver_from_tableau {
    ($method:ident, $method_sens:ident, $method_solver:ident, $method_solver_sens:ident, $method_state_adjoint:ident, $method_solver_adjoint:ident, $method_solver_adjoint_from_state:ident, $tableau:ident) => {
        #[doc = concat!("Create a new ", stringify!($tableau), " SDIRK solver instance with the given initial state.\n\n",
            "This method uses the built-in ", stringify!($tableau), " Butcher tableau.\n\n",
            "# Type Parameters\n",
            "- `LS`: The linear solver type\n\n",
            "# Arguments\n",
            "- `state`: The initial state for the solver\n\n",
            "# Returns\n",
            "An SDIRK solver instance configured with the ", stringify!($tableau), " method")]
        pub fn $method_solver<LS: LinearSolver<Eqn::M>>(
            &self,
            state: RkState<Eqn::V>,
        ) -> Result<Sdirk<'_, Eqn, LS>, DiffsolError>
        where
            Eqn: OdeEquationsImplicit,
        {
            SdirkMethod::<LS, _>::$tableau().solver_from_state(self, state)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " SDIRK solver instance with forward sensitivities, given the initial state.\n\n",
            "This method uses the built-in ", stringify!($tableau), " Butcher tableau and simultaneously solves\n",
            "the state equations and forward sensitivity equations.\n\n",
            "# Type Parameters\n",
            "- `LS`: The linear solver type\n\n",
            "# Arguments\n",
            "- `state`: The initial state for the solver (including sensitivities)\n\n",
            "# Returns\n",
            "An SDIRK solver instance configured for forward sensitivity analysis using ", stringify!($tableau))]
        pub fn $method_solver_sens<LS: LinearSolver<Eqn::M>>(
            &self,
            state: RkState<Eqn::V>,
        ) -> Result<
            Sdirk<'_, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'_, Eqn>>,
            DiffsolError,
        >
        where
            Eqn: OdeEquationsImplicitSens,
        {
            SdirkMethod::<LS, _>::$tableau().solver_sens_from_state(self, state)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " SDIRK solver instance for adjoint sensitivity analysis.\n\n",
            "This method creates a solver for the backward adjoint equations using the ", stringify!($tableau), " method.\n",
            "Requires a checkpointer to provide the forward solution during the backward solve.\n\n",
            "# Type Parameters\n",
            "- `LS`: The linear solver type\n",
            "- `S`: The forward solver method type used for checkpointing\n\n",
            "# Arguments\n",
            "- `checkpointer`: The checkpointing path containing the stored forward solution segments and interpolation data across reset events\n",
            "- `solver`: Optional replay solver used to rebuild checkpoint interpolation segments when interpolation leaves the current segment. This may be `None` only when the existing checkpoint segments already cover all required interpolation times\n",
            "- `nout_override`: Optional override for the number of adjoint output equations. Use this when the backward solve should track a different output dimension than `eqn.nout()`\n\n",
            "# Returns\n",
            "An SDIRK solver instance configured for adjoint sensitivity analysis using ", stringify!($tableau))]
        pub fn $method_solver_adjoint<'a, LS: LinearSolver<Eqn::M>, S: OdeSolverMethod<'a, Eqn>>(
            &'a self,
            checkpointer: CheckpointingPath<Eqn, S::State>,
            solver: Option<S>,
            nout_override: Option<usize>,
        ) -> Result<
            Sdirk<'a, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, AdjointEquations<'a, Eqn, S>>,
            DiffsolError,
        >
        where
            Eqn: OdeEquationsImplicitAdjoint,
        {
            SdirkMethod::<LS, _>::$tableau().solver_adjoint(self, checkpointer, solver, nout_override)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " SDIRK adjoint initial state.")]
        pub fn $method_state_adjoint<'a, LS: LinearSolver<Eqn::M>, S: OdeSolverMethod<'a, Eqn>>(
            &'a self,
            adjoint_eqn: &mut AdjointEquations<'a, Eqn, S>,
        ) -> Result<RkState<Eqn::V>, DiffsolError>
        where
            Eqn: OdeEquationsImplicitAdjoint,
        {
            SdirkMethod::<LS, _>::$tableau().state_adjoint(self, adjoint_eqn)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " SDIRK adjoint solver instance from an existing state.")]
        pub fn $method_solver_adjoint_from_state<
            'a,
            LS: LinearSolver<Eqn::M>,
            S: OdeSolverMethod<'a, Eqn>,
        >(
            &'a self,
            state: RkState<Eqn::V>,
            adjoint_eqn: AdjointEquations<'a, Eqn, S>,
        ) -> Result<
            Sdirk<'a, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, AdjointEquations<'a, Eqn, S>>,
            DiffsolError,
        >
        where
            Eqn: OdeEquationsImplicitAdjoint,
        {
            SdirkMethod::<LS, _>::$tableau().solver_adjoint_from_state(self, state, adjoint_eqn)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " SDIRK solver instance with a consistent initial state.\n\n",
            "This convenience method combines state creation and solver initialization using the\n",
            "built-in ", stringify!($tableau), " Butcher tableau. It will create a consistent initial state,\n",
            "which may require solving a nonlinear system if a mass matrix is present.\n\n",
            "# Type Parameters\n",
            "- `LS`: The linear solver type\n\n",
            "# Returns\n",
            "An SDIRK solver instance configured with the ", stringify!($tableau), " method and consistent initial state")]
        pub fn $method<LS: LinearSolver<Eqn::M>>(&self) -> Result<Sdirk<'_, Eqn, LS>, DiffsolError>
        where
            Eqn: OdeEquationsImplicit,
        {
            SdirkMethod::<LS, _>::$tableau().solver(self)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " SDIRK solver instance with forward sensitivities and consistent initial state.\n\n",
            "This convenience method combines state creation and solver initialization for forward\n",
            "sensitivity analysis using the built-in ", stringify!($tableau), " Butcher tableau. It will create\n",
            "a consistent initial state, which may require solving a nonlinear system if a mass matrix is present.\n\n",
            "# Type Parameters\n",
            "- `LS`: The linear solver type\n\n",
            "# Returns\n",
            "An SDIRK solver instance configured for forward sensitivity analysis using ", stringify!($tableau))]
        pub fn $method_sens<LS: LinearSolver<Eqn::M>>(
            &self,
        ) -> Result<
            Sdirk<'_, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'_, Eqn>>,
            DiffsolError,
        >
        where
            Eqn: OdeEquationsImplicitSens,
        {
            SdirkMethod::<LS, _>::$tableau().solver_sens(self)
        }
    };
}

macro_rules! rk_solver_from_tableau {
    ($method:ident, $method_sens:ident, $method_solver:ident, $method_solver_sens:ident, $method_state_adjoint:ident, $method_solver_adjoint:ident, $method_solver_adjoint_from_state:ident, $tableau:ident) => {
        #[doc = concat!("Create a new ", stringify!($tableau), " explicit Runge-Kutta solver instance with the given initial state.\n\n",
            "This method uses the built-in ", stringify!($tableau), " Butcher tableau.\n\n",
            "# Arguments\n",
            "- `state`: The initial state for the solver\n\n",
            "# Returns\n",
            "An explicit RK solver instance configured with the ", stringify!($tableau), " method")]
        pub fn $method_solver(
            &self,
            state: RkState<Eqn::V>,
        ) -> Result<ExplicitRk<'_, Eqn>, DiffsolError>
        where
            Eqn: OdeEquations,
        {
            ExplicitRkMethod::$tableau().solver_from_state(self, state)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " explicit Runge-Kutta solver instance with forward sensitivities, given the initial state.\n\n",
            "This method uses the built-in ", stringify!($tableau), " Butcher tableau and simultaneously solves\n",
            "the state equations and forward sensitivity equations.\n\n",
            "# Arguments\n",
            "- `state`: The initial state for the solver (including sensitivities)\n\n",
            "# Returns\n",
            "An explicit RK solver instance configured for forward sensitivity analysis using ", stringify!($tableau))]
        pub fn $method_solver_sens(
            &self,
            state: RkState<Eqn::V>,
        ) -> Result<
            ExplicitRk<'_, Eqn, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'_, Eqn>>,
            DiffsolError,
        >
        where
            Eqn: OdeEquationsImplicitSens,
        {
            ExplicitRkMethod::$tableau().solver_sens_from_state(self, state)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " explicit Runge-Kutta solver instance for adjoint sensitivity analysis.\n\n",
            "This method creates a solver for the backward adjoint equations using the ", stringify!($tableau), " method.\n",
            "Requires a checkpointer to provide the forward solution during the backward solve.\n\n",
            "# Type Parameters\n",
            "- `S`: The forward solver method type used for checkpointing\n\n",
            "# Arguments\n",
            "- `checkpointer`: The checkpointing path containing the stored forward solution segments and interpolation data across reset events\n",
            "- `solver`: Optional replay solver used to rebuild checkpoint interpolation segments when interpolation leaves the current segment. This may be `None` only when the existing checkpoint segments already cover all required interpolation times\n",
            "- `nout_override`: Optional override for the number of adjoint output equations. Use this when the backward solve should track a different output dimension than `eqn.nout()`\n\n",
            "# Returns\n",
            "An explicit RK solver instance configured for adjoint sensitivity analysis using ", stringify!($tableau))]
        pub fn $method_solver_adjoint<'a, S: OdeSolverMethod<'a, Eqn>>(
            &'a self,
            checkpointer: CheckpointingPath<Eqn, S::State>,
            solver: Option<S>,
            nout_override: Option<usize>,
        ) -> Result<
            ExplicitRk<'a, Eqn, <Eqn::V as DefaultDenseMatrix>::M, AdjointEquations<'a, Eqn, S>>,
            DiffsolError,
        >
        where
            Eqn: OdeEquationsImplicitAdjoint,
        {
            ExplicitRkMethod::$tableau().solver_adjoint(self, checkpointer, solver, nout_override)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " explicit Runge-Kutta adjoint initial state.")]
        pub fn $method_state_adjoint<'a, S: OdeSolverMethod<'a, Eqn>>(
            &'a self,
            adjoint_eqn: &mut AdjointEquations<'a, Eqn, S>,
        ) -> Result<RkState<Eqn::V>, DiffsolError>
        where
            Eqn: OdeEquationsImplicitAdjoint,
        {
            ExplicitRkMethod::$tableau().state_adjoint(self, adjoint_eqn)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " explicit Runge-Kutta adjoint solver instance from an existing state.")]
        pub fn $method_solver_adjoint_from_state<'a, S: OdeSolverMethod<'a, Eqn>>(
            &'a self,
            state: RkState<Eqn::V>,
            adjoint_eqn: AdjointEquations<'a, Eqn, S>,
        ) -> Result<
            ExplicitRk<'a, Eqn, <Eqn::V as DefaultDenseMatrix>::M, AdjointEquations<'a, Eqn, S>>,
            DiffsolError,
        >
        where
            Eqn: OdeEquationsImplicitAdjoint,
        {
            ExplicitRkMethod::$tableau().solver_adjoint_from_state(self, state, adjoint_eqn)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " explicit Runge-Kutta solver instance with initial state.\n\n",
            "This convenience method combines state creation and solver initialization using the\n",
            "built-in ", stringify!($tableau), " Butcher tableau.\n\n",
            "# Returns\n",
            "An explicit RK solver instance configured with the ", stringify!($tableau), " method")]
        pub fn $method(&self) -> Result<ExplicitRk<'_, Eqn>, DiffsolError>
        where
            Eqn: OdeEquations,
        {
            ExplicitRkMethod::$tableau().solver(self)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " explicit Runge-Kutta solver instance with forward sensitivities.\n\n",
            "This convenience method combines state creation and solver initialization for forward\n",
            "sensitivity analysis using the built-in ", stringify!($tableau), " Butcher tableau.\n\n",
            "# Returns\n",
            "An explicit RK solver instance configured for forward sensitivity analysis using ", stringify!($tableau))]
        pub fn $method_sens(
            &self,
        ) -> Result<
            ExplicitRk<'_, Eqn, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'_, Eqn>>,
            DiffsolError,
        >
        where
            Eqn: OdeEquationsImplicitSens,
        {
            ExplicitRkMethod::$tableau().solver_sens(self)
        }
    };
}

impl<Eqn> OdeSolverProblem<Eqn>
where
    Eqn: OdeEquations,
{
    /// Returns whether outputs are included in the error control.
    ///
    /// This returns `true` if all of the following conditions are met:
    /// - Output integration is enabled (`integrate_out` is true)
    /// - The equations have output functions defined
    /// - Output relative tolerance is specified
    /// - Output absolute tolerance is specified
    pub fn output_in_error_control(&self) -> bool {
        self.integrate_out
            && self.eqn.out().is_some()
            && self.out_rtol.is_some()
            && self.out_atol.is_some()
    }

    /// The number of forward sensitivity channels for each problem batch: the number of directions
    /// of [`Self::sens_seed`], or the number of parameters if there is no seed.
    pub fn nsens_directions(&self) -> usize {
        match &self.sens_seed {
            Some(seed) => seed.context().nbatch() / self.eqn.context().nbatch(),
            None => self.eqn.rhs().nparams(),
        }
    }

    /// Whether `s` has the shape of the forward sensitivities of this problem.
    pub(crate) fn is_sens_shape(&self, s: &Eqn::V) -> bool {
        s.len() == self.eqn.rhs().nstates()
            && s.context().nbatch() == self.context().nbatch() * self.nsens_directions()
    }

    /// The pairs of sensitivity directions for the second-order forward sensitivities:
    /// [`Self::sens_pairs`], or every pair `(k, l)` with `k <= l` if it is `None`.
    pub fn sens2_pairs(&self) -> Vec<(usize, usize)> {
        match &self.sens_pairs {
            Some(pairs) => pairs.clone(),
            None => {
                let n = self.nsens_directions();
                (0..n).flat_map(|k| (k..n).map(move |l| (k, l))).collect()
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        eqn: Eqn,
        rtol: Eqn::T,
        atol: Eqn::V,
        sens_rtol: Option<Eqn::T>,
        sens_atol: Option<Eqn::V>,
        out_rtol: Option<Eqn::T>,
        out_atol: Option<Eqn::V>,
        param_rtol: Option<Eqn::T>,
        param_atol: Option<Eqn::V>,
        t0: Eqn::T,
        h0: Eqn::T,
        integrate_out: bool,
        ic_options: InitialConditionSolverOptions<Eqn::T>,
        ode_options: OdeSolverOptions<Eqn::T>,
    ) -> Result<Self, DiffsolError> {
        Ok(Self {
            eqn,
            rtol,
            atol,
            out_atol,
            out_rtol,
            param_atol,
            param_rtol,
            adjoint_atol: None,
            adjoint_rtol: None,
            sens_atol,
            sens_rtol,
            sens_seed: None,
            sens_pairs: None,
            t0,
            h0,
            integrate_out,
            ic_options,
            ode_options,
        })
    }

    /// Returns a reference to the ODE equations being solved.
    pub fn eqn(&self) -> &Eqn {
        &self.eqn
    }
    /// Returns a mutable reference to the ODE equations being solved.
    pub fn eqn_mut(&mut self) -> &mut Eqn {
        &mut self.eqn
    }
    /// Returns a reference to the context associated with the ODE equations.
    pub fn context(&self) -> &Eqn::C {
        self.eqn.context()
    }
}

impl<Eqn> OdeSolverProblem<Eqn>
where
    Eqn: OdeEquationsAdjoint,
{
    pub fn adjoint_equations<'a, S: OdeSolverMethod<'a, Eqn>>(
        &'a self,
        checkpointer: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<AdjointEquations<'a, Eqn, S>, DiffsolError> {
        let nout = nout_override.unwrap_or_else(|| self.eqn.nout());
        // the adjoint state holds one channel per output in its batch lanes
        let aug_ctx = self
            .context()
            .clone_with_nbatch(self.context().nbatch() * nout)?;
        let context = Rc::new(RefCell::new(AdjointContext::new(
            &self.eqn,
            checkpointer,
            solver,
            nout,
            aug_ctx,
        )));
        Ok(AdjointEquations::new(self, context, self.integrate_out))
    }
}

impl<Eqn> OdeSolverProblem<Eqn>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
{
    /// Create the first-order ([`AdjointEquations`]) and second-order ([`Adjoint2Equations`])
    /// adjoint equations, which share one context of the forward solution. The arguments are as
    /// for [`Self::adjoint_equations`]; make the checkpoints with
    /// [`crate::SensitivitiesOdeSolverMethod::solve_with_sens_checkpointing`].
    #[allow(clippy::type_complexity)]
    pub fn adjoint2_equations<'a, S: OdeSolverMethod<'a, Eqn>>(
        &'a self,
        checkpointer: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<(AdjointEquations<'a, Eqn, S>, Adjoint2Equations<'a, Eqn, S>), DiffsolError> {
        // a replay solver rebuilds the interpolation of a segment with its own steps, so it must
        // solve the forward sensitivities too, or the sensitivities stay at their checkpoint values
        if solver
            .as_ref()
            .is_some_and(|solver| solver.state().s.len() == 0)
        {
            return Err(DiffsolError::Other(
                "The replay solver does not solve the forward sensitivities (use a solver from bdf_sens or a similar constructor)".to_string(),
            ));
        }
        let adjoint_eqn = self.adjoint_equations(checkpointer, solver, nout_override)?;
        if !adjoint_eqn.has_forward_sens() {
            return Err(DiffsolError::Other(
                "The checkpoints do not hold the forward sensitivities (use solve_with_sens_checkpointing for the forward solve)".to_string(),
            ));
        }
        let adjoint2_eqn =
            Adjoint2Equations::new(self, adjoint_eqn.context().clone(), self.integrate_out)?;
        Ok((adjoint_eqn, adjoint2_eqn))
    }
}

impl<Eqn> OdeSolverProblem<Eqn>
where
    Eqn: OdeEquations,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    /// Create a new state for the Bdf solver. This will provide a consistent initial state,
    /// so might require solving a nonlinear system if a mass matrix is present.
    pub fn bdf_state<LS: LinearSolver<Eqn::M>>(&self) -> Result<BdfState<Eqn::V>, DiffsolError>
    where
        Eqn: OdeEquationsImplicit,
    {
        BdfMethod::<LS>::new().state(self)
    }

    /// Create a new state for the Bdf solver with sensitivities. This will provide a consistent initial state,
    /// so might require solving a nonlinear system if a mass matrix is present.
    pub fn bdf_state_sens<LS: LinearSolver<Eqn::M>>(&self) -> Result<BdfState<Eqn::V>, DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens,
    {
        BdfMethod::<LS>::new().state_sens(self)
    }

    /// Create a new BDF solver instance for the problem with the given initial state.
    ///
    /// This method creates a BDF solver with a Newton nonlinear solver using the specified
    /// linear solver type. The state must be provided and should typically be created using
    /// [`Self::bdf_state`], which ensures consistency for problems with mass matrices.
    ///
    /// # Type Parameters
    /// - `LS`: The linear solver type used in the Newton solver
    ///
    /// # Arguments
    /// - `state`: The initial state for the solver
    ///
    /// # Returns
    /// A BDF solver instance configured for this problem
    #[allow(clippy::type_complexity)]
    pub fn bdf_solver<LS: LinearSolver<Eqn::M>>(
        &self,
        state: BdfState<Eqn::V>,
    ) -> Result<Bdf<'_, Eqn, LS>, DiffsolError>
    where
        Eqn: OdeEquationsImplicit,
    {
        BdfMethod::<LS>::new().solver_from_state(self, state)
    }

    /// Create a new BDF solver instance for the problem. This will create a consistent initial state,
    /// so might require solving a nonlinear system if a mass matrix is present.
    ///
    /// This is a convenience method that combines [`Self::bdf_state`] and [`Self::bdf_solver`].
    ///
    /// # Type Parameters
    /// - `LS`: The linear solver type used in the Newton solver
    ///
    /// # Returns
    /// A BDF solver instance configured for this problem with a consistent initial state
    #[allow(clippy::type_complexity)]
    pub fn bdf<LS: LinearSolver<Eqn::M>>(&self) -> Result<Bdf<'_, Eqn, LS>, DiffsolError>
    where
        Eqn: OdeEquationsImplicit,
    {
        BdfMethod::<LS>::new().solver(self)
    }

    /// Create a new BDF solver instance for the backwards solve for the adjoint equations. This requires
    /// a checkpointer to provide the forward solution during the backward solve.
    ///
    /// If you are computing adjoint sensitivites of the continuous integral of the outputs, the number
    /// of output equations are taken from the equations being solved. If you are computing adjoint sensitivities
    /// for a discrete sum of outputs not in your equations, you must override the number of outputs via `nout_override`.
    ///
    /// # Type Parameters
    /// - `LS`: The linear solver type used in the Newton solver
    /// - `S`: The forward solver method type used for checkpointing (this can be auto-deduced from the `checkpointer`)
    ///
    /// # Arguments
    /// - `checkpointer`: The checkpointing path containing the forward solution segments
    /// - `nout_override`: Optional override for the number of output equations
    ///
    /// # Returns
    /// An initial BDF state configured for adjoint sensitivity analysis
    #[allow(clippy::type_complexity)]
    pub fn bdf_state_adjoint<'a, LS: LinearSolver<Eqn::M>, S: OdeSolverMethod<'a, Eqn>>(
        &'a self,
        augmented_eqn: &mut AdjointEquations<'a, Eqn, S>,
    ) -> Result<BdfState<Eqn::V>, DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint,
    {
        BdfMethod::<LS>::new().state_adjoint(self, augmented_eqn)
    }

    /// Create a new BDF solver instance for the backwards solve for the adjoint equations, using
    /// a caller-supplied state.
    ///
    /// The state must be consistent with the equations, as for [Self::bdf_solver]. A state from
    /// [Self::bdf_state_adjoint] is consistent. If you change the state (for example with
    /// [crate::StateRefMut::apply_reset_with_adjoint]), call [crate::StateRefMut::set_consistent]
    /// and then [crate::StateRefMut::set_consistent_augmented] with `augmented_eqn` first.
    #[allow(clippy::type_complexity)]
    pub fn bdf_solver_adjoint_from_state<
        'a,
        LS: LinearSolver<Eqn::M>,
        S: OdeSolverMethod<'a, Eqn>,
    >(
        &'a self,
        state: BdfState<Eqn::V>,
        augmented_eqn: AdjointEquations<'a, Eqn, S>,
    ) -> Result<
        Bdf<'a, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, AdjointEquations<'a, Eqn, S>>,
        DiffsolError,
    >
    where
        Eqn: OdeEquationsImplicitAdjoint,
    {
        BdfMethod::<LS>::new().solver_adjoint_from_state(self, state, augmented_eqn)
    }

    /// Create a new BDF solver instance for the backwards solve for the adjoint equations.
    ///
    /// This method creates a solver for the backward adjoint equations using BDF and requires
    /// a checkpointer to provide the forward solution during the backward solve.
    ///
    /// # Type Parameters
    /// - `LS`: The linear solver type used in the Newton solver
    /// - `S`: The forward solver method type used for checkpointing
    ///
    /// # Arguments
    /// - `checkpointer`: The checkpointing path containing the stored forward solution segments and interpolation data across reset events
    /// - `solver`: Optional replay solver used to rebuild checkpoint interpolation segments when interpolation leaves the current segment. This may be `None` only when the existing checkpoint segments already cover all required interpolation times
    /// - `nout_override`: Optional override for the number of adjoint output equations. Use this when the backward solve should track a different output dimension than `eqn.nout()`
    ///
    /// # Returns
    /// A BDF solver instance configured for adjoint sensitivity analysis
    #[allow(clippy::type_complexity)]
    pub fn bdf_solver_adjoint<'a, LS: LinearSolver<Eqn::M>, S: OdeSolverMethod<'a, Eqn>>(
        &'a self,
        checkpointer: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<
        Bdf<'a, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, AdjointEquations<'a, Eqn, S>>,
        DiffsolError,
    >
    where
        Eqn: OdeEquationsImplicitAdjoint,
    {
        BdfMethod::<LS>::new().solver_adjoint(self, checkpointer, solver, nout_override)
    }

    /// Create a new BDF solver instance for the problem with forward sensitivities, given the initial state.
    ///
    /// This method creates a BDF solver that simultaneously solves the state equations and the
    /// forward sensitivity equations with respect to the parameters.
    ///
    /// # Type Parameters
    /// - `LS`: The linear solver type used in the Newton solver
    ///
    /// # Arguments
    /// - `state`: The initial state for the solver (including sensitivities)
    ///
    /// # Returns
    /// A BDF solver instance configured for forward sensitivity analysis
    #[allow(clippy::type_complexity)]
    pub fn bdf_solver_sens<LS: LinearSolver<Eqn::M>>(
        &self,
        state: BdfState<Eqn::V>,
    ) -> Result<
        Bdf<'_, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'_, Eqn>>,
        DiffsolError,
    >
    where
        Eqn: OdeEquationsImplicitSens,
    {
        BdfMethod::<LS>::new().solver_sens_from_state(self, state)
    }

    /// Create a new BDF solver instance for the problem with forward sensitivities. This will create
    /// a consistent initial state, so might require solving a nonlinear system if a mass matrix is present.
    ///
    /// This is a convenience method that combines [`Self::bdf_state_sens`] and [`Self::bdf_solver_sens`].
    ///
    /// # Type Parameters
    /// - `LS`: The linear solver type used in the Newton solver
    ///
    /// # Returns
    /// A BDF solver instance configured for forward sensitivity analysis with a consistent initial state
    #[allow(clippy::type_complexity)]
    pub fn bdf_sens<LS: LinearSolver<Eqn::M>>(
        &self,
    ) -> Result<
        Bdf<'_, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'_, Eqn>>,
        DiffsolError,
    >
    where
        Eqn: OdeEquationsImplicitSens,
    {
        BdfMethod::<LS>::new().solver_sens(self)
    }

    /// Create a new state for the Runge-Kutta solvers (explict or implicit).
    /// Note: This function will not provide a consistent initial state for
    /// problems with a mass matrix, for this case please use [Self::rk_state_and_consistent]
    /// or initialise the state manually.
    ///
    /// Note that in-built tableaus (e.g. TR-BDF2, ESDIRK34) have their own methods, so
    /// only use this method for custom tableaus.
    pub fn rk_state(&self, tableau: &Tableau<Eqn::T>) -> Result<RkState<Eqn::V>, DiffsolError>
    where
        Eqn: OdeEquations,
    {
        ExplicitRkMethod::new(*tableau).state(self)
    }

    /// Create a new state for the Runge-Kutta solvers (explict or implicit). This will provide
    /// a consistent initial state for problems with a mass matrix, so might require solving
    /// a nonlinear system if a mass matrix is present.
    pub fn rk_state_and_consistent<LS: LinearSolver<Eqn::M>>(
        &self,
        tableau: &Tableau<Eqn::T>,
    ) -> Result<RkState<Eqn::V>, DiffsolError>
    where
        Eqn: OdeEquationsImplicit,
    {
        SdirkMethod::<LS, _>::new(*tableau).state(self)
    }

    /// Create a new state for the Runge-Kutta solvers with sensitivities. Note: This function will not
    /// provide a consistent initial state for problems with a mass matrix, for this case please use
    /// [Self::rk_state_sens_and_consistent] or initialise the state manually.
    pub fn rk_state_sens(&self, tableau: &Tableau<Eqn::T>) -> Result<RkState<Eqn::V>, DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens,
    {
        ExplicitRkMethod::new(*tableau).state_sens(self)
    }

    /// Create a new state for the Runge-Kutta solvers with sensitivities. This will provide
    /// a consistent initial state for problems with a mass matrix, so might require solving
    /// a nonlinear system if a mass matrix is present.
    pub fn rk_state_sens_and_consistent<LS: LinearSolver<Eqn::M>>(
        &self,
        tableau: &Tableau<Eqn::T>,
    ) -> Result<RkState<Eqn::V>, DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens,
    {
        SdirkMethod::<LS, _>::new(*tableau).state_sens(self)
    }

    /// Create a new SDIRK (Singly Diagonally Implicit Runge-Kutta) solver instance with a custom tableau.
    ///
    /// This method creates an SDIRK solver using the provided Butcher tableau. For built-in tableaus
    /// like TR-BDF2 or ESDIRK34, use the specialized methods [`Self::tr_bdf2_solver`] or [`Self::esdirk34_solver`].
    ///
    /// # Type Parameters
    /// - `LS`: The linear solver type
    ///
    /// # Arguments
    /// - `state`: The initial state for the solver
    /// - `tableau`: The Butcher tableau defining the SDIRK method
    ///
    /// # Returns
    /// An SDIRK solver instance configured for this problem
    pub fn sdirk_solver<LS: LinearSolver<Eqn::M>>(
        &self,
        state: RkState<Eqn::V>,
        tableau: Tableau<Eqn::T>,
    ) -> Result<Sdirk<'_, Eqn, LS>, DiffsolError>
    where
        Eqn: OdeEquationsImplicit,
    {
        SdirkMethod::<LS, _>::new(tableau).solver_from_state(self, state)
    }

    /// Create a new SDIRK solver instance with forward sensitivities using a custom tableau.
    ///
    /// This method creates an SDIRK solver that simultaneously solves the state equations and the
    /// forward sensitivity equations. For built-in tableaus, use specialized methods like
    /// [`Self::tr_bdf2_solver_sens`] or [`Self::esdirk34_solver_sens`].
    ///
    /// # Type Parameters
    /// - `LS`: The linear solver type
    ///
    /// # Arguments
    /// - `state`: The initial state for the solver (including sensitivities)
    /// - `tableau`: The Butcher tableau defining the SDIRK method
    ///
    /// # Returns
    /// An SDIRK solver instance configured for forward sensitivity analysis
    #[allow(clippy::type_complexity)]
    pub fn sdirk_solver_sens<LS: LinearSolver<Eqn::M>>(
        &self,
        state: RkState<Eqn::V>,
        tableau: Tableau<Eqn::T>,
    ) -> Result<
        Sdirk<'_, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'_, Eqn>>,
        DiffsolError,
    >
    where
        Eqn: OdeEquationsImplicitSens,
    {
        SdirkMethod::<LS, _>::new(tableau).solver_sens_from_state(self, state)
    }

    sdirk_solver_from_tableau!(
        tr_bdf2,
        tr_bdf2_sens,
        tr_bdf2_solver,
        tr_bdf2_solver_sens,
        tr_bdf2_state_adjoint,
        tr_bdf2_solver_adjoint,
        tr_bdf2_solver_adjoint_from_state,
        tr_bdf2
    );
    sdirk_solver_from_tableau!(
        esdirk34,
        esdirk34_sens,
        esdirk34_solver,
        esdirk34_solver_sens,
        esdirk34_state_adjoint,
        esdirk34_solver_adjoint,
        esdirk34_solver_adjoint_from_state,
        esdirk34
    );

    /// Create a new explicit Runge-Kutta solver instance with a custom tableau.
    ///
    /// This method creates an explicit RK solver using the provided Butcher tableau. For built-in
    /// tableaus like Tsitouras 4(5), use the specialized method [`Self::tsit45_solver`].
    ///
    /// # Arguments
    /// - `state`: The initial state for the solver
    /// - `tableau`: The Butcher tableau defining the explicit RK method
    ///
    /// # Returns
    /// An explicit RK solver instance configured for this problem
    pub fn explicit_rk_solver(
        &self,
        state: RkState<Eqn::V>,
        tableau: Tableau<Eqn::T>,
    ) -> Result<ExplicitRk<'_, Eqn>, DiffsolError>
    where
        Eqn: OdeEquations,
    {
        ExplicitRkMethod::new(tableau).solver_from_state(self, state)
    }

    /// Create a new explicit Runge-Kutta solver instance with forward sensitivities using a custom tableau.
    ///
    /// This method creates an explicit RK solver that simultaneously solves the state equations and the
    /// forward sensitivity equations. For built-in tableaus, use specialized methods like [`Self::tsit45_solver_sens`].
    ///
    /// # Arguments
    /// - `state`: The initial state for the solver (including sensitivities)
    /// - `tableau`: The Butcher tableau defining the explicit RK method
    ///
    /// # Returns
    /// An explicit RK solver instance configured for forward sensitivity analysis
    #[allow(clippy::type_complexity)]
    pub fn explicit_rk_solver_sens(
        &self,
        state: RkState<Eqn::V>,
        tableau: Tableau<Eqn::T>,
    ) -> Result<
        ExplicitRk<'_, Eqn, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'_, Eqn>>,
        DiffsolError,
    >
    where
        Eqn: OdeEquationsImplicitSens,
    {
        ExplicitRkMethod::new(tableau).solver_sens_from_state(self, state)
    }

    rk_solver_from_tableau!(
        tsit45,
        tsit45_sens,
        tsit45_solver,
        tsit45_solver_sens,
        tsit45_state_adjoint,
        tsit45_solver_adjoint,
        tsit45_solver_adjoint_from_state,
        tsit45
    );
}

macro_rules! sdirk_solver_sens2_from_tableau {
    ($method_sens2:ident, $method_solver_sens2:ident, $tableau:ident) => {
        #[doc = concat!("Create a new ", stringify!($tableau), " SDIRK solver instance with first- and second-order forward\n",
            "sensitivities (see [`Sens2Equations`]), given the initial state.")]
        #[allow(clippy::type_complexity)]
        pub fn $method_solver_sens2<LS: LinearSolver<Eqn::M>>(
            &self,
            state: RkState<Eqn::V>,
        ) -> Result<
            Sdirk<'_, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'_, Eqn>, Sens2Equations<'_, Eqn>>,
            DiffsolError,
        > {
            SdirkMethod::<LS, _>::$tableau().solver_sens2_from_state(self, state)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " SDIRK solver instance with first- and second-order forward\n",
            "sensitivities (see [`Sens2Equations`]) and a consistent initial state.")]
        #[allow(clippy::type_complexity)]
        pub fn $method_sens2<LS: LinearSolver<Eqn::M>>(
            &self,
        ) -> Result<
            Sdirk<'_, Eqn, LS, <Eqn::V as DefaultDenseMatrix>::M, SensEquations<'_, Eqn>, Sens2Equations<'_, Eqn>>,
            DiffsolError,
        > {
            SdirkMethod::<LS, _>::$tableau().solver_sens2(self)
        }
    };
}

/// Solvers with second-order forward sensitivities, see [`Sens2Equations`].
impl<Eqn> OdeSolverProblem<Eqn>
where
    Eqn: OdeEquationsImplicitHessian,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    /// Create a new state for the Bdf solver with first- and second-order forward sensitivities
    /// (see [`Sens2Equations`]). This will provide a consistent initial state, so might require
    /// solving a nonlinear system if a mass matrix is present.
    pub fn bdf_state_sens2<LS: LinearSolver<Eqn::M>>(
        &self,
    ) -> Result<BdfState<Eqn::V>, DiffsolError> {
        BdfMethod::<LS>::new().state_sens2(self)
    }

    /// Create a new BDF solver instance with first- and second-order forward sensitivities (see
    /// [`Sens2Equations`]), given the initial state.
    #[allow(clippy::type_complexity)]
    pub fn bdf_solver_sens2<LS: LinearSolver<Eqn::M>>(
        &self,
        state: BdfState<Eqn::V>,
    ) -> Result<
        Bdf<
            '_,
            Eqn,
            LS,
            <Eqn::V as DefaultDenseMatrix>::M,
            SensEquations<'_, Eqn>,
            Sens2Equations<'_, Eqn>,
        >,
        DiffsolError,
    > {
        BdfMethod::<LS>::new().solver_sens2_from_state(self, state)
    }

    /// Create a new BDF solver instance with first- and second-order forward sensitivities (see
    /// [`Sens2Equations`]) and a consistent initial state.
    #[allow(clippy::type_complexity)]
    pub fn bdf_sens2<LS: LinearSolver<Eqn::M>>(
        &self,
    ) -> Result<
        Bdf<
            '_,
            Eqn,
            LS,
            <Eqn::V as DefaultDenseMatrix>::M,
            SensEquations<'_, Eqn>,
            Sens2Equations<'_, Eqn>,
        >,
        DiffsolError,
    > {
        BdfMethod::<LS>::new().solver_sens2(self)
    }

    /// Create a new state for the Runge-Kutta solvers with first- and second-order forward
    /// sensitivities. This does not provide a consistent initial state for problems with a mass
    /// matrix: use [Self::rk_state_sens2_and_consistent] for these problems.
    pub fn rk_state_sens2(
        &self,
        tableau: &Tableau<Eqn::T>,
    ) -> Result<RkState<Eqn::V>, DiffsolError> {
        ExplicitRkMethod::new(*tableau).state_sens2(self)
    }

    /// Create a new state for the Runge-Kutta solvers with first- and second-order forward
    /// sensitivities. This will provide a consistent initial state, so might require solving a
    /// nonlinear system if a mass matrix is present.
    pub fn rk_state_sens2_and_consistent<LS: LinearSolver<Eqn::M>>(
        &self,
        tableau: &Tableau<Eqn::T>,
    ) -> Result<RkState<Eqn::V>, DiffsolError> {
        SdirkMethod::<LS, _>::new(*tableau).state_sens2(self)
    }

    /// Create a new SDIRK solver instance with first- and second-order forward sensitivities
    /// (see [`Sens2Equations`]) and a custom tableau.
    #[allow(clippy::type_complexity)]
    pub fn sdirk_solver_sens2<LS: LinearSolver<Eqn::M>>(
        &self,
        state: RkState<Eqn::V>,
        tableau: Tableau<Eqn::T>,
    ) -> Result<
        Sdirk<
            '_,
            Eqn,
            LS,
            <Eqn::V as DefaultDenseMatrix>::M,
            SensEquations<'_, Eqn>,
            Sens2Equations<'_, Eqn>,
        >,
        DiffsolError,
    > {
        SdirkMethod::<LS, _>::new(tableau).solver_sens2_from_state(self, state)
    }

    sdirk_solver_sens2_from_tableau!(tr_bdf2_sens2, tr_bdf2_solver_sens2, tr_bdf2);
    sdirk_solver_sens2_from_tableau!(esdirk34_sens2, esdirk34_solver_sens2, esdirk34);

    /// Create a new explicit Runge-Kutta solver instance with first- and second-order forward
    /// sensitivities (see [`Sens2Equations`]) and a custom tableau.
    #[allow(clippy::type_complexity)]
    pub fn explicit_rk_solver_sens2(
        &self,
        state: RkState<Eqn::V>,
        tableau: Tableau<Eqn::T>,
    ) -> Result<
        ExplicitRk<
            '_,
            Eqn,
            <Eqn::V as DefaultDenseMatrix>::M,
            SensEquations<'_, Eqn>,
            Sens2Equations<'_, Eqn>,
        >,
        DiffsolError,
    > {
        ExplicitRkMethod::new(tableau).solver_sens2_from_state(self, state)
    }

    /// Create a new TSIT45 explicit Runge-Kutta solver instance with first- and second-order
    /// forward sensitivities (see [`Sens2Equations`]), given the initial state.
    #[allow(clippy::type_complexity)]
    pub fn tsit45_solver_sens2(
        &self,
        state: RkState<Eqn::V>,
    ) -> Result<
        ExplicitRk<
            '_,
            Eqn,
            <Eqn::V as DefaultDenseMatrix>::M,
            SensEquations<'_, Eqn>,
            Sens2Equations<'_, Eqn>,
        >,
        DiffsolError,
    > {
        ExplicitRkMethod::tsit45().solver_sens2_from_state(self, state)
    }

    /// Create a new TSIT45 explicit Runge-Kutta solver instance with first- and second-order
    /// forward sensitivities (see [`Sens2Equations`]).
    #[allow(clippy::type_complexity)]
    pub fn tsit45_sens2(
        &self,
    ) -> Result<
        ExplicitRk<
            '_,
            Eqn,
            <Eqn::V as DefaultDenseMatrix>::M,
            SensEquations<'_, Eqn>,
            Sens2Equations<'_, Eqn>,
        >,
        DiffsolError,
    > {
        ExplicitRkMethod::tsit45().solver_sens2(self)
    }
}

macro_rules! sdirk_solver_adjoint2_from_tableau {
    ($method_solver_adjoint2:ident, $method_solver_adjoint2_from_state:ident, $tableau:ident) => {
        #[doc = concat!("Create a new ", stringify!($tableau), " SDIRK solver instance for the backwards solve of the ",
            "first- and second-order adjoint equations (see [`Self::bdf_solver_adjoint2`]).")]
        #[allow(clippy::type_complexity)]
        pub fn $method_solver_adjoint2<'a, LS: LinearSolver<Eqn::M>, S: OdeSolverMethod<'a, Eqn>>(
            &'a self,
            checkpointer: CheckpointingPath<Eqn, S::State>,
            solver: Option<S>,
            nout_override: Option<usize>,
        ) -> Result<
            Sdirk<
                'a,
                Eqn,
                LS,
                <Eqn::V as DefaultDenseMatrix>::M,
                AdjointEquations<'a, Eqn, S>,
                Adjoint2Equations<'a, Eqn, S>,
            >,
            DiffsolError,
        > {
            SdirkMethod::<LS, _>::$tableau().solver_adjoint2(self, checkpointer, solver, nout_override)
        }

        #[doc = concat!("Create a new ", stringify!($tableau), " SDIRK solver instance for the backwards solve of the ",
            "first- and second-order adjoint equations, with a caller-supplied state ",
            "(see [`Self::bdf_solver_adjoint2_from_state`]).")]
        #[allow(clippy::type_complexity)]
        pub fn $method_solver_adjoint2_from_state<
            'a,
            LS: LinearSolver<Eqn::M>,
            S: OdeSolverMethod<'a, Eqn>,
        >(
            &'a self,
            state: RkState<Eqn::V>,
            adjoint_eqn: AdjointEquations<'a, Eqn, S>,
            adjoint2_eqn: Adjoint2Equations<'a, Eqn, S>,
        ) -> Result<
            Sdirk<
                'a,
                Eqn,
                LS,
                <Eqn::V as DefaultDenseMatrix>::M,
                AdjointEquations<'a, Eqn, S>,
                Adjoint2Equations<'a, Eqn, S>,
            >,
            DiffsolError,
        > {
            SdirkMethod::<LS, _>::$tableau().solver_adjoint2_from_state(self, state, adjoint_eqn, adjoint2_eqn)
        }
    };
}

/// Solvers of the second-order adjoint (Hessian-vector products), see [`Adjoint2Equations`].
impl<Eqn> OdeSolverProblem<Eqn>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    /// Create a new BDF state for the backwards solve of the first- and second-order adjoint
    /// equations (see [`Self::bdf_state_adjoint`]).
    pub fn bdf_state_adjoint2<'a, LS: LinearSolver<Eqn::M>, S: OdeSolverMethod<'a, Eqn>>(
        &'a self,
        adjoint_eqn: &mut AdjointEquations<'a, Eqn, S>,
        adjoint2_eqn: &mut Adjoint2Equations<'a, Eqn, S>,
    ) -> Result<BdfState<Eqn::V>, DiffsolError> {
        BdfMethod::<LS>::new().state_adjoint2(self, adjoint_eqn, adjoint2_eqn)
    }

    /// Create a new BDF solver instance for the backwards solve of the first- and second-order
    /// adjoint equations, with a caller-supplied state (see [`Self::bdf_solver_adjoint_from_state`]).
    #[allow(clippy::type_complexity)]
    pub fn bdf_solver_adjoint2_from_state<
        'a,
        LS: LinearSolver<Eqn::M>,
        S: OdeSolverMethod<'a, Eqn>,
    >(
        &'a self,
        state: BdfState<Eqn::V>,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
        adjoint2_eqn: Adjoint2Equations<'a, Eqn, S>,
    ) -> Result<
        Bdf<
            'a,
            Eqn,
            LS,
            <Eqn::V as DefaultDenseMatrix>::M,
            AdjointEquations<'a, Eqn, S>,
            Adjoint2Equations<'a, Eqn, S>,
        >,
        DiffsolError,
    > {
        BdfMethod::<LS>::new().solver_adjoint2_from_state(self, state, adjoint_eqn, adjoint2_eqn)
    }

    /// Create a new BDF solver instance for the backwards solve of the first- and second-order
    /// adjoint equations, for the gradient and the Hessian-vector products of a loss (see
    /// [`crate::Adjoint2OdeSolverMethod::solve_adjoint2_backwards_pass`]).
    ///
    /// The arguments are as for [`Self::bdf_solver_adjoint`]. The checkpoints must hold the
    /// forward sensitivities: make them with
    /// [`crate::SensitivitiesOdeSolverMethod::solve_with_sens_checkpointing`] (or the dense
    /// form), with the same sensitivity directions as this problem. The replay solver must also
    /// solve the forward sensitivities: use the solver of the forward solve.
    #[allow(clippy::type_complexity)]
    pub fn bdf_solver_adjoint2<'a, LS: LinearSolver<Eqn::M>, S: OdeSolverMethod<'a, Eqn>>(
        &'a self,
        checkpointer: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<
        Bdf<
            'a,
            Eqn,
            LS,
            <Eqn::V as DefaultDenseMatrix>::M,
            AdjointEquations<'a, Eqn, S>,
            Adjoint2Equations<'a, Eqn, S>,
        >,
        DiffsolError,
    > {
        BdfMethod::<LS>::new().solver_adjoint2(self, checkpointer, solver, nout_override)
    }

    /// Create a new SDIRK solver instance with a custom tableau for the backwards solve of the
    /// first- and second-order adjoint equations (see [`Self::bdf_solver_adjoint2`]).
    #[allow(clippy::type_complexity)]
    pub fn sdirk_solver_adjoint2<'a, LS: LinearSolver<Eqn::M>, S: OdeSolverMethod<'a, Eqn>>(
        &'a self,
        tableau: Tableau<Eqn::T>,
        checkpointer: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<
        Sdirk<
            'a,
            Eqn,
            LS,
            <Eqn::V as DefaultDenseMatrix>::M,
            AdjointEquations<'a, Eqn, S>,
            Adjoint2Equations<'a, Eqn, S>,
        >,
        DiffsolError,
    > {
        SdirkMethod::<LS, _>::new(tableau).solver_adjoint2(
            self,
            checkpointer,
            solver,
            nout_override,
        )
    }

    sdirk_solver_adjoint2_from_tableau!(
        tr_bdf2_solver_adjoint2,
        tr_bdf2_solver_adjoint2_from_state,
        tr_bdf2
    );
    sdirk_solver_adjoint2_from_tableau!(
        esdirk34_solver_adjoint2,
        esdirk34_solver_adjoint2_from_state,
        esdirk34
    );

    /// Create a new explicit Runge-Kutta solver instance with a custom tableau for the backwards
    /// solve of the first- and second-order adjoint equations (see
    /// [`Self::bdf_solver_adjoint2`]). The problem must have no mass matrix.
    #[allow(clippy::type_complexity)]
    pub fn explicit_rk_solver_adjoint2<'a, S: OdeSolverMethod<'a, Eqn>>(
        &'a self,
        tableau: Tableau<Eqn::T>,
        checkpointer: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<
        ExplicitRk<
            'a,
            Eqn,
            <Eqn::V as DefaultDenseMatrix>::M,
            AdjointEquations<'a, Eqn, S>,
            Adjoint2Equations<'a, Eqn, S>,
        >,
        DiffsolError,
    > {
        ExplicitRkMethod::new(tableau).solver_adjoint2(self, checkpointer, solver, nout_override)
    }

    /// Create a new TSIT45 explicit Runge-Kutta solver instance for the backwards solve of the
    /// first- and second-order adjoint equations, with a caller-supplied state (see
    /// [`Self::bdf_solver_adjoint2_from_state`]).
    #[allow(clippy::type_complexity)]
    pub fn tsit45_solver_adjoint2_from_state<'a, S: OdeSolverMethod<'a, Eqn>>(
        &'a self,
        state: RkState<Eqn::V>,
        adjoint_eqn: AdjointEquations<'a, Eqn, S>,
        adjoint2_eqn: Adjoint2Equations<'a, Eqn, S>,
    ) -> Result<
        ExplicitRk<
            'a,
            Eqn,
            <Eqn::V as DefaultDenseMatrix>::M,
            AdjointEquations<'a, Eqn, S>,
            Adjoint2Equations<'a, Eqn, S>,
        >,
        DiffsolError,
    > {
        ExplicitRkMethod::tsit45().solver_adjoint2_from_state(
            self,
            state,
            adjoint_eqn,
            adjoint2_eqn,
        )
    }

    /// Create a new TSIT45 explicit Runge-Kutta solver instance for the backwards solve of the
    /// first- and second-order adjoint equations (see [`Self::bdf_solver_adjoint2`]).
    #[allow(clippy::type_complexity)]
    pub fn tsit45_solver_adjoint2<'a, S: OdeSolverMethod<'a, Eqn>>(
        &'a self,
        checkpointer: CheckpointingPath<Eqn, S::State>,
        solver: Option<S>,
        nout_override: Option<usize>,
    ) -> Result<
        ExplicitRk<
            'a,
            Eqn,
            <Eqn::V as DefaultDenseMatrix>::M,
            AdjointEquations<'a, Eqn, S>,
            Adjoint2Equations<'a, Eqn, S>,
        >,
        DiffsolError,
    > {
        ExplicitRkMethod::tsit45().solver_adjoint2(self, checkpointer, solver, nout_override)
    }
}

/// A single point in the ODE solver solution, consisting of the state vector and time.
#[derive(Debug, Clone)]
pub struct OdeSolverSolutionPoint<V: Vector> {
    /// The state vector at this solution point
    pub state: V,
    /// The time at this solution point
    pub t: V::T,
}

/// Container for the complete ODE solver solution, including state and sensitivity solution points.
///
/// This struct stores the solution trajectory, keeping points sorted by time. It supports both
/// forward-time integration (increasing time) and backward-time integration (decreasing time).
pub struct OdeSolverSolution<V: Vector> {
    /// The solution points for the state variables, sorted by time
    pub solution_points: Vec<OdeSolverSolutionPoint<V>>,
    /// Optional sensitivity solution points, one vector per parameter
    pub sens_solution_points: Option<Vec<Vec<OdeSolverSolutionPoint<V>>>>,
    /// Relative tolerance used for the solution
    pub rtol: V::T,
    /// Absolute tolerance used for the solution
    pub atol: V,
    /// Whether this is a backward-time integration (decreasing time)
    pub negative_time: bool,
}

impl<V: Vector> OdeSolverSolution<V> {
    /// Add a new solution point to the solution, maintaining time-sorted order.
    ///
    /// The point is inserted at the correct position to keep the solution points
    /// sorted by time (increasing for forward integration, decreasing for backward).
    ///
    /// # Arguments
    /// - `state`: The state vector at this solution point
    /// - `t`: The time at this solution point
    pub fn push(&mut self, state: V, t: V::T) {
        // find the index to insert the new point keeping the times sorted
        let index = self.get_index(t);
        // insert the new point at that index
        self.solution_points
            .insert(index, OdeSolverSolutionPoint { state, t });
    }
    fn get_index(&self, t: V::T) -> usize {
        if self.negative_time {
            self.solution_points
                .iter()
                .position(|x| x.t < t)
                .unwrap_or(self.solution_points.len())
        } else {
            self.solution_points
                .iter()
                .position(|x| x.t > t)
                .unwrap_or(self.solution_points.len())
        }
    }
    /// Add a new solution point with sensitivities to the solution, maintaining time-sorted order.
    ///
    /// This method adds both the state and its sensitivities with respect to parameters.
    /// The points are inserted at the correct position to keep all solution points sorted by time.
    ///
    /// # Arguments
    /// - `state`: The state vector at this solution point
    /// - `t`: The time at this solution point
    /// - `sens`: The sensitivity vectors at this solution point (one per parameter)
    pub fn push_sens(&mut self, state: V, t: V::T, sens: &[V]) {
        // find the index to insert the new point keeping the times sorted
        let index = self.get_index(t);
        // insert the new point at that index
        self.solution_points
            .insert(index, OdeSolverSolutionPoint { state, t });
        // if the sensitivity solution is not initialized, initialize it
        if self.sens_solution_points.is_none() {
            self.sens_solution_points = Some(vec![vec![]; sens.len()]);
        }
        // insert the new sensitivity point at that index
        for (i, s) in sens.iter().enumerate() {
            self.sens_solution_points.as_mut().unwrap()[i].insert(
                index,
                OdeSolverSolutionPoint {
                    state: s.clone(),
                    t,
                },
            );
        }
    }
}

impl<V: Vector> Default for OdeSolverSolution<V> {
    fn default() -> Self {
        Self {
            solution_points: Vec::new(),
            sens_solution_points: None,
            rtol: V::T::from_f64(1e-6).unwrap(),
            atol: V::from_element(1, V::T::from_f64(1e-6).unwrap(), V::C::default()),
            negative_time: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::OdeSolverOptions;
    use crate::{
        ode_equations::test_models::hessian_models::{model_problem, Logistic},
        BdfMethod, ExplicitRkMethod, NalgebraLU, NalgebraMat, OdeEquations, OdeMethod,
        OdeMethodAdjoint, OdeMethodAdjoint2, OdeMethodSens, OdeMethodSens2, OdeSolverMethod,
        OdeSolverState, SdirkMethod, SensitivitiesOdeSolverMethod, Tableau, Vector,
    };

    #[test]
    fn timestep_defaults() {
        assert_eq!(
            OdeSolverOptions::<f64>::default().min_timestep,
            f64::EPSILON
        );
        assert_eq!(
            OdeSolverOptions::<f32>::default().min_timestep,
            f32::EPSILON
        );
        assert_eq!(
            OdeSolverOptions::<f64>::default().max_timestep,
            f64::INFINITY
        );
        assert_eq!(
            OdeSolverOptions::<f32>::default().max_timestep,
            f32::INFINITY
        );
    }

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;

    fn values<V: Vector<T = f64>>(state: &impl OdeSolverState<V>) -> Vec<Vec<f64>> {
        let state = state.as_ref();
        let vectors = [state.y, state.dy, state.s, state.sg, state.s2, state.sg2];
        let mut values: Vec<_> = vectors.iter().map(|v| v.clone_as_vec()).collect();
        values.push(vec![state.t, state.h]);
        values
    }

    /// The state after a few steps, which is different for each method.
    fn stepped<'a, Eqn: OdeEquations<T = f64> + 'a>(
        mut solver: impl OdeSolverMethod<'a, Eqn>,
    ) -> Vec<Vec<f64>> {
        for _ in 0..3 {
            solver.step().unwrap();
        }
        values(&solver.state_clone())
    }

    /// The constructors `NAME`, `NAME_solver`, ... give the solvers of `$method`.
    macro_rules! assert_constructors {
        ($name:ident, $method:expr $(, $ls:ty)?) => { paste::paste! {{
            let method = $method;
            let problem = model_problem::<Logistic, M>(&[2.0, 2.0, 1.0], 1e-6, 1e-6);

            let expected = stepped(method.solver(&problem).unwrap());
            assert_eq!(stepped(problem.$name$(::<$ls>)?().unwrap()), expected);
            let state = method.state(&problem).unwrap();
            let solver = problem.[<$name _solver>]$(::<$ls>)?(state).unwrap();
            assert_eq!(stepped(solver), expected);

            let expected = stepped(method.solver_sens(&problem).unwrap());
            assert_eq!(stepped(problem.[<$name _sens>]$(::<$ls>)?().unwrap()), expected);
            let state = method.state_sens(&problem).unwrap();
            let solver = problem.[<$name _solver_sens>]$(::<$ls>)?(state).unwrap();
            assert_eq!(stepped(solver), expected);

            let expected = stepped(method.solver_sens2(&problem).unwrap());
            assert_eq!(stepped(problem.[<$name _sens2>]$(::<$ls>)?().unwrap()), expected);
            let state = method.state_sens2(&problem).unwrap();
            let solver = problem.[<$name _solver_sens2>]$(::<$ls>)?(state).unwrap();
            assert_eq!(stepped(solver), expected);

            let mut problem = problem;
            problem.integrate_out = true;
            let problem = &problem;
            let forward = || {
                let mut solver = method.solver_sens(problem).unwrap();
                let (path, ..) = solver.solve_with_sens_checkpointing(1.0, None).unwrap();
                (path, Some(solver))
            };

            let (path, solver) = forward();
            let expected = stepped(method.solver_adjoint(problem, path, solver, None).unwrap());
            let (path, solver) = forward();
            let solver = problem.[<$name _solver_adjoint>]$(::<$ls, _>)?(path, solver, None);
            assert_eq!(stepped(solver.unwrap()), expected);
            let (path, solver) = forward();
            let mut eqn = problem.adjoint_equations(path, solver, None).unwrap();
            let state = problem.[<$name _state_adjoint>]$(::<$ls, _>)?(&mut eqn).unwrap();
            let solver = problem.[<$name _solver_adjoint_from_state>]$(::<$ls, _>)?(state, eqn);
            assert_eq!(stepped(solver.unwrap()), expected);

            let (path, solver) = forward();
            let expected = stepped(method.solver_adjoint2(problem, path, solver, None).unwrap());
            let (path, solver) = forward();
            let solver = problem.[<$name _solver_adjoint2>]$(::<$ls, _>)?(path, solver, None);
            assert_eq!(stepped(solver.unwrap()), expected);
            let (path, solver) = forward();
            let (mut eqn, mut eqn2) = problem.adjoint2_equations(path, solver, None).unwrap();
            let state = method.state_adjoint2(problem, &mut eqn, &mut eqn2).unwrap();
            let solver =
                problem.[<$name _solver_adjoint2_from_state>]$(::<$ls, _>)?(state, eqn, eqn2);
            assert_eq!(stepped(solver.unwrap()), expected);
        }}};
    }

    #[test]
    fn bdf_constructors() {
        assert_constructors!(bdf, BdfMethod::<LS>::new(), LS);

        let mut problem = model_problem::<Logistic, M>(&[2.0, 2.0, 1.0], 1e-6, 1e-6);
        let method = BdfMethod::<LS>::new();
        let state = problem.bdf_state::<LS>().unwrap();
        assert_eq!(values(&state), values(&method.state(&problem).unwrap()));
        let state = problem.bdf_state_sens::<LS>().unwrap();
        let expected = method.state_sens(&problem).unwrap();
        assert_eq!(values(&state), values(&expected));
        let state = problem.bdf_state_sens2::<LS>().unwrap();
        let expected = method.state_sens2(&problem).unwrap();
        assert_eq!(values(&state), values(&expected));

        problem.integrate_out = true;
        let mut solver = problem.bdf_sens::<LS>().unwrap();
        let (path, ..) = solver.solve_with_sens_checkpointing(1.0, None).unwrap();
        let (mut eqn, mut eqn2) = problem
            .adjoint2_equations(path, Some(solver), None)
            .unwrap();
        let state = problem.bdf_state_adjoint2::<LS, _>(&mut eqn, &mut eqn2);
        let expected = method.state_adjoint2(&problem, &mut eqn, &mut eqn2);
        assert_eq!(values(&state.unwrap()), values(&expected.unwrap()));
    }

    #[test]
    fn tr_bdf2_constructors() {
        assert_constructors!(tr_bdf2, SdirkMethod::<LS, _>::tr_bdf2(), LS);
    }

    #[test]
    fn esdirk34_constructors() {
        assert_constructors!(esdirk34, SdirkMethod::<LS, _>::esdirk34(), LS);
    }

    #[test]
    fn tsit45_constructors() {
        assert_constructors!(tsit45, ExplicitRkMethod::tsit45());
    }

    /// The constructors that take a tableau.
    #[test]
    fn tableau_constructors() {
        let mut problem = model_problem::<Logistic, M>(&[2.0, 2.0, 1.0], 1e-6, 1e-6);
        let (sdirk, explicit) = (Tableau::esdirk34(), Tableau::tsit45());

        let expected = stepped(problem.esdirk34::<LS>().unwrap());
        let state = problem.rk_state_and_consistent::<LS>(&sdirk).unwrap();
        let solver = problem.sdirk_solver::<LS>(state, sdirk).unwrap();
        assert_eq!(stepped(solver), expected);
        let expected = stepped(problem.esdirk34_sens::<LS>().unwrap());
        let state = problem.rk_state_sens_and_consistent::<LS>(&sdirk).unwrap();
        let solver = problem.sdirk_solver_sens::<LS>(state, sdirk).unwrap();
        assert_eq!(stepped(solver), expected);
        let expected = stepped(problem.esdirk34_sens2::<LS>().unwrap());
        let state = problem.rk_state_sens2_and_consistent::<LS>(&sdirk).unwrap();
        let solver = problem.sdirk_solver_sens2::<LS>(state, sdirk).unwrap();
        assert_eq!(stepped(solver), expected);

        let expected = stepped(problem.tsit45().unwrap());
        let state = problem.rk_state(&explicit).unwrap();
        let solver = problem.explicit_rk_solver(state, explicit).unwrap();
        assert_eq!(stepped(solver), expected);
        let expected = stepped(problem.tsit45_sens().unwrap());
        let state = problem.rk_state_sens(&explicit).unwrap();
        let solver = problem.explicit_rk_solver_sens(state, explicit).unwrap();
        assert_eq!(stepped(solver), expected);
        let expected = stepped(problem.tsit45_sens2().unwrap());
        let state = problem.rk_state_sens2(&explicit).unwrap();
        let solver = problem.explicit_rk_solver_sens2(state, explicit).unwrap();
        assert_eq!(stepped(solver), expected);

        problem.integrate_out = true;
        let forward = || {
            let mut solver = problem.tsit45_sens().unwrap();
            let (path, ..) = solver.solve_with_sens_checkpointing(1.0, None).unwrap();
            (path, Some(solver))
        };
        let (path, solver) = forward();
        let expected = problem.esdirk34_solver_adjoint2::<LS, _>(path, solver, None);
        let (path, solver) = forward();
        let solver = problem.sdirk_solver_adjoint2::<LS, _>(sdirk, path, solver, None);
        assert_eq!(stepped(solver.unwrap()), stepped(expected.unwrap()));
        let (path, solver) = forward();
        let expected = problem.tsit45_solver_adjoint2(path, solver, None);
        let (path, solver) = forward();
        let solver = problem.explicit_rk_solver_adjoint2(explicit, path, solver, None);
        assert_eq!(stepped(solver.unwrap()), stepped(expected.unwrap()));
    }
}
