use super::step_ad::check_step_vjp_inputs;
use super::step_ad2::{check_step_vjp2_inputs, Vjp2Work};
use crate::error::DiffsolError;
use crate::error::OdeSolverError;
use crate::ode_solver::sdirk_state::RkStepRecord;
use crate::op::sdirk::SdirkCallable;
use crate::scale;
use crate::AugmentedOdeEquationsImplicit;
use crate::OdeEquationsImplicit;
use crate::OdeSolverStopReason;
use crate::RkState;
use crate::RootFinder;
use crate::Tableau;
use crate::{
    ode_solver_error, AugmentedOdeEquations, AugmentedOdeEquations2, Context, Convergence,
    DefaultDenseMatrix, DenseMatrix, NonLinearOp, NonLinearOpAdjoint, NonLinearOpSensAdjoint,
    NonLinearSolver, OdeEquations, OdeEquationsImplicitAdjoint,
    OdeEquationsImplicitSecondOrderAdjoint, OdeSolverProblem, OdeSolverState, Op, Scalar, Vector,
    VectorViewMut,
};
use crate::{TableauMat, TableauVec};
use log::info;
use log::trace;
use num_traits::{abs, FromPrimitive, One, ToPrimitive, Zero};

use super::jacobian_update::SolverState;
use super::method::{
    at_stop_time, check_interpolate_bounds, check_interpolate_shape, check_interpolate_time,
    root_at_tstop, tstop_roundoff,
};
use super::pi_controller::pi_controller_raw;
use super::OdeSolverStatistics;
use std::collections::HashMap;
use std::ops::{MulAssign, SubAssign};

/// Work vectors for pulling a cotangent back through a step (see [Rk::vjp_start]), for
/// cotangents of one lane count. The cotangent's own `dy` is free while the stages are pulled
/// back, and serves as a third: a scratch vector for the stage solve, then `-J^T w`.
#[derive(Clone)]
struct RkVjpWork<V> {
    /// The solution `w` of the current stage's transposed solve.
    w: V,
    /// `-f_p^T w` at the current stage.
    fpt_w: V,
}

/// A Runge-Kutta method.
///
/// The particular method is defined by the [Tableau] used to create the solver.
/// If the `beta` matrix of the [Tableau] is present this is used for interpolation, otherwise hermite interpolation is used.
///
/// Restrictions:
/// - The upper triangular and diagonal parts of the `a` matrix must be zero (i.e. explicit).
/// - The last row of the `a` matrix must be the same as the `b` vector, and the last element of the `c` vector must be 1 (i.e. a stiffly accurate method)
pub struct Rk<'a, Eqn, M = <<Eqn as Op>::V as DefaultDenseMatrix>::M>
where
    Eqn: OdeEquations,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
    problem: &'a OdeSolverProblem<Eqn>,
    tableau: Tableau<Eqn::T>,
    /// The state, whose `diff` holds the stage increments of the step that ended there, which
    /// interpolation reads.
    state: Box<RkState<Eqn::V, M>>,
    statistics: OdeSolverStatistics,
    root_finder: Option<RootFinder<Eqn::V>>,
    tstop: Option<Eqn::T>,
    /// The solver solves augmented equations, whose stage increments are in the state's `sdiff`.
    has_aug: bool,
    sgdiff: M,
    /// The stage increments of the state of the second augmented equations, if any
    s2diff: M,
    /// the stage derivatives of the output of the second augmented equations, if any
    sg2diff: M,
    gdiff: M,
    /// The state at the start of the last step, and the scratch state the next step attempt is
    /// built in, stage increments included, until it is accepted and swapped with `state`.
    old_state: Box<RkState<Eqn::V, M>>,
    is_state_mutated: bool,

    error: Option<Eqn::V>,
    out_error: Option<Eqn::V>,
    sens_error: Option<Eqn::V>,
    sens_out_error: Option<Eqn::V>,

    /// Work vectors for pulling a cotangent back through a step, keyed by the lane count of the
    /// cotangents.
    vjp_work: HashMap<usize, RkVjpWork<Eqn::V>>,
    /// The value of the stage being pulled back, set by [Self::vjp_stage_value].
    pub(crate) vjp_y_i: Eqn::V,
    /// The second-order terms of the stages for [crate::StepVjp2], for the last number of losses.
    pub(crate) vjp2_work: Option<Vjp2Work<Eqn::V>>,
    /// Column `i` holds the coefficients of stage `i`'s value relative to the end of the step,
    /// for [Self::vjp_stage_value]: see [Self::stage_coeffs_from_end].
    vjp_stage_value_coeffs: TableauMat<Eqn::T>,
}

impl<'a, Eqn, M> Drop for Rk<'a, Eqn, M>
where
    Eqn: OdeEquations,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
    fn drop(&mut self) {
        info!("Runge-Kutta Solver Statistics: {}", self.statistics);
    }
}

impl<Eqn, M> Clone for Rk<'_, Eqn, M>
where
    Eqn: OdeEquations,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
    fn clone(&self) -> Self {
        Self {
            old_state: self.old_state.clone(),
            tableau: self.tableau,
            problem: self.problem,
            state: self.state.clone(),
            statistics: self.statistics.clone(),
            root_finder: self.root_finder.clone(),
            tstop: self.tstop,
            is_state_mutated: self.is_state_mutated,
            has_aug: self.has_aug,
            sgdiff: self.sgdiff.clone(),
            s2diff: self.s2diff.clone(),
            sg2diff: self.sg2diff.clone(),
            gdiff: self.gdiff.clone(),
            error: self.error.clone(),
            out_error: self.out_error.clone(),
            sens_error: self.sens_error.clone(),
            sens_out_error: self.sens_out_error.clone(),
            vjp_y_i: self.vjp_y_i.clone(),
            vjp_work: HashMap::new(),
            vjp2_work: None,
            vjp_stage_value_coeffs: self.vjp_stage_value_coeffs,
        }
    }
}

impl<'a, Eqn, M> Rk<'a, Eqn, M>
where
    Eqn: OdeEquations,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
    pub(crate) fn new(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<Eqn::V, M>,
        tableau: Tableau<Eqn::T>,
    ) -> Result<Self, DiffsolError> {
        Self::_new(problem, state, tableau, true)
    }

    fn _new(
        problem: &'a OdeSolverProblem<Eqn>,
        mut state: RkState<Eqn::V, M>,
        tableau: Tableau<Eqn::T>,
        integrate_main_eqn: bool,
    ) -> Result<Self, DiffsolError> {
        // update statistics
        let statistics = OdeSolverStatistics::default();

        state.check_consistent_with_problem(problem)?;

        let nstates = state.y.len();
        let order = tableau.s();

        let ctx = problem.context();

        state.set_problem(problem)?;
        state.set_nstages(order);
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

        let gdiff_rows = if problem.integrate_out {
            // the output, or the state if there is no output function
            problem.eqn.nout()
        } else {
            0
        };
        let gdiff = M::zeros(gdiff_rows, order, ctx.clone());

        let old_state = state.clone();

        let error = Some(<Eqn::V as Vector>::zeros(nstates, ctx.clone()));
        let out_error_control = problem.output_in_error_control();
        let out_error = if out_error_control {
            Some(<Eqn::V as Vector>::zeros(
                problem.eqn.out().unwrap().nout(),
                ctx.clone(),
            ))
        } else {
            None
        };

        Ok(Self {
            tableau,
            state: Box::new(state),
            old_state: Box::new(old_state),
            problem,
            statistics,
            root_finder,
            tstop: None,
            // there is no step to interpolate yet
            is_state_mutated: true,
            gdiff,
            has_aug: false,
            sgdiff: M::zeros(0, 0, ctx.clone()),
            s2diff: M::zeros(0, tableau.s(), ctx.clone()),
            sg2diff: M::zeros(0, 0, ctx.clone()),
            error,
            out_error,
            sens_error: None,
            sens_out_error: None,
            vjp_y_i: Eqn::V::zeros(problem.eqn.rhs().nstates(), ctx.clone()),
            vjp_work: HashMap::new(),
            vjp2_work: None,
            vjp_stage_value_coeffs: Self::stage_coeffs_from_end(&tableau),
        })
    }

    pub(crate) fn new_augmented<AugmentedEqn: AugmentedOdeEquations<Eqn>>(
        problem: &'a OdeSolverProblem<Eqn>,
        state: RkState<Eqn::V, M>,
        tableau: Tableau<Eqn::T>,
        augmented_eqn: &AugmentedEqn,
    ) -> Result<Self, DiffsolError> {
        state.check_sens_consistent_with_problem(problem, augmented_eqn)?;
        let integrate_main_eqn = augmented_eqn.integrate_main_eqn();
        let mut ret = Self::_new(problem, state, tableau, integrate_main_eqn)?;
        let order = ret.tableau.s();
        ret.has_aug = true;
        let aug_ctx = augmented_eqn.aug_context().clone();
        let nout_sens = augmented_eqn.out().map(|out| out.nout()).unwrap_or(0);
        ret.sgdiff = M::zeros(nout_sens, order, aug_ctx.clone());
        if augmented_eqn.include_in_error_control() {
            ret.sens_error = Some(<Eqn::V as Vector>::zeros(
                augmented_eqn.rhs().nstates(),
                aug_ctx.clone(),
            ))
        };
        if augmented_eqn.include_out_in_error_control() {
            ret.sens_out_error = Some(<Eqn::V as Vector>::zeros(
                augmented_eqn.out().unwrap().nout(),
                aug_ctx,
            ));
        };
        if !integrate_main_eqn {
            ret.error = None;
            ret.out_error = None;
        }
        Ok(ret)
    }

    /// Set up the solver for second augmented equations `aug2` (see [AugmentedOdeEquations2]),
    /// after [Self::new_augmented].
    ///
    /// # Errors
    /// Returns an error if `augmented_eqn` or `aug2` does not integrate the main equations, if
    /// `aug2` has an output or error control, or if the state does not hold the state of `aug2`.
    pub(crate) fn set_augmented2(
        &mut self,
        augmented_eqn: &impl AugmentedOdeEquations<Eqn>,
        aug2: &impl AugmentedOdeEquations2<Eqn>,
    ) -> Result<(), DiffsolError> {
        self.state
            .check_sens2_consistent_with_problem(self.problem, augmented_eqn, aug2)?;
        let nstates = aug2.rhs().nstates();
        self.s2diff = M::zeros(nstates, self.tableau.s(), aug2.aug_context().clone());
        let nout2 = aug2.out().map_or(0, |out| out.nout());
        self.sg2diff = M::zeros(nout2, self.tableau.s(), aug2.aug_context().clone());
        Ok(())
    }

    /// True if the solver solves second augmented equations (see [Self::set_augmented2]).
    fn has_aug2(&self) -> bool {
        self.s2diff.nrows() > 0
    }

    /// The state and time of stage `i`, the stage that was solved last, of a step of size `h`.
    pub(crate) fn stage_state(&self, i: usize, h: Eqn::T) -> (&Eqn::V, Eqn::T) {
        (&self.old_state.y, self.state.t + self.tableau.c()[i] * h)
    }

    /// The state of the first augmented equations at the stage that was solved last.
    pub(crate) fn stage_aug_state(&self) -> &Eqn::V {
        &self.old_state.s
    }

    pub(crate) fn check_explicit_rk(
        problem: &'a OdeSolverProblem<Eqn>,
        tableau: &Tableau<Eqn::T>,
    ) -> Result<(), DiffsolError> {
        // check that there isn't any mass matrix
        if problem.eqn.mass().is_some() {
            return Err(DiffsolError::from(OdeSolverError::MassMatrixNotSupported));
        }
        // check that the upper triangular and diagonal parts of a are zero
        let s = tableau.s();
        for i in 0..s {
            for j in i..s {
                if tableau.a(i, j) != Eqn::T::zero() {
                    return Err(ode_solver_error!(
                        InvalidTableau,
                        format!(
                            "Invalid tableau, expected a(i, j) = 0 for i >= j, but found a({}, {}) = {}",
                            i,
                            j,
                            tableau.a(i, j)
                        )
                    ));
                }
            }
        }

        // check last row of a is the same as b
        for i in 0..s {
            if tableau.a(s - 1, i) != tableau.b()[i] {
                return Err(ode_solver_error!(
                    InvalidTableau,
                    "Invalid tableau, expected a(s-1, i) = b(i)"
                ));
            }
        }

        // check that last c is 1
        if tableau.c()[s - 1] != Eqn::T::one() {
            return Err(ode_solver_error!(
                InvalidTableau,
                "Invalid tableau, expected c(s-1) = 1"
            ));
        }

        // check that first c is 0
        if tableau.c()[0] != Eqn::T::zero() {
            return Err(ode_solver_error!(
                InvalidTableau,
                "Invalid tableau, expected c(0) = 0"
            ));
        }
        Ok(())
    }

    pub(crate) fn skip_first_stage(&self) -> bool {
        self.tableau.a(0, 0) == Eqn::T::zero()
    }

    pub(crate) fn check_sdirk_rk(tableau: &Tableau<Eqn::T>) -> Result<(), DiffsolError> {
        // check that the upper triangular part of a is zero
        let s = tableau.s();
        for i in 0..s {
            for j in (i + 1)..s {
                if tableau.a(i, j) != Eqn::T::zero() {
                    return Err(ode_solver_error!(
                        InvalidTableau,
                        "Invalid tableau, expected a(i, j) = 0 for i > j"
                    ));
                }
            }
        }
        let gamma = tableau.a(1, 1);
        //check that for i = 1..s-1, a(i, i) = gamma
        for i in 1..tableau.s() {
            if tableau.a(i, i) != gamma {
                return Err(ode_solver_error!(
                    InvalidTableau,
                    format!("Invalid tableau, expected a(i, i) = gamma = {gamma} for i = 1..s-1")
                ));
            }
        }
        // if a(0, 0) = gamma, then we're a SDIRK method
        // if a(0, 0) = 0, then we're a ESDIRK method
        // otherwise, error
        let zero = Eqn::T::zero();
        if tableau.a(0, 0) != zero && tableau.a(0, 0) != gamma {
            return Err(ode_solver_error!(
                InvalidTableau,
                "Invalid tableau, expected a(0, 0) = 0 or a(0, 0) = gamma"
            ));
        }
        let is_sdirk = tableau.a(0, 0) == gamma;

        // check last row of a is the same as b
        for i in 0..s {
            if tableau.a(s - 1, i) != tableau.b()[i] {
                return Err(ode_solver_error!(
                    InvalidTableau,
                    "Invalid tableau, expected a(s-1, i) = b(i)"
                ));
            }
        }

        // check that last c is 1
        if tableau.c()[s - 1] != Eqn::T::one() {
            return Err(ode_solver_error!(
                InvalidTableau,
                "Invalid tableau, expected c(s-1) = 1"
            ));
        }

        // check that the first c is 0 for esdirk methods
        if !is_sdirk && tableau.c()[0] != Eqn::T::zero() {
            return Err(ode_solver_error!(
                InvalidTableau,
                "Invalid tableau, expected c(0) = 0 for esdirk methods"
            ));
        }
        Ok(())
    }

    /// The coefficients of the stages relative to the end of a step, a stiffly accurate one's
    /// `y`: column `i` holds `c_ij` such that `y + sum_j c_ij K_j` is stage `i`'s value `Y_i`.
    /// With `y0 = y - sum_j b_j K_j`, `c_ij = a_ij - b_j` for `j <= i`, and `-b_j` otherwise.
    fn stage_coeffs_from_end(tableau: &Tableau<Eqn::T>) -> TableauMat<Eqn::T> {
        let s = tableau.s();
        let b = tableau.b();
        let mut coeffs = TableauMat::zeros(s, s);
        for i in 0..s {
            for (j, c) in coeffs.as_col_slice_mut(i).iter_mut().enumerate() {
                let a_ij = if j <= i {
                    tableau.a(i, j)
                } else {
                    Eqn::T::zero()
                };
                *c = a_ij - b[j];
            }
        }
        coeffs
    }

    pub(crate) fn tableau(&self) -> &Tableau<Eqn::T> {
        &self.tableau
    }

    pub(crate) fn get_statistics(&self) -> &OdeSolverStatistics {
        &self.statistics
    }

    pub(crate) fn statistics_mut(&mut self) -> &mut OdeSolverStatistics {
        &mut self.statistics
    }

    pub(crate) fn set_state(&mut self, state: RkState<Eqn::V, M>) {
        self.is_state_mutated = true;
        *self.state = state;
        self.state.set_nstages(self.tableau.s());
    }

    pub(crate) fn into_state(mut self) -> RkState<Eqn::V, M> {
        let ctx = self.problem().eqn.context().clone();
        *std::mem::replace(&mut self.state, Box::new(RkState::new_empty(ctx)))
    }

    pub(crate) fn checkpoint(&mut self) -> RkState<Eqn::V, M> {
        (*self.state).clone()
    }

    pub(crate) fn order(&self) -> usize {
        self.tableau.order()
    }

    pub(crate) fn problem(&self) -> &'a OdeSolverProblem<Eqn> {
        self.problem
    }

    pub(crate) fn state(&self) -> &RkState<Eqn::V, M> {
        &self.state
    }

    pub(crate) fn state_mut(&mut self) -> &mut RkState<Eqn::V, M> {
        self.is_state_mutated = true;
        &mut self.state
    }

    pub(crate) fn state_mut_back(&mut self, t: M::T) -> Result<(), DiffsolError> {
        if self.is_state_mutated {
            if t != self.state.t {
                return Err(ode_solver_error!(InterpolationTimeOutsideCurrentStep));
            }
            // already at the requested time, nothing to do
            return Ok(());
        }
        check_interpolate_bounds(t, self.state.t, self.state.h, Some(self.old_state.t))?;
        // a value and its time derivative at `t`, from the start `s0` and the end `s1` (with
        // the derivative `ds1`) of the step and its stage increments `diff`
        let back = |s0: &M::V, s1: &M::V, ds1: &M::V, diff: &M| {
            let mut x = M::V::zeros(s1.len(), s1.context().clone());
            let mut dx = M::V::zeros(s1.len(), s1.context().clone());
            self.interpolate_value(t, s0, s1, diff, &mut x);
            self.interpolate_derivative(t, s0, s1, ds1, diff, &mut dx);
            (x, dx)
        };
        let (old, new) = (&*self.old_state, &*self.state);
        let y = back(&old.y, &new.y, &new.dy, &new.diff);
        let g = self
            .problem
            .integrate_out
            .then(|| back(&old.g, &new.g, &new.dg, &self.gdiff));
        let s = self
            .has_aug
            .then(|| back(&old.s, &new.s, &new.ds, &new.sdiff));
        let sg = (self.sgdiff.nrows() > 0).then(|| back(&old.sg, &new.sg, &new.dsg, &self.sgdiff));
        // the state can hold a state of second augmented equations that the solver does not
        // solve: it is then not changed, as in the other solvers
        let s2 = self
            .has_aug2()
            .then(|| back(&old.s2, &new.s2, &new.ds2, &self.s2diff));
        let sg2 =
            (self.sg2diff.nrows() > 0).then(|| back(&old.sg2, &new.sg2, &new.dsg2, &self.sg2diff));

        let state = self.state_mut();
        // the state is no longer the end of the recorded step
        state.last_step = None;
        state.prev_error_norm = None;
        state.t = t;
        let set = |(x, dx): (M::V, M::V), to: &mut M::V, dto: &mut M::V| {
            to.copy_from(&x);
            dto.copy_from(&dx);
        };
        set(y, &mut state.y, &mut state.dy);
        if let Some(g) = g {
            set(g, &mut state.g, &mut state.dg);
        }
        if let Some(s) = s {
            set(s, &mut state.s, &mut state.ds);
        }
        if let Some(sg) = sg {
            set(sg, &mut state.sg, &mut state.dsg);
        }
        if let Some(s2) = s2 {
            set(s2, &mut state.s2, &mut state.ds2);
        }
        if let Some(sg2) = sg2 {
            set(sg2, &mut state.sg2, &mut state.dsg2);
        }
        Ok(())
    }

    pub(crate) fn set_stop_time(&mut self, tstop: <Eqn as Op>::T) -> Result<(), DiffsolError> {
        if self.problem.ode_options.fixed_step {
            return Err(DiffsolError::from(OdeSolverError::StopTimeWithFixedStep));
        }
        // a stop time that is rejected is not kept
        self.tstop = None;
        if let Some(OdeSolverStopReason::TstopReached) = self.handle_tstop(tstop)? {
            return Err(DiffsolError::from(OdeSolverError::StopTimeAtCurrentTime));
        }
        self.tstop = Some(tstop);
        Ok(())
    }

    /// Return the stop reason if the solver is at the stop time, or else limit the next step to it.
    /// Call this also before a step: a root on the last step returns before the check at its end, and
    /// the caller can change the state.
    pub(crate) fn check_tstop(
        &mut self,
    ) -> Result<Option<OdeSolverStopReason<Eqn::T>>, DiffsolError> {
        let Some(tstop) = self.tstop.take() else {
            return Ok(None);
        };
        let reason = self.handle_tstop(tstop)?;
        if reason.is_none() {
            self.tstop = Some(tstop);
        }
        Ok(reason)
    }

    pub(crate) fn start_step(&mut self) -> Result<Eqn::T, DiffsolError> {
        if self.is_state_mutated {
            // reinitalise root finder if needed
            if let (Some(root_fn), Some(root_finder)) =
                (self.problem.eqn.root(), self.root_finder.as_ref())
            {
                let state = &self.state;
                root_finder.init(&root_fn, &state.y, state.t);
            }
            self.is_state_mutated = false;
        }

        Ok(self.state.h)
    }

    pub(crate) fn factor(
        &self,
        error_norm: Eqn::T,
        safety_factor: f64,
        min_reduce_factor: Eqn::T,
        max_reduce_factor: Eqn::T,
        min_increase_factor: Eqn::T,
        max_increase_factor: Eqn::T,
    ) -> Eqn::T {
        let safety = Eqn::T::from_f64(0.9 * safety_factor).unwrap();
        let raw = pi_controller_raw(
            error_norm,
            self.state.prev_error_norm,
            self.problem().ode_options.pi_control_integral,
            self.problem().ode_options.pi_control_proportional,
            self.order() + 1,
        );

        let mut factor = safety * raw;
        // a NaN error (e.g. a stage evaluated where the RHS is NaN) must shrink the step, not
        // poison it, since no comparison below would catch it
        if factor.is_nan() {
            return min_reduce_factor;
        }
        if factor > max_reduce_factor && factor < min_increase_factor {
            factor = Eqn::T::one();
        }
        if factor < min_reduce_factor {
            factor = min_reduce_factor;
        }
        if factor > max_increase_factor {
            factor = max_increase_factor;
        }
        factor
    }

    pub(crate) fn set_prev_error(&mut self, error: Eqn::T) {
        self.state.prev_error_norm = Some(error);
    }

    pub(crate) fn reset_prev_error(&mut self) {
        self.state.prev_error_norm = None;
    }

    pub(crate) fn start_step_attempt(
        &mut self,
        h: Eqn::T,
        augmented_eqn: Option<&mut impl AugmentedOdeEquations<Eqn>>,
    ) {
        // if start == 1, then we need to compute the first stage
        // from the last stage of the previous step
        if self.skip_first_stage() {
            trace!("Skipping first stage, setting to h * dy from previous step");
            self.old_state
                .diff
                .column_mut(0)
                .axpy(h, &self.state.dy, Eqn::T::zero());

            // sensitivities too
            if augmented_eqn.is_some() {
                self.old_state
                    .sdiff
                    .column_mut(0)
                    .axpy(h, &self.state.ds, Eqn::T::zero());
                self.sgdiff
                    .column_mut(0)
                    .axpy(h, &self.state.dsg, Eqn::T::zero());
                if self.has_aug2() {
                    self.s2diff
                        .column_mut(0)
                        .axpy(h, &self.state.ds2, Eqn::T::zero());
                    if self.sg2diff.nrows() > 0 {
                        self.sg2diff
                            .column_mut(0)
                            .axpy(h, &self.state.dsg2, Eqn::T::zero());
                    }
                }
            }

            // output function
            if self.problem.integrate_out {
                self.gdiff
                    .column_mut(0)
                    .axpy(h, &self.state.dg, Eqn::T::zero());
            }
        }
    }

    pub(crate) fn do_stage(
        &mut self,
        i: usize,
        h: Eqn::T,
        augmented_eqn: Option<&mut impl AugmentedOdeEquations<Eqn>>,
        aug2: Option<&mut impl AugmentedOdeEquations2<Eqn>>,
    ) {
        let t = self.state.t + self.tableau.c()[i] * h;

        // main equation
        let integrate_main_eqn = augmented_eqn
            .as_ref()
            .map(|eqn| eqn.integrate_main_eqn())
            .unwrap_or(true);
        if integrate_main_eqn {
            let new = &mut *self.old_state;
            new.y.copy_from(&self.state.y);
            new.diff.gemv_cols(
                0,
                i,
                Eqn::T::one(),
                self.tableau.stage_coeffs(i),
                Eqn::T::one(),
                &mut new.y,
            );

            // update diff with solved dy
            self.problem.eqn.rhs().call_inplace(&new.y, t, &mut new.dy);
            new.diff.column_mut(i).axpy(h, &new.dy, Eqn::T::zero());

            // calculate dg and store in gdiff
            if self.problem.integrate_out {
                // with no output function the output is the identity on the state
                let old_state = &mut *self.old_state;
                match self.problem.eqn.out() {
                    Some(out) => out.call_inplace(&old_state.y, t, &mut old_state.dg),
                    None => old_state.dg.copy_from(&old_state.y),
                }
                self.gdiff
                    .column_mut(i)
                    .axpy(h, &self.old_state.dg, Eqn::T::zero());
            }
        }

        // calculate sensitivities
        if let Some(aug_eqn) = augmented_eqn {
            (*aug_eqn).update_rhs_out_state(&self.old_state.y, &self.old_state.dy, t);
            let new = &mut *self.old_state;
            new.s.copy_from(&self.state.s);
            new.sdiff.gemv_cols(
                0,
                i,
                Eqn::T::one(),
                self.tableau.stage_coeffs(i),
                Eqn::T::one(),
                &mut new.s,
            );

            aug_eqn
                .rhs()
                .call_inplace(&self.old_state.s, t, &mut self.old_state.ds);

            let new = &mut *self.old_state;
            new.sdiff.column_mut(i).axpy(h, &new.ds, Eqn::T::zero());

            // calculate sdg and store in sgdiff
            if let Some(out) = aug_eqn.out() {
                out.call_inplace(&self.old_state.s, t, &mut self.old_state.dsg);
                self.sgdiff
                    .column_mut(i)
                    .axpy(h, &self.old_state.dsg, Eqn::T::zero());
            }
        }

        // the second augmented equations, with the stage of the first
        if let Some(aug2) = aug2 {
            aug2.update_rhs_out_state(&self.old_state.y, &self.old_state.dy, t);
            aug2.update_aug_state(&self.old_state.s, None);
            self.old_state.s2.copy_from(&self.state.s2);
            self.s2diff.gemv_cols(
                0,
                i,
                Eqn::T::one(),
                self.tableau.stage_coeffs(i),
                Eqn::T::one(),
                &mut self.old_state.s2,
            );
            aug2.rhs()
                .call_inplace(&self.old_state.s2, t, &mut self.old_state.ds2);
            self.s2diff
                .column_mut(i)
                .axpy(h, &self.old_state.ds2, Eqn::T::zero());

            // calculate dsg2 and store in sg2diff
            if let Some(out) = aug2.out() {
                out.call_inplace(&self.old_state.s2, t, &mut self.old_state.dsg2);
                self.sg2diff
                    .column_mut(i)
                    .axpy(h, &self.old_state.dsg2, Eqn::T::zero());
            }
        }
    }

    fn predict_stage_sdirk(
        i: usize,
        h: Eqn::T,
        dy0: &Eqn::V,
        diff: &M,
        hdy: &mut Eqn::V,
        tableau: &Tableau<Eqn::T>,
    ) {
        if i == 0 {
            hdy.axpy(h, dy0, Eqn::T::zero());
        } else if i == 1 {
            hdy.copy_from_view(&diff.column(i - 1));
        } else {
            let c =
                (tableau.c()[i] - tableau.c()[i - 2]) / (tableau.c()[i - 1] - tableau.c()[i - 2]);
            // dy = (1 + c) * c1 - c * c2, in one pass over the two adjacent columns
            diff.gemv_cols(
                i - 2,
                i,
                Eqn::T::one(),
                &[-c, Eqn::T::one() + c],
                Eqn::T::zero(),
                hdy,
            );
        }
    }

    /// Solve stage `i` of the main equations, if `op` is given.
    pub(crate) fn do_stage_sdirk(
        &mut self,
        i: usize,
        h: Eqn::T,
        op: Option<&SdirkCallable<&Eqn>>,
        nonlinear_solver: &mut impl NonLinearSolver<Eqn::M>,
        convergence: &mut Convergence<'a, Eqn::V>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicit,
    {
        let t = self.state.t + self.tableau.c()[i] * h;
        // main equation
        if let Some(op) = op {
            let new = &mut *self.old_state;
            op.set_phi(
                Eqn::T::one(),
                &new.diff,
                i,
                &self.state.y,
                self.tableau.stage_coeffs(i),
            );
            Self::predict_stage_sdirk(i, h, &self.state.dy, &new.diff, &mut new.dy, &self.tableau);
            if !nonlinear_solver.is_jacobian_set() {
                // at the state at the start of the step, as a Jacobian update would
                op.refresh_rhs_jacobian(&self.state.y, self.state.t);
                nonlinear_solver.reset_jacobian(op, &self.state.y, t)?;
                self.statistics
                    .record_linear_solver_setup(SolverState::Checkpoint);
            }
            let solve_result = nonlinear_solver.solve_in_place(
                op,
                &mut self.old_state.dy,
                t,
                &self.state.y,
                //&self.diff.column(0).into_owned(),
                convergence,
            );
            self.statistics.number_of_nonlinear_solver_iterations += convergence.niter();
            solve_result?;
            op.get_f_eval(&self.old_state.dy, &mut self.old_state.y);

            // update diff with solved dy
            let new = &mut *self.old_state;
            new.diff.column_mut(i).copy_from(&new.dy);

            // calculate dg and store in gdiff
            if self.problem.integrate_out {
                // with no output function the output is the identity on the state
                let old_state = &mut *self.old_state;
                match self.problem.eqn.out() {
                    Some(out) => out.call_inplace(&old_state.y, t, &mut old_state.dg),
                    None => old_state.dg.copy_from(&old_state.y),
                }
                self.gdiff
                    .column_mut(i)
                    .axpy(h, &self.old_state.dg, Eqn::T::zero());
            }
        }

        Ok(())
    }

    /// Solve stage `i` of the augmented equations, after the main equations' stage `i` (if any)
    /// has been solved by [Self::do_stage_sdirk]. With `second`, these are the second augmented
    /// equations (see [AugmentedOdeEquations2]), whose state is `s2`, after the stage of the first
    /// augmented equations: the caller updates them with the stage of the first augmented
    /// equations ([Self::stage_aug_state]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn do_stage_sdirk_sens<AugEqn>(
        &mut self,
        i: usize,
        h: Eqn::T,
        op: &mut SdirkCallable<AugEqn>,
        nonlinear_solver: &mut impl NonLinearSolver<Eqn::M>,
        convergence: &mut Convergence<'a, Eqn::V>,
        second: bool,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicit,
        AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
    {
        let t = self.state.t + self.tableau.c()[i] * h;
        // update for new state
        op.eqn_mut()
            .update_rhs_out_state(&self.old_state.y, &self.old_state.dy, t);

        let (state, new) = (&*self.state, &mut *self.old_state);
        let (diff, s0, ds0, s, ds) = if second {
            (
                &mut self.s2diff,
                &state.s2,
                &state.ds2,
                &mut new.s2,
                &mut new.ds2,
            )
        } else {
            (&mut new.sdiff, &state.s, &state.ds, &mut new.s, &mut new.ds)
        };

        // solve for the augmented equations discretised using the sdirk equation, every
        // channel at once
        op.set_phi(Eqn::T::one(), diff, i, s0, self.tableau.stage_coeffs(i));
        Self::predict_stage_sdirk(i, h, ds0, diff, ds, &self.tableau);

        if !nonlinear_solver.is_jacobian_set() {
            nonlinear_solver.reset_jacobian::<SdirkCallable<AugEqn>>(op, s, t)?;
            self.statistics
                .record_linear_solver_setup(SolverState::Checkpoint);
        }

        // solve every channel at once against the already-factorised Jacobian, which is
        // shared by all channels
        let solver_result = nonlinear_solver.solve_in_place(op, ds, t, s0, convergence);
        self.statistics.number_of_nonlinear_solver_iterations += convergence.niter();
        solver_result?;

        op.get_f_eval(ds, s);
        diff.column_mut(i).copy_from(ds);

        // calculate the derivative of the output and store it in its stage derivatives
        if let Some(out) = op.eqn().out() {
            let new = &mut *self.old_state;
            let (s, dsg, sgdiff) = if second {
                (&new.s2, &mut new.dsg2, &mut self.sg2diff)
            } else {
                (&new.s, &mut new.dsg, &mut self.sgdiff)
            };
            out.call_inplace(s, t, dsg);
            sgdiff.column_mut(i).axpy(h, dsg, Eqn::T::zero());
        }
        Ok(())
    }

    fn handle_tstop(
        &mut self,
        tstop: Eqn::T,
    ) -> Result<Option<OdeSolverStopReason<Eqn::T>>, DiffsolError> {
        let state = &mut self.state;
        if at_stop_time(state.t, state.h, tstop)? {
            state.t = tstop;
            return Ok(Some(OdeSolverStopReason::TstopReached));
        }

        // check if the next step will be beyond tstop, if so adjust the step size
        let troundoff = tstop_roundoff(tstop, state.h);
        if (state.h > Eqn::T::zero() && state.t + state.h > tstop + troundoff)
            || (state.h < Eqn::T::zero() && state.t + state.h < tstop - troundoff)
        {
            let factor = (tstop - state.t) / state.h;
            state.h.mul_assign(factor);
        }
        Ok(None)
    }

    pub(crate) fn error_norm(
        &mut self,
        _h: Eqn::T,
        augmented_eqn: Option<&impl AugmentedOdeEquations<Eqn>>,
        linear_solver: impl Fn(&mut Eqn::V) -> Result<(), DiffsolError>,
    ) -> Result<Eqn::T, DiffsolError> {
        let s = self.tableau.s();
        let mut error_norm = Eqn::T::zero();
        if let Some(error) = self.error.as_mut() {
            self.old_state.diff.gemv_cols(
                0,
                s,
                Eqn::T::one(),
                self.tableau.d().as_slice(),
                Eqn::T::zero(),
                error,
            );
            linear_solver(error)?;

            // compute error norm
            let atol = &self.problem.atol;
            let rtol = self.problem.rtol;
            let err = error.squared_norm(&self.state.y, atol, rtol);
            error_norm = error_norm.max(err);
        }

        if let Some(out_error) = self.out_error.as_mut() {
            // output errors
            self.gdiff.gemv_cols(
                0,
                s,
                Eqn::T::one(),
                self.tableau.d().as_slice(),
                Eqn::T::zero(),
                out_error,
            );
            let atol = self.problem.out_atol.as_ref().unwrap();
            let rtol = self.problem.out_rtol.unwrap();
            let out_error_norm = out_error.squared_norm(&self.state.g, atol, rtol);
            error_norm = error_norm.max(out_error_norm);
        }

        // sensitivity errors: the batched norm reduces by taking the maximum over the channels
        if let Some(sens_error) = self.sens_error.as_mut() {
            let aug_eqn = augmented_eqn.as_ref().unwrap();
            let rtol = aug_eqn.rtol().unwrap();
            self.old_state.sdiff.gemv_cols(
                0,
                s,
                Eqn::T::one(),
                self.tableau.d().as_slice(),
                Eqn::T::zero(),
                sens_error,
            );
            // the state's filter removes the algebraic components.
            if self.problem.eqn.mass().is_some() {
                linear_solver(sens_error)?;
            }
            let atol = aug_eqn.atol().unwrap();
            let err = sens_error.squared_norm(&self.state.s, atol, rtol);
            error_norm = error_norm.max(err);
        }

        // sensitivity output errors
        if let Some(sens_out_error) = self.sens_out_error.as_mut() {
            let aug_eqn = augmented_eqn.as_ref().unwrap();
            let atol = aug_eqn.out_atol().unwrap();
            let rtol = aug_eqn.out_rtol().unwrap();
            self.sgdiff.gemv_cols(
                0,
                s,
                Eqn::T::one(),
                self.tableau.d().as_slice(),
                Eqn::T::zero(),
                sens_out_error,
            );
            let err = sens_out_error.squared_norm(&self.state.sg, atol, rtol);
            error_norm = error_norm.max(err);
        }

        Ok(error_norm)
    }

    pub(crate) fn error_test_fail(
        &mut self,
        h: Eqn::T,
        nattempts: usize,
        max_error_test_fails: usize,
        min_timestep: Eqn::T,
    ) -> Result<(), DiffsolError> {
        self.statistics.number_of_error_test_failures += 1;
        // if too many error test failures, then fail
        if nattempts >= max_error_test_fails {
            return Err(DiffsolError::from(
                OdeSolverError::TooManyErrorTestFailures {
                    time: self.state.t.to_f64().unwrap(),
                    num_failures: nattempts,
                },
            ));
        }
        // if step size too small, then fail
        if abs(h) < min_timestep {
            return Err(DiffsolError::from(OdeSolverError::StepSizeTooSmall {
                time: self.state.t.to_f64().unwrap(),
            }));
        }
        Ok(())
    }

    /// Record a nonlinear solver failure after which the step is not tried again, the
    /// `nonlinear_failures`th of the step, and return the error for it.
    pub(crate) fn last_solve_fail(&mut self, nonlinear_failures: usize) -> DiffsolError {
        self.statistics.number_of_nonlinear_solver_fails += 1;
        DiffsolError::from(OdeSolverError::TooManyNonlinearSolverFailures {
            time: self.state.t.to_f64().unwrap(),
            num_failures: nonlinear_failures,
        })
    }

    pub(crate) fn solve_fail(
        &mut self,
        h: Eqn::T,
        nonlinear_failures: usize,
        min_timestep: Eqn::T,
        max_nonlinear_solver_fails: usize,
    ) -> Result<(), DiffsolError> {
        // if too many nonlinear solver failures, then fail
        if nonlinear_failures > max_nonlinear_solver_fails {
            return Err(self.last_solve_fail(nonlinear_failures));
        }
        self.statistics.number_of_nonlinear_solver_fails += 1;
        // if step size too small, then fail
        if abs(h) < min_timestep {
            return Err(DiffsolError::from(OdeSolverError::StepSizeTooSmall {
                time: self.state.t.to_f64().unwrap(),
            }));
        }
        Ok(())
    }

    pub(crate) fn step_accepted(
        &mut self,
        h: Eqn::T,
        new_h: Eqn::T,
        rescale_dy: bool,
    ) -> Result<OdeSolverStopReason<Eqn::T>, DiffsolError> {
        let s = self.tableau.s();
        // step accepted, so integrate output functions
        if self.problem.integrate_out {
            self.old_state.g.copy_from(&self.state.g);
            self.gdiff.gemv_cols(
                0,
                s,
                Eqn::T::one(),
                self.tableau.b().as_slice(),
                Eqn::T::one(),
                &mut self.old_state.g,
            );
        }

        if self.sgdiff.nrows() > 0 {
            self.old_state.sg.copy_from(&self.state.sg);
            self.sgdiff.gemv_cols(
                0,
                s,
                Eqn::T::one(),
                self.tableau.b().as_slice(),
                Eqn::T::one(),
                &mut self.old_state.sg,
            );
        }
        if self.sg2diff.nrows() > 0 {
            self.old_state.sg2.copy_from(&self.state.sg2);
            self.sg2diff.gemv_cols(
                0,
                s,
                Eqn::T::one(),
                self.tableau.b().as_slice(),
                Eqn::T::one(),
                &mut self.old_state.sg2,
            );
        }

        // take the step
        self.old_state.last_step = Some(RkStepRecord {
            t0: self.state.t,
            h,
            with_aug: self.has_aug,
        });
        self.old_state.t = self.state.t + h;
        self.old_state.h = new_h;
        self.old_state.prev_error_norm = self.state.prev_error_norm;
        if rescale_dy {
            self.old_state.dy *= scale(Eqn::T::one() / h);
            self.old_state.ds.mul_assign(scale(Eqn::T::one() / h));
            self.old_state.ds2.mul_assign(scale(Eqn::T::one() / h));
        }
        std::mem::swap(&mut self.old_state, &mut self.state);

        // update statistics
        self.statistics.number_of_steps += 1;

        // check for root within accepted step
        if let (Some(root_fn), Some(root_finder)) =
            (self.problem.eqn.root(), self.root_finder.as_ref())
        {
            let ret = root_finder.check_root(
                &|t, y| self.interpolate_inplace(t, y),
                &root_fn,
                &self.state.y,
                self.state.t,
            )?;
            if let Some((mut root, root_idx)) = ret {
                if let Some(tstop) = root_at_tstop(root, self.tstop, self.state.h) {
                    self.state.t = tstop;
                    root = tstop;
                }
                return Ok(OdeSolverStopReason::RootFound(root, root_idx));
            }
        }

        // check if the we are at tstop
        if let Some(reason) = self.check_tstop()? {
            return Ok(reason);
        }

        // just a normal step, no roots or tstop reached
        Ok(OdeSolverStopReason::InternalTimestep)
    }

    /// The fraction of the way through the step from `t0` to `t1` that `t` lies, at which the
    /// interpolant is evaluated: one for a step of zero length.
    fn interpolate_theta(t: M::T, t0: M::T, t1: M::T) -> M::T {
        let dt = t1 - t0;
        if dt == M::T::zero() {
            M::T::one()
        } else {
            (t - t0) / dt
        }
    }

    fn interpolate_from_diff(y0: &M::V, beta_f: &[M::T], diff: &M, ret: &mut M::V) {
        // ret = old_y + sum_{i=0}^{s_star-1} beta[i] * diff[:, i]
        ret.copy_from(y0);
        diff.gemv_cols(0, beta_f.len(), M::T::one(), beta_f, M::T::one(), ret);
    }

    /// `beta * [theta, theta^2, ..., theta^p]`, scaled by `scale`: one weight per stage.
    ///
    /// `beta_t` is the tableau's beta matrix transposed, so stage `i`'s polynomial coefficients
    /// are the contiguous column `i`. The returned length is the stage count, which is what
    /// callers hand to `gemv_cols` as the column count.
    fn interpolate_beta_weights(
        theta: M::T,
        beta_t: &TableauMat<M::T>,
        scale: M::T,
    ) -> TableauVec<M::T> {
        let mut out = TableauVec::zeros(beta_t.ncols());
        for (i, o) in out.as_mut_slice().iter_mut().enumerate() {
            let row = beta_t.as_col_slice(i);
            // theta^(k+1), accumulated as k advances
            let mut theta_pow = theta;
            let mut acc = M::T::zero();
            for r in row {
                acc += *r * theta_pow;
                theta_pow *= theta;
            }
            *o = scale * acc;
        }
        out
    }

    /// Derivative of [`Self::interpolate_beta_weights`] w.r.t. `theta`:
    /// `d/dtheta [theta, theta^2, ..., theta^p] = [1, 2*theta, ..., p*theta^{p-1}]`.
    fn interpolate_beta_weights_deriv(
        theta: M::T,
        beta_t: &TableauMat<M::T>,
        scale: M::T,
    ) -> TableauVec<M::T> {
        let mut out = TableauVec::zeros(beta_t.ncols());
        for (i, o) in out.as_mut_slice().iter_mut().enumerate() {
            let row = beta_t.as_col_slice(i);
            let mut theta_pow = M::T::one();
            let mut acc = M::T::zero();
            for (k, r) in row.iter().enumerate() {
                let coeff = M::T::from_f64(k as f64 + 1.0).unwrap();
                acc += *r * coeff * theta_pow;
                theta_pow *= theta;
            }
            *o = scale * acc;
        }
        out
    }

    fn interpolate_hermite(
        scale_diff: M::T,
        theta: M::T,
        u0: &M::V,
        u1: &M::V,
        diff: &M,
        y: &mut M::V,
    ) {
        let f0 = diff.column(0);
        let f1 = diff.column(diff.ncols() - 1);

        y.copy_from(u1);
        y.sub_assign(u0);
        y.axpy_v(
            scale_diff * (theta - M::T::one()),
            &f0,
            M::T::one() - M::T::from_f64(2.0).unwrap() * theta,
        );
        y.axpy_v(scale_diff * theta, &f1, M::T::one());
        y.axpy(M::T::one() - theta, u0, theta * (theta - M::T::one()));
        y.axpy(theta, u1, M::T::one());
    }

    // Derivative of the Hermite interpolant w.r.t. t.
    //
    // The Hermite polynomial is p(theta) = theta*(theta-1)*Q(theta) + (1-theta)*u0 + theta*u1
    // where Q(theta) = (1-2*theta)*(u1-u0) + scale_diff*(theta-1)*f0 + scale_diff*theta*f1
    //
    // Its derivative w.r.t. theta is:
    //   p'(theta) = (2*theta-1)*Q(theta) + theta*(theta-1)*Q'(theta) + (u1-u0)
    // where Q'(theta) = -2*(u1-u0) + scale_diff*(f0 + f1)
    //
    // And dy/dt = p'(theta) / dt.
    fn interpolate_hermite_deriv(
        scale_diff: M::T,
        theta: M::T,
        dt: M::T,
        u0: &M::V,
        u1: &M::V,
        diff: &M,
        dy: &mut M::V,
    ) {
        let f0 = diff.column(0);
        let f1 = diff.column(diff.ncols() - 1);
        let nstates = dy.len();

        // Build Q(theta) into a temporary
        let mut q = <M::V as Vector>::zeros(nstates, diff.context().clone());
        q.copy_from(u1);
        q.sub_assign(u0); // q = u1 - u0
        q.axpy_v(
            scale_diff * (theta - M::T::one()),
            &f0,
            M::T::one() - M::T::from_f64(2.0).unwrap() * theta,
        ); // q = (1-2*theta)*(u1-u0) + scale_diff*(theta-1)*f0
        q.axpy_v(scale_diff * theta, &f1, M::T::one()); // q = Q(theta)

        // dy = (u1-u0)/dt + (2*theta-1)/dt * Q(theta)
        dy.copy_from(u1);
        dy.sub_assign(u0); // dy = u1 - u0
        dy.axpy(
            (M::T::from_f64(2.0).unwrap() * theta - M::T::one()) / dt,
            &q,
            M::T::one() / dt,
        ); // dy = (1/dt)*(u1-u0) + (2*theta-1)/dt * Q(theta)

        // Reuse q for Q'(theta) = 2*(u0-u1) + scale_diff*(f0 + f1)
        q.copy_from(u0);
        q.sub_assign(u1); // q = u0 - u1
        q.axpy_v(scale_diff, &f0, M::T::from_f64(2.0).unwrap()); // q = 2*(u0-u1) + scale_diff*f0
        q.axpy_v(scale_diff, &f1, M::T::one()); // q = Q'(theta)

        // dy += theta*(theta-1)/dt * Q'(theta)
        dy.axpy(theta * (theta - M::T::one()) / dt, &q, M::T::one());
    }

    pub(crate) fn interpolate_inplace(&self, t: M::T, ret: &mut M::V) -> Result<(), DiffsolError> {
        check_interpolate_shape(ret, &self.state.y)?;
        if !check_interpolate_time(
            t,
            ret,
            &self.state.y,
            self.state.t,
            self.state.h,
            Some(self.old_state.t),
            self.is_state_mutated,
        )? {
            return Ok(());
        }
        self.interpolate_value(t, &self.old_state.y, &self.state.y, &self.state.diff, ret);
        Ok(())
    }

    pub(crate) fn interpolate_dy_inplace(
        &self,
        t: M::T,
        dy: &mut M::V,
    ) -> Result<(), DiffsolError> {
        check_interpolate_shape(dy, &self.state.y)?;
        if !check_interpolate_time(
            t,
            dy,
            &self.state.dy,
            self.state.t,
            self.state.h,
            Some(self.old_state.t),
            self.is_state_mutated,
        )? {
            return Ok(());
        }
        self.interpolate_derivative(
            t,
            &self.old_state.y,
            &self.state.y,
            &self.state.dy,
            &self.state.diff,
            dy,
        );
        Ok(())
    }

    pub(crate) fn interpolate_out_inplace(
        &self,
        t: M::T,
        g: &mut M::V,
    ) -> Result<(), DiffsolError> {
        check_interpolate_shape(g, &self.state.g)?;
        if !check_interpolate_time(
            t,
            g,
            &self.state.g,
            self.state.t,
            self.state.h,
            Some(self.old_state.t),
            self.is_state_mutated,
        )? {
            return Ok(());
        }
        self.interpolate_value(t, &self.old_state.g, &self.state.g, &self.gdiff, g);
        Ok(())
    }

    pub(crate) fn interpolate_sens_inplace(
        &self,
        t: Eqn::T,
        ret: &mut M::V,
    ) -> Result<(), DiffsolError> {
        self.interpolate_aug_inplace(t, &self.old_state.s, &self.state.s, &self.state.sdiff, ret)
    }

    pub(crate) fn interpolate_sens2_inplace(
        &self,
        t: Eqn::T,
        ret: &mut M::V,
    ) -> Result<(), DiffsolError> {
        self.interpolate_aug_inplace(t, &self.old_state.s2, &self.state.s2, &self.s2diff, ret)
    }

    /// Interpolate an augmented state, with the value `s0` at the start of the step, `s1` at
    /// the end, and the stage increments `diff`.
    fn interpolate_aug_inplace(
        &self,
        t: Eqn::T,
        s0: &M::V,
        s1: &M::V,
        diff: &M,
        ret: &mut M::V,
    ) -> Result<(), DiffsolError> {
        check_interpolate_shape(ret, s1)?;
        // no augmented state to interpolate
        if s1.len() == 0 {
            return Ok(());
        }
        if !check_interpolate_time(
            t,
            ret,
            s1,
            self.state.t,
            self.state.h,
            Some(self.old_state.t),
            self.is_state_mutated,
        )? {
            return Ok(());
        }
        self.interpolate_value(t, s0, s1, diff, ret);
        Ok(())
    }

    /// The value at `t` of the interpolant of the last step, for a state with the value `s0` at
    /// the start of the step, `s1` at the end, and the stage increments `diff`. The caller
    /// checks that `t` is in the step.
    fn interpolate_value(&self, t: Eqn::T, s0: &M::V, s1: &M::V, diff: &M, ret: &mut M::V) {
        let theta = Self::interpolate_theta(t, self.old_state.t, self.state.t);
        let scale_diff = Eqn::T::one();
        if let Some(beta_t) = self.tableau.beta_t() {
            let beta_f = Self::interpolate_beta_weights(theta, beta_t, scale_diff);
            Self::interpolate_from_diff(s0, beta_f.as_slice(), diff, ret);
        } else {
            Self::interpolate_hermite(scale_diff, theta, s0, s1, diff, ret);
        }
    }

    /// The time derivative at `t` of the interpolant of [Self::interpolate_value]. `ds1` is the
    /// time derivative at the end of the step, for a step of zero length.
    fn interpolate_derivative(
        &self,
        t: Eqn::T,
        s0: &M::V,
        s1: &M::V,
        ds1: &M::V,
        diff: &M,
        ret: &mut M::V,
    ) {
        let dt = self.state.t - self.old_state.t;
        if dt == M::T::zero() {
            ret.copy_from(ds1);
            return;
        }
        // dt is non-zero here, so this is Self::interpolate_theta without its zero check
        let theta = (t - self.old_state.t) / dt;
        let scale_diff = Eqn::T::one();
        if let Some(beta_t) = self.tableau.beta_t() {
            // ds/dt = (scale_diff / dt) * diff * d_beta_f, with the scalar folded into the
            // weights so no extra pass is needed
            let d_beta_f = Self::interpolate_beta_weights_deriv(theta, beta_t, scale_diff / dt);
            diff.gemv_cols(
                0,
                d_beta_f.len(),
                M::T::one(),
                d_beta_f.as_slice(),
                M::T::zero(),
                ret,
            );
        } else {
            Self::interpolate_hermite_deriv(scale_diff, theta, dt, s0, s1, diff, ret);
        }
    }
}

impl<'a, Eqn, M> Rk<'a, Eqn, M>
where
    Eqn: OdeEquationsImplicitAdjoint,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
    /// Check the inputs of [crate::StepVjp::step_vjp], and return the record of the step that
    /// ended at `end`: `end` is the end of a step, the cotangent has the sizes of `end` and
    /// `p_bar` has `nparams` elements, the cotangent's lanes are a whole number of directions for
    /// each lane of `end`, and `p_bar` has exactly as many.
    pub(crate) fn vjp_check_inputs(
        &self,
        end: &RkState<Eqn::V, M>,
        cotangent: &RkState<Eqn::V, M>,
        p_bar: &Eqn::V,
    ) -> Result<RkStepRecord<Eqn::T>, DiffsolError> {
        let step = end
            .last_step
            .ok_or(ode_solver_error!(NoStepToDifferentiate))?;
        check_step_vjp_inputs(
            (&end.y, &end.dy, &end.diff),
            self.tableau.s(),
            (&cotangent.y, &cotangent.dy, &cotangent.diff),
            (
                "the parameter cotangent",
                p_bar,
                self.problem.eqn.rhs().nparams(),
            ),
        )?;
        Ok(step)
    }

    // VJP methods
    // ===========
    //
    // Pulling a cotangent back through a step, the reverse of [Self::start_step_attempt],
    // [Self::do_stage] / [Self::do_stage_sdirk] and [Self::step_accepted]. As in the forward
    // step, the solver owns the loop over the stages:
    //
    // - [Self::vjp_start] folds in the cotangent of the step's outputs,
    // - then for each stage from the last down to the first computed one (not a first stage
    //   taken from `dy`), [Self::vjp_stage_rhs] gives the right-hand side `k_bar` of the stage's
    //   transposed solve `(M - a_ii h J_i)^T w = k_bar` in `w`, which the solver solves in
    //   place (an explicit stage has `w = k_bar`), and [Self::vjp_stage_inputs] pulls `w` back
    //   to the earlier stages, the start of the step and the parameters,
    // - and [Self::vjp_finish] reads out the cotangent at the start of the step.
    //
    // The stages solve `M K_i = h f(Y_i, t_i)` for their increments `K_i = diff[:, i]`, with
    // `Y_i = y0 + sum_{j <= i} a_ij K_j` and `t_i = t0 + c_i h`, and the step's outputs are
    // `y = y0 + sum_j b_j K_j` and `dy = K_{s-1} / h`. A method whose first stage is explicit
    // takes `K_0 = h dy0` from the start of the step instead.

    /// The weights `w_j - b_j` of the stage increments `K_j` in the value at `theta` of the
    /// interpolant of a step, relative to the end of the step: `y(theta) = y + sum_j (w_j - b_j) K_j`,
    /// where `y(theta) = y0 + sum_j w_j K_j` and `y = y0 + sum_j b_j K_j`, so that y0 is never
    /// formed.
    fn interpolate_weights_from_end(&self, theta: Eqn::T) -> TableauVec<Eqn::T> {
        let one = Eqn::T::one();
        let s = self.tableau.s();
        let b = self.tableau.b().as_slice();
        let mut w = match self.tableau.beta_t() {
            Some(beta_t) => Self::interpolate_beta_weights(theta, beta_t, one),
            None => {
                // [Self::interpolate_hermite] is c_u0 y0 + c_u1 y + c_f0 K_0 + c_f1 K_{s-1},
                // with c_u0 + c_u1 = 1, so its weight on the increments through y is c_u1 b_j
                let two = Eqn::T::from_f64(2.0).unwrap();
                let bubble = theta * (theta - one);
                let c_u1 = theta + bubble * (one - two * theta);
                let mut w = TableauVec::zeros(s);
                for (w_j, b_j) in w.as_mut_slice().iter_mut().zip(b) {
                    *w_j = c_u1 * *b_j;
                }
                w.as_mut_slice()[0] += bubble * (theta - one);
                w.as_mut_slice()[s - 1] += bubble * theta;
                w
            }
        };
        for (w_j, b_j) in w.as_mut_slice().iter_mut().zip(b) {
            *w_j -= *b_j;
        }
        w
    }

    /// [crate::StepVjp::interpolate_vjp] for the Runge-Kutta solvers. The interpolant is taken
    /// relative to the end of the step (see [Self::interpolate_weights_from_end]), so the
    /// cotangent is added to `c.y` and to `c.diff`, the cotangent of the stage increments.
    pub(crate) fn interpolate_vjp(
        &self,
        end: &RkState<Eqn::V, M>,
        t: Eqn::T,
        y_bar: &Eqn::V,
        c: &mut RkState<Eqn::V, M>,
    ) -> Result<(), DiffsolError> {
        let step = end
            .last_step
            .ok_or(ode_solver_error!(NoStepToDifferentiate))?;
        check_step_vjp_inputs(
            (&end.y, &end.dy, &end.diff),
            self.tableau.s(),
            (&c.y, &c.dy, &c.diff),
            (
                "the cotangent of the interpolated value",
                y_bar,
                end.y.len(),
            ),
        )?;
        // the bounds and theta of the forward interpolation straight after the step
        check_interpolate_bounds(t, end.t, step.h, Some(step.t0))?;
        let theta = Self::interpolate_theta(t, step.t0, end.t);
        let w = self.interpolate_weights_from_end(theta);
        let one = Eqn::T::one();
        c.y.axpy(one, y_bar, one);
        c.diff
            .ger_cols(0, self.tableau.s(), one, w.as_slice(), y_bar);
        Ok(())
    }

    /// Start pulling the cotangent `c` back through the step `step`, from the end of the step:
    /// fold the cotangents of the step's outputs into those of the stage increments, `c.diff`
    /// (added to what it holds, the cotangent of the increments themselves, as from
    /// [Self::interpolate_vjp]), with `c.y` left as the cotangent of the start of the step.
    pub(crate) fn vjp_start(
        &mut self,
        step: RkStepRecord<Eqn::T>,
        c: &mut RkState<Eqn::V, M>,
        p_bar: &Eqn::V,
    ) {
        let one = Eqn::T::one();
        let s = self.tableau.s();
        let b = self.tableau.b();

        self.vjp_work
            .entry(c.y.context().nbatch())
            .or_insert_with(|| {
                let state = |v: &Eqn::V| Eqn::V::zeros(v.len(), v.context().clone());
                RkVjpWork {
                    w: state(&c.y),
                    fpt_w: state(p_bar),
                }
            });

        // y_bar stays as the cotangent of y0, and the increments get b_j y_bar, and dy_bar / h
        // for the last one, added to any cotangent they already carry
        c.diff.ger_cols(0, s, one, b.as_slice(), &c.y);
        c.diff.column_mut(s - 1).axpy(one / step.h, &c.dy, one);
    }

    /// The time of stage `i` of the step `step`, as the forward step computed it.
    pub(crate) fn vjp_stage_time(&self, i: usize, step: RkStepRecord<Eqn::T>) -> Eqn::T {
        step.t0 + self.tableau.c()[i] * step.h
    }

    /// The right-hand side `k_bar` of stage `i`'s transposed solve, written into `w`, the first
    /// vector returned, for the solver to solve for in place. The second is a free vector of the
    /// same shape (the cotangent's `dy`, which [Self::vjp_start] has folded in), for a solve that
    /// needs `k_bar` alongside its iterate.
    pub(crate) fn vjp_stage_rhs<'s>(
        &'s mut self,
        i: usize,
        c: &'s mut RkState<Eqn::V, M>,
    ) -> (&'s mut Eqn::V, &'s mut Eqn::V) {
        let work = self.vjp_work.get_mut(&c.y.context().nbatch()).unwrap();
        work.w.copy_from_view(&c.diff.column(i));
        (&mut work.w, &mut c.dy)
    }

    /// The value `Y_i` of stage `i` of the step that ended at `end`, which the forward step
    /// evaluated f at, for [Self::vjp_stage_inputs]. It is taken relative to the end of the step
    /// so that y0 is never formed.
    pub(crate) fn vjp_stage_value(&mut self, i: usize, end: &RkState<Eqn::V, M>) -> &Eqn::V {
        let y_i = &mut self.vjp_y_i;
        y_i.copy_from(&end.y);
        end.diff.gemv_cols(
            0,
            self.tableau.s(),
            Eqn::T::one(),
            self.vjp_stage_value_coeffs.as_col_slice(i),
            Eqn::T::one(),
            y_i,
        );
        y_i
    }

    /// Pull the solution `w` of stage `i`'s transposed solve back through `h f(Y_i, t_i; p)`,
    /// with `Y_i` as [Self::vjp_stage_value] last computed it: to the earlier stages'
    /// increments and the start of the step through `Y_i`, and to the parameters, added to
    /// `p_bar`.
    pub(crate) fn vjp_stage_inputs(
        &mut self,
        i: usize,
        step: RkStepRecord<Eqn::T>,
        c: &mut RkState<Eqn::V, M>,
        p_bar: &mut Eqn::V,
    ) {
        let one = Eqn::T::one();
        let h = step.h;
        let t_i = self.vjp_stage_time(i, step);
        let rhs = self.problem.eqn.rhs();
        let work = self.vjp_work.get_mut(&c.y.context().nbatch()).unwrap();

        // Y_i depends on y0 and the earlier increments with cotangent h J_i^T w, and p with
        // cotangent h f_p^T w. The ops give the negated transposes; c.dy holds -J_i^T w
        rhs.jac_transpose_mul_inplace(&self.vjp_y_i, t_i, &work.w, &mut c.dy);
        c.y.axpy(-h, &c.dy, one);
        c.diff
            .ger_cols(0, i, -h, self.tableau.stage_coeffs(i), &c.dy);
        rhs.sens_transpose_mul_inplace(&self.vjp_y_i, t_i, &work.w, &mut work.fpt_w);
        p_bar.axpy(-h, &work.fpt_w, one);
    }

    /// Finish pulling the cotangent back: on return it is carried by `y` and `dy` (`diff` is
    /// zero), as the cotangents of the state and, for a first stage taken from it, its
    /// derivative at the start of the step.
    pub(crate) fn vjp_finish(&self, step: RkStepRecord<Eqn::T>, c: &mut RkState<Eqn::V, M>) {
        let zero = Eqn::T::zero();
        // a first stage taken from the start of the step, K_0 = h dy0
        if self.skip_first_stage() {
            c.dy.copy_from_view(&c.diff.column(0));
            c.dy.mul_assign(scale(step.h));
        } else {
            c.dy.fill(zero);
        }
        c.diff.fill(zero);

        // the cotangent now sits at the start of the step
        c.t = step.t0;
        c.h = step.h;
        c.last_step = None;
    }
}

impl<'a, Eqn, M> Rk<'a, Eqn, M>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
    /// Check the inputs of [crate::StepVjp2::step_vjp2], and return the record of the step that
    /// ended at `end` and the work vectors for the number of losses (put them back in
    /// `vjp2_work` afterwards).
    #[allow(clippy::type_complexity)]
    pub(crate) fn vjp2_check_inputs(
        &mut self,
        end: &RkState<Eqn::V, M>,
        (lambda, p_bar): (&RkState<Eqn::V, M>, &Eqn::V),
        (mu, p_bar2): (&RkState<Eqn::V, M>, &Eqn::V),
    ) -> Result<(RkStepRecord<Eqn::T>, Vjp2Work<Eqn::V>), DiffsolError> {
        let step = self.vjp_check_inputs(end, lambda, p_bar)?;
        self.vjp_check_inputs(end, mu, p_bar2)?;
        check_step_vjp2_inputs(self.problem, &end.s, step.with_aug, &lambda.y, &mu.y)?;
        let work = Vjp2Work::take(&mut self.vjp2_work, self.problem, &lambda.y)?;
        Ok((step, work))
    }

    /// Add the second-order terms of stage `i` to `mu` and `p_bar2`, between the stage's pull back
    /// of `lambda` and its transposed solve for `mu`. The terms are `h (D f_y^T) w` and
    /// `h (D f_p^T) w`, with `w` the stage's solution for `lambda` and `D` the derivative along the
    /// stage's sensitivities `(S_i, v)`. The first is a cotangent of `Y_i`, which depends on y0
    /// and on the increments up to that of the stage itself.
    pub(crate) fn vjp2_stage_forcing(
        &self,
        i: usize,
        step: RkStepRecord<Eqn::T>,
        end: &RkState<Eqn::V, M>,
        lambda: &RkState<Eqn::V, M>,
        (mu, p_bar2): (&mut RkState<Eqn::V, M>, &mut Eqn::V),
        work: &mut Vjp2Work<Eqn::V>,
    ) {
        let one = Eqn::T::one();
        let w = &self.vjp_work[&lambda.y.context().nbatch()];
        let s_i = work.sens_mut();
        s_i.copy_from(&end.s);
        end.sdiff.gemv_cols(
            0,
            self.tableau.s(),
            one,
            self.vjp_stage_value_coeffs.as_col_slice(i),
            one,
            s_i,
        );
        let t_i = self.vjp_stage_time(i, step);
        work.update(&self.problem.eqn.rhs(), &self.vjp_y_i, t_i, &w.w);
        let h = step.h;
        p_bar2.axpy(-h, work.p_term(), one);
        mu.y.axpy(-h, work.y_term(), one);
        mu.diff
            .ger_cols(0, i, -h, self.tableau.stage_coeffs(i), work.y_term());
        let a_ii = self.tableau.a(i, i);
        if a_ii != Eqn::T::zero() {
            mu.diff.column_mut(i).axpy(-a_ii * h, work.y_term(), one);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        context::nalgebra::NalgebraContext,
        error::{DiffsolError, OdeSolverError},
        matrix::dense_nalgebra_serial::NalgebraMat,
        ode_equations::test_models::{
            exponential_decay::exponential_decay_problem,
            exponential_decay_with_algebraic::exponential_decay_with_algebraic_problem,
        },
        DefaultDenseMatrix, OdeEquations, OdeSolverProblem, Tableau,
    };

    use super::Rk;
    use crate::TableauMat;

    type M = NalgebraMat<f64>;

    fn check_sdirk_for_problem<Eqn>(
        _problem: &OdeSolverProblem<Eqn>,
        tableau: &Tableau<Eqn::T>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquations<T = f64, V = crate::NalgebraVec<f64>, C = NalgebraContext>,
        Eqn::V: DefaultDenseMatrix<T = f64, C = NalgebraContext, M = M>,
    {
        Rk::<Eqn, M>::check_sdirk_rk(tableau)
    }

    /// `base` with `a[0, 0]` overwritten, rebuilt through the public natural-orientation API.
    fn tableau_with_a00(base: Tableau<f64>, a00: f64) -> Tableau<f64> {
        let s = base.s();
        let mut a = TableauMat::zeros(s, s);
        for i in 0..s {
            for j in 0..s {
                a[(i, j)] = base.a(i, j);
            }
        }
        a[(0, 0)] = a00;
        Tableau::new(
            a,
            *base.b(),
            *base.c(),
            *base.d(),
            base.order(),
            base.beta_t().map(|beta_t| beta_t.transposed()),
        )
    }

    fn make_invalid_explicit_tableau() -> Tableau<f64> {
        tableau_with_a00(Tableau::tsit45(), 1.0)
    }

    fn make_invalid_sdirk_tableau() -> Tableau<f64> {
        tableau_with_a00(Tableau::tr_bdf2(), 0.25)
    }

    fn expect_invalid_tableau(err: DiffsolError) {
        assert!(err.to_string().contains("Invalid tableau"));
    }

    #[test]
    fn explicit_rk_rejects_mass_matrices() {
        let (problem, _soln) = exponential_decay_with_algebraic_problem::<M>(1);
        let err = Rk::<_, M>::check_explicit_rk(&problem, &Tableau::tsit45()).unwrap_err();
        assert!(matches!(
            err,
            DiffsolError::OdeSolverError(OdeSolverError::MassMatrixNotSupported)
        ));
    }

    #[test]
    fn explicit_rk_rejects_invalid_a_diagonal() {
        let (problem, _soln) = exponential_decay_problem::<M>(1);
        let err =
            Rk::<_, M>::check_explicit_rk(&problem, &make_invalid_explicit_tableau()).unwrap_err();
        expect_invalid_tableau(err);
    }

    #[test]
    fn sdirk_rk_rejects_invalid_first_diagonal_entry() {
        let (problem, _soln) = exponential_decay_problem::<M>(1);
        let err = check_sdirk_for_problem(&problem, &make_invalid_sdirk_tableau()).unwrap_err();
        expect_invalid_tableau(err);
    }
}
