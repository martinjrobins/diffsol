use crate::{
    error::DiffsolError, ode_solver_error, scalar::IndexType, AugmentedOdeEquations, Context,
    DefaultDenseMatrix, DenseMatrix, OdeEquations, OdeSolverProblem, OdeSolverState, Op, StateRef,
    StateRefMut, Vector, VectorViewMut,
};
use num_traits::Zero;

use super::state::{zeros_mat_with_directions, zeros_with_directions, StateCommon};

/// What a [crate::Bdf] step needs to replay itself for [crate::StepVjp]:
/// the scalars that, with the end-of-step state, fix the step as a linear map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BdfStepRecord<T> {
    /// Step size of the history the step started from: `h_init` after a first-order
    /// initialisation, otherwise the step size the previous step ended with.
    pub(crate) h_ref: T,
    /// Step size of the accepted attempt.
    pub(crate) h: T,
    /// Order of the accepted attempt.
    pub(crate) order: usize,
    /// Step size the step ended with, after any rescale at its end, which the next step's
    /// history starts from. Unlike the state's `h`, a later `set_stop_time` does not change it.
    pub(crate) h_end: T,
    /// Whether the step started from a first-order initialisation of `diff` from `(y, dy)`.
    pub(crate) from_init: bool,
}

/// State container for the BDF integrator. For the common state API use `as_ref` and `as_mut` methods.
///
/// The history `diff` is the integrator's real state; after a step `y` and `dy` are readouts of
/// it: `y = diff[:, 0]`, and `dy` is `diff[:, 1] / h` of the accepted attempt, taken before any
/// step-size rescale at the end of the step.
#[derive(Clone)]
pub struct BdfState<V, M = <V as DefaultDenseMatrix>::M>
where
    V: Vector + DefaultDenseMatrix,
    M: DenseMatrix<T = V::T, V = V>,
{
    pub(crate) order: usize,
    pub(crate) diff: M,
    pub(crate) sdiff: M,
    pub(crate) gdiff: M,
    pub(crate) sgdiff: M,
    pub(crate) s2diff: M,
    pub(crate) sg2diff: M,
    pub(crate) y: V,
    pub(crate) dy: V,
    pub(crate) g: V,
    pub(crate) dg: V,
    pub(crate) s: V,
    pub(crate) ds: V,
    pub(crate) sg: V,
    pub(crate) dsg: V,
    pub(crate) s2: V,
    pub(crate) ds2: V,
    pub(crate) sg2: V,
    pub(crate) dsg2: V,
    pub(crate) t: V::T,
    pub(crate) h: V::T,
    pub(crate) diff_initialised: bool,
    pub(crate) sdiff_initialised: bool,
    pub(crate) gdiff_initialised: bool,
    pub(crate) sgdiff_initialised: bool,
    pub(crate) s2diff_initialised: bool,
    pub(crate) sg2diff_initialised: bool,
    /// The last step taken to reach this state, if any.
    pub(crate) last_step: Option<BdfStepRecord<V::T>>,
    /// The step size `diff` was last initialised to first order with, until a step runs from it.
    pub(crate) h_init: Option<V::T>,
    /// The number of steps since the last change of the step size or the order. The solver changes
    /// the order (and increases the step size) only after more than `order` equal steps.
    pub(crate) n_equal_steps: usize,
    /// The error norm of the last accepted step, for the PI controller of the step size.
    /// `None` after a restart or a failed attempt.
    ///
    /// This and `n_equal_steps` are in the state so that a solver that starts from a checkpoint
    /// makes the same steps as the solver that made the checkpoint.
    pub(crate) prev_error_norm: Option<V::T>,
}

/// Highest BDF order.
pub(crate) const MAX_ORDER: IndexType = 5;

impl<V, M> BdfState<V, M>
where
    V: Vector + DefaultDenseMatrix,
    M: DenseMatrix<T = V::T, V = V, C = V::C>,
{
    pub(crate) fn new_empty(ctx: V::C) -> Self {
        let default_v = V::zeros(0, ctx.clone());
        let default_m = M::zeros(0, 0, ctx.clone());
        Self {
            order: 1,
            diff: default_m.clone(),
            sdiff: default_m.clone(),
            gdiff: default_m.clone(),
            sgdiff: default_m.clone(),
            s2diff: default_m.clone(),
            sg2diff: default_m.clone(),
            y: default_v.clone(),
            dy: default_v.clone(),
            g: default_v.clone(),
            dg: default_v.clone(),
            s: default_v.clone(),
            ds: default_v.clone(),
            sg: default_v.clone(),
            dsg: default_v.clone(),
            s2: default_v.clone(),
            ds2: default_v.clone(),
            sg2: default_v.clone(),
            dsg2: default_v.clone(),
            t: V::T::zero(),
            h: V::T::zero(),
            diff_initialised: false,
            sdiff_initialised: false,
            gdiff_initialised: false,
            sgdiff_initialised: false,
            s2diff_initialised: false,
            sg2diff_initialised: false,
            last_step: None,
            h_init: None,
            n_equal_steps: 0,
            prev_error_norm: None,
        }
    }

    /// Mark the differences as out of date, after a change of the state: a solver that gets
    /// this state makes them first order (see `set_problem` and `Bdf::set_state`). A changed
    /// state is also no longer the end of the recorded step.
    pub(crate) fn invalidate_diffs(&mut self) {
        self.diff_initialised = false;
        self.sdiff_initialised = false;
        self.gdiff_initialised = false;
        self.sgdiff_initialised = false;
        self.s2diff_initialised = false;
        self.sg2diff_initialised = false;
        self.last_step = None;
    }

    pub fn initialise_diff_to_first_order(&mut self) {
        self.order = 1usize;
        self.h_init = Some(self.h);
        self.n_equal_steps = 0;
        self.prev_error_norm = None;
        self.diff.column_mut(0).copy_from(&self.y);
        self.diff.column_mut(1).axpy(self.h, &self.dy, M::T::zero());
        self.diff_initialised = true;
    }

    pub fn initialise_sdiff_to_first_order(&mut self) {
        self.sdiff.column_mut(0).copy_from(&self.s);
        self.sdiff
            .column_mut(1)
            .axpy(self.h, &self.ds, M::T::zero());
        self.sdiff_initialised = true;
    }

    pub fn initialise_s2diff_to_first_order(&mut self) {
        self.s2diff.column_mut(0).copy_from(&self.s2);
        self.s2diff
            .column_mut(1)
            .axpy(self.h, &self.ds2, M::T::zero());
        self.s2diff_initialised = true;
    }

    pub fn initialise_sg2diff_to_first_order(&mut self) {
        self.sg2diff.column_mut(0).copy_from(&self.sg2);
        self.sg2diff
            .column_mut(1)
            .axpy(self.h, &self.dsg2, M::T::zero());
        self.sg2diff_initialised = true;
    }

    pub fn initialise_gdiff_to_first_order(&mut self) {
        self.gdiff.column_mut(0).copy_from(&self.g);
        self.gdiff
            .column_mut(1)
            .axpy(self.h, &self.dg, M::T::zero());
        self.gdiff_initialised = true;
    }

    pub fn initialise_sgdiff_to_first_order(&mut self) {
        self.sgdiff.column_mut(0).copy_from(&self.sg);
        self.sgdiff
            .column_mut(1)
            .axpy(self.h, &self.dsg, M::T::zero());
        self.sgdiff_initialised = true;
    }
}

impl<V, M> OdeSolverState<V> for BdfState<V, M>
where
    V: Vector + DefaultDenseMatrix,
    M: DenseMatrix<T = V::T, V = V, C = V::C>,
{
    fn set_problem<Eqn: OdeEquations>(
        &mut self,
        ode_problem: &OdeSolverProblem<Eqn>,
    ) -> Result<(), DiffsolError> {
        let nstates = ode_problem.eqn.rhs().nstates();
        if self.diff.nrows() != nstates {
            return Err(ode_solver_error!(StateProblemMismatch));
        }
        let expected_gdiff_len = if ode_problem.integrate_out {
            ode_problem.eqn.nout()
        } else {
            0
        };
        if self.gdiff.nrows() != expected_gdiff_len {
            return Err(ode_solver_error!(StateProblemMismatch));
        }
        if !self.diff_initialised {
            self.initialise_diff_to_first_order();
        }
        if !self.gdiff_initialised {
            self.initialise_gdiff_to_first_order();
        }
        Ok(())
    }

    fn set_augmented_problem<Eqn: OdeEquations, AugmentedEqn: AugmentedOdeEquations<Eqn>>(
        &mut self,
        ode_problem: &OdeSolverProblem<Eqn>,
        augmented_eqn: &AugmentedEqn,
    ) -> Result<(), DiffsolError> {
        let nlanes = augmented_eqn.aug_context().nbatch();
        let nstates = ode_problem.eqn.rhs().nstates();
        if self.sdiff.nrows() != nstates || self.sdiff.context().nbatch() != nlanes {
            return Err(ode_solver_error!(StateProblemMismatch));
        }
        let sgdiff_size = augmented_eqn.out().map(|out| out.nout()).unwrap_or(0);
        if self.sgdiff.nrows() != sgdiff_size || self.sgdiff.context().nbatch() != nlanes {
            return Err(ode_solver_error!(StateProblemMismatch));
        }
        if !self.sdiff_initialised {
            self.initialise_sdiff_to_first_order();
        }
        if !self.sgdiff_initialised {
            self.initialise_sgdiff_to_first_order();
        }
        Ok(())
    }

    fn new_from_common(state: super::state::StateCommon<V>) -> Self {
        let StateCommon {
            y,
            dy,
            g,
            dg,
            s,
            ds,
            sg,
            dsg,
            s2,
            ds2,
            sg2,
            dsg2,
            t,
            h,
        } = state;
        let nstates = y.len();
        let ctx = y.context();
        let diff = M::zeros(nstates, MAX_ORDER + 3, ctx.clone());
        // the augmented differences carry the augmented batch count of the state they track
        let sdiff = M::zeros(s.len(), MAX_ORDER + 3, s.context().clone());
        let gdiff = M::zeros(g.len(), MAX_ORDER + 3, ctx.clone());
        let sgdiff = M::zeros(sg.len(), MAX_ORDER + 3, sg.context().clone());
        let s2diff = M::zeros(s2.len(), MAX_ORDER + 3, s2.context().clone());
        let sg2diff = M::zeros(sg2.len(), MAX_ORDER + 3, sg2.context().clone());
        Self {
            order: 1,
            diff,
            sdiff,
            gdiff,
            sgdiff,
            s2diff,
            sg2diff,
            y,
            dy,
            g,
            dg,
            s,
            ds,
            sg,
            dsg,
            s2,
            ds2,
            sg2,
            dsg2,
            t,
            h,
            diff_initialised: false,
            sdiff_initialised: false,
            gdiff_initialised: false,
            sgdiff_initialised: false,
            s2diff_initialised: false,
            sg2diff_initialised: false,
            last_step: None,
            h_init: None,
            n_equal_steps: 0,
            prev_error_norm: None,
        }
    }

    /// Builds the new state directly, rather than cloning this one only to replace every vector
    /// and matrix, and keeps the step data and the history flags.
    fn zeros_like_with_directions(&self, ndirections: usize) -> Result<Self, DiffsolError> {
        let v = |v: &V| zeros_with_directions(v, ndirections);
        let m = |m: &M| zeros_mat_with_directions(m, ndirections);
        Ok(Self {
            order: self.order,
            diff: m(&self.diff)?,
            sdiff: m(&self.sdiff)?,
            gdiff: m(&self.gdiff)?,
            sgdiff: m(&self.sgdiff)?,
            s2diff: m(&self.s2diff)?,
            sg2diff: m(&self.sg2diff)?,
            y: v(&self.y)?,
            dy: v(&self.dy)?,
            g: v(&self.g)?,
            dg: v(&self.dg)?,
            s: v(&self.s)?,
            ds: v(&self.ds)?,
            sg: v(&self.sg)?,
            dsg: v(&self.dsg)?,
            s2: v(&self.s2)?,
            ds2: v(&self.ds2)?,
            sg2: v(&self.sg2)?,
            dsg2: v(&self.dsg2)?,
            t: self.t,
            h: self.h,
            diff_initialised: self.diff_initialised,
            sdiff_initialised: self.sdiff_initialised,
            gdiff_initialised: self.gdiff_initialised,
            sgdiff_initialised: self.sgdiff_initialised,
            s2diff_initialised: self.s2diff_initialised,
            sg2diff_initialised: self.sg2diff_initialised,
            last_step: self.last_step,
            h_init: self.h_init,
            n_equal_steps: self.n_equal_steps,
            prev_error_norm: self.prev_error_norm,
        })
    }

    fn into_common(self) -> StateCommon<V> {
        StateCommon {
            y: self.y,
            dy: self.dy,
            g: self.g,
            dg: self.dg,
            s: self.s,
            ds: self.ds,
            sg: self.sg,
            dsg: self.dsg,
            s2: self.s2,
            ds2: self.ds2,
            sg2: self.sg2,
            dsg2: self.dsg2,
            t: self.t,
            h: self.h,
        }
    }

    fn as_ref(&self) -> StateRef<'_, V> {
        StateRef {
            y: &self.y,
            dy: &self.dy,
            g: &self.g,
            dg: &self.dg,
            s: &self.s,
            ds: &self.ds,
            sg: &self.sg,
            dsg: &self.dsg,
            s2: &self.s2,
            ds2: &self.ds2,
            sg2: &self.sg2,
            dsg2: &self.dsg2,
            t: self.t,
            h: self.h,
        }
    }

    fn as_mut(&mut self) -> StateRefMut<'_, V> {
        // the differences may no longer agree with the state
        self.invalidate_diffs();
        StateRefMut {
            y: &mut self.y,
            dy: &mut self.dy,
            g: &mut self.g,
            dg: &mut self.dg,
            s: &mut self.s,
            ds: &mut self.ds,
            sg: &mut self.sg,
            dsg: &mut self.dsg,
            s2: &mut self.s2,
            ds2: &mut self.ds2,
            sg2: &mut self.sg2,
            dsg2: &mut self.dsg2,
            t: &mut self.t,
            h: &mut self.h,
        }
    }
}
