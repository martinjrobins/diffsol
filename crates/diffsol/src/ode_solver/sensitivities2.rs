//! Dense output of the second-order forward sensitivities. See
//! [`Sensitivities2OdeSolverMethod`].

use crate::ode_solver::method::check_t_eval;
use crate::{
    error::DiffsolError,
    matrix::MatrixRef,
    ode_equations::{
        sens2_equations::{add_pair_hessian, PairTemps, Sens2Lanes},
        sens_equations::ParamTerm,
    },
    ode_solver::sensitivities::{dense_loop, write_channels},
    ode_solver::solution::{Solution, SolutionMode},
    ode_solver_error, AugmentedOdeEquations, AugmentedOdeSolverMethod, Bdf, Context,
    DefaultDenseMatrix, DenseMatrix, ExplicitRk, LinearSolver, MatrixCommon, NonLinearOp,
    NonLinearOpJacobian, OdeEquationsImplicitHessian, OdeSolverProblem, OdeSolverStopReason, Op,
    Sdirk, Sens2Equations, SensEquations, Vector, VectorRef, VectorViewMut,
};

/// The dense output of a solve with second-order sensitivities: the solution, the first-order
/// sensitivities (one matrix per direction), the second-order sensitivities (one matrix per
/// pair) and the reason the solve stopped.
pub type DenseSecondOrderSensitivities<V, T> = (
    <V as DefaultDenseMatrix>::M,
    Vec<<V as DefaultDenseMatrix>::M>,
    Vec<<V as DefaultDenseMatrix>::M>,
    OdeSolverStopReason<T>,
);

/// A solver of the main equations, the first-order forward sensitivities
/// ([`SensEquations`]) and the second-order forward sensitivities ([`Sens2Equations`]).
pub trait Sensitivities2OdeSolverMethod<'a, Eqn>:
    AugmentedOdeSolverMethod<'a, Eqn, SensEquations<'a, Eqn>>
where
    Eqn: OdeEquationsImplicitHessian + 'a,
{
    /// The second-order sensitivity equations of the solver.
    fn sens2_eqn(&self) -> &Sens2Equations<'a, Eqn>;

    /// Solve the ODE, the forward sensitivity equations and the second-order forward
    /// sensitivity equations (see [`Sens2Equations`]) from the current time to
    /// `t_eval[t_eval.len()-1]`, and evaluate them at the times in `t_eval`.
    ///
    /// # Returns
    /// A tuple `(ode_solution, sensitivities, second_order_sensitivities, stop_reason)`:
    /// - `ode_solution` has one column per time in `t_eval` and one row per output (or per
    ///   state if there is no output function).
    /// - `sensitivities` has one matrix of the same shape for each sensitivity direction `v_k`:
    ///   `d(out)/dp v_k`.
    /// - `second_order_sensitivities` has one matrix of the same shape for each pair `(k, l)` of
    ///   [`OdeSolverProblem::sens2_pairs`]: `d²(out)/dp² [v_k, v_l]`.
    ///
    /// If a root function is given and a root is found, and the problem has no reset operator,
    /// the solve stops at the root, and the last column (the stop column) holds the values at the
    /// root time `τ` (which may not be in `t_eval`). The stop time changes with the parameters,
    /// and the first- and second-order sensitivities in the stop column include this change: they
    /// are the derivatives of the output `u(y(τ(p)), p, τ(p))`. If the problem has a reset operator, the reset is applied with
    /// [`crate::OdeSolverMethod::apply_reset_with_sens2`] and the solve continues to the last
    /// time in `t_eval`: values in `t_eval` at the root time (see
    /// [`crate::OdeSolverMethod::solve_dense`]) are the values after the reset.
    fn solve_dense_second_order_sensitivities(
        &mut self,
        t_eval: &[Eqn::T],
    ) -> Result<DenseSecondOrderSensitivities<Eqn::V, Eqn::T>, DiffsolError>
    where
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        if t_eval.is_empty() {
            return Err(ode_solver_error!(InvalidTEval));
        }
        check_t_eval(self, t_eval)?;
        let problem = self.problem();
        let sens_eqn = self.augmented_eqn().unwrap();
        let lanes = self.sens2_eqn().lanes();
        let nrows = problem
            .eqn
            .out()
            .map(|out| out.nout())
            .unwrap_or_else(|| problem.eqn.rhs().nout());
        let ctx = problem.context().clone();
        let mut ret = ctx.dense_mat_zeros::<Eqn::V>(nrows, t_eval.len());
        let mut ret_sens =
            vec![ctx.dense_mat_zeros::<Eqn::V>(nrows, t_eval.len()); lanes.ndirections()];
        let mut ret_sens2 =
            vec![ctx.dense_mat_zeros::<Eqn::V>(nrows, t_eval.len()); lanes.npairs()];
        let mut out = Sens2Writer::new(problem, sens_eqn, lanes);
        let reset = problem
            .eqn
            .reset()
            .is_some()
            .then_some(|solver: &mut Self, root_idx| solver.apply_reset_with_sens2(root_idx));
        let nstates = problem.eqn.rhs().nstates();
        let mut y = Eqn::V::zeros(nstates, ctx);
        let mut s = Eqn::V::zeros(nstates, sens_eqn.aug_context().clone());
        let (stop_reason, col) = dense_write_loop(
            self,
            t_eval,
            0,
            false,
            &mut out,
            (&mut y, &mut s),
            (&mut ret, &mut ret_sens, &mut ret_sens2),
            reset,
        )?;

        if let OdeSolverStopReason::RootFound(_, root_idx) = stop_reason {
            if col < t_eval.len() {
                out.write_stop::<Self::LS>(
                    self.sens2_eqn().lanes(),
                    &self.state(),
                    root_idx,
                    col,
                    &mut ret,
                    &mut ret_sens,
                    &mut ret_sens2,
                )?;
                if col + 1 < ret.ncols() {
                    ret.resize_cols(col + 1);
                    for m in ret_sens.iter_mut().chain(ret_sens2.iter_mut()) {
                        m.resize_cols(col + 1);
                    }
                }
            }
        }
        Ok((ret, ret_sens, ret_sens2, stop_reason))
    }

    /// Continue solving the ODE and the first- and second-order forward sensitivities into an
    /// existing dense [`Solution`] (made with [`Solution::new_dense`]). The second-order
    /// sensitivities go to [`Solution::y_sens2`].
    ///
    /// This is the staged form of [Self::solve_dense_second_order_sensitivities]: it stops at
    /// each root and does not apply the reset. Use it if the equations change at a reset: apply
    /// the reset with [`crate::StateRefMut::reset_event_sens2_mass`] and
    /// [`crate::StateRefMut::apply_reset_event_with_sens2_mass`], then continue with a new solver.
    /// If the problem has no reset operator, the root is the end of the solve: call
    /// [`Solution::truncate_sens2`] to write the stop column.
    fn solve_soln_second_order_sensitivities(
        mut self,
        soln: &mut Solution<Eqn::V>,
    ) -> Result<Self, DiffsolError>
    where
        Eqn::V: DefaultDenseMatrix,
        Self: Sized,
    {
        let SolutionMode::Tevals(start_col) = soln.mode else {
            return Err(ode_solver_error!(
                Other,
                "solve_soln_second_order_sensitivities requires Solution::new_dense"
            ));
        };
        let at_root = soln.stopped_at(self.state().t);
        let problem = self.problem();
        let sens_eqn = self.augmented_eqn().unwrap();
        let lanes = self.sens2_eqn().lanes();
        let ctx = problem.context().clone();
        let nstates = problem.eqn.rhs().nstates();
        let nout = problem.eqn.out().map(|out| out.nout()).unwrap_or(0);
        let nrows = problem.eqn.out().map_or(nstates, |out| out.nout());
        soln.ensure_sens_allocation(&ctx, sens_eqn.aug_context(), nrows, nout, nstates)?;
        soln.ensure_sens2_allocation(&ctx, lanes.npairs(), nrows)?;
        let mut out = Sens2Writer::new(problem, sens_eqn, lanes);

        let (stop_reason, col) = dense_write_loop(
            &mut self,
            &soln.ts,
            start_col,
            at_root,
            &mut out,
            (&mut soln.tmp_nstates, &mut soln.tmp_nsens),
            (&mut soln.ys, &mut soln.y_sens, &mut soln.y_sens2),
            None::<fn(&mut Self, usize) -> Result<(), DiffsolError>>,
        )?;
        soln.stop_reason = Some(stop_reason);
        soln.mode = SolutionMode::Tevals(col);
        Ok(self)
    }
}

/// The dense matrices of the solution, the first-order and the second-order sensitivities.
type DenseOutputs<'m, V> = (
    &'m mut <V as DefaultDenseMatrix>::M,
    &'m mut [<V as DefaultDenseMatrix>::M],
    &'m mut [<V as DefaultDenseMatrix>::M],
);

/// Run [dense_loop] from column `start_col`, and write each column with `out`. `y` and `s` are
/// temporaries for the state and the first-order sensitivities.
#[allow(clippy::too_many_arguments)]
fn dense_write_loop<'a, Eqn, S>(
    solver: &mut S,
    t_eval: &[Eqn::T],
    start_col: usize,
    at_root: bool,
    out: &mut Sens2Writer<'_, Eqn>,
    (y, s): (&mut Eqn::V, &mut Eqn::V),
    (ret, ret_sens, ret_sens2): DenseOutputs<'_, Eqn::V>,
    reset: Option<impl FnMut(&mut S, usize) -> Result<(), DiffsolError>>,
) -> Result<(OdeSolverStopReason<Eqn::T>, usize), DiffsolError>
where
    Eqn: OdeEquationsImplicitHessian + 'a,
    Eqn::V: DefaultDenseMatrix,
    S: Sensitivities2OdeSolverMethod<'a, Eqn>,
{
    let mut w = solver.sens2_eqn().lanes().zeros(y.len());
    let write = |solver: &S, t, col| {
        solver.interpolate_inplace(t, y)?;
        solver.interpolate_sens_inplace(t, s)?;
        solver.interpolate_sens2_inplace(t, &mut w)?;
        let lanes = solver.sens2_eqn().lanes();
        out.write(lanes, (&*y, &*s, &w), t, col, ret, ret_sens, ret_sens2);
        Ok(())
    };
    dense_loop(solver, t_eval, start_col, at_root, |_, _| (), write, reset)
}

/// Writes the solution and its first- and second-order sensitivities, or those of the output
/// function, into the columns of dense matrices.
pub(crate) struct Sens2Writer<'p, Eqn>
where
    Eqn: OdeEquationsImplicitHessian,
{
    pub(crate) problem: &'p OdeSolverProblem<Eqn>,
    /// the parameter term `g_p v_k` of the output function
    pub(crate) out_sens: ParamTerm<'p, Eqn::M>,
    /// one output, at the problem's batch count
    pub(crate) tmp_nout: Eqn::V,
    /// one state, at the problem's batch count
    tmp_nstates: Eqn::V,
    /// one output per (batch, first-order direction)
    pub(crate) tmp_sens_out: Eqn::V,
    /// one output per (batch, pair)
    pub(crate) tmp_pair_out: Eqn::V,
    tmp_pairs: PairTemps<Eqn::V>,
}

impl<'p, Eqn> Sens2Writer<'p, Eqn>
where
    Eqn: OdeEquationsImplicitHessian,
{
    pub(crate) fn new(
        problem: &'p OdeSolverProblem<Eqn>,
        sens_eqn: &SensEquations<'_, Eqn>,
        lanes: &Sens2Lanes<Eqn::V>,
    ) -> Self {
        let ctx = problem.context().clone();
        let nstates = problem.eqn.rhs().nstates();
        let nout = problem.eqn.out().map(|out| out.nout()).unwrap_or(0);
        Self {
            problem,
            out_sens: ParamTerm::for_out(problem),
            tmp_nout: Eqn::V::zeros(nout, ctx.clone()),
            tmp_nstates: Eqn::V::zeros(nstates, ctx),
            tmp_sens_out: Eqn::V::zeros(nout, sens_eqn.aug_context().clone()),
            tmp_pair_out: lanes.zeros(nout),
            tmp_pairs: PairTemps::new(lanes, nstates, nout),
        }
    }

    /// Write column `col` from the state `y`, the first-order sensitivities `s` and the
    /// second-order sensitivities `w` at time `t`.
    #[allow(clippy::too_many_arguments)]
    fn write(
        &mut self,
        lanes: &Sens2Lanes<Eqn::V>,
        (y, s, w): (&Eqn::V, &Eqn::V, &Eqn::V),
        t: Eqn::T,
        col: usize,
        ret: &mut <Eqn::V as DefaultDenseMatrix>::M,
        ret_sens: &mut [<Eqn::V as DefaultDenseMatrix>::M],
        ret_sens2: &mut [<Eqn::V as DefaultDenseMatrix>::M],
    ) where
        Eqn::V: DefaultDenseMatrix,
    {
        let (s, w, tmp) = match self.problem.eqn.out() {
            Some(out) => {
                out.call_inplace(y, t, &mut self.tmp_nout);
                ret.column_mut(col).copy_from(&self.tmp_nout);
                // g_y s_k + g_p v_k
                out.jac_mul_inplace(y, t, s, &mut self.tmp_sens_out);
                self.out_sens.update(&out, y, t);
                self.out_sens.add_to(&mut self.tmp_sens_out);
                // g_y w + D²g[(s_k, v_k), (s_l, v_l)]
                out.jac_mul_inplace(y, t, w, &mut self.tmp_pair_out);
                add_pair_hessian(
                    &out,
                    lanes,
                    y,
                    t,
                    s,
                    &mut self.tmp_pair_out,
                    &mut self.tmp_pairs,
                );
                (&self.tmp_sens_out, &self.tmp_pair_out, &mut self.tmp_nout)
            }
            None => {
                ret.column_mut(col).copy_from(y);
                (s, w, &mut self.tmp_nstates)
            }
        };
        for (src, ret) in [(s, ret_sens), (w, ret_sens2)] {
            write_channels(src, col, ret, tmp);
        }
    }
}

impl<'a, M, Eqn, LS> Sensitivities2OdeSolverMethod<'a, Eqn>
    for Bdf<'a, Eqn, LS, M, SensEquations<'a, Eqn>, Sens2Equations<'a, Eqn>>
where
    Eqn: OdeEquationsImplicitHessian + 'a,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
    LS: LinearSolver<Eqn::M>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T>,
{
    fn sens2_eqn(&self) -> &Sens2Equations<'a, Eqn> {
        self.augmented2_eqn()
            .expect("a second-order sensitivity solver has second augmented equations")
    }
}

impl<'a, M, Eqn, LS> Sensitivities2OdeSolverMethod<'a, Eqn>
    for Sdirk<'a, Eqn, LS, M, SensEquations<'a, Eqn>, Sens2Equations<'a, Eqn>>
where
    Eqn: OdeEquationsImplicitHessian + 'a,
    M: DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    LS: LinearSolver<Eqn::M>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    fn sens2_eqn(&self) -> &Sens2Equations<'a, Eqn> {
        self.augmented2_eqn()
            .expect("a second-order sensitivity solver has second augmented equations")
    }
}

impl<'a, Eqn, M> Sensitivities2OdeSolverMethod<'a, Eqn>
    for ExplicitRk<'a, Eqn, M, SensEquations<'a, Eqn>, Sens2Equations<'a, Eqn>>
where
    Eqn: OdeEquationsImplicitHessian + 'a,
    M: DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    Eqn::V: DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
{
    fn sens2_eqn(&self) -> &Sens2Equations<'a, Eqn> {
        self.augmented2_eqn()
            .expect("a second-order sensitivity solver has second augmented equations")
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        ode_equations::test_models::{
            ad_test_model::ad_test_problem,
            hessian_models::{model_problem, LogisticRoot},
        },
        DefaultDenseMatrix, DefaultSolver, Matrix, NalgebraMat, Vector,
    };

    type M = NalgebraMat<f64>;

    /// A grazing root (`r_y f + r_t = 0`) at a stop is an error.
    #[test]
    fn grazing_stop_is_an_error() {
        type Ls = <M as DefaultSolver>::LS;
        let problem = model_problem::<LogisticRoot, M>(&[2.0, 2.0, 1.0], 1e-8, 1e-8);
        let mut state = problem.bdf_state_sens2::<Ls>().unwrap();
        // at y = 0: f = 0 and r_t = -r y / 10 = 0
        crate::OdeSolverState::as_mut(&mut state).y.fill(0.0);
        crate::OdeSolverState::as_mut(&mut state).dy.fill(0.0);
        let sens_eqn = crate::SensEquations::new(&problem).unwrap();
        let sens2_eqn = crate::Sens2Equations::new(&problem).unwrap();
        let mut out = super::Sens2Writer::new(&problem, &sens_eqn, sens2_eqn.lanes());
        type Dense = <<M as crate::MatrixCommon>::V as DefaultDenseMatrix>::M;
        let zeros = || Dense::zeros(1, 1, *problem.context());
        let err = out
            .write_stop::<Ls>(
                sens2_eqn.lanes(),
                &crate::OdeSolverState::as_ref(&state),
                0,
                0,
                &mut zeros(),
                &mut vec![zeros(); 3],
                &mut vec![zeros(); 6],
            )
            .unwrap_err();
        assert!(err.to_string().contains("zero"), "{err}");
    }

    /// The second-order sensitivities need first augmented equations that integrate the main
    /// equations, which the adjoint equations do not.
    #[test]
    fn sens2_after_adjoint_is_an_error() {
        use crate::OdeSolverMethod;
        type Ls = <M as DefaultSolver>::LS;
        let problem = ad_test_problem::<M>([1.0, 2.0, 0.5], false, 1e-6);
        let mut solver = problem.bdf::<Ls>().unwrap();
        let (checkpointer, _, _) = solver.solve_dense_with_checkpointing(&[1.0], None).unwrap();
        // one adjoint channel per parameter, so the state of the first augmented equations has
        // the right shape
        let adjoint_eqn = problem
            .adjoint_equations(checkpointer, Some(solver), Some(3))
            .unwrap();
        let sens2 = crate::Sens2Equations::new(&problem).unwrap();
        let state = problem.bdf_state_sens2::<Ls>().unwrap();
        let err = crate::Bdf::new_augmented2(state, &problem, adjoint_eqn, sens2, Ls::default())
            .err()
            .expect("the solver must not accept the adjoint equations");
        assert!(
            err.to_string().contains("first augmented equations"),
            "{err}"
        );
    }
}
