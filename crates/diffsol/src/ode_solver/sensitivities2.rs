//! Dense output of the second-order forward sensitivities. See
//! [`Sensitivities2OdeSolverMethod`].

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
    DefaultDenseMatrix, DefaultSolver, DenseMatrix, ExplicitRk, LinearSolver, MatrixCommon,
    NonLinearOp, NonLinearOpJacobian, OdeEquationsImplicitHessian, OdeSolverProblem,
    OdeSolverStopReason, Op, Sdirk, Sens2Equations, SensEquations, Vector, VectorRef,
    VectorViewMut,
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
    /// time in `t_eval`: values in `t_eval` exactly at the root time are the values before the
    /// reset.
    fn solve_dense_second_order_sensitivities(
        &mut self,
        t_eval: &[Eqn::T],
    ) -> Result<DenseSecondOrderSensitivities<Eqn::V, Eqn::T>, DiffsolError>
    where
        Eqn::V: DefaultDenseMatrix,
        Eqn::M: DefaultSolver,
        Self: Sized,
    {
        let t0 = self.state().t;
        if t_eval.is_empty() || t_eval.windows(2).any(|w| w[0] > w[1]) || t_eval[0] < t0 {
            return Err(ode_solver_error!(InvalidTEval));
        }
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
            &mut out,
            (&mut y, &mut s),
            (&mut ret, &mut ret_sens, &mut ret_sens2),
            reset,
        )?;

        if let OdeSolverStopReason::RootFound(_, root_idx) = stop_reason {
            if col < t_eval.len() {
                out.write_stop::<<Eqn::M as DefaultSolver>::LS>(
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
fn dense_write_loop<'a, Eqn, S>(
    solver: &mut S,
    t_eval: &[Eqn::T],
    start_col: usize,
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
    dense_loop(solver, t_eval, start_col, |_, _| Ok(()), write, reset)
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
        matrix::MatrixRef,
        ode_equations::test_models::{
            ad_test_model::ad_test_problem,
            hessian_models::{
                model_problem, model_problem_batched, HessModel, Logistic, LogisticDaeReset,
                LogisticReset, LogisticResetFd, LogisticResetMass, LogisticRoot, ModelEqn, NoReset,
                Robertson,
            },
        },
        Context, DefaultDenseMatrix, DefaultSolver, DenseMatrix, FaerMat, Matrix, MatrixCommon,
        NalgebraMat, OdeBuilder, OdeEquations, OdeEquationsImplicitHessian, OdeSolverMethod,
        OdeSolverProblem, OdeSolverState, Sensitivities2OdeSolverMethod,
        SensitivitiesOdeSolverMethod, Tableau, Vector, VectorRef, VectorView,
    };

    type M = NalgebraMat<f64>;

    /// The columns of a dense matrix: `[time][row]`
    type Cols = Vec<Vec<f64>>;

    fn cols<D: DenseMatrix<T = f64>>(m: &D) -> Cols {
        (0..m.ncols())
            .map(|i| m.column(i).into_owned().clone_as_vec())
            .collect()
    }

    /// The result of a solve: the solution, the first-order sensitivities `[direction]` and the
    /// second-order sensitivities `[pair]`, and the number of steps.
    struct Solve2 {
        ys: Cols,
        sens: Vec<Cols>,
        sens2: Vec<Cols>,
        nsteps: usize,
    }

    fn solve2<'a, Eqn, S>(mut solver: S, t_eval: &[f64]) -> Solve2
    where
        Eqn: OdeEquationsImplicitHessian<T = f64> + 'a,
        Eqn::M: DefaultSolver,
        Eqn::V: DefaultDenseMatrix<T = f64>,
        S: Sensitivities2OdeSolverMethod<'a, Eqn>,
    {
        let (ys, sens, sens2, _) = solver
            .solve_dense_second_order_sensitivities(t_eval)
            .unwrap();
        Solve2 {
            ys: cols(&ys),
            sens: sens.iter().map(cols).collect(),
            sens2: sens2.iter().map(cols).collect(),
            nsteps: solver.get_statistics().number_of_steps,
        }
    }

    /// The second-order sensitivities of every solver (the explicit one only with no mass
    /// matrix).
    fn solve_all<Eqn>(
        problem: &OdeSolverProblem<Eqn>,
        t_eval: &[f64],
    ) -> Vec<(&'static str, Solve2)>
    where
        Eqn: OdeEquationsImplicitHessian<T = f64>,
        Eqn::M: DefaultSolver,
        Eqn::V: DefaultDenseMatrix<T = f64, C = Eqn::C>,
        for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
        for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
    {
        type Ls<Eqn> = <<Eqn as crate::Op>::M as DefaultSolver>::LS;
        let mut ret = vec![
            (
                "bdf",
                solve2(problem.bdf_sens2::<Ls<Eqn>>().unwrap(), t_eval),
            ),
            (
                "tr_bdf2",
                solve2(problem.tr_bdf2_sens2::<Ls<Eqn>>().unwrap(), t_eval),
            ),
            (
                "esdirk34",
                solve2(problem.esdirk34_sens2::<Ls<Eqn>>().unwrap(), t_eval),
            ),
        ];
        if problem.eqn.mass().is_none() {
            ret.push(("tsit45", solve2(problem.tsit45_sens2().unwrap(), t_eval)));
        }
        ret
    }

    /// Check that `actual` is `expected` to `rtol` of the largest value of `expected`.
    fn assert_close(name: &str, actual: &Cols, expected: &Cols, rtol: f64) {
        let size = expected
            .iter()
            .flatten()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        assert_eq!(actual.len(), expected.len(), "{name}");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            for (j, (a, e)) in a.iter().zip(e).enumerate() {
                assert!(
                    (a - e).abs() <= rtol * size + 1e-12,
                    "{name}: time {i}, row {j}: {a} != {e} (size {size})"
                );
            }
        }
    }

    /// The output `g = y^2` of the logistic model in closed form, with its first and second
    /// derivatives wrt the parameters from central differences.
    fn logistic_reference(p: &[f64], t_eval: &[f64]) -> (Cols, Vec<Cols>, Vec<Cols>) {
        let g = |p: &[f64], t: f64| Logistic::solution(p, t).powi(2);
        let shift = |p: &[f64], d: &[(usize, f64)]| {
            let mut p = p.to_vec();
            for &(i, h) in d {
                p[i] += h;
            }
            p
        };
        let at = |f: &dyn Fn(f64) -> f64| t_eval.iter().map(|&t| vec![f(t)]).collect::<Cols>();
        let ys = at(&|t| g(p, t));
        let h = 1e-5;
        let sens = (0..3)
            .map(|k| {
                at(&|t| (g(&shift(p, &[(k, h)]), t) - g(&shift(p, &[(k, -h)]), t)) / (2.0 * h))
            })
            .collect();
        let h = 1e-4;
        let pairs: Vec<_> = (0..3).flat_map(|k| (k..3).map(move |l| (k, l))).collect();
        let sens2 = pairs
            .iter()
            .map(|&(k, l)| {
                at(&|t| {
                    let gs = |a: f64, b: f64| g(&shift(p, &[(k, a), (l, b)]), t);
                    (gs(h, h) - gs(h, -h) - gs(-h, h) + gs(-h, -h)) / (4.0 * h * h)
                })
            })
            .collect();
        (ys, sens, sens2)
    }

    fn check_logistic<Mat>()
    where
        Mat: Matrix<T = f64> + DefaultSolver,
        Mat::V: DefaultDenseMatrix<T = f64, C = Mat::C>,
        for<'b> &'b Mat::V: VectorRef<Mat::V>,
        for<'b> &'b Mat: MatrixRef<Mat>,
    {
        let p = [1.0, 2.0, 0.3];
        let t_eval = [0.0, 1.0, 3.0, 6.0];
        let problem = model_problem::<Logistic, Mat>(&p, 1e-10, 1e-10);
        let (ys, sens, sens2) = logistic_reference(&p, &t_eval);
        for (name, s) in solve_all(&problem, &t_eval) {
            assert_close(name, &s.ys, &ys, 1e-6);
            assert_eq!(s.sens.len(), 3);
            assert_eq!(s.sens2.len(), 6);
            for (a, e) in s.sens.iter().zip(&sens) {
                assert_close(name, a, e, 1e-5);
            }
            for (a, e) in s.sens2.iter().zip(&sens2) {
                assert_close(name, a, e, 1e-5);
            }
        }
    }

    #[test]
    fn logistic_matches_closed_form() {
        check_logistic::<NalgebraMat<f64>>();
        check_logistic::<FaerMat<f64>>();
    }

    /// The pairs `(0, 1)` and `(1, 0)` give the same second-order sensitivity.
    #[test]
    fn symmetric_pairs() {
        let mut problem = model_problem::<Logistic, M>(&[1.0, 2.0, 0.3], 1e-10, 1e-10);
        problem.sens_pairs = Some(vec![(0, 1), (1, 0), (2, 1), (1, 2)]);
        for (name, s) in solve_all(&problem, &[0.5, 2.0, 5.0]) {
            assert_eq!(s.sens2.len(), 4);
            assert_close(name, &s.sens2[0], &s.sens2[1], 1e-12);
            assert_close(name, &s.sens2[2], &s.sens2[3], 1e-12);
        }
    }

    /// Set the seed of `problem` to the directions `p_k e_k`, so that each direction is a relative
    /// change of one parameter.
    fn set_relative_seed<D: HessModel>(problem: &mut OdeSolverProblem<ModelEqn<D, M>>, p: &[f64]) {
        let seed = relative_directions(p).concat();
        let ctx = problem.context().clone_with_nbatch(p.len()).unwrap();
        problem.sens_seed = Some(<M as crate::MatrixCommon>::V::from_vec(seed, ctx));
    }

    /// The first-order sensitivities from BDF, `[direction][time][row]`.
    fn bdf_sens<Eqn>(problem: &OdeSolverProblem<Eqn>, t_eval: &[f64]) -> Vec<Cols>
    where
        Eqn: OdeEquationsImplicitHessian<
            T = f64,
            M = M,
            V = <M as crate::MatrixCommon>::V,
            C = <M as crate::MatrixCommon>::C,
        >,
    {
        let mut solver = problem.bdf_sens::<<M as DefaultSolver>::LS>().unwrap();
        let (_, sens, _) = solver.solve_dense_sensitivities(t_eval).unwrap();
        sens.iter().map(cols).collect()
    }

    /// Check the second-order sensitivities from BDF against central differences of the
    /// first-order sensitivities: `w_kl = (s_k(p + h dp_l) - s_k(p - h dp_l)) / 2h`, where
    /// `dp_l` is the direction `l` (with the seed `seed` held fixed) or `e_l` without a seed.
    fn check_against_fd<Eqn>(
        name: &str,
        make: impl Fn(&[f64]) -> OdeSolverProblem<Eqn>,
        p: &[f64],
        directions: &[Vec<f64>],
        t_eval: &[f64],
        steps: &[f64],
        rtol: f64,
    ) where
        Eqn: OdeEquationsImplicitHessian<
            T = f64,
            M = M,
            V = <M as crate::MatrixCommon>::V,
            C = <M as crate::MatrixCommon>::C,
        >,
    {
        let problem = make(p);
        let s = solve2(
            problem.bdf_sens2::<<M as DefaultSolver>::LS>().unwrap(),
            t_eval,
        );
        let base = bdf_sens(&problem, t_eval);
        for (j, sens) in s.sens.iter().enumerate() {
            assert_close(&format!("{name}: sens {j}"), sens, &base[j], 1e-8);
        }
        let pairs = problem.sens2_pairs();
        assert_eq!(pairs.len(), s.sens2.len());
        let fd = fd_sens2(|q| bdf_sens(&make(q), t_eval), p, directions, steps, &pairs);
        for ((pair, w), fd) in pairs.iter().zip(&s.sens2).zip(&fd) {
            assert_close(&format!("{name}: pair {pair:?}"), w, fd, rtol);
        }
    }

    /// The second-order sensitivities of `pairs` from central differences of the first-order
    /// sensitivities `first_order(p)`: `w_kl = (s_k(p + h dp_l) - s_k(p - h dp_l)) / 2h`, with the
    /// step `h = steps[l]` along the direction `dp_l = directions[l]`.
    fn fd_sens2(
        first_order: impl Fn(&[f64]) -> Vec<Cols>,
        p: &[f64],
        directions: &[Vec<f64>],
        steps: &[f64],
        pairs: &[(usize, usize)],
    ) -> Vec<Cols> {
        let shifted: Vec<_> = directions
            .iter()
            .zip(steps)
            .map(|(dir, &h)| {
                let at = |e: f64| {
                    let p: Vec<f64> = p.iter().zip(dir).map(|(p, d)| p + e * d).collect();
                    first_order(&p)
                };
                (at(h), at(-h))
            })
            .collect();
        pairs
            .iter()
            .map(|&(k, l)| {
                let ((sp, sm), h) = (&shifted[l], steps[l]);
                sp[k]
                    .iter()
                    .zip(&sm[k])
                    .map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b) / (2.0 * h)).collect())
                    .collect()
            })
            .collect()
    }

    /// The parameters of the reset models: the resets are at t ≈ 0.605, 1.222, 1.827 and 2.438.
    const RESET_P: [f64; 3] = [2.0, 2.0, 1.0];
    /// Times between the resets, far enough from them for the central differences in `p`.
    const RESET_T_EVAL: [f64; 4] = [0.3, 0.9, 1.5, 2.1];

    /// The directions `p_k e_k` of [set_relative_seed].
    fn relative_directions(p: &[f64]) -> Vec<Vec<f64>> {
        unit_directions(p.len())
            .into_iter()
            .zip(p)
            .map(|(d, p)| d.iter().map(|d| d * p).collect())
            .collect()
    }

    /// Check the second-order sensitivities of all solvers through several resets against
    /// central differences of the first-order sensitivities (which already go through the
    /// resets).
    fn check_reset_model<D: HessModel>(name: &str, rtol: f64) {
        let p = RESET_P;
        let make_tol = |q: &[f64], tol: f64| {
            let mut problem = model_problem::<D, M>(q, tol, tol);
            set_relative_seed(&mut problem, &p);
            problem
        };
        let problem = make_tol(&p, 1e-10);
        let pairs = problem.sens2_pairs();
        // the central differences through the resets need tighter tolerances
        let fd = fd_sens2(
            |q| bdf_sens(&make_tol(q, 1e-12), &RESET_T_EVAL),
            &p,
            &relative_directions(&p),
            &[1e-5; 3],
            &pairs,
        );
        let base = bdf_sens(&problem, &RESET_T_EVAL);
        for (solver, s) in solve_all(&problem, &RESET_T_EVAL) {
            for (j, sens) in s.sens.iter().enumerate() {
                assert_close(&format!("{name} {solver}: sens {j}"), sens, &base[j], 1e-4);
            }
            assert_eq!(s.sens2.len(), pairs.len());
            for ((pair, w), fd) in pairs.iter().zip(&s.sens2).zip(&fd) {
                assert_close(&format!("{name} {solver}: pair {pair:?}"), w, fd, rtol);
            }
        }
    }

    #[test]
    fn logistic_reset_matches_finite_differences() {
        check_reset_model::<LogisticReset>("logistic reset", 1e-4);
    }

    /// The finite-difference defaults of the time-mixed second derivatives of the root and the
    /// reset give the same result, within their accuracy.
    #[test]
    fn logistic_reset_with_fd_time_terms_matches_finite_differences() {
        check_reset_model::<LogisticResetFd>("logistic reset fd", 1e-4);
    }

    #[test]
    fn dae_reset_matches_finite_differences() {
        check_reset_model::<LogisticDaeReset>("dae reset", 1e-4);
    }

    /// The pairs `(k, l)` and `(l, k)` give the same second-order sensitivity through resets.
    #[test]
    fn symmetric_pairs_through_resets() {
        let mut problem = model_problem::<LogisticReset, M>(&RESET_P, 1e-10, 1e-10);
        set_relative_seed(&mut problem, &RESET_P);
        problem.sens_pairs = Some(vec![(0, 1), (1, 0), (2, 1), (1, 2)]);
        for (name, s) in solve_all(&problem, &RESET_T_EVAL) {
            assert_close(name, &s.sens2[0], &s.sens2[1], 1e-9);
            assert_close(name, &s.sens2[2], &s.sens2[3], 1e-9);
        }
    }

    /// Two batches with different seeds give the results of two solves with one batch each.
    #[test]
    fn batched_reset_with_seed() {
        check_batched_with_seed::<LogisticReset>(&RESET_T_EVAL);
    }

    /// As [batched_reset_with_seed], for a solve that stops at the root.
    #[test]
    fn batched_stop_with_seed() {
        check_batched_with_seed::<LogisticRoot>(&STOP_T_EVAL);
    }

    fn check_batched_with_seed<D: HessModel>(t_eval: &[f64]) {
        // two directions for each of two batches: `[batch][direction][param]`
        let seed = [
            [[2.0, 0.0, 0.5], [0.0, 2.0, -1.0]],
            [[0.3, 0.1, 0.0], [-1.0, 0.0, 1.0]],
        ];
        let pairs = vec![(0, 0), (0, 1), (1, 1)];
        let batched = {
            let mut problem = model_problem_batched::<D, M>(&RESET_P, 1e-10, 1e-10, 2);
            let ctx = problem.context().clone_with_nbatch(4).unwrap();
            problem.sens_seed = Some(<M as crate::MatrixCommon>::V::from_vec(
                seed.as_flattened().as_flattened().to_vec(),
                ctx,
            ));
            problem.sens_pairs = Some(pairs.clone());
            solve_all(&problem, t_eval)
        };
        let single: Vec<_> = seed
            .iter()
            .map(|seed| {
                let mut problem = model_problem::<D, M>(&RESET_P, 1e-10, 1e-10);
                let ctx = problem.context().clone_with_nbatch(2).unwrap();
                problem.sens_seed = Some(<M as crate::MatrixCommon>::V::from_vec(
                    seed.as_flattened().to_vec(),
                    ctx,
                ));
                problem.sens_pairs = Some(pairs.clone());
                solve_all(&problem, t_eval)
            })
            .collect();
        for (i, (name, s)) in batched.iter().enumerate() {
            for (b, single) in single.iter().enumerate() {
                let one = &single[i].1;
                // one row (the output) per batch
                let lane = |m: &Cols| m.iter().map(|c| vec![c[b]]).collect::<Cols>();
                for (w, w1) in s.sens2.iter().zip(&one.sens2) {
                    assert_close(&format!("{name}: batch {b}"), &lane(w), w1, 1e-6);
                }
            }
        }
    }

    /// The first-order reset does not change the second-order sensitivities, so it is an error
    /// on a solver of the second-order sensitivities.
    #[test]
    fn first_order_reset_on_sens2_solver_is_an_error() {
        type Ls = <M as DefaultSolver>::LS;
        let problem = model_problem::<LogisticReset, M>(&RESET_P, 1e-8, 1e-8);
        fn check<'a, Eqn: OdeEquationsImplicitHessian<T = f64> + 'a>(
            mut solver: impl crate::OdeSolverMethod<'a, Eqn>,
        ) {
            solver.set_stop_time(1.0).unwrap();
            let root_idx = loop {
                if let crate::OdeSolverStopReason::RootFound(t, idx) = solver.step().unwrap() {
                    solver.state_mut_back(t).unwrap();
                    break idx;
                }
            };
            let err = solver.apply_reset_with_sens(root_idx).unwrap_err();
            assert!(err.to_string().contains("apply_reset_with_sens2"), "{err}");
            solver.apply_reset_with_sens2(root_idx).unwrap();
        }
        check(problem.bdf_sens2::<Ls>().unwrap());
        check(problem.tr_bdf2_sens2::<Ls>().unwrap());
        check(problem.tsit45_sens2().unwrap());
    }

    /// A grazing root (`r_y f + r_t = 0`) is an error, as for the first-order jump.
    #[test]
    fn grazing_root_is_an_error() {
        type Ls = <M as DefaultSolver>::LS;
        let problem = model_problem::<LogisticReset, M>(&RESET_P, 1e-8, 1e-8);
        let mut solver = problem.bdf_sens2::<Ls>().unwrap();
        // at y = 0 and t = 0: f = 0 and r_t = -r y / 10 = 0
        {
            let state = solver.state_mut();
            state.y.fill(0.0);
            state.dy.fill(0.0);
        }
        let err = solver.apply_reset_with_sens2(0).unwrap_err();
        assert!(err.to_string().contains("zero"), "{err}");
    }

    /// Times for a solve that stops at the root (`τ ≈ 0.605` with [RESET_P]): the last time is
    /// after the root, so it is the stop column.
    const STOP_T_EVAL: [f64; 3] = [0.2, 0.4, 2.0];

    /// A solve that stops at a root: check the first-order sensitivities against those of
    /// `solve_dense_sensitivities`, and the second-order ones against central differences of them.
    /// Both include the change of the stop time in the stop column. The differences use ESDIRK34,
    /// because the steps of BDF are not smooth in the parameters.
    fn check_stop_model<D: HessModel>(name: &str, rtol: f64) {
        type Ls = <M as DefaultSolver>::LS;
        let p = RESET_P;
        let first_order = |q: &[f64]| -> Vec<Cols> {
            let mut problem = model_problem::<NoReset<D>, M>(q, 1e-12, 1e-12);
            set_relative_seed(&mut problem, &p);
            let mut solver = problem.esdirk34_sens::<Ls>().unwrap();
            let (_, sens, stop) = solver.solve_dense_sensitivities(&STOP_T_EVAL).unwrap();
            assert!(matches!(stop, crate::OdeSolverStopReason::RootFound(_, _)));
            sens.iter().map(cols).collect()
        };
        let mut problem = model_problem::<NoReset<D>, M>(&p, 1e-10, 1e-10);
        set_relative_seed(&mut problem, &p);
        let base = first_order(&p);
        let pairs = problem.sens2_pairs();
        let fd = fd_sens2(
            first_order,
            &p,
            &relative_directions(&p),
            &[1e-4; 3],
            &pairs,
        );
        for (solver, s) in solve_all(&problem, &STOP_T_EVAL) {
            assert_eq!(s.ys.len(), STOP_T_EVAL.len());
            for (j, sens) in s.sens.iter().enumerate() {
                assert_close(&format!("{name} {solver}: sens {j}"), sens, &base[j], 1e-6);
            }
            // compare each time on its own, with the values of all the pairs: some of them are 0
            // at the stop
            for i in 0..STOP_T_EVAL.len() {
                let w: Cols = s.sens2.iter().map(|w| w[i].clone()).collect();
                let fd: Cols = fd.iter().map(|w| w[i].clone()).collect();
                assert_close(&format!("{name} {solver}: column {i}, pair"), &w, &fd, rtol);
            }
        }
    }

    #[test]
    fn stop_matches_finite_differences() {
        check_stop_model::<LogisticReset>("stop", 1e-4);
        check_stop_model::<LogisticResetFd>("stop fd", 1e-4);
    }

    #[test]
    fn stop_with_mass_matches_finite_differences() {
        check_stop_model::<LogisticResetMass>("stop mass", 1e-4);
        check_stop_model::<LogisticDaeReset>("stop dae", 1e-4);
    }

    /// The pairs `(k, l)` and `(l, k)` give the same values at a stop.
    #[test]
    fn symmetric_pairs_at_stop() {
        let mut problem = model_problem::<LogisticRoot, M>(&RESET_P, 1e-10, 1e-10);
        problem.sens_pairs = Some(vec![(0, 1), (1, 0), (2, 1), (1, 2)]);
        for (name, s) in solve_all(&problem, &STOP_T_EVAL) {
            assert_close(name, &s.sens2[0], &s.sens2[1], 1e-9);
            assert_close(name, &s.sens2[2], &s.sens2[3], 1e-9);
        }
    }

    /// A time exactly at the root is the stop column.
    #[test]
    fn time_at_stop_is_stop_column() {
        type Ls = <M as DefaultSolver>::LS;
        let problem = model_problem::<LogisticRoot, M>(&RESET_P, 1e-10, 1e-10);
        let mut solver = problem.bdf_sens2::<Ls>().unwrap();
        solver
            .solve_dense_second_order_sensitivities(&STOP_T_EVAL)
            .unwrap();
        let tau = solver.state().t;
        let expected = solve2(problem.bdf_sens2::<Ls>().unwrap(), &STOP_T_EVAL);
        let s = solve2(
            problem.bdf_sens2::<Ls>().unwrap(),
            &[STOP_T_EVAL[0], STOP_T_EVAL[1], tau, STOP_T_EVAL[2]],
        );
        for (a, e) in s.sens2.iter().zip(&expected.sens2) {
            assert_close("time at the stop", a, e, 1e-6);
        }
    }

    /// A grazing root (`r_y f + r_t = 0`) at a stop is an error.
    #[test]
    fn grazing_stop_is_an_error() {
        type Ls = <M as DefaultSolver>::LS;
        let problem = model_problem::<LogisticRoot, M>(&RESET_P, 1e-8, 1e-8);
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

    fn unit_directions(n: usize) -> Vec<Vec<f64>> {
        (0..n)
            .map(|k| (0..n).map(|i| if i == k { 1.0 } else { 0.0 }).collect())
            .collect()
    }

    #[test]
    fn ad_test_model_matches_finite_differences() {
        let p = [0.04, 3e2, 1.1];
        for dae in [false, true] {
            let make = |p: &[f64]| ad_test_problem::<M>([p[0], p[1], p[2]], dae, 1e-11);
            // no seed: the directions are the unit vectors, so the step is scaled for each
            // parameter by a seed of steps
            check_against_fd(
                if dae { "dae" } else { "ode" },
                make,
                &p,
                &unit_directions(3),
                &[0.5, 2.0, 5.0],
                &[1e-4 * p[0], 1e-4 * p[1], 1e-4 * p[2]],
                1e-4,
            );
        }
    }

    #[test]
    fn robertson_matches_finite_differences() {
        let p = [0.04, 1e4, 3e7];
        let t_eval = [0.4, 4.0, 40.0, 400.0];
        // the seed is relative to the base parameters, and is held fixed when p changes
        let directions = relative_directions(&p);
        fn make<const DAE: bool>(
            p: &[f64],
            base: &[f64],
        ) -> OdeSolverProblem<ModelEqn<Robertson<DAE>, M>> {
            let mut problem = model_problem::<Robertson<DAE>, M>(p, 1e-10, 1e-14);
            set_relative_seed(&mut problem, base);
            problem
        }
        check_against_fd(
            "robertson ode",
            |q| make::<false>(q, &p),
            &p,
            &directions,
            &t_eval,
            &[1e-4; 3],
            1e-3,
        );
        check_against_fd(
            "robertson dae",
            |q| make::<true>(q, &p),
            &p,
            &directions,
            &t_eval,
            &[1e-4; 3],
            1e-3,
        );
    }

    /// The second-order sensitivities are not in error control, so a solve with them takes
    /// almost the same steps as one with the first-order sensitivities only, with and without
    /// the first-order sensitivities in error control. The steps of the explicit solver are the
    /// same. The steps of the implicit solvers can be different, because the solves of the
    /// second-order sensitivities can cause more updates of the Newton matrix.
    #[test]
    fn steps_near_first_order() {
        type Ls = <M as DefaultSolver>::LS;
        fn nsteps<'a, Eqn, S>(mut solver: S, t_eval: &[f64]) -> usize
        where
            Eqn: OdeEquationsImplicitHessian<T = f64> + 'a,
            Eqn::M: DefaultSolver,
            Eqn::V: DefaultDenseMatrix<T = f64>,
            S: SensitivitiesOdeSolverMethod<'a, Eqn>,
        {
            solver.solve_dense_sensitivities(t_eval).unwrap();
            solver.get_statistics().number_of_steps
        }
        fn check<D: HessModel>(
            mut problem: OdeSolverProblem<ModelEqn<D, M>>,
            t_eval: &[f64],
            implicit: bool,
        ) {
            for in_error_control in [false, true] {
                if in_error_control {
                    problem.sens_rtol = Some(1e-6);
                    let ctx = *problem.context();
                    problem.sens_atol = Some(<M as crate::MatrixCommon>::V::from_element(
                        D::N,
                        1e-10,
                        ctx,
                    ));
                }
                let mut pairs = vec![];
                if implicit {
                    pairs.push((
                        "bdf",
                        solve2(problem.bdf_sens2::<Ls>().unwrap(), t_eval).nsteps,
                        nsteps(problem.bdf_sens::<Ls>().unwrap(), t_eval),
                    ));
                    pairs.push((
                        "tr_bdf2",
                        solve2(problem.tr_bdf2_sens2::<Ls>().unwrap(), t_eval).nsteps,
                        nsteps(problem.tr_bdf2_sens::<Ls>().unwrap(), t_eval),
                    ));
                    pairs.push((
                        "esdirk34",
                        solve2(problem.esdirk34_sens2::<Ls>().unwrap(), t_eval).nsteps,
                        nsteps(problem.esdirk34_sens::<Ls>().unwrap(), t_eval),
                    ));
                } else {
                    pairs.push((
                        "tsit45",
                        solve2(problem.tsit45_sens2().unwrap(), t_eval).nsteps,
                        nsteps(problem.tsit45_sens().unwrap(), t_eval),
                    ));
                }
                for (name, with_w, without_w) in pairs {
                    let msg = format!(
                        "{name}, s in error control: {in_error_control}, steps {with_w} and {without_w}"
                    );
                    if implicit {
                        assert!(with_w.abs_diff(without_w) * 10 <= without_w, "{msg}");
                    } else {
                        assert_eq!(with_w, without_w, "{msg}");
                    }
                }
            }
        }
        let p = [0.04, 1e4, 3e7];
        let mut problem = model_problem::<Robertson<false>, M>(&p, 1e-6, 1e-10);
        set_relative_seed(&mut problem, &p);
        check(problem, &[0.4, 4.0, 40.0, 400.0, 4000.0], true);
        let mut problem = model_problem::<Robertson<true>, M>(&p, 1e-6, 1e-10);
        set_relative_seed(&mut problem, &p);
        check(problem, &[0.4, 4.0, 40.0, 400.0, 4000.0], true);
        let problem = model_problem::<Logistic, M>(&[1.0, 2.0, 0.3], 1e-8, 1e-8);
        check(problem, &[1.0, 5.0, 10.0], false);
    }

    #[test]
    fn invalid_problems() {
        type Ls = <M as DefaultSolver>::LS;
        let mut problem = model_problem::<Logistic, M>(&[1.0, 2.0, 0.3], 1e-6, 1e-6);
        problem.sens_pairs = Some(vec![(0, 3)]);
        assert!(problem.bdf_sens2::<Ls>().is_err());
        problem.sens_pairs = Some(vec![]);
        assert!(problem.bdf_sens2::<Ls>().is_err());
        problem.sens_pairs = None;
        problem.integrate_out = true;
        assert!(problem.bdf_sens2::<Ls>().is_err());
        problem.integrate_out = false;
        assert!(problem.bdf_sens2::<Ls>().is_ok());
        // a reset is no longer an error
        let problem = model_problem::<LogisticReset, M>(&[1.0, 2.0, 0.3], 1e-6, 1e-6);
        assert!(problem.bdf_sens2::<Ls>().is_ok());
    }

    /// A state from a second-order sensitivity constructor can start a solver of the
    /// first-order sensitivities only: the solver does not change the second-order state.
    #[test]
    fn first_order_solvers_accept_sens2_state() {
        type Ls = <M as DefaultSolver>::LS;
        let problem = model_problem::<Logistic, M>(&[1.0, 2.0, 0.3], 1e-6, 1e-6);
        fn step_and_go_back<'a, Eqn: crate::OdeEquations<T = f64> + 'a>(
            mut solver: impl crate::OdeSolverMethod<'a, Eqn>,
        ) {
            let t0 = solver.state().t;
            solver.step().unwrap();
            solver.step().unwrap();
            let t1 = solver.state().t;
            solver.state_mut_back(0.5 * (t0 + t1)).unwrap();
        }
        let state = problem.rk_state_sens2(&Tableau::<f64>::tsit45()).unwrap();
        step_and_go_back(problem.tsit45_solver_sens(state).unwrap());
        let state = problem.rk_state_sens2(&Tableau::<f64>::esdirk34()).unwrap();
        step_and_go_back(problem.esdirk34_solver_sens::<Ls>(state).unwrap());
        let state = problem.bdf_state_sens2::<Ls>().unwrap();
        step_and_go_back(problem.bdf_solver_sens::<Ls>(state).unwrap());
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

    /// Check that the staged solve into a [crate::Solution] agrees with the dense solve, and
    /// return the number of segments.
    fn check_soln<D: HessModel>(p: &[f64], t_eval: &[f64]) -> usize {
        type Ls = <M as DefaultSolver>::LS;
        let problem = model_problem::<D, M>(p, 1e-8, 1e-8);
        let (ys, sens, sens2, stop) = problem
            .bdf_sens2::<Ls>()
            .unwrap()
            .solve_dense_second_order_sensitivities(t_eval)
            .unwrap();

        let mut soln = crate::Solution::new_dense(t_eval.to_vec()).unwrap();
        let mut solver = problem.bdf_sens2::<Ls>().unwrap();
        let mut nsegments = 0;
        while !soln.is_complete() {
            solver = solver
                .solve_soln_second_order_sensitivities(&mut soln)
                .unwrap();
            nsegments += 1;
            let Some(crate::OdeSolverStopReason::RootFound(t_root, root_idx)) = soln.stop_reason
            else {
                continue;
            };
            if problem.eqn.reset().is_none() {
                assert!(matches!(stop, crate::OdeSolverStopReason::RootFound(..)));
                soln.truncate_sens2::<Ls, _, _>(&solver).unwrap();
                assert_eq!(soln.ts.last(), Some(&t_root));
                assert!(soln.is_complete());
                break;
            }
            let mut state = solver.into_state();
            let event = state
                .as_mut()
                .reset_event_sens2_mass::<Ls, _>(&problem, root_idx)
                .unwrap();
            state
                .as_mut()
                .apply_reset_event_with_sens2_mass::<Ls, _>(&problem, event)
                .unwrap();
            solver = problem.bdf_solver_sens2::<Ls>(state).unwrap();
        }
        assert_eq!(soln.ts.len(), ys.ncols());
        assert_close("y", &cols(&soln.ys), &cols(&ys), 1e-5);
        assert_eq!(soln.y_sens.len(), sens.len());
        assert_eq!(soln.y_sens2.len(), sens2.len());
        for (a, e) in soln.y_sens.iter().zip(&sens) {
            assert_close("s", &cols(a), &cols(e), 1e-5);
        }
        for (a, e) in soln.y_sens2.iter().zip(&sens2) {
            assert_close("s2", &cols(a), &cols(e), 1e-4);
        }
        nsegments
    }

    #[test]
    fn staged_solution_matches_dense_solve() {
        assert_eq!(check_soln::<Logistic>(&RESET_P, &RESET_T_EVAL), 1);
        assert!(check_soln::<LogisticReset>(&RESET_P, &RESET_T_EVAL) > 1);
        assert_eq!(check_soln::<LogisticRoot>(&RESET_P, &RESET_T_EVAL), 1);
    }

    #[test]
    fn staged_solution_needs_evaluation_times() {
        let problem = model_problem::<Logistic, M>(&[1.0, 2.0, 0.3], 1e-6, 1e-6);
        let solver = problem.tsit45_sens2().unwrap();
        let err = solver
            .solve_soln_second_order_sensitivities(&mut crate::Solution::new(1.0))
            .err()
            .unwrap();
        assert!(err.to_string().contains("new_dense"), "{err}");
    }

    #[test]
    fn builder_validates_pairs() {
        let builder = || {
            OdeBuilder::<M>::new()
                .p([0.1, 1.0])
                .rhs_sens_implicit(
                    |x, p, _t, y| y[0] = -p[0] * x[0],
                    |_x, p, _t, v, y| y[0] = -p[0] * v[0],
                    |x, _p, _t, v, y| y[0] = -v[0] * x[0],
                )
                .init_sens(|p, _t, y| y[0] = p[1], |_p, _t, v, y| y[0] = v[1], 1)
        };
        assert!(builder().sens_pairs(vec![(0, 1)]).build().is_ok());
        assert!(builder().sens_pairs(vec![(0, 2)]).build().is_err());
        assert!(builder().sens_pairs(vec![]).build().is_err());
        // one direction
        assert!(builder()
            .sens_seed([1.0, 1.0], 1)
            .sens_pairs(vec![(0, 1)])
            .build()
            .is_err());
        let problem = builder()
            .sens_seed([1.0, 1.0], 1)
            .sens_pairs(vec![(0, 0)])
            .build()
            .unwrap();
        assert_eq!(problem.sens2_pairs(), vec![(0, 0)]);
    }
}
