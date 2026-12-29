//! The gradient of a loss with respect to the parameters, by the continuous adjoint
//! (`solve_dense_with_checkpointing` then `solve_adjoint_backwards_pass`) and by pulling the
//! loss back through the solver's steps (`StepVjp::solve_dense_vjp`). Each measurement is a
//! whole gradient, forward and backward passes, of the loss `G = 1/2 sum_i |u(t_i)|^2` over
//! the model's reference times (or the given times for a model with no reference solution).
//! For comparison, `<name>_forward` measures the loss alone: a plain dense solve to the same
//! times, without checkpoints or derivatives.
//!
//! The `_hess` groups measure the Hessian of the same loss, along one direction for each
//! parameter: by the forward second-order sensitivities (`<name>_sens2`), the continuous
//! second-order adjoint (`<name>_adjoint2`) and `StepVjp2::solve_dense_vjp2`
//! (`<name>_step_vjp2`). The methods use the same tolerances, which does not mean that their
//! errors are the same.
//!
//! The `logistic_reset` groups measure solves that go through resets.

use std::time::Duration;

use criterion::{
    criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, Criterion,
};
use diffsol::{
    error::DiffsolError,
    ode_equations::test_models::{
        exponential_decay::exponential_decay_problem_adjoint,
        hessian_models::{
            model_problem, HessModel, Logistic, LogisticDaeReset, LogisticReset, ModelEqn,
            Robertson,
        },
        robertson::robertson_adjoint,
        robertson_ode::robertson_ode,
    },
    Adjoint2OdeSolverMethod, AdjointOdeSolverMethod, CheckpointingPath, Context, DenseMatrix,
    Matrix, MatrixCommon, NalgebraLU, NalgebraMat, NalgebraVec, OdeEquationsImplicitAdjoint,
    OdeEquationsImplicitSecondOrderAdjoint, OdeSolverMethod, OdeSolverProblem, OdeSolverState,
    Sensitivities2OdeSolverMethod, SensitivitiesOdeSolverMethod, StepVjp, StepVjp2, Vector,
    VectorView,
};

// only the problem setup of the shared bench helpers is used here
#[allow(dead_code, unused_imports, unused_macros)]
mod common;

type M = NalgebraMat<f64>;
type V = NalgebraVec<f64>;
type LS = NalgebraLU<f64>;

/// The parameters `(r, k, y0)` of the logistic models with resets, and their solver tolerance.
const RESET_P: [f64; 3] = [2.0, 2.0, 1.0];
const RESET_TOL: f64 = 1e-8;
/// The times of the loss: the forward solves apply three resets before the last time.
const RESET_T_EVAL: [f64; 4] = [0.3, 0.9, 1.5, 2.1];

/// The parameters `(r, k, y0)` and the times of the loss of the logistic model with no resets.
const LOGISTIC_P: [f64; 3] = [1.3, 2.0, 0.4];
const LOGISTIC_T_EVAL: [f64; 3] = [0.33, 1.0, 2.0];
/// The parameters and the times of the loss of the Robertson models with second derivatives.
const ROBERTSON_P: [f64; 3] = [0.04, 1e4, 3e7];
const ROBERTSON_T_EVAL: [f64; 4] = [0.4, 4.0, 40.0, 400.0];

/// `g += 1/2 |u|^2`, in every lane
fn half_squares(_i: usize, _t: f64, u: &V, g: &mut V) {
    g.for_each_batch_host([u], |g, [u], _| {
        g[0] += 0.5 * u.iter().map(|x| x * x).sum::<f64>()
    });
}

/// `dg/du = u`, in every lane
fn identity(_i: usize, _t: f64, u: &V, dgdu: &mut V) {
    dgdu.for_each_batch_host([u], |d, [u], _| d.copy_from_slice(u));
}

/// The loss alone, summed over the lanes, from a dense solve.
fn loss_forward<'a, Eqn, S>(t_eval: &[f64], mut solver: S) -> Result<f64, DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V = V, M = M> + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    let (soln, _) = solver.solve_dense(t_eval)?;
    Ok((0..soln.ncols())
        .flat_map(|i| soln.column(i).into_owned().clone_as_vec())
        .map(|x| 0.5 * x * x)
        .sum())
}

fn grad_adjoint<'a, Eqn, S, A>(
    t_eval: &[f64],
    mut solver: S,
    adjoint: impl FnOnce(CheckpointingPath<Eqn, S::State>, S) -> Result<A, DiffsolError>,
) -> Result<V, DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V = V, M = M> + 'a,
    S: OdeSolverMethod<'a, Eqn>,
    A: AdjointOdeSolverMethod<'a, Eqn, S>,
{
    let (checkpoints, soln, _) = solver.solve_dense_with_checkpointing(t_eval, None)?;
    // dg/du = u, so the dense solution is the cost gradient
    let (state, _) =
        adjoint(checkpoints, solver)?.solve_adjoint_backwards_pass(t_eval, &[&soln])?;
    Ok(state.into_common().sg)
}

fn grad_step_vjp<'a, Eqn, S>(t_eval: &[f64], mut solver: S) -> Result<V, DiffsolError>
where
    Eqn: OdeEquationsImplicitAdjoint<T = f64, V = V, M = M> + 'a,
    S: StepVjp<'a, Eqn>,
{
    Ok(solver.solve_dense_vjp(t_eval, 1, half_squares, identity)?.1)
}

/// The solve for the first- and second-order sensitivities of the outputs. The sums over the times
/// that give the Hessian of the loss are not included: their cost is negligible.
fn hess_sens2<'a, Eqn, S>(t_eval: &[f64], mut solver: S) -> Result<Vec<M>, DiffsolError>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64, V = V, M = M> + 'a,
    S: Sensitivities2OdeSolverMethod<'a, Eqn>,
{
    Ok(solver.solve_dense_second_order_sensitivities(t_eval)?.2)
}

/// The gradient and the Hessian-vector products. `solver` must have forward sensitivities.
fn hess_adjoint2<'a, Eqn, S, A>(
    t_eval: &[f64],
    mut solver: S,
    adjoint: impl FnOnce(CheckpointingPath<Eqn, S::State>, S) -> Result<A, DiffsolError>,
) -> Result<(V, V), DiffsolError>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64, V = V, M = M> + 'a,
    S: SensitivitiesOdeSolverMethod<'a, Eqn>,
    A: Adjoint2OdeSolverMethod<'a, Eqn, S>,
{
    let (checkpoints, soln, _) = solver.solve_dense_with_sens_checkpointing(t_eval, None)?;
    // the Hessian of the loss with respect to u is the identity at each time
    let nout = soln.nrows();
    let mut d2gdu2 = M::zeros(nout, nout * t_eval.len(), *soln.context());
    for col in 0..d2gdu2.ncols() {
        d2gdu2.set_index(col % nout, col, 1.0);
    }
    let (state, _) = adjoint(checkpoints, solver)?.solve_adjoint2_backwards_pass(
        t_eval,
        &[&soln],
        &[&d2gdu2],
    )?;
    let state = state.into_common();
    Ok((state.sg, state.sg2))
}

/// The gradient and the Hessian-vector products. `solver` must have forward sensitivities.
fn hess_step_vjp2<'a, Eqn, S>(t_eval: &[f64], mut solver: S) -> Result<(V, V), DiffsolError>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64, V = V, M = M> + 'a,
    S: StepVjp2<'a, Eqn>,
{
    let (_, grad, hvp) =
        solver.solve_dense_vjp2(t_eval, 1, half_squares, identity, |_, _, _, du, d| {
            d.copy_from(du)
        })?;
    Ok((grad, hvp))
}

/// Benchmark `grad`, after one untimed run: one that fails is reported and skipped, as not
/// every method solves every problem yet.
fn bench_gradient<R>(
    g: &mut BenchmarkGroup<'_, WallTime>,
    name: String,
    grad: impl Fn() -> Result<R, DiffsolError>,
) {
    if let Err(e) = grad() {
        eprintln!("skipping {name}: {e}");
        return;
    }
    g.bench_function(name, |b| b.iter(|| grad().unwrap()));
}

/// Benchmark `<name>_forward` and `<name>_step_vjp` for the problem `$problem`, at its
/// reference times, with the solver made by the problem method `$new`, and,
/// with `adjoint`, `<name>_adjoint` with the adjoint solver made by that method.
///
/// With `times = $t_evals`, `$problem` is the problem alone (with no reference solution), and
/// the times are `$t_evals`.
macro_rules! bench_gradients {
    ($g:expr, $name:expr, $problem:expr, times = $t_evals:expr, new = { $($new:tt)* },
     adjoint = { $($adjoint:tt)* }) => {{
        let problem = $problem;
        let t_evals: Vec<f64> = $t_evals.to_vec();
        bench_gradients!(@run $g, $name, problem, t_evals, { $($new)* }, { $($adjoint)* });
    }};
    ($g:expr, $name:expr, $problem:expr, new = { $($new:tt)* },
     adjoint = { $($adjoint:tt)* }) => {{
        let (problem, t_evals) = common::setup_problem!($problem);
        bench_gradients!(@run $g, $name, problem, t_evals, { $($new)* }, { $($adjoint)* });
    }};
    (@run $g:expr, $name:expr, $problem:ident, $t_evals:ident, { $($new:tt)* },
     { $($adjoint:tt)* }) => {{
        let (problem, t_evals) = (&$problem, &$t_evals);
        let name: String = $name;
        bench_gradient($g, format!("{name}_forward"), || {
            loss_forward(t_evals, problem.$($new)*()?)
        });
        bench_gradient($g, format!("{name}_adjoint"), || {
            grad_adjoint(t_evals, problem.$($new)*()?, |checkpoints, solver| {
                problem.$($adjoint)*(checkpoints, Some(solver), Some(1))
            })
        });
        bench_gradient($g, format!("{name}_step_vjp"), || {
            grad_step_vjp(t_evals, problem.$($new)*()?)
        });
    }};
    ($g:expr, $name:expr, $problem:expr, new = { $($new:tt)* }) => {{
        let (problem, t_evals) = common::setup_problem!($problem);
        let name: String = $name;
        bench_gradient($g, format!("{name}_forward"), || {
            loss_forward(&t_evals, problem.$($new)*()?)
        });
        bench_gradient($g, format!("{name}_step_vjp"), || {
            grad_step_vjp(&t_evals, problem.$($new)*()?)
        });
    }};
}

/// Benchmark `<name>_sens2`, `<name>_adjoint2` and `<name>_step_vjp2` for `$problem`, with the
/// solvers made by the given problem methods: with forward sensitivities (`sens`), with
/// second-order forward sensitivities (`sens2`), and for the backward pass (`adjoint2`).
macro_rules! bench_hessians {
    ($g:expr, $name:expr, $problem:expr, $t_eval:expr, sens = { $($sens:tt)* },
     sens2 = { $($sens2:tt)* }, adjoint2 = { $($adjoint2:tt)* }) => {{
        let (problem, t_eval, name) = ($problem, $t_eval, $name);
        bench_gradient($g, format!("{name}_sens2"), || {
            hess_sens2(t_eval, problem.$($sens2)*()?)
        });
        bench_gradient($g, format!("{name}_adjoint2"), || {
            hess_adjoint2(t_eval, problem.$($sens)*()?, |checkpoints, solver| {
                problem.$($adjoint2)*(checkpoints, Some(solver), Some(1))
            })
        });
        bench_gradient($g, format!("{name}_step_vjp2"), || {
            hess_step_vjp2(t_eval, problem.$($sens)*()?)
        });
    }};
}

/// The Hessian benchmarks of `problem`, for BDF and ESDIRK34, with names that start with `prefix`.
fn implicit_hessians<D: HessModel>(
    g: &mut BenchmarkGroup<'_, WallTime>,
    prefix: &str,
    problem: &OdeSolverProblem<ModelEqn<D, M>>,
    t_eval: &[f64],
) {
    bench_hessians!(
        g,
        format!("{prefix}bdf"),
        problem,
        t_eval,
        sens = { bdf_sens::<LS> },
        sens2 = { bdf_sens2::<LS> },
        adjoint2 = { bdf_solver_adjoint2::<LS, _> }
    );
    bench_hessians!(
        g,
        format!("{prefix}esdirk34"),
        problem,
        t_eval,
        sens = { esdirk34_sens::<LS> },
        sens2 = { esdirk34_sens2::<LS> },
        adjoint2 = { esdirk34_solver_adjoint2::<LS, _> }
    );
}

/// The Robertson model with directions scaled by the parameters, so that the entries of the
/// Hessian have similar sizes.
fn robertson_scaled<const DAE: bool>(
    rtol: f64,
    atol: f64,
) -> OdeSolverProblem<ModelEqn<Robertson<DAE>, M>> {
    let mut problem = model_problem::<Robertson<DAE>, M>(&ROBERTSON_P, rtol, atol);
    let n = ROBERTSON_P.len();
    let mut seed = vec![0.0; n * n];
    for (i, p) in ROBERTSON_P.into_iter().enumerate() {
        seed[i * n + i] = p;
    }
    let ctx = problem.context().clone_with_nbatch(n).unwrap();
    problem.sens_seed = Some(V::from_vec(seed, ctx));
    problem
}

fn robertson_ode_sizes(g: &mut BenchmarkGroup<'_, WallTime>) {
    for nbatch in [1, 25, 100] {
        bench_gradients!(
            g,
            format!("bdf_{nbatch}"),
            robertson_ode::<M>(nbatch),
            new = { bdf::<LS> },
            adjoint = { bdf_solver_adjoint::<LS, _> }
        );
        bench_gradients!(
            g,
            format!("esdirk34_{nbatch}"),
            robertson_ode::<M>(nbatch),
            new = { esdirk34::<LS> },
            adjoint = { esdirk34_solver_adjoint::<LS, _> }
        );
    }
}

/// The gradient benchmarks of the logistic model `D` with resets, for BDF and ESDIRK34.
fn logistic_reset<D: HessModel>(g: &mut BenchmarkGroup<'_, WallTime>, name: &str) {
    let problem = || model_problem::<D, M>(&RESET_P, RESET_TOL, RESET_TOL);
    bench_gradients!(
        g,
        format!("{name}_bdf"),
        problem(),
        times = &RESET_T_EVAL,
        new = { bdf::<LS> },
        adjoint = { bdf_solver_adjoint::<LS, _> }
    );
    bench_gradients!(
        g,
        format!("{name}_esdirk34"),
        problem(),
        times = &RESET_T_EVAL,
        new = { esdirk34::<LS> },
        adjoint = { esdirk34_solver_adjoint::<LS, _> }
    );
}

fn criterion_benchmark(c: &mut Criterion) {
    *c = std::mem::take(c)
        .measurement_time(Duration::from_secs(3))
        .sample_size(50)
        .warm_up_time(Duration::from_secs(1));

    // -------------------------------------------------------------------------
    // Robertson ODE (stiff, one copy of the system per batch lane)
    // -------------------------------------------------------------------------
    {
        let mut g = c.benchmark_group("robertson_ode_grad");
        robertson_ode_sizes(&mut g);
        g.finish();
    }

    // -------------------------------------------------------------------------
    // Robertson DAE (stiff). The continuous adjoint does not yet solve this DAE (its backward
    // solve fails at the first step once the loss involves a differential state), so only the
    // step derivatives are measured.
    // -------------------------------------------------------------------------
    {
        let mut g = c.benchmark_group("robertson_grad");
        bench_gradients!(
            &mut g,
            "bdf".to_string(),
            robertson_adjoint::<M>(),
            new = { bdf::<LS> }
        );
        bench_gradients!(
            &mut g,
            "esdirk34".to_string(),
            robertson_adjoint::<M>(),
            new = { esdirk34::<LS> }
        );
        g.finish();
    }

    // -------------------------------------------------------------------------
    // Logistic growth with three resets (see the hessian test models): as a DAE whose root and
    // reset depend on the algebraic state, and as the ODE with the same solution, root and
    // resets. The difference is mostly the cost of the mass matrix and the algebraic state, with
    // the adjoint reset of a DAE. The losses are not the same: the output of the ODE is `x^2`, and
    // the DAE has no output function, so its loss uses the state.
    // -------------------------------------------------------------------------
    {
        let mut g = c.benchmark_group("logistic_reset_grad");
        logistic_reset::<LogisticDaeReset>(&mut g, "dae");
        logistic_reset::<LogisticReset>(&mut g, "ode");
        g.finish();
    }

    // -------------------------------------------------------------------------
    // Exponential decay (non-stiff)
    // -------------------------------------------------------------------------
    {
        let mut g = c.benchmark_group("exponential_decay_grad");
        bench_gradients!(
            &mut g,
            "tsit45".to_string(),
            exponential_decay_problem_adjoint::<M>(1, false, false),
            new = { tsit45 },
            adjoint = { tsit45_solver_adjoint }
        );
        g.finish();
    }

    // -------------------------------------------------------------------------
    // Hessians: logistic growth (non-stiff), with no resets and with the resets of
    // `logistic_reset_grad`, and Robertson as an ODE and as a DAE (stiff).
    // -------------------------------------------------------------------------
    {
        let mut g = c.benchmark_group("logistic_hess");
        let problem = model_problem::<Logistic, M>(&LOGISTIC_P, 1e-6, 1e-8);
        implicit_hessians(&mut g, "", &problem, &LOGISTIC_T_EVAL);
        bench_hessians!(
            &mut g,
            "tsit45",
            &problem,
            &LOGISTIC_T_EVAL,
            sens = { tsit45_sens },
            sens2 = { tsit45_sens2 },
            adjoint2 = { tsit45_solver_adjoint2 }
        );
        g.finish();
    }
    {
        let mut g = c.benchmark_group("logistic_reset_hess");
        let dae = model_problem::<LogisticDaeReset, M>(&RESET_P, RESET_TOL, RESET_TOL);
        implicit_hessians(&mut g, "dae_", &dae, &RESET_T_EVAL);
        let ode = model_problem::<LogisticReset, M>(&RESET_P, RESET_TOL, RESET_TOL);
        implicit_hessians(&mut g, "ode_", &ode, &RESET_T_EVAL);
        bench_hessians!(
            &mut g,
            "ode_tsit45",
            &ode,
            &RESET_T_EVAL,
            sens = { tsit45_sens },
            sens2 = { tsit45_sens2 },
            adjoint2 = { tsit45_solver_adjoint2 }
        );
        g.finish();
    }
    {
        let mut g = c.benchmark_group("robertson_ode_hess");
        let problem = robertson_scaled::<false>(1e-8, 1e-12);
        implicit_hessians(&mut g, "", &problem, &ROBERTSON_T_EVAL);
        g.finish();
    }
    {
        // the backward solve of the DAE takes too many steps at the tolerances of the ODE
        let mut g = c.benchmark_group("robertson_hess");
        let problem = robertson_scaled::<true>(1e-6, 1e-10);
        implicit_hessians(&mut g, "", &problem, &ROBERTSON_T_EVAL);
        g.finish();
    }
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
