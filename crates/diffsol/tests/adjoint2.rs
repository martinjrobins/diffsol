//! Tests of the second-order adjoint, with [OdeMethodAdjoint2]: the gradients of losses, and the
//! products of their Hessians with the directions of the sensitivities.
//!
//! The references are the derivatives of losses of the closed-form solutions of the models, or of
//! accurate solves for the models that have none. The data losses are quadratic in the outputs,
//! except where the loss also has the integrals of the outputs.

mod common;

use common::*;
use diffsol::VectorViewMut;
use diffsol::{
    ode_equations::test_models::{ad_test_model::ad_test_problem, hessian_models::*},
    ode_solver::{checkpointing::CheckpointingPath, OdeSolverStatistics},
    Adjoint2OdeSolverMethod, AdjointOdeSolverMethod, BdfMethod, DefaultDenseMatrix, DefaultSolver,
    DenseMatrix, ExplicitRkMethod, FaerLU, FaerMat, FaerSparseLU, FaerSparseMat, Matrix,
    MatrixCommon, NalgebraLU, NalgebraMat, OdeEquationsImplicitHessian,
    OdeEquationsImplicitSecondOrderAdjoint, OdeEquationsImplicitSens, OdeMethodAdjoint2,
    OdeMethodSens, OdeSolverMethod, OdeSolverProblem, OdeSolverState, OdeSolverStopReason,
    SegmentEnd, SensitivitiesOdeSolverMethod, Solution, Vector, VectorRef,
};
use diffsol_la::MatrixRef;

/// The error of the gradients that is permitted. The largest errors here and below are for the
/// logistic models: the solution grows after each reset, and the tolerances are 1e-8. This one is
/// that of tr_bdf2 (3900).
const GRADIENT_FACTOR: f64 = 5000.0;
/// As [GRADIENT_FACTOR], for the Hessian-vector products, which are not in the error control. The
/// largest errors are those of BDF (10020) and tr_bdf2 (9060), a relative error of 1e-4.
const HESSIAN_FACTOR: f64 = 12000.0;
/// As [HESSIAN_FACTOR], for [check_against_solves]. The largest error is that of BDF (2710).
const SOLVES_FACTOR: f64 = 4000.0;

/// The solve stops at the root, t = 0.605, before the last time.
const STOP_T_EVAL: [f64; 3] = [0.2, 0.4, 2.0];
const ROBERTSON_T_EVAL: [f64; 4] = [0.4, 4.0, 40.0, 400.0];

// ---------------------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------------------

/// The gradient of each loss, and the products `[loss][direction]` of its Hessian.
struct Derivatives<V> {
    gradients: Vec<V>,
    products: Vec<Vec<V>>,
}

type Path<Eqn, Method> = CheckpointingPath<Eqn, <Method as diffsol::OdeMethod<Eqn>>::State>;

/// A backward pass over `path`, for the outputs `ys` at `t_eval`.
fn backward<'a, Eqn, Method>(
    method: &Method,
    problem: &'a OdeSolverProblem<Eqn>,
    path: Path<Eqn, Method>,
    replay: Option<Method::SensSolver<'a>>,
    t_eval: &[f64],
    ys: &<Eqn::V as DefaultDenseMatrix>::M,
    loss: Loss,
) -> Derivatives<Eqn::V>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodSens<Eqn> + OdeMethodAdjoint2<Eqn>,
{
    let nlosses = loss.nlosses(problem.eqn.nout());
    // with `integrate_out`, `ys` are the integrals of the outputs
    let quadratic = loss == Loss::Data;
    let dgdu = if quadratic {
        quadratic_loss_gradients(problem, nlosses, ys)
    } else {
        data_loss_gradients(problem, nlosses, t_eval.len(), 1.0)
    };
    let d2gdu2 = loss_hessians(problem, nlosses, t_eval.len(), quadratic);
    let (dgdu, d2gdu2): (Vec<_>, Vec<_>) = (dgdu.iter().collect(), d2gdu2.iter().collect());
    let adjoint = method
        .solver_adjoint2(problem, path, replay, Some(nlosses))
        .unwrap();
    let (state, _) = if loss.has_data() {
        adjoint.solve_adjoint2_backwards_pass(t_eval, &dgdu, &d2gdu2)
    } else {
        adjoint.solve_adjoint2_backwards_pass(&[], &[], &[])
    }
    .unwrap();
    assert_eq!(state.as_ref().t, problem.t0);
    derivatives(problem, &state, nlosses)
}

/// The derivatives in the state at the end of a backward pass.
fn derivatives<Eqn, State>(
    problem: &OdeSolverProblem<Eqn>,
    state: &State,
    nlosses: usize,
) -> Derivatives<Eqn::V>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64>,
    State: OdeSolverState<Eqn::V>,
{
    let state = state.as_ref();
    let ndirections = problem.nsens_directions();
    let products = channels(state.sg2, nlosses * ndirections);
    Derivatives {
        gradients: channels(state.sg, nlosses),
        products: products.chunks(ndirections).map(<[_]>::to_vec).collect(),
    }
}

/// The derivatives of the losses, for the output `out(p, t)` of one lane and its integral.
fn exact_derivatives<Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64>>(
    problem: &OdeSolverProblem<Eqn>,
    t_eval: &[f64],
    loss: Loss,
    t_final: f64,
    out: impl Fn(&[f64], f64) -> Vec<f64>,
    integral: impl Fn(&[f64], f64) -> Vec<f64>,
) -> Derivatives<Vec<f64>> {
    let nlosses = loss.nlosses(problem.eqn.nout());
    let value = |lane: usize, i: usize, p: &[f64]| {
        let mut value = 0.0;
        if loss.has_data() {
            let outs: Vec<_> = t_eval.iter().map(|&t| out(p, t)).collect();
            value += data_loss(lane, i, outs.len(), |j| outs[j].clone());
            if loss == Loss::Data {
                value += quadratic_loss(i, outs.len(), |j| outs[j].clone());
            }
        }
        if loss.has_integral() {
            value += integral(p, t_final).get(i).unwrap_or(&0.0);
        }
        value
    };
    Derivatives {
        gradients: gradients_of(problem, nlosses, value),
        products: hessian_products_of(problem, nlosses, value),
    }
}

fn assert_derivatives<Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64>>(
    problem: &OdeSolverProblem<Eqn>,
    what: &str,
    actual: &Derivatives<Eqn::V>,
    expected: &Derivatives<Vec<f64>>,
    factors: (f64, f64),
) {
    assert_eq!(actual.gradients.len(), expected.gradients.len(), "{what}");
    for (i, (a, e)) in actual.gradients.iter().zip(&expected.gradients).enumerate() {
        assert_gradient(problem, &format!("{what}, gradient"), i, a, e, factors.0);
    }
    for (i, (a, e)) in actual.products.iter().zip(&expected.products).enumerate() {
        assert_eq!(a.len(), e.len(), "{what}");
        for (k, (a, e)) in a.iter().zip(e).enumerate() {
            let what = format!("{what}, Hessian, direction {k}");
            assert_gradient(problem, &what, i, a, e, factors.1);
        }
    }
}

const FACTORS: (f64, f64) = (GRADIENT_FACTOR, HESSIAN_FACTOR);

/// The derivatives of `loss` after a solve, which applies the resets or stops at the root, and is
/// dense if the loss has data, with all the steps in memory, and with a solver that makes them again from the checkpoints.
fn check_loss<D, M, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<ModelEqn<D, M>>,
    loss: Loss,
) -> OdeSolverProblem<ModelEqn<D, M>>
where
    D: HessModel,
    M: Matrix<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodSens<ModelEqn<D, M>> + OdeMethodAdjoint2<ModelEqn<D, M>>,
{
    problem.integrate_out = loss.has_integral();
    let stops = D::NROOT > 0 && !D::HAS_RESET;
    let t_eval = if stops {
        &STOP_T_EVAL[..]
    } else {
        &LOGISTIC_T_EVAL
    };
    let t_final = *t_eval.last().unwrap();
    let (out, integral) = (logistic_at::<D>, logistic_integral::<D>);
    let expected = exact_derivatives(&problem, t_eval, loss, t_final, out, integral);
    for (replay, max_steps) in [(false, 100_000), (true, 5)] {
        let mut solver = method.solver_sens(&problem).unwrap();
        let (path, ys, reason) = if loss.has_data() {
            solver
                .solve_dense_with_sens_checkpointing(t_eval, Some(max_steps))
                .unwrap()
        } else {
            let (path, ys, _, reason) = solver
                .solve_with_sens_checkpointing(t_final, Some(max_steps))
                .unwrap();
            (path, ys, reason)
        };
        assert_eq!(path.len(), if D::HAS_RESET { 4 } else { 1 });
        assert_eq!(matches!(reason, OdeSolverStopReason::RootFound(..)), stops);
        assert_eq!(path.iter().any(|segment| segment.needs_solver()), replay);
        let solver = replay.then_some(solver);
        let actual = backward(method, &problem, path, solver, t_eval, &ys, loss);
        let what = format!("{loss:?}, replay {replay}");
        assert_derivatives(&problem, &what, &actual, &expected, FACTORS);
    }
    problem
}

/// [check_loss] for each loss, in the directions of `seed`, or for each parameter.
fn check_logistic<D, M, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<ModelEqn<D, M>>,
    seed: &[f64],
) where
    D: HessModel,
    M: Matrix<T = f64, V: DefaultDenseMatrix>,
    Method: OdeMethodSens<ModelEqn<D, M>> + OdeMethodAdjoint2<ModelEqn<D, M>>,
{
    if !seed.is_empty() {
        let nbatch = diffsol::Context::nbatch(problem.context());
        set_seed(&mut problem, seed, seed.len() / D::NP / nbatch);
    }
    for loss in Loss::ALL.into_iter().chain([Loss::MoreThanOutputs]) {
        problem = check_loss(method, problem, loss);
    }
}

/// The stop column is the first time at or after the stop. The data after it is not used, and
/// data before it has no change of the stop time.
fn check_stop_column<D, Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethodSens<ModelEqn<D, NalgebraMat<f64>>>
        + OdeMethodAdjoint2<ModelEqn<D, NalgebraMat<f64>>>,
{
    let mut solver = method.solver_sens(&problem).unwrap();
    let (path, ys, _) = solver
        .solve_dense_with_sens_checkpointing(&STOP_T_EVAL, None)
        .unwrap();
    let end = path[0].end();
    assert!(matches!(end, SegmentEnd::Stop { root_idx: 0, .. }));
    let solve = |t_eval: &[f64]| {
        // the output does not change after the stop
        let mut out = NalgebraMat::zeros(ys.nrows(), t_eval.len(), *problem.context());
        for j in 0..t_eval.len() {
            out.column_mut(j).copy_from_view(&ys.column(j.min(2)));
        }
        backward(
            method,
            &problem,
            path.clone(),
            None,
            t_eval,
            &out,
            Loss::Data,
        )
    };
    let to_vecs = |d: Derivatives<_>| Derivatives {
        gradients: d.gradients.iter().map(to_vec).collect(),
        products: (d.products.iter())
            .map(|p| p.iter().map(to_vec).collect())
            .collect(),
    };
    let expected = to_vecs(solve(&STOP_T_EVAL));
    for t_eval in [vec![0.2, 0.4, path[0].end_t()], vec![0.2, 0.4, 2.0, 3.0]] {
        let what = format!("{t_eval:?}");
        assert_derivatives(&problem, &what, &solve(&t_eval), &expected, (1e-3, 1e-3));
    }

    let t_eval = &STOP_T_EVAL[..2];
    let (out, integral) = (logistic_at::<D>, logistic_integral::<D>);
    let expected = exact_derivatives(&problem, t_eval, Loss::Data, 2.0, out, integral);
    let what = "data before the stop";
    assert_derivatives(&problem, what, &solve(t_eval), &expected, FACTORS);
}

/// `solve_soln_with_sens_checkpointing` stops at each root. A caller that applies the resets and
/// continues on the same path gets the derivatives of the dense solve. Data at the time of a reset
/// is on the side before it.
fn check_staged<D, Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<D, NalgebraMat<f64>>>,
) where
    D: HessModel,
    Method: OdeMethodSens<ModelEqn<D, NalgebraMat<f64>>>
        + OdeMethodAdjoint2<ModelEqn<D, NalgebraMat<f64>>>,
{
    // the solve takes the same steps for the same final time
    let mut solver = method.solver_sens(&problem).unwrap();
    let (path, ..) = solver
        .solve_dense_with_sens_checkpointing(&LOGISTIC_T_EVAL, None)
        .unwrap();
    let t_reset = path[0].end_t();
    let t_eval = [0.3, t_reset, 0.9, 1.5, 2.1];

    let mut soln = Solution::new_dense(t_eval.to_vec()).unwrap();
    let mut path = Vec::new();
    let mut state = method.state_sens(&problem).unwrap();
    let solver = loop {
        let mut solver = method
            .solver_sens_from_state(&problem, state)
            .unwrap()
            .solve_soln_with_sens_checkpointing(&mut soln, &mut path, None)
            .unwrap();
        if soln.is_complete() {
            break solver;
        }
        solver.apply_reset_with_sens(0).unwrap();
        state = solver.into_state();
    };
    assert_eq!((path.len(), path[0].end_t()), (4, t_reset));
    let out = |p: &[f64], t: f64| {
        if t == t_reset {
            logistic_before_reset::<D>(p, t)
        } else {
            logistic_at::<D>(p, t)
        }
    };
    let expected = exact_derivatives(&problem, &t_eval, Loss::Data, 2.1, out, out);
    let loss = Loss::Data;
    let actual = backward(
        method,
        &problem,
        path,
        Some(solver),
        &t_eval,
        &soln.ys,
        loss,
    );
    assert_derivatives(&problem, "staged", &actual, &expected, FACTORS);
}

/// The derivatives of the data losses, multiplied by the parameters, against differences of
/// accurate solves. The model must have no output function, and one lane.
fn check_against_solves<Eqn, Ref, Method>(
    method: &Method,
    mut problem: OdeSolverProblem<Eqn>,
    mut reference: OdeSolverProblem<Ref>,
    t_eval: &[f64],
) where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint<T = f64, V: DefaultDenseMatrix>
        + OdeEquationsImplicitHessian,
    Ref: OdeEquationsImplicitSens<T = f64, V: DefaultDenseMatrix, M: DefaultSolver>,
    Method: OdeMethodSens<Eqn> + OdeMethodAdjoint2<Eqn>,
    for<'b> &'b Ref::V: VectorRef<Ref::V>,
    for<'b> &'b Ref::M: MatrixRef<Ref::M>,
{
    let p = params(&problem).concat();
    let n = p.len();
    let dy: Vec<_> = (0..n)
        .map(|k| relative_derivative_of_solve(&mut reference, k, t_eval))
        .collect();
    let d2y: Vec<_> = (0..n)
        .map(|k| relative_derivative_of_sensitivities(&mut reference, k, t_eval))
        .collect();

    // the directions are the parameters
    let seed: Vec<_> = (0..n)
        .flat_map(|k| unit(n, k).into_iter().zip(&p).map(|(u, p)| u * p))
        .collect();
    set_seed(&mut problem, &seed, n);
    let mut solver = method.solver_sens(&problem).unwrap();
    let (path, ys, _) = solver
        .solve_dense_with_sens_checkpointing(t_eval, None)
        .unwrap();

    let nlosses = Loss::Data.nlosses(0);
    let dgdu = quadratic_loss_gradients(&problem, nlosses, &ys);
    let d2gdu2 = loss_hessians(&problem, nlosses, 1, true);
    let [dgdu, d2gdu2] = [dgdu, d2gdu2].map(|m| {
        let columns = m.iter().map(|m| columns(m).iter().map(to_vec).collect());
        columns.collect::<Vec<Vec<Vec<f64>>>>()
    });
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let sum = |f: &dyn Fn(usize) -> f64| (0..t_eval.len()).map(f).sum::<f64>();
    let gradient = |i: usize| {
        let (dgdu, dy) = (&dgdu[i], &dy);
        (0..n).map(move |l| sum(&|j| dot(&dgdu[j], &dy[l][j])))
    };
    let product = |i: usize, k: usize| {
        let (dgdu, c, d2y, dy) = (&dgdu[i], &d2gdu2[i], &d2y, &dy);
        (0..n).map(move |l| {
            sum(&|j| {
                let c_dy: Vec<_> = c.iter().map(|c| dot(c, &dy[k][j])).collect();
                dot(&dgdu[j], &d2y[k][l][j]) + dot(&dy[l][j], &c_dy)
            })
        })
    };
    let expected = Derivatives {
        gradients: (0..nlosses).map(|i| gradient(i).collect()).collect(),
        products: (0..nlosses)
            .map(|i| (0..n).map(|k| product(i, k).collect()).collect())
            .collect(),
    };

    let replay = Some(solver);
    let mut actual = backward(method, &problem, path, replay, t_eval, &ys, Loss::Data);
    let p = Eqn::V::from_vec(p, problem.context().clone());
    let products = actual.products.iter_mut().flatten();
    for v in actual.gradients.iter_mut().chain(products) {
        v.component_mul_assign(&p);
    }
    let factors = (SOLVES_FACTOR, SOLVES_FACTOR);
    assert_derivatives(&problem, "data", &actual, &expected, factors);
}

/// A path that starts after `t0`, with no reset at its start: the passes use the data exactly at
/// the start. The output is `y²`.
fn check_data_at_start<Method>(
    method: &Method,
    problem: OdeSolverProblem<ModelEqn<Logistic, NalgebraMat<f64>>>,
) where
    Method: OdeMethodSens<ModelEqn<Logistic, NalgebraMat<f64>>>
        + OdeMethodAdjoint2<ModelEqn<Logistic, NalgebraMat<f64>>>,
{
    let mut solver = method.solver_sens(&problem).unwrap();
    step_to(&mut solver, 0.5);
    let start = solver.into_state();
    let y = start.as_ref().y.get_index(0);
    let mut solver = method.solver_sens_from_state(&problem, start).unwrap();
    let t_eval = [0.5, 1.0];
    let (path, ..) = solver
        .solve_dense_with_sens_checkpointing(&t_eval, None)
        .unwrap();
    let ctx = *problem.context();
    let d2gdu2 = NalgebraMat::zeros(1, 2, ctx);
    // the adjoint states at the start, for the weight `w` of the data there
    let at_start = |w: f64| {
        let dgdu = NalgebraMat::from_vec(1, 2, vec![w, 1.0], ctx);
        let replay = Some(method.solver_sens(&problem).unwrap());
        let (first, _) = method
            .solver_adjoint(&problem, path.clone(), replay, None)
            .unwrap()
            .solve_adjoint_backwards_pass(&t_eval, &[&dgdu])
            .unwrap();
        let replay = Some(method.solver_sens(&problem).unwrap());
        let (second, _) = method
            .solver_adjoint2(&problem, path.clone(), replay, None)
            .unwrap()
            .solve_adjoint2_backwards_pass(&t_eval, &[&dgdu], &[&d2gdu2])
            .unwrap();
        [first, second].map(|state| state.as_ref().s.get_index(0))
    };
    for (with, without) in at_start(1.0).into_iter().zip(at_start(0.0)) {
        assert_close("jump at the start", with - without, 2.0 * y, 1e-6);
    }
}

/// `h0 = 0` has no direction, so the backward solve takes its direction from the forward solve.
fn check_zero_h0<Method>(
    method: &Method,
    mut problem: OdeSolverProblem<ModelEqn<Logistic, NalgebraMat<f64>>>,
) where
    Method: OdeMethodSens<ModelEqn<Logistic, NalgebraMat<f64>>>
        + OdeMethodAdjoint2<ModelEqn<Logistic, NalgebraMat<f64>>>,
{
    problem.h0 = 0.0;
    {
        let mut solver = method.solver_sens(&problem).unwrap();
        let (path, ..) = solver
            .solve_dense_with_sens_checkpointing(&[0.5], None)
            .unwrap();
        let adjoint = method
            .solver_adjoint2(&problem, path, Some(solver), None)
            .unwrap();
        assert!(adjoint.state().h < 0.0);
    }
    check_loss(method, problem, Loss::Data);
}

// ---------------------------------------------------------------------------------------------
// Staged solves with a model index for each segment
// ---------------------------------------------------------------------------------------------

#[cfg(feature = "diffsl-llvm")]
mod staged {
    use super::{
        model_index::{restart, Eqn, Problem, P, STOP_ROOT, T_EVAL},
        *,
    };
    use diffsol::{OdeEquations, Op, SdirkMethod};

    type LS = NalgebraLU<f64>;

    /// The direction of the Hessian-vector products.
    const DIRECTION: [f64; 4] = [0.6, -0.4, 0.9, 0.3];
    pub const TO_FIXED_TIME: &[f64] = T_EVAL.split_at(6).0;
    pub const TO_STOP: &[f64] = &T_EVAL;

    struct Forward<State: OdeSolverState<<Eqn as Op>::V>> {
        loss: f64,
        path: CheckpointingPath<Eqn, State>,
        t_eval: Vec<f64>,
        ys: NalgebraMat<f64>,
    }

    /// A staged solve with the model index of the last root. The event of a reset is calculated
    /// with the model before the reset, and applied with the one after it.
    fn forward<Method: OdeMethodSens<Eqn>>(
        method: &Method,
        problem: &mut Problem,
        p: &[f64],
        t_eval: &[f64],
        loss: Loss,
    ) -> Forward<Method::State> {
        restart(problem, p);
        let mut soln = if loss.has_data() {
            Solution::new_dense(t_eval.to_vec()).unwrap()
        } else {
            Solution::new(*t_eval.last().unwrap())
        };
        let mut path = Vec::new();
        let mut state = method.state_sens(problem).unwrap();
        loop {
            let solver = method
                .solver_sens_from_state(problem, state)
                .unwrap()
                .solve_soln_with_sens_checkpointing(&mut soln, &mut path, Some(20))
                .unwrap();
            let root = match soln.stop_reason {
                Some(OdeSolverStopReason::RootFound(_, root)) => Some(root),
                _ => None,
            };
            if root == Some(STOP_ROOT) {
                soln.truncate(problem, solver.state()).unwrap();
            }
            state = solver.into_state();
            let Some(root) = root.filter(|&root| root != STOP_ROOT) else {
                break;
            };
            let mut s = state.as_mut();
            let event = s.reset_event_sens(problem, root).unwrap();
            problem.eqn_mut().set_model_index(root);
            if problem.eqn.mass().is_some() {
                s.apply_reset_event_with_sens_mass::<LS, _>(problem, event)
            } else {
                s.apply_reset_event_with_sens(problem, event)
            }
            .unwrap();
        }
        let value = if loss.has_data() {
            let ys: Vec<_> = columns(&soln.ys).iter().map(to_vec).collect();
            let out = |j: usize| ys[j].clone();
            data_loss(0, 0, ys.len(), out) + quadratic_loss(0, ys.len(), out)
        } else {
            state.as_ref().g.get_index(0)
        };
        Forward {
            loss: value,
            path,
            t_eval: soln.ts,
            ys: soln.ys,
        }
    }

    /// A backward pass for each segment, with the jump of each reset between them.
    fn backward<Method: OdeMethodSens<Eqn> + OdeMethodAdjoint2<Eqn>>(
        method: &Method,
        problem: &mut Problem,
        forward: Forward<Method::State>,
        loss: Loss,
    ) -> Derivatives<<Eqn as Op>::V> {
        let Forward {
            mut path,
            t_eval,
            ys,
            ..
        } = forward;
        let mut data = (vec![], vec![], vec![]);
        if loss.has_data() {
            let dgdu = quadratic_loss_gradients(problem, 1, &ys);
            let d2gdu2 = loss_hessians(problem, 1, t_eval.len(), true);
            data = (t_eval, dgdu, d2gdu2);
        }
        let (dgdu, d2gdu2): (Vec<_>, Vec<_>) = (data.1.iter().collect(), data.2.iter().collect());
        let mut jump = None;
        loop {
            let segment = path.pop().unwrap();
            let root = path.last().and_then(|s| s.terminal_reset_root_idx());
            problem.eqn_mut().set_model_index(root.unwrap_or(0));
            let replay = method.solver_sens(problem).unwrap();
            let (mut eqn, mut eqn2) = problem
                .adjoint2_equations(vec![segment], Some(replay), None)
                .unwrap();
            let state = match jump.take() {
                None => method.state_adjoint2(problem, &mut eqn, &mut eqn2).unwrap(),
                Some((mut state, root, minus, plus)) => {
                    let minus = Method::State::as_ref(&minus);
                    Method::State::as_mut(&mut state)
                        .apply_adjoint2_reset::<LS, _, _>(
                            problem, &mut eqn, &mut eqn2, root, minus, plus,
                        )
                        .unwrap();
                    state
                }
            };
            let (mut state, later) = method
                .solver_adjoint2_from_state(problem, state, eqn, eqn2)
                .unwrap()
                .solve_adjoint2_backwards_pass(&data.0, &dgdu, &d2gdu2)
                .unwrap();
            let Some(segment) = path.last() else {
                return derivatives(problem, &state, 1);
            };
            let minus = segment.last_checkpoint().clone();
            let plus = later[0].first_checkpoint().as_ref();
            let plus = state
                .as_mut()
                .adjoint2_reset_plus::<LS, _>(problem, &minus.as_ref(), &plus)
                .unwrap();
            jump = Some((state, root.unwrap(), minus, plus));
        }
    }

    fn problem(code: &str, p: &[f64], direction: &[f64], tol: f64, loss: Loss) -> Problem {
        let mut problem = model_index::problem(code, p, tol);
        problem.integrate_out = loss.has_integral();
        // the builder makes one tolerance for each parameter, and there is one direction
        problem.sens_atol = Some(problem.atol.clone());
        set_seed(&mut problem, direction, 1);
        problem
    }

    /// All the functions of the model `code` use the model index. The solve has two resets, and
    /// stops at `end`. The reference is differences of accurate ESDIRK34 solves: of the losses for
    /// the gradient, and of the gradients for the Hessian-vector product.
    pub fn check_model_index<Method: OdeMethodSens<Eqn> + OdeMethodAdjoint2<Eqn>>(
        method: &Method,
        code: &str,
        t_eval: &[f64],
        end: Option<usize>,
    ) {
        for loss in [Loss::Data, Loss::Integral] {
            let key = format!("{code} {t_eval:?} {loss:?}");
            let [gradient, product]: [Vec<f64>; 2] = shared(key, || {
                let esdirk34 = SdirkMethod::<LS, _>::esdirk34();
                let mut accurate = problem(code, &P, &DIRECTION, 1e-10, loss);
                let mut value =
                    |p: &[f64]| vec![forward(&esdirk34, &mut accurate, p, t_eval, loss).loss];
                let gradient = (0..P.len())
                    .flat_map(|k| derivative(&mut value, &P, &unit(P.len(), k), 1e-5))
                    .collect();
                let gradient_at = |p: &[f64]| {
                    let forward = forward(&esdirk34, &mut accurate, p, t_eval, loss);
                    to_vec(&backward(&esdirk34, &mut accurate, forward, loss).gradients[0])
                };
                let product = derivative(gradient_at, &P, &DIRECTION, 1e-4);
                [gradient, product]
            });
            let expected = Derivatives {
                gradients: vec![gradient],
                products: vec![vec![product]],
            };

            let mut problem = problem(code, &P, &DIRECTION, 1e-8, loss);
            let forward = forward(method, &mut problem, &P, t_eval, loss);
            let path = &forward.path;
            let roots: Vec<_> = path.iter().map(|s| s.terminal_reset_root_idx()).collect();
            assert_eq!(roots, [Some(1), Some(2), None]);
            match path[2].end() {
                SegmentEnd::Stop { root_idx, .. } => assert_eq!(Some(root_idx), end),
                end_of_path => assert_eq!((end_of_path, end), (SegmentEnd::Time, None)),
            }
            let actual = backward(method, &mut problem, forward, loss);
            assert_derivatives(&problem, &format!("{loss:?}"), &actual, &expected, FACTORS);
        }
    }

    /// Data exactly at a reset belongs to the segment before it, so the passes use it one time. A
    /// path that ends at a reset has no change of the stop time.
    pub fn check_ends_of_segments<Method: OdeMethodSens<Eqn> + OdeMethodAdjoint2<Eqn>>(
        method: &Method,
    ) {
        let (code, p, seed) = (model_index::LOGISTIC_RESET, LOGISTIC_P, &SEED[..3]);
        let mut problem_data = problem(code, &p, seed, 1e-8, Loss::Data);
        let first = forward(method, &mut problem_data, &p, &[0.3, 0.9], Loss::Data);
        let t_reset = first.path[0].end_t();
        let t_eval = [0.3, t_reset, 0.9];
        let staged = forward(method, &mut problem_data, &p, &t_eval, Loss::Data);
        assert_eq!((staged.path.len(), staged.path[0].end_t()), (2, t_reset));
        let out = |p: &[f64], t: f64| {
            if t == t_reset {
                logistic_before_reset::<LogisticReset>(p, t)
            } else {
                logistic_at::<LogisticReset>(p, t)
            }
        };
        let actual = backward(method, &mut problem_data, staged, Loss::Data);
        // one loss, not the number of [Loss::Data]
        let mut expected = exact_derivatives(&problem_data, &t_eval, Loss::Data, 0.9, out, out);
        expected.gradients.truncate(1);
        expected.products.truncate(1);
        assert_derivatives(
            &problem_data,
            "data at a reset",
            &actual,
            &expected,
            FACTORS,
        );

        let loss = Loss::Integral;
        let mut problem = problem(code, &p, seed, 1e-8, loss);
        let mut staged = forward(method, &mut problem, &p, &[0.9], loss);
        staged.path.truncate(1);
        assert_eq!(staged.path[0].terminal_reset_root_idx(), Some(0));
        let t_reset = staged.path[0].end_t();
        let actual = backward(method, &mut problem, staged, loss);
        let integral = logistic_integral::<Logistic>;
        let expected = exact_derivatives(&problem, &[], loss, t_reset, integral, integral);
        assert_derivatives(&problem, "end at a reset", &actual, &expected, FACTORS);
    }
}

// ---------------------------------------------------------------------------------------------
// The test matrix
// ---------------------------------------------------------------------------------------------

const ROBERTSON_P: [f64; 3] = [0.04, 1e4, 3e7];

#[rustfmt::skip]
solver_tests! {
    mod nalgebra<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        solve: check_logistic(logistic::<Logistic, M>(), &[]);
        solve_batched: check_logistic(logistic_batched::<Logistic, M>(), &SEED_BATCHED);
        against_solves: check_against_solves(ad_test_problem::<M>([1.5, 3.0, 1.0], false, 1e-8), ad_test_problem::<Dense>([1.5, 3.0, 1.0], false, 1e-8), &[0.5, 2.0, 5.0]);

        resets: check_logistic(logistic::<LogisticReset, M>(), &[]);
        resets_batched: check_logistic(logistic_batched::<LogisticReset, M>(), &SEED_BATCHED);
        resets_with_differences_in_time: check_logistic(logistic::<LogisticResetFd, M>(), &[]);
        resets_staged: check_staged(logistic::<LogisticReset, M>());
        stops_on_root: check_logistic(logistic::<LogisticRoot, M>(), &[]);
        stops_on_root_batched: check_logistic(logistic_batched::<LogisticRoot, M>(), &SEED_BATCHED);
        stop_column: check_stop_column(logistic::<LogisticRoot, M>());

        seed: check_logistic(logistic::<Logistic, M>(), &SEED);
        seed_resets: check_logistic(logistic::<LogisticReset, M>(), &SEED);
        seed_stops_on_root: check_logistic(logistic::<LogisticRoot, M>(), &SEED);

        data_at_start: check_data_at_start(logistic::<Logistic, M>());
        zero_h0: check_zero_h0(logistic::<Logistic, M>());

        #[cfg(feature = "diffsl-llvm")]
        model_index: staged::check_model_index(model_index::ODE, staged::TO_FIXED_TIME, None);
        #[cfg(feature = "diffsl-llvm")]
        model_index_stops_on_root: staged::check_model_index(model_index::ODE, staged::TO_STOP, Some(model_index::STOP_ROOT));
        #[cfg(feature = "diffsl-llvm")]
        model_index_tensor: staged::check_model_index(model_index::ODE_TENSOR, staged::TO_STOP, Some(model_index::STOP_ROOT));
        #[cfg(feature = "diffsl-llvm")]
        ends_of_segments: staged::check_ends_of_segments();
    }

    // stiff problems and mass matrices
    mod nalgebra_implicit<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        dae_against_solves: check_against_solves(ad_test_problem::<M>([1.5, 3.0, 1.0], true, 1e-8), ad_test_problem::<Dense>([1.5, 3.0, 1.0], true, 1e-8), &[0.5, 2.0, 5.0]);
        robertson_ode: check_against_solves(model_problem::<Robertson<false>, M>(&ROBERTSON_P, 1e-6, 1e-10), model_problem::<Robertson<false>, Dense>(&ROBERTSON_P, 1e-6, 1e-10), &ROBERTSON_T_EVAL);
        robertson_dae: check_against_solves(model_problem::<Robertson<true>, M>(&ROBERTSON_P, 1e-6, 1e-10), model_problem::<Robertson<true>, Dense>(&ROBERTSON_P, 1e-6, 1e-10), &ROBERTSON_T_EVAL);

        resets_mass: check_logistic(logistic::<LogisticResetMass, M>(), &[]);
        resets_dae: check_logistic(logistic::<LogisticDaeReset, M>(), &[]);
        resets_dae_batched: check_logistic(logistic_batched::<LogisticDaeReset, M>(), &SEED_BATCHED);
        resets_dae_staged: check_staged(logistic::<LogisticDaeReset, M>());
        stops_on_root_mass: check_logistic(logistic::<NoReset<LogisticResetMass>, M>(), &[]);
        stops_on_root_dae: check_logistic(logistic::<LogisticDaeRoot, M>(), &[]);
        stop_column_dae: check_stop_column(logistic::<LogisticDaeRoot, M>());

        #[cfg(feature = "diffsl-llvm")]
        model_index_dae: staged::check_model_index(model_index::DAE, staged::TO_FIXED_TIME, None);
        #[cfg(feature = "diffsl-llvm")]
        model_index_dae_stops_on_root: staged::check_model_index(model_index::DAE, staged::TO_STOP, Some(model_index::STOP_ROOT));
    }

    #[cfg(feature = "diffsl-llvm")]
    mod nalgebra_sdirk<NalgebraMat<f64>, NalgebraLU<f64>> for [tr_bdf2, esdirk34] {
        model_index_dae_tensor: staged::check_model_index(model_index::DAE_TENSOR, staged::TO_STOP, Some(model_index::STOP_ROOT));
    }

    #[cfg(feature = "diffsl-llvm")]
    mod nalgebra_bdf<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf] {
        #[ignore = "bug: too many error test failures in the backward pass with a replay of the forward solve"]
        model_index_dae_tensor: staged::check_model_index(model_index::DAE_TENSOR, staged::TO_STOP, Some(model_index::STOP_ROOT));
    }

    // one loss for each, because these are slow
    mod faer<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        solve: check_loss(logistic::<Logistic, M>(), Loss::Both);
        resets_batched: check_loss(logistic_batched::<LogisticReset, M>(), Loss::Both);
    }

    mod faer_implicit<FaerMat<f64>, FaerLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        resets_dae: check_loss(logistic::<LogisticDaeReset, M>(), Loss::Both);
    }

    // the other models have no sparsity pattern
    mod faer_sparse<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        against_solves: check_against_solves(ad_test_problem::<M>([1.5, 3.0, 1.0], false, 1e-8), ad_test_problem::<Dense>([1.5, 3.0, 1.0], false, 1e-8), &[0.5, 2.0, 5.0]);
    }

    mod faer_sparse_implicit<FaerSparseMat<f64>, FaerSparseLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        dae_against_solves: check_against_solves(ad_test_problem::<M>([1.5, 3.0, 1.0], true, 1e-8), ad_test_problem::<Dense>([1.5, 3.0, 1.0], true, 1e-8), &[0.5, 2.0, 5.0]);
    }

    #[cfg(feature = "suitesparse")]
    mod klu<FaerSparseMat<f64>, diffsol::KLU<FaerSparseMat<f64>>> for [bdf, tr_bdf2, esdirk34] {
        dae_against_solves: check_against_solves(ad_test_problem::<M>([1.5, 3.0, 1.0], true, 1e-8), ad_test_problem::<Dense>([1.5, 3.0, 1.0], true, 1e-8), &[0.5, 2.0, 5.0]);
    }

    // one loss for each, because these are slow
    #[cfg(feature = "cuda")]
    mod cuda<diffsol::CudaMat<f64>, diffsol::CudaLU<f64>> for [bdf, tr_bdf2, esdirk34, tsit45] {
        solve: check_loss(logistic::<Logistic, M>(), Loss::Data);
        resets_batched: check_loss(logistic_batched::<LogisticReset, M>(), Loss::Data);
    }

    #[cfg(feature = "cuda")]
    mod cuda_implicit<diffsol::CudaMat<f64>, diffsol::CudaLU<f64>> for [bdf, tr_bdf2, esdirk34] {
        resets_dae: check_loss(logistic::<LogisticDaeReset, M>(), Loss::Integral);
    }
}

mod errors {
    use super::*;
    use diffsol::{
        error::{DiffsolError, OdeSolverError},
        OdeMethod,
    };

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;

    const T_EVAL: [f64; 2] = [1.0, 2.0];

    fn method() -> BdfMethod<LS> {
        BdfMethod::new()
    }

    #[test]
    fn checkpoints_without_sensitivities() {
        let problem = logistic::<Logistic, M>();
        let mut solver = method().solver_sens(&problem).unwrap();
        let (path, ..) = solver
            .solve_dense_with_checkpointing(&T_EVAL, None)
            .unwrap();
        let result = method().solver_adjoint2(&problem, path, Some(solver), Some(1));
        assert!(
            matches!(result, Err(DiffsolError::Other(e)) if e.contains("forward sensitivities"))
        );
    }

    #[test]
    fn replay_solver_without_sensitivities() {
        let problem = logistic::<Logistic, M>();
        let mut solver = method().solver_sens(&problem).unwrap();
        let (path, ..) = solver
            .solve_dense_with_sens_checkpointing(&T_EVAL, Some(2))
            .unwrap();
        let replay = Some(method().solver(&problem).unwrap());
        let result = method().solver_adjoint2(&problem, path, replay, Some(1));
        assert!(matches!(result, Err(DiffsolError::Other(e)) if e.contains("replay solver")));
    }

    #[test]
    fn shapes_of_loss_hessians() {
        let problem = logistic::<Logistic, M>();
        let dgdu = data_loss_gradients(&problem, 1, 2, 1.0);
        let one_time = loss_hessians(&problem, 1, 1, true);
        for (d2gdu2, message) in [
            (vec![], "one matrix for each matrix"),
            (vec![&one_time[0]], "columns"),
        ] {
            let mut solver = method().solver_sens(&problem).unwrap();
            let (path, ..) = solver
                .solve_dense_with_sens_checkpointing(&T_EVAL, None)
                .unwrap();
            let adjoint = method()
                .solver_adjoint2(&problem, path, Some(solver), Some(1))
                .unwrap();
            assert_solver_error!(
                adjoint.solve_adjoint2_backwards_pass(&T_EVAL, &[&dgdu[0]], &d2gdu2),
                OdeSolverError::Other(e) if e.contains(message)
            );
        }
    }

    #[test]
    fn explicit_method_with_mass() {
        let problem = logistic::<LogisticResetMass, M>();
        let mut solver = method().solver_sens(&problem).unwrap();
        let (path, ..) = solver
            .solve_dense_with_sens_checkpointing(&[0.5], None)
            .unwrap();
        let (mut eqn, mut eqn2) = problem
            .adjoint2_equations(path, Some(solver), None)
            .unwrap();
        assert_solver_error!(
            ExplicitRkMethod::tsit45().state_adjoint2(&problem, &mut eqn, &mut eqn2),
            OdeSolverError::MassMatrixNotSupported
        );
    }
}

/// The statistics of the backward solve for the integrals of the outputs to t = 0.6. (The models do
/// not count the calls of the right-hand side.)
mod statistics {
    use super::*;

    type M = NalgebraMat<f64>;
    type LS = NalgebraLU<f64>;

    fn run<D, Method>(
        method: &Method,
        problem: &OdeSolverProblem<ModelEqn<D, M>>,
        _: &(),
    ) -> OdeSolverStatistics
    where
        D: HessModel,
        Method: OdeMethodSens<ModelEqn<D, M>> + OdeMethodAdjoint2<ModelEqn<D, M>>,
    {
        let mut solver = method.solver_sens(problem).unwrap();
        let (path, ..) = solver
            .solve_dense_with_sens_checkpointing(&[0.6], None)
            .unwrap();
        let mut adjoint = method
            .solver_adjoint2(problem, path, Some(solver), None)
            .unwrap();
        step_to(&mut adjoint, 0.0);
        adjoint.get_statistics().clone()
    }

    fn integral<D: HessModel>() -> (OdeSolverProblem<ModelEqn<D, M>>, ()) {
        let mut problem = logistic::<D, M>();
        problem.integrate_out = true;
        (problem, ())
    }

    #[test]
    fn logistic_integral() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34, tsit45],
            integral::<Logistic>(), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         108       11     316       0     30      1      0      0    11    18     0     0     0     0
        tr_bdf2     258        0    1806       0     19      1      0      0     0    18     0     0     0     0
        esdirk34     61        0     767       0      6      1      0      0     0     5     0     0     0     0
        tsit45       11        0       0       0      0      0      0      0     0     0     0     0     0     0
        "###);
    }

    #[test]
    fn logistic_mass_integral() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            integral::<LogisticResetMass>(), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         133       10     360       0     32      1      0      0    10    21     0     0     0     0
        tr_bdf2     247        0    1571       0     21      1      0      0     0    20     0     0     0     0
        esdirk34     66        0     778       0      8      1      0      0     0     7     0     0     0     0
        "###);
    }

    #[test]
    fn logistic_dae_integral() {
        insta::assert_snapshot!(stats_table!(LS, [bdf, tr_bdf2, esdirk34],
            integral::<LogisticDaeReset>(), run), @r###"
        solver    steps err_fail nl_iter nl_fail setups =chkpt +conv1 +conv2  +err +step   rhs   jvp   jac   vjp
        bdf         141       21     443       0     47      1      0      0    21    25     0     0     0     0
        tr_bdf2     329        0    2051       0     24      1      0      0     0    23     0     0     0     0
        esdirk34     61        0     745       0      8      1      0      0     0     7     0     0     0     0
        "###);
    }
}
