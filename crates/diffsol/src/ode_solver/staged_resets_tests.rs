//! Tests of the staged reset jumps, with DiffSL models that change with the model index `N` at
//! each reset: `N` is the index of the root of the last reset, as in `diffsol-c`.

use crate::{
    ode_equations::diffsl::{DiffSl, DiffSlCompileOptions, DiffSlContext},
    ode_solver::adjoint_stop::terminal_root_tests::assert_close,
    Adjoint2OdeSolverMethod, AdjointOdeSolverMethod, CheckpointingPath, DefaultSolver, DenseMatrix,
    DenseVjpTape, LlvmModule, Matrix, NalgebraMat, OdeBuilder, OdeEquations, OdeSolverMethod,
    OdeSolverProblem, OdeSolverState, OdeSolverStopReason, SegmentEnd, SegmentStart,
    SensitivitiesOdeSolverMethod, Solution, StepVjp, StepVjp2, Vector, VjpPass, VjpPass2,
};

type M = NalgebraMat<f64>;
type V = <M as crate::MatrixCommon>::V;
type Ls = <M as DefaultSolver>::LS;
type Eqn = DiffSl<M, LlvmModule>;
type Problem = OdeSolverProblem<Eqn>;

/// All the functions use `N`. Root `k` is active for `N = k - 1`: roots 1 and 2 apply a reset, and
/// the solve stops at root 3 (if it gets there, at t ≈ 1.8).
const ODE: &str = "
    in_i { p0 = 1.0, p1 = 0.9, p2 = 0.8, q = 0.5 }
    u_i { y = 1 }
    F_i { in_i[N] * y * (1 - 0.05 * y) }
    stop_i { 1, y - 2 * in_i[N], y - 3.5 * in_i[N], y - 6 * in_i[N] }
    reset_i { y * (1 + 0.1 * in_i[N]) + 0.05 * q * t }
    out_i { in_i[N] * y + 0.1 * q * y * y }
";

/// As [ODE], with a mass matrix and an algebraic state `z`, whose constraint uses `N`.
const DAE: &str = "
    in_i { p0 = 1.0, p1 = 0.9, p2 = 0.8, q = 0.5 }
    u_i { y = 1, z = 1.05 }
    dudt_i { dydt = 0, dzdt = 0 }
    M_i { 2 * dydt, 0 }
    F_i { 2 * in_i[N] * y * (1 - 0.05 * z), z - y - 0.1 * q * in_i[N] * y * y }
    stop_i { 1, z - 2 * in_i[N], z - 3.5 * in_i[N], z - 6 * in_i[N] }
    reset_i { y * (1 + 0.1 * in_i[N]) + 0.05 * q * t + 0.01 * z, z }
    out_i { in_i[N] * z + 0.1 * q * y * y }
";

/// As [ODE], with a tensor that is calculated from the inputs in place of the inputs, so its
/// tangents (first- and second-order) also depend on `N`.
const ODE_TENSOR: &str = "
    in_i { p0 = 1.0, p1 = 0.9, p2 = 0.8, q = 0.5 }
    k_i { p0 * (1 + 0.1 * q), p1 * p1, p2 + 0.1 * q * q }
    u_i { y = 1 }
    F_i { k_i[N] * y * (1 - 0.05 * y) }
    stop_i { 1, y - 2 * k_i[N], y - 3.5 * k_i[N], y - 6 * k_i[N] }
    reset_i { y * (1 + 0.1 * k_i[N]) + 0.05 * q * t }
    out_i { k_i[N] * y + 0.1 * q * y * y }
";

/// As [DAE], with the tensor of [ODE_TENSOR].
const DAE_TENSOR: &str = "
    in_i { p0 = 1.0, p1 = 0.9, p2 = 0.8, q = 0.5 }
    k_i { p0 * (1 + 0.1 * q), p1 * p1, p2 + 0.1 * q * q }
    u_i { y = 1, z = 1.05 }
    dudt_i { dydt = 0, dzdt = 0 }
    M_i { 2 * dydt, 0 }
    F_i { 2 * k_i[N] * y * (1 - 0.05 * z), z - y - 0.1 * q * k_i[N] * y * y }
    stop_i { 1, z - 2 * k_i[N], z - 3.5 * k_i[N], z - 6 * k_i[N] }
    reset_i { y * (1 + 0.1 * k_i[N]) + 0.05 * q * t + 0.01 * z, z }
    out_i { k_i[N] * z + 0.1 * q * y * y }
";

/// The index of the root where the solve stops, with no reset.
const STOP_ROOT: usize = 3;
const P: [f64; 4] = [1.0, 0.9, 0.8, 0.5];
/// The direction of the Hessian-vector products.
const DIR: [f64; 4] = [0.6, -0.4, 0.9, 0.3];
/// The largest number of steps between checkpoints: with a small number the backward pass uses
/// replay.
const MAX_STEPS: Option<usize> = Some(20);
/// In the third segment, before the stop at root 3.
const T_FIXED: f64 = 1.5;
const T_LONG: f64 = 3.0;
const T_EVAL: [f64; 7] = [0.3, 0.6, 0.9, 1.1, 1.35, 1.5, 3.0];

fn problem(code: &str, p: &[f64], integrate_out: bool, seed: Option<&[f64]>) -> Problem {
    let options = DiffSlCompileOptions {
        second_order: true,
        ..Default::default()
    };
    let context = DiffSlContext::<M, LlvmModule>::new(code, options, Default::default()).unwrap();
    let mut builder = OdeBuilder::<M>::new()
        .p(p.to_vec())
        .rtol(1e-10)
        .atol([1e-10])
        .sens_rtol(1e-10)
        .sens_atol([1e-10])
        .out_rtol(1e-10)
        .out_atol([1e-10])
        .param_rtol(1e-10)
        .param_atol([1e-10])
        .integrate_out(integrate_out);
    if let Some(seed) = seed {
        builder = builder.sens_seed(seed.to_vec(), 1);
    }
    builder
        .build_from_eqn(DiffSl::from_context(context, true))
        .unwrap()
}

/// Set the parameters, and the model of the first segment.
fn restart(problem: &mut Problem, p: &[f64]) {
    let p = V::from_vec(p.to_vec(), Default::default());
    problem.eqn_mut().set_params(&p);
    problem.eqn_mut().set_model_index(0);
}

/// Central differences of `f` along `dir` at [P].
fn central(mut f: impl FnMut(&[f64]) -> Vec<f64>, dir: &[f64], h: f64) -> Vec<f64> {
    let mut at = |e: f64| {
        let p: Vec<f64> = P.iter().zip(dir).map(|(p, d)| p + e * d).collect();
        f(&p)
    };
    let (plus, minus) = (at(h), at(-h));
    plus.iter()
        .zip(&minus)
        .map(|(a, b)| (a - b) / (2.0 * h))
        .collect()
}

fn unit(j: usize) -> Vec<f64> {
    (0..P.len()).map(|i| f64::from(u8::from(i == j))).collect()
}

/// Whether the loss is the integral of the output, or `0.5 Σ g(t_j)²` over the data times.
#[derive(Clone, Copy, PartialEq)]
enum Loss {
    Integral(f64),
    Data(usize),
}

/// The result of the staged adjoint: the loss, its gradient and its Hessian-vector product.
struct Staged {
    loss: f64,
    grad: Vec<f64>,
    hv: Vec<f64>,
}

/// The staged solves with one solver method. `$sens`, `$sens2`, `$adjoint2` and
/// `$adjoint2_from_state` are the constructors of the solvers, and the stages of the jumps are the
/// ones for a problem with (`mass`) or without (`no_mass`) a mass matrix.
macro_rules! staged_method {
    ($name:ident, $stages:tt,
     state: [$($state:tt)+], state2: [$($state2:tt)+],
     sens: [$($sens:tt)+], sens2: [$($sens2:tt)+],
     adjoint2: [$($adjoint2:tt)+], from_state: [$($from_state:tt)+]) => {
        // (no method is used in all the tests)
        #[allow(dead_code)]
        mod $name {
            use super::*;

            /// Solve to `t_final` (or to the stop, or to just after `max_resets` resets) with the
            /// first- and second-order sensitivities. Returns `y`, `s` and `s2`.
            pub fn forward2(
                problem: &mut Problem,
                p: &[f64],
                t_final: f64,
                max_resets: usize,
            ) -> [Vec<f64>; 3] {
                restart(problem, p);
                let mut state = problem.$($state2)+.unwrap();
                let mut nresets = 0;
                while nresets < max_resets {
                    let mut solver = problem.$($sens2)+(state).unwrap();
                    solver.set_stop_time(t_final).unwrap();
                    let root = loop {
                        match solver.step().unwrap() {
                            OdeSolverStopReason::RootFound(t, root) => {
                                solver.state_mut_back(t).unwrap();
                                break Some(root);
                            }
                            OdeSolverStopReason::TstopReached => break None,
                            OdeSolverStopReason::InternalTimestep => {}
                        }
                    };
                    state = solver.into_state();
                    let Some(root) = root.filter(|&root| root != STOP_ROOT) else {
                        break;
                    };
                    let mut s = state.as_mut();
                    let event = staged_method!(@event2 $stages, s, problem, root);
                    problem.eqn_mut().set_model_index(root);
                    staged_method!(@apply2 $stages, s, problem, event);
                    nresets += 1;
                }
                let state = state.as_ref();
                [state.y.clone_as_vec(), state.s.clone_as_vec(), state.s2.clone_as_vec()]
            }

            /// The staged forward solve with the checkpoints of the sensitivities: the loss, the
            /// checkpoints, and the solution of the outputs.
            #[allow(clippy::type_complexity)]
            pub fn forward(
                problem: &mut Problem,
                p: &[f64],
                loss: Loss,
            ) -> (
                f64,
                CheckpointingPath<Eqn, staged_method!(@state_type $name)>,
                Solution<V>,
            ) {
                restart(problem, p);
                let mut soln = match loss {
                    Loss::Integral(t_final) => Solution::new(t_final),
                    Loss::Data(n) => Solution::new_dense(T_EVAL[..n].to_vec()).unwrap(),
                };
                let mut path = Vec::new();
                let mut state = problem.$($state)+.unwrap();
                loop {
                    let solver = problem.$($sens)+(state).unwrap();
                    let solver = solver
                        .solve_soln_with_sens_checkpointing(&mut soln, &mut path, MAX_STEPS)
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
                    staged_method!(@apply1 $stages, s, problem, event);
                }
                let value = match loss {
                    Loss::Integral(_) => *state.as_ref().g.clone_as_vec().first().unwrap_or(&0.0),
                    Loss::Data(_) => {
                        (0..soln.ts.len()).map(|j| soln.ys.column(j)[0].powi(2)).sum::<f64>() / 2.0
                    }
                };
                (value, path, soln)
            }

            /// The staged backward pass over `path`, one solver for each segment.
            pub fn backward(
                problem: &mut Problem,
                mut path: CheckpointingPath<Eqn, staged_method!(@state_type $name)>,
                data: Option<&Solution<V>>,
            ) -> [Vec<f64>; 2] {
                let ctx = Default::default();
                let n = data.map_or(0, |soln| soln.ts.len());
                let t_eval = data.map_or(&[][..], |soln| &soln.ts);
                let mut dgdu = M::zeros(1, n, ctx);
                let mut d2 = M::zeros(1, n, ctx);
                for j in 0..n {
                    dgdu.set_index(0, j, data.unwrap().ys.column(j)[0]);
                    d2.set_index(0, j, 1.0);
                }
                let (dgdu, d2) = (&[&dgdu][..n.min(1)], &[&d2][..n.min(1)]);

                let model = |path: &CheckpointingPath<Eqn, _>| {
                    path.last()
                        .map_or(0, |segment| segment.terminal_reset_root_idx().unwrap())
                };
                let segment = path.pop().unwrap();
                problem.eqn_mut().set_model_index(model(&path));
                let replay = problem.$($sens)+(problem.$($state)+.unwrap()).unwrap();
                let mut solver = problem.$($adjoint2)+(vec![segment], Some(replay), None).unwrap();
                loop {
                    let (mut state, later) =
                        solver.solve_adjoint2_backwards_pass(t_eval, dgdu, d2).unwrap();
                    let Some(segment) = path.pop() else {
                        let state = state.as_ref();
                        return [state.sg.clone_as_vec(), state.sg2.clone_as_vec()];
                    };
                    let root = segment.terminal_reset_root_idx().unwrap();
                    let minus = segment.last_checkpoint().clone();
                    let plus = state
                        .as_mut()
                        .adjoint2_reset_plus::<Ls, _>(
                            problem,
                            &minus.as_ref(),
                            &later[0].first_checkpoint().as_ref(),
                        )
                        .unwrap();
                    problem.eqn_mut().set_model_index(model(&path));
                    let replay = problem.$($sens)+(problem.$($state)+.unwrap()).unwrap();
                    let (mut adjoint, mut adjoint2) = problem
                        .adjoint2_equations(vec![segment], Some(replay), None)
                        .unwrap();
                    state
                        .as_mut()
                        .apply_adjoint2_reset::<Ls, _, _>(
                            problem,
                            &mut adjoint,
                            &mut adjoint2,
                            root,
                            minus.as_ref(),
                            plus,
                        )
                        .unwrap();
                    solver = problem.$($from_state)+(state, adjoint, adjoint2).unwrap();
                }
            }

            /// The staged forward and backward passes.
            pub fn adjoint2(problem: &mut Problem, p: &[f64], loss: Loss) -> Staged {
                let (value, path, soln) = forward(problem, p, loss);
                let data = matches!(loss, Loss::Data(_)).then_some(&soln);
                let [grad, hv] = backward(problem, path, data);
                Staged { loss: value, grad, hv }
            }

            /// Check the staged second-order forward sensitivities against finite differences.
            pub fn check_forward(code: &str, t_final: f64) {
                let mut problem = problem(code, &P, false, None);
                let [y, s, s2] = forward2(&mut problem, &P, t_final, usize::MAX);
                let (n, np) = (y.len(), P.len());
                let pairs = problem.sens2_pairs();
                for k in 0..np {
                    let dy = central(
                        |p| forward2(&mut problem, p, t_final, usize::MAX)[0].clone(),
                        &unit(k),
                        1e-5,
                    );
                    assert_close("s", &s[k * n..(k + 1) * n], &dy, 1e-5);
                    let ds = central(
                        |p| forward2(&mut problem, p, t_final, usize::MAX)[1].clone(),
                        &unit(k),
                        1e-4,
                    );
                    for (i, _) in pairs.iter().enumerate().filter(|(_, pair)| pair.0 == k) {
                        let l = pairs[i].1;
                        assert_close("s2", &s2[i * n..(i + 1) * n], &ds[l * n..(l + 1) * n], 1e-4);
                    }
                }
            }

            /// Check the staged gradient and Hessian-vector product against finite differences.
            pub fn check_adjoint(code: &str, loss: Loss, nsegments: usize, end: Option<usize>) {
                let integrate_out = matches!(loss, Loss::Integral(_));
                let mut problem = problem(code, &P, integrate_out, Some(&DIR));
                let (value, path, _) = forward(&mut problem, &P, loss);
                assert_eq!(path.len(), nsegments);
                for (i, segment) in path[..nsegments - 1].iter().enumerate() {
                    assert_eq!(segment.terminal_reset_root_idx(), Some(i + 1));
                }
                let last = match path[nsegments - 1].end() {
                    SegmentEnd::Time => None,
                    SegmentEnd::Stop { root_idx, .. } => Some(root_idx),
                    end => panic!("the last segment ends at {end:?}"),
                };
                assert_eq!(last, end);
                for (i, segment) in path.iter().enumerate() {
                    assert_eq!(segment.start() == SegmentStart::Reset, i > 0);
                }

                let staged = adjoint2(&mut problem, &P, loss);
                assert_eq!(staged.loss, value);
                let grad: Vec<f64> = (0..P.len())
                    .map(|k| {
                        central(|p| vec![forward(&mut problem, p, loss).0], &unit(k), 1e-5)[0]
                    })
                    .collect();
                assert_close("gradient", &staged.grad, &grad, 1e-5);
                let hv = central(|p| adjoint2(&mut problem, p, loss).grad, &DIR, 1e-4);
                assert_close("Hessian-vector product", &staged.hv, &hv, 1e-4);
            }
        }
    };
    (@state_type bdf) => { crate::BdfState<V> };
    (@state_type $name:ident) => { crate::RkState<V> };
    (@event2 no_mass, $s:ident, $p:ident, $root:ident) => {
        $s.reset_event_sens2($p, $root).unwrap()
    };
    (@event2 mass, $s:ident, $p:ident, $root:ident) => {
        $s.reset_event_sens2_mass::<Ls, _>($p, $root).unwrap()
    };
    (@apply2 no_mass, $s:ident, $p:ident, $event:ident) => {
        $s.apply_reset_event_with_sens2($p, $event).unwrap()
    };
    (@apply2 mass, $s:ident, $p:ident, $event:ident) => {
        $s.apply_reset_event_with_sens2_mass::<Ls, _>($p, $event).unwrap()
    };
    (@apply1 no_mass, $s:ident, $p:ident, $event:ident) => {
        $s.apply_reset_event_with_sens($p, $event).unwrap()
    };
    (@apply1 mass, $s:ident, $p:ident, $event:ident) => {
        $s.apply_reset_event_with_sens_mass::<Ls, _>($p, $event).unwrap()
    };
}

staged_method!(bdf, mass, 
    state: [bdf_state_sens::<Ls>()], state2: [bdf_state_sens2::<Ls>()],
    sens: [bdf_solver_sens::<Ls>], sens2: [bdf_solver_sens2::<Ls>],
    adjoint2: [bdf_solver_adjoint2::<Ls, _>],
    from_state: [bdf_solver_adjoint2_from_state::<Ls, _>]);
staged_method!(tr_bdf2, mass, 
    state: [rk_state_sens_and_consistent::<Ls>(&crate::Tableau::tr_bdf2())],
    state2: [rk_state_sens2_and_consistent::<Ls>(&crate::Tableau::tr_bdf2())],
    sens: [tr_bdf2_solver_sens::<Ls>], sens2: [tr_bdf2_solver_sens2::<Ls>],
    adjoint2: [tr_bdf2_solver_adjoint2::<Ls, _>],
    from_state: [tr_bdf2_solver_adjoint2_from_state::<Ls, _>]);
staged_method!(esdirk34, mass, 
    state: [rk_state_sens_and_consistent::<Ls>(&crate::Tableau::esdirk34())],
    state2: [rk_state_sens2_and_consistent::<Ls>(&crate::Tableau::esdirk34())],
    sens: [esdirk34_solver_sens::<Ls>], sens2: [esdirk34_solver_sens2::<Ls>],
    adjoint2: [esdirk34_solver_adjoint2::<Ls, _>],
    from_state: [esdirk34_solver_adjoint2_from_state::<Ls, _>]);
staged_method!(tsit45, no_mass, 
    state: [rk_state_sens(&crate::Tableau::tsit45())],
    state2: [rk_state_sens2(&crate::Tableau::tsit45())],
    sens: [tsit45_solver_sens], sens2: [tsit45_solver_sens2],
    adjoint2: [tsit45_solver_adjoint2],
    from_state: [tsit45_solver_adjoint2_from_state]);

/// `y' = in_i[N] y`, with the root `y = 2` and the reset `y / 2`: after the reset the solution is
/// `exp(b (t - ln 2 / a))`.
#[test]
fn growth_after_reset_matches_exact() {
    const CODE: &str = "
        in_i { a = 1, b = 3 }
        u_i { y = 1 }
        F_i { in_i[N] * y }
        stop_i { 1, y - 2 }
        reset_i { y / 2 }
    ";
    let p = [1.0, 3.0];
    let ln2 = 2.0_f64.ln();
    let s = [3.0 * ln2, 0.0];
    // the pairs (a, a), (a, b), (b, b)
    let s2 = [-6.0 * ln2 + 9.0 * ln2 * ln2, ln2, 0.0];
    for forward2 in [
        bdf::forward2 as fn(&mut Problem, &[f64], f64, usize) -> [Vec<f64>; 3],
        tr_bdf2::forward2,
        tsit45::forward2,
    ] {
        let mut problem = problem(CODE, &p, false, None);
        let [y, ds, ds2] = forward2(&mut problem, &p, 2.0, 1);
        assert_close("y", &y, &[1.0], 1e-6);
        assert_close("s", &ds, &s, 1e-6);
        assert_close("s2", &ds2, &s2, 1e-5);
    }
}

/// The threshold of the root uses `N`: the time of the reset changes with the input of the model
/// before the reset (`c0`), and not with that of the model after it (`c1`).
#[test]
fn root_with_model_index_uses_old_model() {
    const CODE: &str = "
        in_i { c0 = 2, c1 = 5 }
        u_i { y = 1 }
        F_i { y }
        stop_i { 1, y - in_i[N] }
        reset_i { 1 }
        out_i { y }
    ";
    let p = [2.0, 5.0];
    // y = exp(t - ln c0) after the reset
    let y = 1.0_f64.exp() / 2.0;
    let mut forward = problem(CODE, &p, false, None);
    let [_, s, s2] = tsit45::forward2(&mut forward, &p, 1.0, usize::MAX);
    assert_close("s", &s, &[-y / 2.0, 0.0], 1e-6);
    assert_close("s2", &s2, &[y / 2.0, 0.0, 0.0], 1e-6);

    // the integral is (c0 - 1) + (y - 1)
    let mut adjoint = problem(CODE, &p, true, Some(&[1.0, 0.0]));
    let staged = tsit45::adjoint2(&mut adjoint, &p, Loss::Integral(1.0));
    assert_close("loss", &[staged.loss], &[y], 1e-6);
    assert_close("gradient", &staged.grad, &[1.0 - y / 2.0, 0.0], 1e-6);
    assert_close("Hessian-vector product", &staged.hv, &[y / 2.0, 0.0], 1e-6);
}

#[test]
fn forward_ode() {
    bdf::check_forward(ODE, T_FIXED);
    tsit45::check_forward(ODE, T_FIXED);
}

#[test]
fn forward_dae() {
    bdf::check_forward(DAE, T_FIXED);
}

#[test]
fn adjoint_ode_integral() {
    tsit45::check_adjoint(ODE, Loss::Integral(T_FIXED), 3, None);
    bdf::check_adjoint(ODE, Loss::Integral(T_FIXED), 3, None);
}

#[test]
fn adjoint_ode_data() {
    tsit45::check_adjoint(ODE, Loss::Data(6), 3, None);
    esdirk34::check_adjoint(ODE, Loss::Data(6), 3, None);
}

#[test]
fn adjoint_ode_stop() {
    tsit45::check_adjoint(ODE, Loss::Integral(T_LONG), 3, Some(STOP_ROOT));
    tsit45::check_adjoint(ODE, Loss::Data(7), 3, Some(STOP_ROOT));
}

#[test]
fn adjoint_dae_integral() {
    bdf::check_adjoint(DAE, Loss::Integral(T_FIXED), 3, None);
}

#[test]
fn adjoint_dae_data() {
    esdirk34::check_adjoint(DAE, Loss::Data(6), 3, None);
}

#[test]
fn adjoint_dae_stop() {
    for loss in [Loss::Integral(T_LONG), Loss::Data(7)] {
        esdirk34::check_adjoint(DAE, loss, 3, Some(STOP_ROOT));
        // the BDF gradient is not accurate enough for finite differences of it
        let integrate_out = matches!(loss, Loss::Integral(_));
        let mut problem = problem(DAE, &P, integrate_out, Some(&DIR));
        let expected = esdirk34::adjoint2(&mut problem, &P, loss);
        let staged = bdf::adjoint2(&mut problem, &P, loss);
        assert_close("BDF gradient", &staged.grad, &expected.grad, 1e-5);
        assert_close("BDF Hessian-vector product", &staged.hv, &expected.hv, 1e-5);
    }
}

/// The staged discrete adjoint of [crate::StepVjp], with a model index for each segment.
#[test]
fn discrete_adjoint_data() {
    macro_rules! check {
        ($($code:expr, $solver:ident $(::<$ls:ty>)?, $from_state:ident;)+) => {$({
            let mut problem = problem($code, &P, false, Some(&DIR));
            let expected = esdirk34::adjoint2(&mut problem, &P, Loss::Data(6)).grad;

            restart(&mut problem, &P);
            let mut soln = Solution::new_dense(T_EVAL[..6].to_vec()).unwrap();
            let mut solver = problem.$solver$(::<$ls>)?().unwrap();
            let mut tape = DenseVjpTape::new(&solver);
            loop {
                solver = solver.solve_soln_vjp(&mut soln, &mut tape).unwrap();
                if soln.is_complete() {
                    break;
                }
                let Some(OdeSolverStopReason::RootFound(_, root)) = soln.stop_reason else {
                    panic!("the solve stopped before the last time with no root");
                };
                let state = solver.into_state();
                problem.eqn_mut().set_model_index(root);
                solver = problem.$from_state$(::<$ls>)?(state).unwrap();
            }

            drop(solver);
            let mut pass = VjpPass::new(&problem, &tape, &soln.ys).unwrap();
            assert_eq!(pass.next_segment(), Some(2));
            while let Some(segment) = pass.next_segment() {
                let root = tape.reset_root_idx(segment);
                assert_eq!(root.unwrap_or(0), segment);
                problem.eqn_mut().set_model_index(segment);
                let end = tape.segment_end(segment).clone();
                let mut solver = problem.$from_state$(::<$ls>)?(end).unwrap();
                solver.solve_dense_vjp_bkwd_segment(&mut pass).unwrap();
            }
            let grad = pass.into_gradient().unwrap().clone_as_vec();
            assert_close(stringify!($code $solver), &grad, &expected, 1e-5);
        })+};
    }
    check! {
        ODE, tsit45, tsit45_solver;
        ODE, bdf::<Ls>, bdf_solver;
        DAE, bdf::<Ls>, bdf_solver;
        DAE, tr_bdf2::<Ls>, tr_bdf2_solver;
        DAE, esdirk34::<Ls>, esdirk34_solver;
        DAE_TENSOR, esdirk34::<Ls>, esdirk34_solver;
    }
}

/// As [discrete_adjoint_data], for [crate::StepVjp2].
#[test]
fn discrete_adjoint2_data() {
    macro_rules! check {
        ($($code:expr, $solver:ident $(::<$ls:ty>)?, $from_sens:ident, $from_state:ident;)+) => {$({
            let mut problem = problem($code, &P, false, Some(&DIR));
            let expected = esdirk34::adjoint2(&mut problem, &P, Loss::Data(6));

            restart(&mut problem, &P);
            let mut soln = Solution::new_dense(T_EVAL[..6].to_vec()).unwrap();
            let mut solver = problem.$solver$(::<$ls>)?().unwrap();
            let mut tape = DenseVjpTape::new(&solver);
            loop {
                solver = solver.solve_soln_vjp2(&mut soln, &mut tape).unwrap();
                if soln.is_complete() {
                    break;
                }
                let Some(OdeSolverStopReason::RootFound(_, root)) = soln.stop_reason else {
                    panic!("the solve stopped before the last time with no root");
                };
                let state = solver.into_state();
                problem.eqn_mut().set_model_index(root);
                solver = problem.$from_sens$(::<$ls>)?(state).unwrap();
            }

            drop(solver);
            // the loss is `0.5 Σ g²`, with one direction
            let mut pass = VjpPass2::new(&problem, &tape, &soln.ys, &soln.y_sens[0]).unwrap();
            assert_eq!(pass.next_segment(), Some(2));
            while let Some(segment) = pass.next_segment() {
                let root = tape.reset_root_idx(segment);
                assert_eq!(root.unwrap_or(0), segment);
                problem.eqn_mut().set_model_index(segment);
                let end = tape.segment_end(segment).clone();
                let mut solver = problem.$from_state$(::<$ls>)?(end).unwrap();
                solver.solve_dense_vjp2_bkwd_segment(&mut pass).unwrap();
            }
            let (grad, hv) = pass.into_derivatives().unwrap();
            let name = stringify!($code $solver);
            assert_close(name, &grad.clone_as_vec(), &expected.grad, 1e-5);
            assert_close(name, &hv.clone_as_vec(), &expected.hv, 1e-5);
        })+};
    }
    check! {
        ODE, tsit45_sens, tsit45_solver_sens, tsit45_solver;
        ODE, bdf_sens::<Ls>, bdf_solver_sens, bdf_solver;
        DAE, bdf_sens::<Ls>, bdf_solver_sens, bdf_solver;
        DAE, tr_bdf2_sens::<Ls>, tr_bdf2_solver_sens, tr_bdf2_solver;
        DAE, esdirk34_sens::<Ls>, esdirk34_solver_sens, esdirk34_solver;
        DAE_TENSOR, esdirk34_sens::<Ls>, esdirk34_solver_sens, esdirk34_solver;
    }
}

#[test]
fn tensor_with_model_index_forward() {
    tsit45::check_forward(ODE_TENSOR, T_FIXED);
    bdf::check_forward(DAE_TENSOR, T_FIXED);
}

#[test]
fn tensor_with_model_index_adjoint_ode() {
    tsit45::check_adjoint(ODE_TENSOR, Loss::Integral(T_FIXED), 3, None);
    tsit45::check_adjoint(ODE_TENSOR, Loss::Data(7), 3, Some(STOP_ROOT));
}

#[test]
fn tensor_with_model_index_adjoint_dae() {
    esdirk34::check_adjoint(DAE_TENSOR, Loss::Data(6), 3, None);
    esdirk34::check_adjoint(DAE_TENSOR, Loss::Integral(T_LONG), 3, Some(STOP_ROOT));
}

/// A last segment that ends at a reset has no stop-time correction: the gradient of the integral
/// up to the reset is that at a fixed time.
#[test]
fn last_segment_at_a_reset_has_no_stop_correction() {
    let mut problem = problem(ODE, &P, true, Some(&DIR));
    let (_, mut path, _) = tsit45::forward(&mut problem, &P, Loss::Integral(T_FIXED));
    path.truncate(1);
    assert_eq!(path[0].terminal_reset_root_idx(), Some(1));
    let t_reset = path[0].last_checkpoint().as_ref().t;
    let [grad, hv] = tsit45::backward(&mut problem, path, None);

    // a fixed time just before the reset
    let loss = Loss::Integral(t_reset - 1e-8);
    let (_, path, _) = tsit45::forward(&mut problem, &P, loss);
    assert_eq!((path.len(), path[0].end()), (1, SegmentEnd::Time));
    let [expected, expected_hv] = tsit45::backward(&mut problem, path, None);
    assert_close("gradient", &grad, &expected, 1e-6);
    assert_close("Hessian-vector product", &hv, &expected_hv, 1e-6);
}

/// Data exactly at a reset belongs to the segment before the reset: with a constant model, the
/// staged pass agrees with one pass over the full path.
#[test]
fn data_at_a_reset_is_used_one_time() {
    const CODE: &str = "
        in_i { a = 1, c = 2 }
        u_i { y = 1 }
        F_i { a * y }
        stop_i { 1, y - c }
        reset_i { y / 2 }
        out_i { a * y * y }
    ";
    let p = [1.0, 2.0];
    let mut problem = problem(CODE, &p, false, Some(&[0.7, -0.4]));
    let (_, path, _) = tsit45::forward(&mut problem, &p, Loss::Integral(1.2));
    let t_reset = path[0].last_checkpoint().as_ref().t;

    // the same steps again, with a data time at the reset
    let t_eval = vec![0.3, t_reset, 1.0, 1.2];
    let mut soln = Solution::new_dense(t_eval.clone()).unwrap();
    let mut path = Vec::new();
    let tableau = crate::Tableau::tsit45();
    let solver = problem
        .tsit45_solver_sens(problem.rk_state_sens(&tableau).unwrap())
        .unwrap()
        .solve_soln_with_sens_checkpointing(&mut soln, &mut path, None)
        .unwrap();
    let mut state = solver.into_state();
    assert_eq!(state.as_ref().t, t_reset);
    state.as_mut().apply_reset_with_sens(&problem, 1).unwrap();
    problem
        .tsit45_solver_sens(state)
        .unwrap()
        .solve_soln_with_sens_checkpointing(&mut soln, &mut path, None)
        .unwrap();
    assert_eq!(path.len(), 2);

    let mut dgdu = M::zeros(1, t_eval.len(), Default::default());
    let mut d2 = M::zeros(1, t_eval.len(), Default::default());
    for j in 0..t_eval.len() {
        dgdu.set_index(0, j, soln.ys.column(j)[0]);
        d2.set_index(0, j, 1.0);
    }
    let replay = problem.tsit45_sens().unwrap();
    let (full, _) = problem
        .tsit45_solver_adjoint2(path.clone(), Some(replay), None)
        .unwrap()
        .solve_adjoint2_backwards_pass(&t_eval, &[&dgdu], &[&d2])
        .unwrap();
    let full = [
        full.as_ref().sg.clone_as_vec(),
        full.as_ref().sg2.clone_as_vec(),
    ];
    let [grad, hv] = tsit45::backward(&mut problem, path.clone(), Some(&soln));
    assert_close("gradient", &grad, &full[0], 1e-6);
    assert_close("Hessian-vector product", &hv, &full[1], 1e-6);

    // the first-order pass, with its stages for a problem with no mass matrix
    let first = path.remove(0);
    let replay = problem.tsit45().unwrap();
    let (mut state, later) = problem
        .tsit45_solver_adjoint(path, Some(replay), None)
        .unwrap()
        .solve_adjoint_backwards_pass(&t_eval, &[&dgdu])
        .unwrap();
    let minus = first.last_checkpoint().clone();
    let plus = state
        .as_mut()
        .adjoint_reset_plus(
            &problem,
            &minus.as_ref(),
            &later[0].first_checkpoint().as_ref(),
        )
        .unwrap();
    let replay = problem.tsit45().unwrap();
    let mut adjoint = problem
        .adjoint_equations(vec![first], Some(replay), None)
        .unwrap();
    state
        .as_mut()
        .apply_adjoint_reset(&problem, &mut adjoint, 1, minus.as_ref(), plus)
        .unwrap();
    let (state, _) = problem
        .tsit45_solver_adjoint_from_state(state, adjoint)
        .unwrap()
        .solve_adjoint_backwards_pass(&t_eval, &[&dgdu])
        .unwrap();
    assert_close(
        "first-order gradient",
        &state.as_ref().sg.clone_as_vec(),
        &full[0],
        1e-6,
    );
}

/// The event of one order cannot be used for the jump of the other order.
#[test]
fn event_of_the_other_order_is_an_error() {
    let problem = problem(ODE, &P, false, None);
    let tableau = crate::Tableau::tsit45();
    let mut state = problem.rk_state_sens2(&tableau).unwrap();
    let mut state = state.as_mut();
    let event = state.reset_event_sens(&problem, 1).unwrap();
    let err = state
        .apply_reset_event_with_sens2(&problem, event)
        .unwrap_err();
    assert!(err.to_string().contains("reset_event_sens2"), "{err}");
    let event = state.reset_event_sens2(&problem, 1).unwrap();
    let err = state
        .apply_reset_event_with_sens(&problem, event)
        .unwrap_err();
    assert!(err.to_string().contains("apply_reset_with_sens2"), "{err}");
}

/// Each stage makes its solver at the state before the reset. The equations after the reset are not
/// finite there.
#[test]
fn discrete_adjoint2_not_finite_before_reset() {
    const CODE: &str = "
        in_i { k = 1, q = 0.5 }
        c_i { 10, 0.8 }
        u_i { y = 0.5 }
        F_i { k * (y + log(c_i[N] - y)) }
        stop_i { y - 0.9 }
        reset_i { q * y }
    ";
    const P: [f64; 2] = [1.0, 0.5];
    const DIR: [f64; 2] = [0.6, -0.4];
    macro_rules! check {
        ($($solver:ident $(::<$ls:ty>)?, $from_sens:ident, $from_state:ident;)+) => {$({
            let what = stringify!($solver);
            let solve = |p: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
                let mut problem = problem(CODE, p, false, Some(&DIR));
                restart(&mut problem, p);
                let mut soln = Solution::new_dense(vec![0.1, 0.3, 0.5]).unwrap();
                let mut solver = problem.$solver$(::<$ls>)?().unwrap();
                let mut tape = DenseVjpTape::new(&solver);
                while !soln.is_complete() {
                    solver = solver.solve_soln_vjp2(&mut soln, &mut tape).expect(what);
                    if tape.stop().is_none() {
                        break;
                    }
                    let state = solver.into_state();
                    problem.eqn_mut().set_model_index(1);
                    solver = problem.$from_sens$(::<$ls>)?(state).expect(what);
                }
                drop(solver);
                assert!(tape.reset_root_idx(1).is_some());
                let loss = (0..3).map(|j| 0.5 * soln.ys[(0, j)].powi(2)).sum();
                let mut pass = VjpPass2::new(&problem, &tape, &soln.ys, &soln.y_sens[0]).unwrap();
                while let Some(segment) = pass.next_segment() {
                    problem.eqn_mut().set_model_index(segment);
                    let end = tape.segment_end(segment).clone();
                    let mut solver = problem.$from_state$(::<$ls>)?(end).unwrap();
                    solver.solve_dense_vjp2_bkwd_segment(&mut pass).unwrap();
                }
                let (grad, hv) = pass.into_derivatives().unwrap();
                (loss, grad.clone_as_vec(), hv.clone_as_vec())
            };
            let at = |e: f64| solve(&[P[0] + e * DIR[0], P[1] + e * DIR[1]]);
            let h = 1e-4;
            let (_, grad, hv) = at(0.0);
            let (plus, minus) = (at(h), at(-h));
            let slope = grad[0] * DIR[0] + grad[1] * DIR[1];
            assert_close(what, &[slope], &[(plus.0 - minus.0) / (2.0 * h)], 1e-5);
            let hv_fd = [0, 1].map(|i| (plus.1[i] - minus.1[i]) / (2.0 * h));
            assert_close(what, &hv, &hv_fd, 1e-5);
        })+};
    }
    check! {
        tsit45_sens, tsit45_solver_sens, tsit45_solver;
        esdirk34_sens::<Ls>, esdirk34_solver_sens, esdirk34_solver;
        bdf_sens::<Ls>, bdf_solver_sens, bdf_solver;
    }
}
