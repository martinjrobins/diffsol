//! Problems that more than one test file uses.

use diffsol::{
    ode_equations::test_models::{
        ad_test_model::{ad_test_problem, AdTestEqn},
        hessian_models::{
            model_problem, model_problem_batched, HessModel, ModelEqn, Robertson, TimeReset,
        },
    },
    Matrix, NalgebraMat, OdeEquations, OdeEquationsImplicitSens, OdeSolverProblem, Op, Vector,
};

use super::{set_seed, LOGISTIC_P};

/// The matrix of the reference solves, which is the fastest one for small problems.
pub type Dense = NalgebraMat<f64>;

/// `problem` with the sensitivities in the error control, with the tolerances of the states.
pub fn controlled<Eqn: OdeEquationsImplicitSens<T = f64>>(
    mut problem: OdeSolverProblem<Eqn>,
) -> OdeSolverProblem<Eqn> {
    problem.sens_rtol = Some(problem.rtol);
    problem.sens_atol = Some(problem.atol.clone());
    problem
}

/// `problem` with only the states in the error control.
pub fn uncontrolled<Eqn: OdeEquations<T = f64>>(
    mut problem: OdeSolverProblem<Eqn>,
) -> OdeSolverProblem<Eqn> {
    (problem.sens_rtol, problem.sens_atol) = (None, None);
    problem
}

/// As [controlled], with the directions `seed` of the sensitivities.
pub fn seeded<Eqn: OdeEquationsImplicitSens<T = f64>>(
    problem: OdeSolverProblem<Eqn>,
    seed: &[f64],
) -> OdeSolverProblem<Eqn> {
    let mut problem = controlled(problem);
    set_seed(&mut problem, seed);
    problem
}

/// One of the models with the solution [super::logistic_at], with the sensitivities, the gradients
/// and the integrals in the error control.
pub fn logistic<D: HessModel, M: Matrix<T = f64>>() -> OdeSolverProblem<ModelEqn<D, M>> {
    logistic_lanes(&LOGISTIC_P, 1)
}

/// As [logistic], with two lanes.
pub fn logistic_batched<D: HessModel, M: Matrix<T = f64>>() -> OdeSolverProblem<ModelEqn<D, M>> {
    logistic_lanes(&LOGISTIC_P, 2)
}

/// [TimeReset] with the error `e` of the time of its root, in two lanes.
pub fn time_reset<const N: usize, M: Matrix<T = f64>>(
    e: f64,
) -> OdeSolverProblem<ModelEqn<TimeReset<N>, M>> {
    let [r, k, y0] = LOGISTIC_P;
    time_reset_with_params(&[r, k, y0, e])
}

/// As [time_reset], for `p = (r, k, y0, e)`.
pub fn time_reset_with_params<const N: usize, M: Matrix<T = f64>>(
    p: &[f64],
) -> OdeSolverProblem<ModelEqn<TimeReset<N>, M>> {
    logistic_lanes(p, 2)
}

/// As [time_reset], but it starts just before `t = 1` and takes steps much smaller than the window of
/// the root.
pub fn time_reset_small_steps<M: Matrix<T = f64>>(
    e: f64,
) -> OdeSolverProblem<ModelEqn<TimeReset<1>, M>> {
    let mut problem = time_reset(e);
    (problem.t0, problem.h0) = (1.0 - 1e-7, 1e-9);
    problem.ode_options.max_timestep = 2e-9;
    problem
}

/// Errors `e` of the time of the root of [time_reset], and the times of a dense solve with a time
/// exactly at its `nresets` resets, which can be the last time. Two roots have different times.
pub fn time_reset_cases(nresets: usize) -> Vec<(f64, &'static [f64])> {
    let t_evals: [&[f64]; 2] = [&[0.3, 1.0, 1.5], &[0.3, 1.0]];
    [0.0, 1e-12, -1e-12, 1e-9, -1e-9]
        .into_iter()
        .filter(|&e| nresets == 1 || f64::abs(e) > 1e-10)
        .flat_map(|e| t_evals.map(|t_eval| (e, t_eval)))
        .collect()
}

fn logistic_lanes<D: HessModel, M: Matrix<T = f64>>(
    p: &[f64],
    nbatch: usize,
) -> OdeSolverProblem<ModelEqn<D, M>> {
    const TOL: f64 = 1e-8;
    let problem = model_problem_batched::<D, M>(p, TOL, TOL, nbatch);
    let mut problem = controlled(problem);
    let ctx = problem.context().clone();
    let atol = |n| Some(M::V::from_element(n, TOL, ctx.clone()));
    (problem.param_rtol, problem.param_atol) = (Some(TOL), atol(D::NP));
    (problem.out_rtol, problem.out_atol) = (Some(TOL), atol(problem.eqn.nout()));
    problem
}

/// Two directions of the parameters `(r, k, y0)` of [logistic].
pub const SEED: [f64; 6] = [0.3, -2.0, 0.5, 0.0, 0.0, 1.0];
/// Two directions for each lane of [logistic_batched].
pub const SEED_BATCHED: [f64; 12] = [2.0, 0.0, 0.5, 0.0, 2.0, -1.0, 0.3, 0.1, 0.0, -1.0, 0.0, 1.0];

/// Models with an input for each segment of a staged solve, compiled from DiffSL.
#[cfg(feature = "diffsl-llvm")]
pub mod model_index {
    use diffsol::{
        ode_equations::diffsl::{DiffSl, DiffSlCompileOptions, DiffSlContext},
        LlvmModule, NalgebraMat, OdeBuilder, OdeEquations, OdeSolverProblem,
    };

    type M = NalgebraMat<f64>;
    pub type Eqn = DiffSl<M, LlvmModule>;
    pub type Problem = OdeSolverProblem<Eqn>;

    /// All the functions use the model index `N`. Root `k` is active for `N = k - 1`: roots 1 and
    /// 2 apply a reset, and the solve stops at root 3 (if it gets there, at t = 1.8).
    pub const ODE: &str = "
        in_i { p0 = 1.0, p1 = 0.9, p2 = 0.8, q = 0.5 }
        u_i { y = 1 }
        F_i { in_i[N] * y * (1 - 0.05 * y) }
        stop_i { 1, y - 2 * in_i[N], y - 3.5 * in_i[N], y - 6 * in_i[N] }
        reset_i { y * (1 + 0.1 * in_i[N]) + 0.05 * q * t }
        out_i { in_i[N] * y + 0.1 * q * y * y }
    ";

    /// As [ODE], with a mass matrix and an algebraic state `z`, whose constraint uses `N`.
    pub const DAE: &str = "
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
    pub const ODE_TENSOR: &str = "
        in_i { p0 = 1.0, p1 = 0.9, p2 = 0.8, q = 0.5 }
        k_i { p0 * (1 + 0.1 * q), p1 * p1, p2 + 0.1 * q * q }
        u_i { y = 1 }
        F_i { k_i[N] * y * (1 - 0.05 * y) }
        stop_i { 1, y - 2 * k_i[N], y - 3.5 * k_i[N], y - 6 * k_i[N] }
        reset_i { y * (1 + 0.1 * k_i[N]) + 0.05 * q * t }
        out_i { k_i[N] * y + 0.1 * q * y * y }
    ";

    /// As [DAE], with the tensor of [ODE_TENSOR].
    pub const DAE_TENSOR: &str = "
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

    /// [DAE] with no algebraic state. The reset uses `z` from before the reset, so from `N - 1`.
    const DAE_EXPLICIT: &str = "
        in_i { p0 = 1.0, p1 = 0.9, p2 = 0.8, q = 0.5 }
        u_i { y = 1 }
        z { y + 0.1 * q * in_i[N] * y * y }
        F_i { in_i[N] * y * (1 - 0.05 * z) }
        stop_i { 1, z - 2 * in_i[N], z - 3.5 * in_i[N], z - 6 * in_i[N] }
        reset_i { y * (1 + 0.1 * in_i[N]) + 0.05 * q * t + 0.01 * (y + 0.1 * q * in_i[N - 1] * y * y) }
        out_i { in_i[N] * z + 0.1 * q * y * y }
    ";

    /// As [DAE_EXPLICIT], for [DAE_TENSOR].
    const DAE_TENSOR_EXPLICIT: &str = "
        in_i { p0 = 1.0, p1 = 0.9, p2 = 0.8, q = 0.5 }
        k_i { p0 * (1 + 0.1 * q), p1 * p1, p2 + 0.1 * q * q }
        u_i { y = 1 }
        z { y + 0.1 * q * k_i[N] * y * y }
        F_i { k_i[N] * y * (1 - 0.05 * z) }
        stop_i { 1, z - 2 * k_i[N], z - 3.5 * k_i[N], z - 6 * k_i[N] }
        reset_i { y * (1 + 0.1 * k_i[N]) + 0.05 * q * t + 0.01 * (y + 0.1 * q * k_i[N - 1] * y * y) }
        out_i { k_i[N] * z + 0.1 * q * y * y }
    ";

    /// The model `code` with no algebraic state, for accurate reference solves with tsit45.
    pub fn explicit(code: &str) -> &str {
        match code {
            DAE => DAE_EXPLICIT,
            DAE_TENSOR => DAE_TENSOR_EXPLICIT,
            _ => code,
        }
    }

    /// The parameters of the models.
    pub const P: [f64; 4] = [1.0, 0.9, 0.8, 0.5];
    /// The root where the solve stops, with no reset.
    pub const STOP_ROOT: usize = 3;
    /// In the third segment, before [STOP_ROOT].
    pub const T_FIXED: f64 = 1.5;

    /// Times in all the segments. The last is after the stop.
    pub const TO_STOP: &[f64] = &[0.3, 0.6, 0.9, 1.1, 1.35, 1.5, 3.0];
    /// [TO_STOP], without the last time.
    pub const TO_FIXED_TIME: &[f64] = TO_STOP.split_at(6).0;
    /// A direction of the Hessian-vector products.
    pub const DIRECTION: [f64; 4] = [0.6, -0.4, 0.9, 0.3];

    /// The logistic model with resets, `LogisticReset`, with no use of `N`.
    pub const LOGISTIC_RESET: &str = "
        in_i { r = 2.0, k = 2.0, y0 = 1.0 }
        u_i { y = y0 }
        F_i { r * y * (1 - y / k) }
        stop_i { y * y / k - k / 2 - r * t * y / 10 }
        reset_i { y0 * y * y / k * (1 + t * t / 20) }
        out_i { y * y }
    ";

    /// The problem of the model `code`, with all the sensitivities in the error control.
    pub fn problem(code: &str, p: &[f64], tol: f64) -> Problem {
        let options = DiffSlCompileOptions {
            second_order: true,
            ..Default::default()
        };
        let context =
            DiffSlContext::<M, LlvmModule>::new(code, options, Default::default()).unwrap();
        OdeBuilder::<M>::new()
            .p(p.to_vec())
            .rtol(tol)
            .atol([tol])
            .sens_rtol(tol)
            .sens_atol([tol])
            .out_rtol(tol)
            .out_atol([tol])
            .param_rtol(tol)
            .param_atol([tol])
            .build_from_eqn(DiffSl::from_context(context, true))
            .unwrap()
    }

    /// Set the parameters, and the model of the first segment.
    pub fn restart(problem: &mut Problem, p: &[f64]) {
        let p = diffsol::Vector::from_vec(p.to_vec(), Default::default());
        problem.eqn_mut().set_params(&p);
        problem.eqn_mut().set_model_index(0);
    }
}

/// The parameters of the AD test model.
pub const AD_TEST_P: [f64; 3] = [1.5, 3.0, 1.0];

/// The AD test model at [AD_TEST_P], whose initial state depends on the parameters. The
/// tolerances are 1e-6 and 1e-10.
pub fn ad_test<M: Matrix<T = f64>>(dae: bool) -> OdeSolverProblem<AdTestEqn<M>> {
    let mut problem = ad_test_problem::<M>(AD_TEST_P, dae, 1e-6);
    problem.atol.fill(1e-10);
    problem
}

/// The times of the solves of the Robertson models.
pub const ROBERTSON_T_EVAL: [f64; 5] = [0.4, 4.0, 40.0, 400.0, 4000.0];

/// The Robertson model with second derivatives, as an ODE or a DAE.
pub fn robertson_model<const DAE: bool, M: Matrix<T = f64>>(
    rtol: f64,
    atol: f64,
) -> OdeSolverProblem<ModelEqn<Robertson<DAE>, M>> {
    model_problem(&[0.04, 1e4, 3e7], rtol, atol)
}
