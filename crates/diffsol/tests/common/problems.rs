//! Problems that more than one test file uses.

use diffsol::{
    ode_equations::test_models::{
        ad_test_model::{ad_test_problem, AdTestEqn},
        hessian_models::{model_problem_batched, HessModel, ModelEqn},
    },
    Matrix, NalgebraMat, OdeEquationsImplicitSens, OdeSolverProblem, Op, Vector,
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

/// As [controlled], with the directions `seed` of the sensitivities.
pub fn seeded<Eqn: OdeEquationsImplicitSens<T = f64>>(
    problem: OdeSolverProblem<Eqn>,
    seed: &[f64],
    ndirections: usize,
) -> OdeSolverProblem<Eqn> {
    let mut problem = controlled(problem);
    set_seed(&mut problem, seed, ndirections);
    problem
}

/// One of the models with the solution [super::logistic_at], with the sensitivities, the gradients
/// and the integrals in the error control.
pub fn logistic<D: HessModel, M: Matrix<T = f64>>() -> OdeSolverProblem<ModelEqn<D, M>> {
    logistic_lanes(1)
}

/// As [logistic], with two lanes.
pub fn logistic_batched<D: HessModel, M: Matrix<T = f64>>() -> OdeSolverProblem<ModelEqn<D, M>> {
    logistic_lanes(2)
}

fn logistic_lanes<D: HessModel, M: Matrix<T = f64>>(
    nbatch: usize,
) -> OdeSolverProblem<ModelEqn<D, M>> {
    const TOL: f64 = 1e-8;
    let problem = model_problem_batched::<D, M>(&LOGISTIC_P, TOL, TOL, nbatch);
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
    use super::super::{columns, data_loss, to_vec};
    use diffsol::{
        ode_equations::diffsl::{DiffSl, DiffSlCompileOptions, DiffSlContext},
        LlvmModule, NalgebraLU, NalgebraMat, OdeBuilder, OdeEquations, OdeMethod, OdeSolverMethod,
        OdeSolverProblem, OdeSolverState, OdeSolverStopReason, SdirkMethod, Solution,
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

    /// The parameters of the models.
    pub const P: [f64; 4] = [1.0, 0.9, 0.8, 0.5];
    /// The root where the solve stops, with no reset.
    pub const STOP_ROOT: usize = 3;
    /// In the third segment, before [STOP_ROOT].
    pub const T_FIXED: f64 = 1.5;

    /// Times in all the segments. The last is after the stop.
    pub const T_EVAL: [f64; 7] = [0.3, 0.6, 0.9, 1.1, 1.35, 1.5, 3.0];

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

    /// The first data loss at `t_eval`, before [STOP_ROOT], of a staged ESDIRK34 solve with the
    /// model index of the last root.
    pub fn data_loss_of_solve(problem: &mut Problem, p: &[f64], t_eval: &[f64]) -> f64 {
        let esdirk34 = SdirkMethod::<NalgebraLU<f64>, _>::esdirk34();
        restart(problem, p);
        let mut soln = Solution::new_dense(t_eval.to_vec()).unwrap();
        let mut state = esdirk34.state(problem).unwrap();
        loop {
            state = esdirk34
                .solver_from_state(problem, state)
                .unwrap()
                .solve_soln(&mut soln)
                .unwrap()
                .into_state();
            if soln.is_complete() {
                break;
            }
            let Some(OdeSolverStopReason::RootFound(_, root)) = soln.stop_reason else {
                panic!("the solve stopped with no root");
            };
            // the reset function is that of the model after the reset
            problem.eqn_mut().set_model_index(root);
            state
                .as_mut()
                .apply_reset_with_mass::<NalgebraLU<f64>, _>(problem)
                .unwrap();
        }
        let ys = columns(&soln.ys);
        data_loss(0, 0, ys.len(), |j| to_vec(&ys[j]))
    }

    /// Set the parameters, and the model of the first segment.
    pub fn restart(problem: &mut Problem, p: &[f64]) {
        let p = diffsol::Vector::from_vec(p.to_vec(), Default::default());
        problem.eqn_mut().set_params(&p);
        problem.eqn_mut().set_model_index(0);
    }
}

/// The AD test model at `p = (1.5, 3, 1)`, whose initial state depends on the parameters. The
/// tolerances are 1e-6 and 1e-10.
pub fn ad_test<M: Matrix<T = f64>>(dae: bool) -> OdeSolverProblem<AdTestEqn<M>> {
    let mut problem = ad_test_problem::<M>([1.5, 3.0, 1.0], dae, 1e-6);
    problem.atol.fill(1e-10);
    problem
}
