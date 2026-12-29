use super::exact_solution;
use crate::{
    ode_solver::problem::OdeSolverSolution, scalar::Scalar, Context, Matrix, OdeBuilder,
    OdeEquationsImplicit, OdeEquationsImplicitAdjoint, OdeEquationsImplicitSens, OdeSolverProblem,
};
use num_traits::{FromPrimitive, One, Zero};

// dy/dt = -ky, y(0) = y0, with two equal states and p = [k, y0]. The transposed products of the
// adjoint operators have a minus sign: y = -J^T v.
fn exponential_decay<M: Matrix>(x: &[M::T], p: &[M::T], _t: M::T, y: &mut [M::T]) {
    for (y, x) in y.iter_mut().zip(x.iter()) {
        *y = -p[0] * *x;
    }
}

fn exponential_decay_jacobian<M: Matrix>(
    _x: &[M::T],
    p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    for (y, v) in y.iter_mut().zip(v.iter()) {
        *y = -p[0] * *v;
    }
}

fn exponential_decay_jacobian_adjoint<M: Matrix>(
    _x: &[M::T],
    p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    for (y, v) in y.iter_mut().zip(v.iter()) {
        *y = p[0] * *v;
    }
}

fn exponential_decay_sens<M: Matrix>(
    x: &[M::T],
    _p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    for (y, x) in y.iter_mut().zip(x.iter()) {
        *y = -v[0] * *x;
    }
}

fn exponential_decay_sens_adjoint<M: Matrix>(
    x: &[M::T],
    _p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    y[0] = x[0] * v[0] + x[1] * v[1];
    y[1] = M::T::zero();
}

pub(super) fn exponential_decay_init<M: Matrix>(p: &[M::T], _t: M::T, y: &mut [M::T]) {
    y.fill(p[1]);
}

pub(super) fn exponential_decay_init_sens<M: Matrix>(
    _p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    y.fill(v[1]);
}

fn exponential_decay_init_sens_adjoint<M: Matrix>(
    _p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    y[0] = M::T::zero();
    y[1] = -v[0] - v[1];
}

/// The mass matrix `diag(2, 1)`.
fn exponential_decay_mass<M: Matrix>(
    x: &[M::T],
    _p: &[M::T],
    _t: M::T,
    beta: M::T,
    y: &mut [M::T],
) {
    y[0] = (M::T::one() + M::T::one()) * x[0] + beta * y[0];
    y[1] = x[1] + beta * y[1];
}

/// The mass matrix `(1 + t) I`.
fn exponential_decay_time_dependent_mass<M: Matrix>(
    x: &[M::T],
    _p: &[M::T],
    t: M::T,
    beta: M::T,
    y: &mut [M::T],
) {
    for (y, x) in y.iter_mut().zip(x.iter()) {
        *y = (M::T::one() + t) * *x + beta * *y;
    }
}

/// The output `(y0 + 2 y1, 3 y0 + 4 y1)`.
fn exponential_decay_out<M: Matrix>(x: &[M::T], _p: &[M::T], _t: M::T, y: &mut [M::T]) {
    let f = |v: f64| M::T::from_f64(v).unwrap();
    y[0] = x[0] + f(2.0) * x[1];
    y[1] = f(3.0) * x[0] + f(4.0) * x[1];
}

fn exponential_decay_out_jacobian<M: Matrix>(
    _x: &[M::T],
    p: &[M::T],
    t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    exponential_decay_out::<M>(v, p, t, y);
}

fn exponential_decay_out_adjoint<M: Matrix>(
    _x: &[M::T],
    _p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    let f = |c: f64| M::T::from_f64(c).unwrap();
    y[0] = -v[0] - f(3.0) * v[1];
    y[1] = -f(2.0) * v[0] - f(4.0) * v[1];
}

/// The product with a derivative that is zero.
pub(super) fn zero_product<M: Matrix>(
    _x: &[M::T],
    _p: &[M::T],
    _t: M::T,
    _v: &[M::T],
    y: &mut [M::T],
) {
    y.fill(M::T::zero());
}

/// The roots `y = 0.6` (which comes first) and `y = 0.3`.
fn root_0_6_and_0_3<M: Matrix>(x: &[M::T], _p: &[M::T], _t: M::T, y: &mut [M::T]) {
    y[0] = x[0] - M::T::from_f64(0.6).unwrap();
    y[1] = x[0] - M::T::from_f64(0.3).unwrap();
}

/// The roots `y = 0.6` (which comes first) and `y = 2`.
pub(super) fn root_0_6_and_2_0<M: Matrix>(x: &[M::T], _p: &[M::T], _t: M::T, y: &mut [M::T]) {
    y[0] = x[0] - M::T::from_f64(0.6).unwrap();
    y[1] = x[0] - M::T::from_f64(2.0).unwrap();
}

/// The Jacobian product of two roots of the first state.
pub(super) fn two_roots_jacobian<M: Matrix>(
    _x: &[M::T],
    _p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    y.fill(v[0]);
}

/// The root `t = 5`.
fn time_root<M: Matrix>(_x: &[M::T], _p: &[M::T], t: M::T, y: &mut [M::T]) {
    y.fill(t - M::T::from_f64(5.0).unwrap());
}

/// The reset to 0.4.
fn constant_reset<M: Matrix>(_x: &[M::T], _p: &[M::T], _t: M::T, y: &mut [M::T]) {
    y.fill(M::T::from_f64(0.4).unwrap());
}

/// The reset to `y + 2`.
pub(super) fn shift_reset<M: Matrix>(x: &[M::T], _p: &[M::T], _t: M::T, y: &mut [M::T]) {
    let two = M::T::from_f64(2.0).unwrap();
    for (y, x) in y.iter_mut().zip(x.iter()) {
        *y = *x + two;
    }
}

pub(super) fn shift_reset_jacobian<M: Matrix>(
    _x: &[M::T],
    _p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    y.copy_from_slice(v);
}

/// The times of the reference solutions with no resets.
fn times() -> impl Iterator<Item = f64> {
    (0..10).map(f64::from)
}

fn decay<T: Scalar>(p: &[T], t: T) -> Vec<T> {
    vec![p[1] * (-p[0] * t).exp(); 2]
}

/// `k = 0.1 (i + 1)` and `y0 = i + 1` in batch lane `i`.
fn builder<M: Matrix>(nbatch: usize) -> OdeBuilder<M> {
    OdeBuilder::<M>::new()
        .context(M::C::default().clone_with_nbatch(nbatch).unwrap())
        .p((1..=nbatch).flat_map(|i| [0.1 * i as f64, i as f64]))
}

/// [builder] with the operators for the sensitivities, whose tolerances are 1e-6.
macro_rules! sens_builder {
    ($nbatch:expr) => {
        builder::<M>($nbatch)
            .sens_rtol(1e-6)
            .sens_atol([1e-6])
            .rhs_sens_implicit(
                exponential_decay::<M>,
                exponential_decay_jacobian::<M>,
                exponential_decay_sens::<M>,
            )
            .init_sens(
                exponential_decay_init::<M>,
                exponential_decay_init_sens::<M>,
                2,
            )
    };
}

/// [builder] with the operators for the adjoint, and the output [exponential_decay_out].
macro_rules! adjoint_builder {
    ($nbatch:expr) => {
        builder::<M>($nbatch)
            .rhs_adjoint_implicit(
                exponential_decay::<M>,
                exponential_decay_jacobian::<M>,
                exponential_decay_jacobian_adjoint::<M>,
                exponential_decay_sens_adjoint::<M>,
            )
            .init_adjoint(
                exponential_decay_init::<M>,
                exponential_decay_init_sens_adjoint::<M>,
                2,
            )
            .out_adjoint_implicit(
                exponential_decay_out::<M>,
                exponential_decay_out_jacobian::<M>,
                exponential_decay_out_adjoint::<M>,
                zero_product::<M>,
                2,
            )
    };
}

#[allow(clippy::type_complexity)]
pub fn exponential_decay_problem<M: Matrix + 'static>(
    nbatch: usize,
) -> (
    OdeSolverProblem<impl OdeEquationsImplicit<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let problem = builder::<M>(nbatch)
        .rhs_implicit(exponential_decay::<M>, exponential_decay_jacobian::<M>)
        .init(exponential_decay_init::<M>, 2)
        .build()
        .unwrap();
    let soln = exact_solution(&problem, times(), decay);
    (problem, soln)
}

/// From `y = exp(-1)` at t = 0 backwards in time.
#[allow(clippy::type_complexity)]
pub fn negative_exponential_decay_problem<M: Matrix + 'static>() -> (
    OdeSolverProblem<impl OdeEquationsImplicit<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let problem = builder::<M>(1)
        .h0(-1.0)
        .p([0.1, (-1.0_f64).exp()])
        .rhs_implicit(exponential_decay::<M>, exponential_decay_jacobian::<M>)
        .init(exponential_decay_init::<M>, 2)
        .build()
        .unwrap();
    let soln = exact_solution(&problem, times().map(|t| -t), decay);
    (problem, soln)
}

/// With the output `(y0 + 2 y1, 3 y0 + 4 y1)` if `prep_adjoint`, which is integrated.
#[cfg(feature = "diffsl")]
pub fn exponential_decay_problem_diffsl<
    M: Matrix<T = f64>,
    CG: crate::CodegenModuleJit + crate::CodegenModuleCompile,
>(
    prep_adjoint: bool,
) -> (
    OdeSolverProblem<crate::DiffSl<M, CG>>,
    OdeSolverSolution<M::V>,
) {
    let out = if prep_adjoint {
        "1 * x  +  2 * y, 3 * x  +  4 * y,"
    } else {
        "u_i"
    };
    let problem = builder::<M>(1)
        .sens_rtol(1e-6)
        .sens_atol([1e-6])
        .param_rtol(1e-6)
        .param_atol([1e-6])
        .integrate_out(prep_adjoint)
        .out_rtol(1e-6)
        .out_atol([1e-6])
        .build_from_diffsl(
            format!(
                "
            in_i {{ k = 0.1, y0 = 1.0 }}
            u_i {{ x = y0, y = y0 }}
            F_i {{ -k * u_i }}
            out_i {{
                {out}
            }}"
            )
            .as_str(),
        )
        .unwrap();
    let soln = exact_solution(&problem, times(), decay);
    (problem, soln)
}

/// With the output `y`, and a stop at the root `y = 0.6`. The reference solution has no stop.
#[allow(clippy::type_complexity)]
pub fn exponential_decay_problem_with_root<M: Matrix + 'static>(
    integrate_out: bool,
) -> (
    OdeSolverProblem<impl OdeEquationsImplicit<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let mut builder = builder::<M>(1)
        .rhs_implicit(exponential_decay::<M>, exponential_decay_jacobian::<M>)
        .init(exponential_decay_init::<M>, 2)
        .root(
            |x: &[M::T], _p: &[M::T], _t: M::T, y: &mut [M::T]| {
                y[0] = x[0] - M::T::from_f64(0.6).unwrap()
            },
            1,
        )
        .out_implicit(
            |x: &[M::T], _p: &[M::T], _t: M::T, y: &mut [M::T]| y.copy_from_slice(x),
            |_x: &[M::T], _p: &[M::T], _t: M::T, v: &[M::T], y: &mut [M::T]| y.copy_from_slice(v),
            2,
        )
        .integrate_out(integrate_out);
    if integrate_out {
        builder = builder
            .out_rtol(1e-6)
            .out_atol([M::T::from_f64(1e-6).unwrap()]);
    }
    let problem = builder.build().unwrap();
    let soln = exact_solution(&problem, times(), decay);
    (problem, soln)
}

#[allow(clippy::type_complexity)]
pub fn exponential_decay_problem_sens<M: Matrix + 'static>(
    nbatch: usize,
    use_coloring: bool,
) -> (
    OdeSolverProblem<impl OdeEquationsImplicitSens<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let problem = sens_builder!(nbatch)
        .use_coloring(use_coloring)
        .build()
        .unwrap();
    let soln = exact_solution(&problem, times(), decay);
    (problem, soln)
}

/// With the output `(y0 + 2 y1, 3 y0 + 4 y1)`. The reference solution is the output.
#[allow(clippy::type_complexity)]
pub fn exponential_decay_problem_sens_with_out<M: Matrix + 'static>() -> (
    OdeSolverProblem<impl OdeEquationsImplicitSens<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let problem = sens_builder!(1)
        .out_sens_implicit(
            exponential_decay_out::<M>,
            exponential_decay_out_jacobian::<M>,
            zero_product::<M>,
            2,
        )
        .build()
        .unwrap();
    let soln = exact_solution(&problem, times(), |p, t| {
        let mut out = decay(p, t);
        exponential_decay_out::<M>(&decay(p, t), p, t, &mut out);
        out
    });
    (problem, soln)
}

/// With the mass matrix `diag(2, 1)`, so the first state decays at half the rate.
#[allow(clippy::type_complexity)]
pub fn exponential_decay_problem_with_mass<M: Matrix + 'static>() -> (
    OdeSolverProblem<impl OdeEquationsImplicitSens<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let problem = sens_builder!(1)
        .mass(exponential_decay_mass::<M>)
        .build()
        .unwrap();
    let soln = exact_solution(&problem, times(), |p, t| {
        let two = M::T::from_f64(2.0).unwrap();
        vec![decay(&[p[0] / two, p[1]], t)[0], decay(p, t)[1]]
    });
    (problem, soln)
}

/// With a reset to 0.4 at the roots `y = 0.6` (index 0, at t = 5.108) and `y = 0.3` (index 1, at
/// t = 7.985 after the first reset). The reference solution has only the second root.
#[allow(clippy::type_complexity)]
pub fn exponential_decay_with_reset_problem<M: Matrix + 'static>() -> (
    OdeSolverProblem<impl OdeEquationsImplicitSens<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let problem = sens_builder!(1)
        .root_sens_implicit(
            root_0_6_and_0_3::<M>,
            two_roots_jacobian::<M>,
            zero_product::<M>,
            2,
        )
        .reset_sens_implicit(constant_reset::<M>, zero_product::<M>, zero_product::<M>)
        .build()
        .unwrap();
    let t_root = 10.0 * (f64::ln(1.0 / 0.6) + f64::ln(0.4 / 0.3));
    let soln = exact_solution(&problem, [t_root], |_, _| {
        vec![M::T::from_f64(0.3).unwrap(); 2]
    });
    (problem, soln)
}

/// With the reset `y + 2` at the roots `y = 0.6` (index 0, at t = 5.108) and `y = 2` (index 1, at
/// t = 7.732 after the first reset). The reference solution has only the second root.
#[allow(clippy::type_complexity)]
pub fn exponential_decay_with_shift_reset_problem<M: Matrix + 'static>() -> (
    OdeSolverProblem<impl OdeEquationsImplicitSens<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let problem = sens_builder!(1)
        .root_sens_implicit(
            root_0_6_and_2_0::<M>,
            two_roots_jacobian::<M>,
            zero_product::<M>,
            2,
        )
        .reset_sens_implicit(
            shift_reset::<M>,
            shift_reset_jacobian::<M>,
            zero_product::<M>,
        )
        .build()
        .unwrap();
    let soln = exact_solution(&problem, [second_shift_reset()], |_, _| {
        vec![M::T::from_f64(2.0).unwrap(); 2]
    });
    (problem, soln)
}

/// The time of the second root of [exponential_decay_with_shift_reset_problem].
pub(super) fn second_shift_reset() -> f64 {
    10.0 * (f64::ln(1.0 / 0.6) + f64::ln(2.6 / 2.0))
}

/// With a reset to 0.4 at t = 5, which is the same time in all the batch lanes.
#[allow(clippy::type_complexity)]
pub fn exponential_decay_with_time_reset_problem<M: Matrix + 'static>(
    nbatch: usize,
) -> (
    OdeSolverProblem<impl OdeEquationsImplicitSens<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let problem = sens_builder!(nbatch)
        .root_sens_implicit(time_root::<M>, zero_product::<M>, zero_product::<M>, 1)
        .reset_sens_implicit(constant_reset::<M>, zero_product::<M>, zero_product::<M>)
        .build()
        .unwrap();
    let soln = exact_solution(&problem, TIME_RESET_TIMES, decay_with_time_reset);
    (problem, soln)
}

/// The times of the reference solution with the reset at t = 5.
const TIME_RESET_TIMES: [f64; 4] = [0.0, 2.0, 5.5, 10.0];

fn decay_with_time_reset<T: Scalar>(p: &[T], t: T) -> Vec<T> {
    let t_reset = T::from_f64(5.0).unwrap();
    if t < t_reset {
        decay(p, t)
    } else {
        decay(&[p[0], T::from_f64(0.4).unwrap()], t - t_reset)
    }
}

/// With the output `(y0 + 2 y1, 3 y0 + 4 y1)`. The reference solution is the state.
#[allow(clippy::type_complexity)]
pub fn exponential_decay_problem_adjoint<M: Matrix + 'static>(
    nbatch: usize,
    use_error_control: bool,
    integrate_out: bool,
) -> (
    OdeSolverProblem<impl OdeEquationsImplicitAdjoint<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let mut builder = adjoint_builder!(nbatch).integrate_out(integrate_out);
    if use_error_control {
        builder = builder.sens_rtol(1e-6).sens_atol([1e-6]);
        builder = builder.param_rtol(1e-6).param_atol([1e-6]);
    }
    if integrate_out {
        builder = builder
            .out_rtol(1e-6)
            .out_atol([M::T::from_f64(1e-6).unwrap()]);
    }
    let problem = builder.build().unwrap();
    let soln = exact_solution(&problem, times(), decay);
    (problem, soln)
}

/// [exponential_decay_problem_adjoint] with a mass matrix that depends on time, which the adjoint
/// does not support.
pub fn exponential_decay_problem_adjoint_with_time_dependent_mass<M: Matrix + 'static>(
) -> OdeSolverProblem<impl OdeEquationsImplicitAdjoint<M = M, V = M::V, T = M::T, C = M::C>> {
    adjoint_builder!(1)
        .mass_adjoint(
            exponential_decay_time_dependent_mass::<M>,
            exponential_decay_time_dependent_mass::<M>,
        )
        .build()
        .unwrap()
}

/// [exponential_decay_with_time_reset_problem] with the integral of the output
/// `(y0 + 2 y1, 3 y0 + 4 y1)`. The reference solution is the state.
#[allow(clippy::type_complexity)]
pub fn exponential_decay_with_time_reset_problem_adjoint<M: Matrix + 'static>(
    nbatch: usize,
) -> (
    OdeSolverProblem<impl OdeEquationsImplicitAdjoint<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let problem = adjoint_builder!(nbatch)
        .integrate_out(true)
        .sens_rtol(1e-6)
        .sens_atol([1e-6])
        .param_rtol(1e-6)
        .param_atol([1e-6])
        .out_rtol(1e-6)
        .out_atol([M::T::from_f64(1e-6).unwrap()])
        .root_adjoint_implicit(
            time_root::<M>,
            zero_product::<M>,
            zero_product::<M>,
            zero_product::<M>,
            1,
        )
        .reset_adjoint_implicit(
            constant_reset::<M>,
            zero_product::<M>,
            zero_product::<M>,
            zero_product::<M>,
        )
        .build()
        .unwrap();
    let soln = exact_solution(&problem, TIME_RESET_TIMES, decay_with_time_reset);
    (problem, soln)
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn test_exponential_decay_diffsl_llvm() {
        use super::*;
        use crate::{
            matrix::dense_nalgebra_serial::NalgebraMat, ConstantOpSens, ConstantOpSensAdjoint,
            NalgebraVec, NonLinearOpAdjoint, NonLinearOpJacobian, NonLinearOpSens,
            NonLinearOpSensAdjoint, OdeEquations, Op, Vector,
        };
        let (problem, _soln) =
            exponential_decay_problem_diffsl::<NalgebraMat<f64>, crate::LlvmModule>(true);
        let ctx = problem.eqn.context();
        let x = NalgebraVec::from_vec(vec![1.0, 2.0], *ctx);
        let t = 0.0;
        let v = NalgebraVec::from_vec(vec![2.0, 3.0], *ctx);
        let p = NalgebraVec::from_vec(vec![0.1, 1.0], *ctx);
        let (xs, ps, vs) = (
            x.batch_as_slice(0),
            p.batch_as_slice(0),
            v.batch_as_slice(0),
        );

        // check the adjoint jacobian
        let mut y_check = NalgebraVec::zeros(2, *ctx);
        exponential_decay_jacobian_adjoint::<NalgebraMat<f64>>(
            xs,
            ps,
            t,
            vs,
            y_check.batch_as_mut_slice(0),
        );
        let mut y = NalgebraVec::zeros(2, *ctx);
        for _i in 0..2 {
            problem
                .eqn()
                .rhs()
                .jac_transpose_mul_inplace(&x, t, &v, &mut y);
            assert_eq!(y, y_check);
        }

        // check the sens jacobian
        let mut y_check = NalgebraVec::zeros(2, *ctx);
        exponential_decay_sens::<NalgebraMat<f64>>(xs, ps, t, vs, y_check.batch_as_mut_slice(0));
        let mut y = NalgebraVec::zeros(2, *ctx);
        for _i in 0..2 {
            problem.eqn().rhs().sens_mul_inplace(&x, t, &v, &mut y);
            assert_eq!(y, y_check);
        }

        // check the sens adjoint jacobian
        let mut y_check = NalgebraVec::zeros(2, *ctx);
        exponential_decay_sens_adjoint::<NalgebraMat<f64>>(
            xs,
            ps,
            t,
            vs,
            y_check.batch_as_mut_slice(0),
        );
        let mut y = NalgebraVec::zeros(2, *ctx);
        for _i in 0..2 {
            problem
                .eqn()
                .rhs()
                .sens_transpose_mul_inplace(&x, t, &v, &mut y);
            assert_eq!(y, y_check);
        }

        // check the set_u0 sens adjoint jacobian
        let mut y_check = NalgebraVec::zeros(2, *ctx);
        exponential_decay_init_sens_adjoint::<NalgebraMat<f64>>(
            ps,
            t,
            vs,
            y_check.batch_as_mut_slice(0),
        );
        let mut y = NalgebraVec::zeros(2, *ctx);
        for _i in 0..2 {
            problem
                .eqn()
                .init()
                .sens_transpose_mul_inplace(t, &v, &mut y);
            assert_eq!(y, y_check);
        }

        // check the set_u0 sens jacobian
        let mut y_check = NalgebraVec::zeros(2, *ctx);
        exponential_decay_init_sens::<NalgebraMat<f64>>(ps, t, vs, y_check.batch_as_mut_slice(0));
        let mut y = NalgebraVec::zeros(2, *ctx);
        for _i in 0..2 {
            problem.eqn().init().sens_mul_inplace(t, &v, &mut y);
            assert_eq!(y, y_check);
        }

        // check the calc_out jacobian
        let mut y_check = NalgebraVec::zeros(2, *ctx);
        exponential_decay_out_jacobian::<NalgebraMat<f64>>(
            xs,
            ps,
            t,
            vs,
            y_check.batch_as_mut_slice(0),
        );
        let mut y = NalgebraVec::zeros(2, *ctx);
        for _i in 0..2 {
            problem
                .eqn()
                .out()
                .unwrap()
                .jac_mul_inplace(&x, t, &v, &mut y);
            assert_eq!(y, y_check);
        }

        // check the calc_out adjoint jacobian
        let mut y_check = NalgebraVec::zeros(2, *ctx);
        exponential_decay_out_adjoint::<NalgebraMat<f64>>(
            xs,
            ps,
            t,
            vs,
            y_check.batch_as_mut_slice(0),
        );
        let mut y = NalgebraVec::zeros(2, *ctx);
        for _i in 0..2 {
            problem
                .eqn()
                .out()
                .unwrap()
                .jac_transpose_mul_inplace(&x, t, &v, &mut y);
            assert_eq!(y, y_check);
        }

        // check the calc_out sens adjoint jacobian
        let mut y_check = NalgebraVec::zeros(2, *ctx);
        zero_product::<NalgebraMat<f64>>(xs, ps, t, vs, y_check.batch_as_mut_slice(0));
        let mut y = NalgebraVec::zeros(2, *ctx);
        for _i in 0..2 {
            problem
                .eqn()
                .out()
                .unwrap()
                .sens_transpose_mul_inplace(&x, t, &v, &mut y);
            assert_eq!(y, y_check);
        }
    }
}
