use super::{
    exact_solution,
    exponential_decay::{
        exponential_decay_init, exponential_decay_init_sens, root_0_6_and_2_0, second_shift_reset,
        shift_reset, shift_reset_jacobian, two_roots_jacobian, zero_product,
    },
};
use crate::{
    matrix::Matrix, ode_solver::problem::OdeSolverSolution, scalar::Scalar, Context, OdeBuilder,
    OdeEquationsImplicit, OdeEquationsImplicitAdjoint, OdeEquationsImplicitSens, OdeSolverProblem,
};
use num_traits::{FromPrimitive, One, Zero};

// Exponential decay with an algebraic state, for x = (u, v, z) and p = [k]:
// du/dt = -ku, dv/dt = -kv, 0 = z - v, with u(0) = v(0) = 1. The transposed products of the
// adjoint operators have a minus sign: y = -J^T v.
fn exponential_decay_with_algebraic<M: Matrix>(x: &[M::T], p: &[M::T], _t: M::T, y: &mut [M::T]) {
    y[0] = -p[0] * x[0];
    y[1] = -p[0] * x[1];
    y[2] = x[2] - x[1];
}

fn exponential_decay_with_algebraic_jacobian<M: Matrix>(
    _x: &[M::T],
    p: &[M::T],
    t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    exponential_decay_with_algebraic::<M>(v, p, t, y);
}

fn exponential_decay_with_algebraic_adjoint<M: Matrix>(
    _x: &[M::T],
    p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    y[0] = p[0] * v[0];
    y[1] = p[0] * v[1] + v[2];
    y[2] = -v[2];
}

fn exponential_decay_with_algebraic_sens<M: Matrix>(
    x: &[M::T],
    _p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    y[0] = -v[0] * x[0];
    y[1] = -v[0] * x[1];
    y[2] = M::T::zero();
}

fn exponential_decay_with_algebraic_sens_adjoint<M: Matrix>(
    x: &[M::T],
    _p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    y[0] = x[0] * v[0] + x[1] * v[1];
}

/// The mass matrix `diag(1, 1, 0)`, which is symmetric.
fn exponential_decay_with_algebraic_mass<M: Matrix>(
    x: &[M::T],
    _p: &[M::T],
    _t: M::T,
    beta: M::T,
    y: &mut [M::T],
) {
    y[0] = x[0] + beta * y[0];
    y[1] = x[1] + beta * y[1];
    y[2] *= beta;
}

/// The algebraic state is not consistent.
fn exponential_decay_with_algebraic_init<M: Matrix>(_p: &[M::T], _t: M::T, y: &mut [M::T]) {
    y[0] = M::T::one();
    y[1] = M::T::one();
    y[2] = M::T::zero();
}

fn exponential_decay_with_algebraic_init_sens<M: Matrix>(
    _p: &[M::T],
    _t: M::T,
    _v: &[M::T],
    y: &mut [M::T],
) {
    y.fill(M::T::zero());
}

/// The output `k z`.
fn exponential_decay_with_algebraic_out<M: Matrix>(
    x: &[M::T],
    p: &[M::T],
    _t: M::T,
    y: &mut [M::T],
) {
    y[0] = p[0] * x[2];
}

fn exponential_decay_with_algebraic_out_jacobian<M: Matrix>(
    _x: &[M::T],
    p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    y[0] = p[0] * v[2];
}

fn exponential_decay_with_algebraic_out_adjoint<M: Matrix>(
    _x: &[M::T],
    p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    y.fill(M::T::zero());
    y[2] = -p[0] * v[0];
}

fn exponential_decay_with_algebraic_out_sens_adjoint<M: Matrix>(
    x: &[M::T],
    _p: &[M::T],
    _t: M::T,
    v: &[M::T],
    y: &mut [M::T],
) {
    y[0] = -x[2] * v[0];
}

/// The times of the reference solutions.
fn times() -> impl Iterator<Item = f64> {
    (0..10).map(|i| i as f64 / 10.0)
}

fn decay<T: Scalar>(p: &[T], t: T) -> Vec<T> {
    vec![(-p[0] * t).exp(); 3]
}

/// `k = 0.1 (i + 1)` in batch lane `i`.
#[allow(clippy::type_complexity)]
pub fn exponential_decay_with_algebraic_problem<M: Matrix + 'static>(
    nbatch: usize,
) -> (
    OdeSolverProblem<impl OdeEquationsImplicit<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let problem = OdeBuilder::<M>::new()
        .context(M::C::default().clone_with_nbatch(nbatch).unwrap())
        .p((1..=nbatch).map(|i| 0.1 * i as f64))
        .rhs_implicit(
            exponential_decay_with_algebraic::<M>,
            exponential_decay_with_algebraic_jacobian::<M>,
        )
        .mass(exponential_decay_with_algebraic_mass::<M>)
        .init(exponential_decay_with_algebraic_init::<M>, 3)
        .build()
        .unwrap();
    let soln = exact_solution(&problem, times(), decay);
    (problem, soln)
}

/// With the output `k z`. The reference solution is the state.
#[allow(clippy::type_complexity)]
pub fn exponential_decay_with_algebraic_problem_adjoint<M: Matrix + 'static>(
    integrate_out: bool,
) -> (
    OdeSolverProblem<impl OdeEquationsImplicitAdjoint<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let mut builder = OdeBuilder::<M>::new()
        .p([0.1])
        .integrate_out(integrate_out)
        .sens_rtol(1e-6)
        .sens_atol([1e-6])
        .param_rtol(1e-6)
        .param_atol([1e-6])
        .rhs_adjoint_implicit(
            exponential_decay_with_algebraic::<M>,
            exponential_decay_with_algebraic_jacobian::<M>,
            exponential_decay_with_algebraic_adjoint::<M>,
            exponential_decay_with_algebraic_sens_adjoint::<M>,
        )
        .init_adjoint(
            exponential_decay_with_algebraic_init::<M>,
            exponential_decay_with_algebraic_init_sens::<M>,
            3,
        )
        .mass_adjoint(
            exponential_decay_with_algebraic_mass::<M>,
            exponential_decay_with_algebraic_mass::<M>,
        )
        .out_adjoint_implicit(
            exponential_decay_with_algebraic_out::<M>,
            exponential_decay_with_algebraic_out_jacobian::<M>,
            exponential_decay_with_algebraic_out_adjoint::<M>,
            exponential_decay_with_algebraic_out_sens_adjoint::<M>,
            1,
        );
    if integrate_out {
        builder = builder
            .out_rtol(1e-6)
            .out_atol([M::T::from_f64(1e-6).unwrap()]);
    }
    let problem = builder.build().unwrap();
    let soln = exact_solution(&problem, (0..10).map(f64::from), decay);
    (problem, soln)
}

#[allow(clippy::type_complexity)]
pub fn exponential_decay_with_algebraic_problem_sens<M: Matrix + 'static>() -> (
    OdeSolverProblem<impl OdeEquationsImplicitSens<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let problem = OdeBuilder::<M>::new()
        .p([0.1])
        .sens_rtol(1e-6)
        .sens_atol([1e-6])
        .rhs_sens_implicit(
            exponential_decay_with_algebraic::<M>,
            exponential_decay_with_algebraic_jacobian::<M>,
            exponential_decay_with_algebraic_sens::<M>,
        )
        .init_sens(
            exponential_decay_with_algebraic_init::<M>,
            exponential_decay_with_algebraic_init_sens::<M>,
            3,
        )
        .mass(exponential_decay_with_algebraic_mass::<M>)
        .build()
        .unwrap();
    let soln = exact_solution(&problem, times(), decay);
    (problem, soln)
}

/// With the output `k z` if `prep_adjoint`, which is integrated.
#[cfg(feature = "diffsl")]
pub fn exponential_decay_with_algebraic_problem_diffsl<
    M: Matrix<T = f64>,
    CG: crate::CodegenModuleJit + crate::CodegenModuleCompile,
>(
    prep_adjoint: bool,
) -> (
    OdeSolverProblem<crate::DiffSl<M, CG>>,
    OdeSolverSolution<M::V>,
) {
    let out = if prep_adjoint { "k * z" } else { "u_i" };
    let problem = OdeBuilder::<M>::new()
        .p([0.1])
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
        in  {{ k = 0.1 }}
        u_i {{ x = 1, y = 1, z = 0 }}
        dudt_i {{ dxdt = 0, dydt = 0, dzdt = 0 }}
        M_i {{ dxdt, dydt, 0 }}
        F_i {{ -k * x, -k * y, z - y }}
        out_i {{ {out} }}
    "
            )
            .as_str(),
        )
        .unwrap();
    let soln = exact_solution(&problem, times(), decay);
    (problem, soln)
}

/// As [exponential_decay_with_shift_reset_problem], with the algebraic state, and with
/// `p = [k, y0]`.
///
/// [exponential_decay_with_shift_reset_problem]: super::exponential_decay::exponential_decay_with_shift_reset_problem
#[allow(clippy::type_complexity)]
pub fn exponential_decay_with_algebraic_with_shift_reset_problem<M: Matrix + 'static>() -> (
    OdeSolverProblem<impl OdeEquationsImplicitSens<M = M, V = M::V, T = M::T, C = M::C>>,
    OdeSolverSolution<M::V>,
) {
    let problem = OdeBuilder::<M>::new()
        .p([0.1, 1.0])
        .sens_rtol(1e-6)
        .sens_atol([1e-6])
        .rhs_sens_implicit(
            exponential_decay_with_algebraic::<M>,
            exponential_decay_with_algebraic_jacobian::<M>,
            exponential_decay_with_algebraic_sens::<M>,
        )
        .init_sens(
            exponential_decay_init::<M>,
            exponential_decay_init_sens::<M>,
            3,
        )
        .mass(exponential_decay_with_algebraic_mass::<M>)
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
        vec![M::T::from_f64(2.0).unwrap(); 3]
    });
    (problem, soln)
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn test_exponential_decay_with_algebraic_diffsl_llvm() {
        use super::*;
        use crate::{
            matrix::dense_nalgebra_serial::NalgebraMat, ConstantOpSens, ConstantOpSensAdjoint,
            NalgebraVec, NonLinearOpAdjoint, NonLinearOpJacobian, NonLinearOpSens,
            NonLinearOpSensAdjoint, OdeEquations, Op, Vector,
        };
        let (problem, _soln) = exponential_decay_with_algebraic_problem_diffsl::<
            NalgebraMat<f64>,
            crate::LlvmModule,
        >(true);
        let ctx = problem.eqn.context();
        let x = NalgebraVec::from_vec(vec![1.0, 2.0, 3.0], *ctx);
        let t = 0.0;
        let v = NalgebraVec::from_vec(vec![2.0, 3.0, 4.0], *ctx);
        let v_in = NalgebraVec::from_vec(vec![5.0], *ctx);
        let p = NalgebraVec::from_vec(vec![0.1], *ctx);
        let (xs, ps, vs, v_ins) = (
            x.batch_as_slice(0),
            p.batch_as_slice(0),
            v.batch_as_slice(0),
            v_in.batch_as_slice(0),
        );

        // check the adjoint jacobian
        let mut y_check = NalgebraVec::zeros(3, *ctx);
        exponential_decay_with_algebraic_adjoint::<NalgebraMat<f64>>(
            xs,
            ps,
            t,
            vs,
            y_check.batch_as_mut_slice(0),
        );
        let mut y = NalgebraVec::zeros(3, *ctx);
        for _i in 0..2 {
            problem
                .eqn()
                .rhs()
                .jac_transpose_mul_inplace(&x, t, &v, &mut y);
            assert_eq!(y, y_check);
        }

        // check the sens jacobian
        let mut y_check = NalgebraVec::zeros(3, *ctx);
        exponential_decay_with_algebraic_sens::<NalgebraMat<f64>>(
            xs,
            ps,
            t,
            v_ins,
            y_check.batch_as_mut_slice(0),
        );
        let mut y = NalgebraVec::zeros(3, *ctx);
        for _i in 0..2 {
            problem.eqn().rhs().sens_mul_inplace(&x, t, &v_in, &mut y);
            assert_eq!(y, y_check);
        }

        // check the sens adjoint jacobian
        let mut y_check = NalgebraVec::zeros(1, *ctx);
        exponential_decay_with_algebraic_sens_adjoint::<NalgebraMat<f64>>(
            xs,
            ps,
            t,
            vs,
            y_check.batch_as_mut_slice(0),
        );
        let mut y = NalgebraVec::zeros(1, *ctx);
        for _i in 0..2 {
            problem
                .eqn()
                .rhs()
                .sens_transpose_mul_inplace(&x, t, &v, &mut y);
            assert_eq!(y, y_check);
        }

        // check the set_u0 sens adjoint jacobian
        let mut y_check = NalgebraVec::zeros(1, *ctx);
        exponential_decay_with_algebraic_init_sens::<NalgebraMat<f64>>(
            ps,
            t,
            vs,
            y_check.batch_as_mut_slice(0),
        );
        let mut y = NalgebraVec::zeros(1, *ctx);
        for _i in 0..2 {
            problem
                .eqn()
                .init()
                .sens_transpose_mul_inplace(t, &v, &mut y);
            assert_eq!(y, y_check);
        }

        // check the set_u0 sens jacobian
        let mut y_check = NalgebraVec::zeros(3, *ctx);
        exponential_decay_with_algebraic_init_sens::<NalgebraMat<f64>>(
            ps,
            t,
            v_ins,
            y_check.batch_as_mut_slice(0),
        );
        let mut y = NalgebraVec::zeros(3, *ctx);
        for _i in 0..2 {
            problem.eqn().init().sens_mul_inplace(t, &v_in, &mut y);
            assert_eq!(y, y_check);
        }

        // check the calc_out jacobian
        let mut y_check = NalgebraVec::zeros(1, *ctx);
        exponential_decay_with_algebraic_out_jacobian::<NalgebraMat<f64>>(
            xs,
            ps,
            t,
            vs,
            y_check.batch_as_mut_slice(0),
        );
        let mut y = NalgebraVec::zeros(1, *ctx);
        for _i in 0..2 {
            problem
                .eqn()
                .out()
                .unwrap()
                .jac_mul_inplace(&x, t, &v, &mut y);
            assert_eq!(y, y_check);
        }

        // check the calc_out adjoint jacobian
        let mut y_check = NalgebraVec::zeros(3, *ctx);
        exponential_decay_with_algebraic_out_adjoint::<NalgebraMat<f64>>(
            xs,
            ps,
            t,
            v_ins,
            y_check.batch_as_mut_slice(0),
        );
        let mut y = NalgebraVec::zeros(3, *ctx);
        for _i in 0..2 {
            problem
                .eqn()
                .out()
                .unwrap()
                .jac_transpose_mul_inplace(&x, t, &v_in, &mut y);
            assert_eq!(y, y_check);
        }

        // check the calc_out sens adjoint jacobian
        let mut y_check = NalgebraVec::zeros(1, *ctx);
        exponential_decay_with_algebraic_out_sens_adjoint::<NalgebraMat<f64>>(
            xs,
            ps,
            t,
            v_ins,
            y_check.batch_as_mut_slice(0),
        );
        let mut y = NalgebraVec::zeros(1, *ctx);
        for _i in 0..2 {
            problem
                .eqn()
                .out()
                .unwrap()
                .sens_transpose_mul_inplace(&x, t, &v_in, &mut y);
            assert_eq!(y, y_check);
        }
    }
}
