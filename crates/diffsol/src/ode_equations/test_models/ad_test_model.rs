//! A small nonlinear model implementing every derivative operator, for testing derivatives of
//! solver steps against each other: Jacobian and transposed Jacobian products, parameter
//! sensitivities and their transposes, and the second derivatives (in forward-over-forward and
//! forward-over-reverse mode), for the right-hand side and the initial condition.
//!
//! With parameters `p = (p0, p1, p2)`:
//! ```text
//! y0' = -p0 y0 + p1 y1 y2
//! y1' =  p0 y0 - p1 y1 y2 - y1^2
//! y2' =  y1^2                         (ODE)
//!   0 =  y0 + y1 + y2 - p2            (DAE: mass diag(1, 1, 0))
//! y(0) = (p2, 0, 0)
//! ```
//! Both forms conserve `y0 + y1 + y2 = p2`.
//!
//! Every operator works lane by lane on batched vectors through [Vector::for_each_batch], with a
//! single-lane state broadcast over the lanes of its argument, as the forward sensitivity
//! equations call them.

use num_traits::{FromPrimitive, One, Zero};

use crate::{
    op::{unit::UnitCallable, ParameterisedOp},
    ConstantOp, ConstantOpHessian, ConstantOpSens, ConstantOpSensAdjoint,
    ConstantOpSensHessianAdjoint, LinearOp, LinearOpTranspose, Matrix, MatrixSparsity, NonLinearOp,
    NonLinearOpAdjoint, NonLinearOpHessian, NonLinearOpHessianAdjoint, NonLinearOpJacobian,
    NonLinearOpSens, NonLinearOpSensAdjoint, NonLinearOpSensHessianAdjoint, OdeEquations,
    OdeEquationsRef, OdeSolverProblem, Op, Vector,
};

const N: usize = 3;
const NP: usize = 3;

/// Every 3x3 matrix of the model (the Jacobian, the mass matrix, and the parameter derivatives
/// of the right-hand side and the initial condition, since `NP == N`) is given a full pattern, so
/// that it can be assembled into sparse as well as dense matrices.
fn full_sparsity<M: Matrix>() -> Option<M::Sparsity> {
    let indices = (0..N).flat_map(|i| (0..N).map(move |j| (i, j))).collect();
    Some(M::Sparsity::try_from_indices(N, N, indices).unwrap())
}

pub struct AdTestRhs<M: Matrix> {
    p: [M::T; 3],
    dae: bool,
    ctx: M::C,
}

pub struct AdTestInit<M: Matrix> {
    p: [M::T; 3],
    ctx: M::C,
}

pub struct AdTestMass<M: Matrix> {
    ctx: M::C,
}

macro_rules! impl_op {
    ($ty:ident, $nout:expr) => {
        impl<M: Matrix> Op for $ty<M> {
            type T = M::T;
            type V = M::V;
            type M = M;
            type C = M::C;
            fn nstates(&self) -> usize {
                N
            }
            fn nout(&self) -> usize {
                $nout
            }
            fn nparams(&self) -> usize {
                NP
            }
            fn context(&self) -> &Self::C {
                &self.ctx
            }
        }
    };
}
impl_op!(AdTestRhs, N);
impl_op!(AdTestInit, N);
impl_op!(AdTestMass, N);

impl<M: Matrix> NonLinearOp for AdTestRhs<M> {
    fn call_inplace(&self, x: &M::V, _t: M::T, y: &mut M::V) {
        let (p, dae) = (self.p, self.dae);
        y.for_each_batch([x], move |y, [x], _| {
            y[0] = -p[0] * x[0] + p[1] * x[1] * x[2];
            y[1] = p[0] * x[0] - p[1] * x[1] * x[2] - x[1] * x[1];
            y[2] = if dae {
                x[0] + x[1] + x[2] - p[2]
            } else {
                x[1] * x[1]
            };
        });
    }
}

/// `y = J v`
impl<M: Matrix> NonLinearOpJacobian for AdTestRhs<M> {
    fn jacobian_sparsity(&self) -> Option<M::Sparsity> {
        full_sparsity::<M>()
    }
    fn jac_mul_inplace(&self, x: &M::V, _t: M::T, v: &M::V, y: &mut M::V) {
        let (p, dae) = (self.p, self.dae);
        y.for_each_batch([x, v], move |y, [x, v], _| {
            let two = M::T::one() + M::T::one();
            y[0] = -p[0] * v[0] + p[1] * x[2] * v[1] + p[1] * x[1] * v[2];
            y[1] = p[0] * v[0] - (p[1] * x[2] + two * x[1]) * v[1] - p[1] * x[1] * v[2];
            y[2] = if dae {
                v[0] + v[1] + v[2]
            } else {
                two * x[1] * v[1]
            };
        });
    }
}

/// `y = -J^T v`
impl<M: Matrix> NonLinearOpAdjoint for AdTestRhs<M> {
    fn adjoint_sparsity(&self) -> Option<M::Sparsity> {
        full_sparsity::<M>()
    }
    fn jac_transpose_mul_inplace(&self, x: &M::V, _t: M::T, v: &M::V, y: &mut M::V) {
        let (p, dae) = (self.p, self.dae);
        y.for_each_batch([x, v], move |y, [x, v], _| {
            let two = M::T::one() + M::T::one();
            // the last row of J is (1, 1, 1) for the DAE and (0, 2 x1, 0) for the ODE
            let (l0, l1, l2) = if dae {
                (v[2], v[2], v[2])
            } else {
                (M::T::zero(), two * x[1] * v[2], M::T::zero())
            };
            y[0] = p[0] * v[0] - p[0] * v[1] - l0;
            y[1] = -p[1] * x[2] * v[0] + (p[1] * x[2] + two * x[1]) * v[1] - l1;
            y[2] = -p[1] * x[1] * v[0] + p[1] * x[1] * v[1] - l2;
        });
    }
}

/// `y = f_p v`
impl<M: Matrix> NonLinearOpSens for AdTestRhs<M> {
    fn sens_sparsity(&self) -> Option<M::Sparsity> {
        full_sparsity::<M>()
    }
    fn sens_mul_inplace(&self, x: &M::V, _t: M::T, v: &M::V, y: &mut M::V) {
        let dae = self.dae;
        y.for_each_batch([x, v], move |y, [x, v], _| {
            y[0] = -x[0] * v[0] + x[1] * x[2] * v[1];
            y[1] = x[0] * v[0] - x[1] * x[2] * v[1];
            y[2] = if dae { -v[2] } else { M::T::zero() };
        });
    }
}

/// `y = -f_p^T v`
impl<M: Matrix> NonLinearOpSensAdjoint for AdTestRhs<M> {
    fn sens_adjoint_sparsity(&self) -> Option<M::Sparsity> {
        full_sparsity::<M>()
    }
    fn sens_transpose_mul_inplace(&self, x: &M::V, _t: M::T, v: &M::V, y: &mut M::V) {
        let dae = self.dae;
        y.for_each_batch([x, v], move |y, [x, v], _| {
            y[0] = x[0] * v[0] - x[0] * v[1];
            y[1] = -x[1] * x[2] * v[0] + x[1] * x[2] * v[1];
            y[2] = if dae { v[2] } else { M::T::zero() };
        });
    }
}

/// `y = F_xx[u1, u2] + F_xp[u1, v2] + F_xp[u2, v1]` (`F_pp = 0`, since `F` is linear in `p`)
impl<M: Matrix> NonLinearOpHessian for AdTestRhs<M> {
    fn hess_mul_inplace(
        &self,
        x: &M::V,
        _t: M::T,
        u1: &M::V,
        v1: &M::V,
        u2: &M::V,
        v2: &M::V,
        y: &mut M::V,
    ) {
        let (p, dae) = (self.p, self.dae);
        y.for_each_batch([x, u1, v1, u2, v2], move |y, [x, a, va, b, vb], _| {
            let two = M::T::one() + M::T::one();
            // F_xp[u, v] for the p1 x1 x2 and p0 x0 terms of the first two rows
            let c = |u: &[M::T], v: &[M::T]| -v[0] * u[0] + v[1] * (x[2] * u[1] + x[1] * u[2]);
            let q = a[1] * b[2] + a[2] * b[1];
            let cross = c(a, vb) + c(b, va);
            y[0] = p[1] * q + cross;
            y[1] = -p[1] * q - two * a[1] * b[1] - cross;
            y[2] = if dae { M::T::zero() } else { two * a[1] * b[1] };
        });
    }
}

/// `y = -(F_xx[u] + F_xp[v])^T λ`
impl<M: Matrix> NonLinearOpHessianAdjoint for AdTestRhs<M> {
    fn hess_transpose_mul_inplace(
        &self,
        x: &M::V,
        _t: M::T,
        lambda: &M::V,
        u: &M::V,
        v: &M::V,
        y: &mut M::V,
    ) {
        let (p, dae) = (self.p, self.dae);
        y.for_each_batch([x, lambda, u, v], move |y, [x, l, u, v], _| {
            let two = M::T::one() + M::T::one();
            let d = l[0] - l[1];
            // the last row has the second derivative 2 in (x1, x1) for the ODE only
            let l2 = if dae { M::T::zero() } else { two * l[2] * u[1] };
            y[0] = d * v[0];
            y[1] = -(p[1] * u[2] * d - two * l[1] * u[1] + l2 + d * x[2] * v[1]);
            y[2] = -(p[1] * u[1] * d + d * x[1] * v[1]);
        });
    }
}

/// `y = -(F_px[u] + F_pp[v])^T λ` (`F_pp = 0`)
impl<M: Matrix> NonLinearOpSensHessianAdjoint for AdTestRhs<M> {
    fn sens_hess_transpose_mul_inplace(
        &self,
        x: &M::V,
        _t: M::T,
        lambda: &M::V,
        u: &M::V,
        _v: &M::V,
        y: &mut M::V,
    ) {
        y.for_each_batch([x, lambda, u], move |y, [x, l, u], _| {
            let d = l[0] - l[1];
            y[0] = d * u[0];
            y[1] = -d * (x[2] * u[1] + x[1] * u[2]);
            y[2] = M::T::zero();
        });
    }
}

impl<M: Matrix> ConstantOp for AdTestInit<M> {
    fn call_inplace(&self, _t: M::T, y: &mut M::V) {
        let p2 = self.p[2];
        y.for_each_batch([], move |y, [], _| {
            y[0] = p2;
            y[1] = M::T::zero();
            y[2] = M::T::zero();
        });
    }
}

impl<M: Matrix> ConstantOpSens for AdTestInit<M> {
    fn sens_sparsity(&self) -> Option<M::Sparsity> {
        full_sparsity::<M>()
    }
    fn sens_mul_inplace(&self, _t: M::T, v: &M::V, y: &mut M::V) {
        y.for_each_batch([v], |y, [v], _| {
            y[0] = v[2];
            y[1] = M::T::zero();
            y[2] = M::T::zero();
        });
    }
}

impl<M: Matrix> ConstantOpSensAdjoint for AdTestInit<M> {
    fn sens_transpose_mul_inplace(&self, _t: M::T, v: &M::V, y: &mut M::V) {
        y.for_each_batch([v], |y, [v], _| {
            y[0] = M::T::zero();
            y[1] = M::T::zero();
            y[2] = -v[0];
        });
    }
}

/// `y = y0_pp[v1, v2] = 0`, since the initial condition is linear in `p`
impl<M: Matrix> ConstantOpHessian for AdTestInit<M> {
    fn hess_mul_inplace(&self, _t: M::T, _v1: &M::V, _v2: &M::V, y: &mut M::V) {
        y.fill(M::T::zero());
    }
}

/// `y = -(y0_pp[v])^T λ = 0`
impl<M: Matrix> ConstantOpSensHessianAdjoint for AdTestInit<M> {
    fn sens_hess_transpose_mul_inplace(&self, _t: M::T, _lambda: &M::V, _v: &M::V, y: &mut M::V) {
        y.fill(M::T::zero());
    }
}

impl<M: Matrix> AdTestMass<M> {
    /// `y = diag(1, 1, 0) x + beta y`, which is its own transpose
    fn gemv(x: &M::V, beta: M::T, y: &mut M::V) {
        y.for_each_batch([x], move |y, [x], _| {
            y[0] = x[0] + beta * y[0];
            y[1] = x[1] + beta * y[1];
            y[2] *= beta;
        });
    }
}

impl<M: Matrix> LinearOp for AdTestMass<M> {
    fn sparsity(&self) -> Option<M::Sparsity> {
        full_sparsity::<M>()
    }
    fn gemv_inplace(&self, x: &M::V, _t: M::T, beta: M::T, y: &mut M::V) {
        Self::gemv(x, beta, y);
    }
}

impl<M: Matrix> LinearOpTranspose for AdTestMass<M> {
    fn transpose_sparsity(&self) -> Option<M::Sparsity> {
        full_sparsity::<M>()
    }
    fn gemv_transpose_inplace(&self, x: &M::V, _t: M::T, beta: M::T, y: &mut M::V) {
        Self::gemv(x, beta, y);
    }
}

pub struct AdTestEqn<M: Matrix> {
    rhs: AdTestRhs<M>,
    init: AdTestInit<M>,
    mass: Option<AdTestMass<M>>,
    ctx: M::C,
}

impl<M: Matrix> Op for AdTestEqn<M> {
    type T = M::T;
    type V = M::V;
    type M = M;
    type C = M::C;
    fn nstates(&self) -> usize {
        N
    }
    fn nout(&self) -> usize {
        N
    }
    fn nparams(&self) -> usize {
        NP
    }
    fn context(&self) -> &Self::C {
        &self.ctx
    }
}

impl<'a, M: Matrix> OdeEquationsRef<'a> for AdTestEqn<M> {
    type Rhs = &'a AdTestRhs<M>;
    type Mass = &'a AdTestMass<M>;
    type Root = ParameterisedOp<'a, UnitCallable<M>>;
    type Init = &'a AdTestInit<M>;
    type Out = ParameterisedOp<'a, UnitCallable<M>>;
    type Reset = ParameterisedOp<'a, UnitCallable<M>>;
}

impl<M: Matrix> OdeEquations for AdTestEqn<M> {
    fn rhs(&self) -> &AdTestRhs<M> {
        &self.rhs
    }
    fn mass(&self) -> Option<&AdTestMass<M>> {
        self.mass.as_ref()
    }
    fn init(&self) -> &AdTestInit<M> {
        &self.init
    }
    fn set_params(&mut self, p: &M::V) {
        let p = p.clone_as_vec();
        self.rhs.p = [p[0], p[1], p[2]];
        self.init.p = self.rhs.p;
    }
    fn get_params(&self, p: &mut M::V) {
        let params = self.rhs.p;
        p.for_each_batch([], move |p, [], _| p.copy_from_slice(&params));
    }
}

/// The model with parameters `p`, as an ODE or (`dae`) a DAE, at tolerances `rtol` (relative
/// and absolute), with the default solver options.
pub fn ad_test_problem<M: Matrix>(
    p: [f64; 3],
    dae: bool,
    rtol: f64,
) -> OdeSolverProblem<AdTestEqn<M>> {
    let ctx = M::C::default();
    let f = |x: f64| M::T::from_f64(x).unwrap();
    let p = p.map(f);
    let eqn = AdTestEqn {
        rhs: AdTestRhs {
            p,
            dae,
            ctx: ctx.clone(),
        },
        init: AdTestInit {
            p,
            ctx: ctx.clone(),
        },
        mass: dae.then(|| AdTestMass { ctx: ctx.clone() }),
        ctx: ctx.clone(),
    };
    let atol = M::V::from_element(N, f(rtol), ctx);
    OdeSolverProblem::new(
        eqn,
        f(rtol),
        atol,
        None,
        None,
        None,
        None,
        None,
        None,
        M::T::zero(),
        f(1e-3),
        false,
        Default::default(),
        Default::default(),
    )
    .unwrap()
}

/// The model for the tests of the sensitivities, with derivative solves that converge to 1e-6.
/// `max_iter` limits them, if given.
#[cfg(test)]
pub(crate) fn ad_test_problem_for_sens<M: Matrix<T = f64>>(
    dae: bool,
    max_iter: Option<usize>,
) -> OdeSolverProblem<AdTestEqn<M>> {
    let mut problem = ad_test_problem::<M>([1.5, 3.0, 1.0], dae, 1e-8);
    problem.ode_options.derivative_solve_tolerance = 1e-6;
    if let Some(max_iter) = max_iter {
        problem.ode_options.derivative_solve_max_iter = max_iter;
    }
    problem
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ode_equations::test_models::hessian_check::{
            check_constant_op_hessian, check_nonlinear_op_hessian,
        },
        FaerMat, FaerSparseMat, NalgebraMat,
    };

    const X: [f64; 3] = [0.9, 0.4, 0.3];
    const P: [f64; 3] = [0.04, 3e2, 1.1];

    fn check_rhs_hessian<M: Matrix>(tol: f64) {
        for dae in [false, true] {
            for k in [1, 2] {
                let rhs = |p: &[M::T]| AdTestRhs::<M> {
                    p: [p[0], p[1], p[2]],
                    dae,
                    ctx: M::C::default(),
                };
                check_nonlinear_op_hessian::<M, _>(rhs, &X, &P, k, tol);
            }
        }
    }

    fn check_init_hessian<M: Matrix>(tol: f64) {
        for k in [1, 2] {
            let init = |p: &[M::T]| AdTestInit::<M> {
                p: [p[0], p[1], p[2]],
                ctx: M::C::default(),
            };
            check_constant_op_hessian::<M, _>(init, &P, k, tol);
        }
    }

    #[test]
    fn rhs_hessian_matches_finite_differences() {
        check_rhs_hessian::<NalgebraMat<f64>>(1e-7);
        check_rhs_hessian::<FaerMat<f64>>(1e-7);
        check_rhs_hessian::<FaerSparseMat<f64>>(1e-7);
        check_rhs_hessian::<NalgebraMat<f32>>(1e-3);
    }

    #[test]
    fn init_hessian_matches_finite_differences() {
        check_init_hessian::<NalgebraMat<f64>>(1e-7);
        check_init_hessian::<FaerMat<f64>>(1e-7);
        check_init_hessian::<FaerSparseMat<f64>>(1e-7);
        check_init_hessian::<NalgebraMat<f32>>(1e-3);
    }
}
