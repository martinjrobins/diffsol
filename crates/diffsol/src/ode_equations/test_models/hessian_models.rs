//! Small hand-written models that give the forward second derivatives
//! ([NonLinearOpHessian] and [ConstantOpHessian]), for tests of the second-order forward
//! sensitivities.
//!
//! A model gives its formulas for one lane in [HessModel]. The operators [ModelRhs], [ModelInit],
//! [ModelOut] and [ModelMass] apply them lane by lane on the host with
//! [Vector::for_each_batch_host], with a single-lane state broadcast over the lanes of the
//! directions. They give no sparsity, so use them with dense matrices.
//!
//! The models:
//! - [Logistic]: `y' = r y (1 - y / k)`, `y(0) = y0`, `p = (r, k, y0)`, output `g = y^2`.
//! - [Robertson]: the Robertson problem, as an ODE or (`DAE = true`) a DAE with the
//!   conservation law `y0 + y1 + y2 = 1`, `p = (p0, p1, p2)`, no output.

use num_traits::Zero;
use std::marker::PhantomData;

use crate::{
    op::{unit::UnitCallable, ParameterisedOp},
    ConstantOp, ConstantOpHessian, ConstantOpSens, LinearOp, Matrix, NonLinearOp,
    NonLinearOpHessian, NonLinearOpJacobian, NonLinearOpSens, OdeEquations, OdeEquationsRef,
    OdeSolverProblem, Op, Scalar, Vector,
};

/// The formulas of a model, for one lane. `x` is the state, `p` the parameters, `a`, `b` state
/// directions and `v`, `va`, `vb` parameter directions.
#[allow(clippy::too_many_arguments)]
pub trait HessModel: 'static {
    const N: usize;
    const NP: usize;
    /// The number of outputs, or 0 for no output function.
    const NOUT: usize;

    fn rhs<T: Scalar>(x: &[T], p: &[T], y: &mut [T]);
    /// `y = f_x v`
    fn rhs_jac<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]);
    /// `y = f_p v`
    fn rhs_sens<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]);
    /// `y = D²f[(a, va), (b, vb)]`
    fn rhs_hess<T: Scalar>(x: &[T], p: &[T], a: &[T], va: &[T], b: &[T], vb: &[T], y: &mut [T]);

    fn init<T: Scalar>(p: &[T], y: &mut [T]);
    /// `y = y0_p v`
    fn init_sens<T: Scalar>(p: &[T], v: &[T], y: &mut [T]);
    /// `y = y0_pp[v1, v2]`
    fn init_hess<T: Scalar>(p: &[T], v1: &[T], v2: &[T], y: &mut [T]);

    fn out<T: Scalar>(_x: &[T], _p: &[T], _y: &mut [T]) {}
    fn out_jac<T: Scalar>(_x: &[T], _p: &[T], _v: &[T], _y: &mut [T]) {}
    fn out_sens<T: Scalar>(_x: &[T], _p: &[T], _v: &[T], _y: &mut [T]) {}
    fn out_hess<T: Scalar>(
        _x: &[T],
        _p: &[T],
        _a: &[T],
        _va: &[T],
        _b: &[T],
        _vb: &[T],
        _y: &mut [T],
    ) {
    }

    /// The diagonal of the mass matrix, or `None` for no mass matrix.
    fn mass_diag<T: Scalar>() -> Option<Vec<T>> {
        None
    }
}

fn f<T: Scalar>(a: f64) -> T {
    T::from_f64(a).unwrap()
}

macro_rules! model_op {
    ($ty:ident, $nout:expr) => {
        pub struct $ty<D: HessModel, M: Matrix> {
            // not read by the mass matrix
            #[allow(dead_code)]
            p: Vec<M::T>,
            ctx: M::C,
            _model: PhantomData<D>,
        }

        impl<D: HessModel, M: Matrix> $ty<D, M> {
            pub fn new(p: &[M::T], ctx: M::C) -> Self {
                Self {
                    p: p.to_vec(),
                    ctx,
                    _model: PhantomData,
                }
            }
        }

        impl<D: HessModel, M: Matrix> Op for $ty<D, M> {
            type T = M::T;
            type V = M::V;
            type M = M;
            type C = M::C;
            fn nstates(&self) -> usize {
                D::N
            }
            fn nout(&self) -> usize {
                $nout
            }
            fn nparams(&self) -> usize {
                D::NP
            }
            fn context(&self) -> &Self::C {
                &self.ctx
            }
        }
    };
}
model_op!(ModelRhs, D::N);
model_op!(ModelInit, D::N);
model_op!(ModelOut, D::NOUT);
model_op!(ModelMass, D::N);

impl<D: HessModel, M: Matrix> NonLinearOp for ModelRhs<D, M> {
    fn call_inplace(&self, x: &M::V, _t: M::T, y: &mut M::V) {
        let p = &self.p;
        y.for_each_batch_host([x], |y, [x], _| D::rhs(x, p, y));
    }
}

impl<D: HessModel, M: Matrix> NonLinearOpJacobian for ModelRhs<D, M> {
    fn jac_mul_inplace(&self, x: &M::V, _t: M::T, v: &M::V, y: &mut M::V) {
        let p = &self.p;
        y.for_each_batch_host([x, v], |y, [x, v], _| D::rhs_jac(x, p, v, y));
    }
}

impl<D: HessModel, M: Matrix> NonLinearOpSens for ModelRhs<D, M> {
    fn sens_mul_inplace(&self, x: &M::V, _t: M::T, v: &M::V, y: &mut M::V) {
        let p = &self.p;
        y.for_each_batch_host([x, v], |y, [x, v], _| D::rhs_sens(x, p, v, y));
    }
}

impl<D: HessModel, M: Matrix> NonLinearOpHessian for ModelRhs<D, M> {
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
        let p = &self.p;
        y.for_each_batch_host([x, u1, v1, u2, v2], |y, [x, a, va, b, vb], _| {
            D::rhs_hess(x, p, a, va, b, vb, y)
        });
    }
}

impl<D: HessModel, M: Matrix> NonLinearOp for ModelOut<D, M> {
    fn call_inplace(&self, x: &M::V, _t: M::T, y: &mut M::V) {
        let p = &self.p;
        y.for_each_batch_host([x], |y, [x], _| D::out(x, p, y));
    }
}

impl<D: HessModel, M: Matrix> NonLinearOpJacobian for ModelOut<D, M> {
    fn jac_mul_inplace(&self, x: &M::V, _t: M::T, v: &M::V, y: &mut M::V) {
        let p = &self.p;
        y.for_each_batch_host([x, v], |y, [x, v], _| D::out_jac(x, p, v, y));
    }
}

impl<D: HessModel, M: Matrix> NonLinearOpSens for ModelOut<D, M> {
    fn sens_mul_inplace(&self, x: &M::V, _t: M::T, v: &M::V, y: &mut M::V) {
        let p = &self.p;
        y.for_each_batch_host([x, v], |y, [x, v], _| D::out_sens(x, p, v, y));
    }
}

impl<D: HessModel, M: Matrix> NonLinearOpHessian for ModelOut<D, M> {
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
        let p = &self.p;
        y.for_each_batch_host([x, u1, v1, u2, v2], |y, [x, a, va, b, vb], _| {
            D::out_hess(x, p, a, va, b, vb, y)
        });
    }
}

impl<D: HessModel, M: Matrix> ConstantOp for ModelInit<D, M> {
    fn call_inplace(&self, _t: M::T, y: &mut M::V) {
        let p = &self.p;
        y.for_each_batch_host([], |y, [], _| D::init(p, y));
    }
}

impl<D: HessModel, M: Matrix> ConstantOpSens for ModelInit<D, M> {
    fn sens_mul_inplace(&self, _t: M::T, v: &M::V, y: &mut M::V) {
        let p = &self.p;
        y.for_each_batch_host([v], |y, [v], _| D::init_sens(p, v, y));
    }
}

impl<D: HessModel, M: Matrix> ConstantOpHessian for ModelInit<D, M> {
    fn hess_mul_inplace(&self, _t: M::T, v1: &M::V, v2: &M::V, y: &mut M::V) {
        let p = &self.p;
        y.for_each_batch_host([v1, v2], |y, [v1, v2], _| D::init_hess(p, v1, v2, y));
    }
}

impl<D: HessModel, M: Matrix> LinearOp for ModelMass<D, M> {
    fn gemv_inplace(&self, x: &M::V, _t: M::T, beta: M::T, y: &mut M::V) {
        let d = D::mass_diag::<M::T>().unwrap();
        y.for_each_batch_host([x], |y, [x], _| {
            for i in 0..D::N {
                y[i] = d[i] * x[i] + beta * y[i];
            }
        });
    }
}

/// The equations of a [HessModel].
pub struct ModelEqn<D: HessModel, M: Matrix> {
    rhs: ModelRhs<D, M>,
    init: ModelInit<D, M>,
    out: ModelOut<D, M>,
    mass: ModelMass<D, M>,
    ctx: M::C,
}

impl<D: HessModel, M: Matrix> Op for ModelEqn<D, M> {
    type T = M::T;
    type V = M::V;
    type M = M;
    type C = M::C;
    fn nstates(&self) -> usize {
        D::N
    }
    fn nout(&self) -> usize {
        if D::NOUT > 0 {
            D::NOUT
        } else {
            D::N
        }
    }
    fn nparams(&self) -> usize {
        D::NP
    }
    fn context(&self) -> &Self::C {
        &self.ctx
    }
}

impl<'a, D: HessModel, M: Matrix> OdeEquationsRef<'a> for ModelEqn<D, M> {
    type Rhs = &'a ModelRhs<D, M>;
    type Mass = &'a ModelMass<D, M>;
    type Root = ParameterisedOp<'a, UnitCallable<M>>;
    type Init = &'a ModelInit<D, M>;
    type Out = &'a ModelOut<D, M>;
    type Reset = ParameterisedOp<'a, UnitCallable<M>>;
}

impl<D: HessModel, M: Matrix> OdeEquations for ModelEqn<D, M> {
    fn rhs(&self) -> &ModelRhs<D, M> {
        &self.rhs
    }
    fn mass(&self) -> Option<&ModelMass<D, M>> {
        D::mass_diag::<M::T>().map(|_| &self.mass)
    }
    fn init(&self) -> &ModelInit<D, M> {
        &self.init
    }
    fn out(&self) -> Option<&ModelOut<D, M>> {
        (D::NOUT > 0).then_some(&self.out)
    }
    fn set_params(&mut self, p: &M::V) {
        let p = p.clone_as_vec();
        self.rhs.p.copy_from_slice(&p);
        self.init.p.copy_from_slice(&p);
        self.out.p.copy_from_slice(&p);
    }
    fn get_params(&self, p: &mut M::V) {
        let params = &self.rhs.p;
        p.for_each_batch_host([], |p, [], _| p.copy_from_slice(params));
    }
}

/// The problem of the model `D` with parameters `p`, with the relative tolerance `rtol`, the
/// absolute tolerance `atol`, and the default solver options.
pub fn model_problem<D: HessModel, M: Matrix>(
    p: &[f64],
    rtol: f64,
    atol: f64,
) -> OdeSolverProblem<ModelEqn<D, M>> {
    model_problem_batched::<D, M>(p, rtol, atol, 1)
}

/// As [model_problem], with `nbatch` copies of the problem in the batch lanes (all with the same
/// parameters).
pub fn model_problem_batched<D: HessModel, M: Matrix>(
    p: &[f64],
    rtol: f64,
    atol: f64,
    nbatch: usize,
) -> OdeSolverProblem<ModelEqn<D, M>> {
    use crate::Context;
    assert_eq!(p.len(), D::NP);
    let ctx = M::C::default().clone_with_nbatch(nbatch).unwrap();
    let p: Vec<M::T> = p.iter().map(|&a| f(a)).collect();
    let eqn = ModelEqn {
        rhs: ModelRhs::new(&p, ctx.clone()),
        init: ModelInit::new(&p, ctx.clone()),
        out: ModelOut::new(&p, ctx.clone()),
        mass: ModelMass::new(&p, ctx.clone()),
        ctx: ctx.clone(),
    };
    let atol = M::V::from_element(D::N, f(atol), ctx);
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

/// `y' = r y (1 - y / k)`, `y(0) = y0`, `p = (r, k, y0)`, output `g = y^2`.
pub struct Logistic;

impl Logistic {
    /// The closed-form solution `y(t) = k y0 / (y0 + (k - y0) exp(-r t))`.
    pub fn solution(p: &[f64], t: f64) -> f64 {
        let (r, k, y0) = (p[0], p[1], p[2]);
        k * y0 / (y0 + (k - y0) * (-r * t).exp())
    }
}

impl HessModel for Logistic {
    const N: usize = 1;
    const NP: usize = 3;
    const NOUT: usize = 1;

    fn rhs<T: Scalar>(x: &[T], p: &[T], y: &mut [T]) {
        let (r, k) = (p[0], p[1]);
        y[0] = r * x[0] * (T::one() - x[0] / k);
    }
    fn rhs_jac<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        let (r, k) = (p[0], p[1]);
        y[0] = (r - f::<T>(2.0) * r * x[0] / k) * v[0];
    }
    fn rhs_sens<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        let (r, k) = (p[0], p[1]);
        let x = x[0];
        y[0] = (x - x * x / k) * v[0] + r * x * x / (k * k) * v[1];
    }
    fn rhs_hess<T: Scalar>(x: &[T], p: &[T], a: &[T], va: &[T], b: &[T], vb: &[T], y: &mut [T]) {
        let (r, k) = (p[0], p[1]);
        let (x, a, b) = (x[0], a[0], b[0]);
        let two = f::<T>(2.0);
        let f_xx = -two * r / k;
        let f_xr = T::one() - two * x / k;
        let f_xk = two * r * x / (k * k);
        let f_rk = x * x / (k * k);
        let f_kk = -two * r * x * x / (k * k * k);
        y[0] = f_xx * a * b
            + f_xr * (a * vb[0] + b * va[0])
            + f_xk * (a * vb[1] + b * va[1])
            + f_rk * (va[0] * vb[1] + va[1] * vb[0])
            + f_kk * va[1] * vb[1];
    }

    fn init<T: Scalar>(p: &[T], y: &mut [T]) {
        y[0] = p[2];
    }
    fn init_sens<T: Scalar>(_p: &[T], v: &[T], y: &mut [T]) {
        y[0] = v[2];
    }
    fn init_hess<T: Scalar>(_p: &[T], _v1: &[T], _v2: &[T], y: &mut [T]) {
        y[0] = T::zero();
    }

    fn out<T: Scalar>(x: &[T], _p: &[T], y: &mut [T]) {
        y[0] = x[0] * x[0];
    }
    fn out_jac<T: Scalar>(x: &[T], _p: &[T], v: &[T], y: &mut [T]) {
        y[0] = f::<T>(2.0) * x[0] * v[0];
    }
    fn out_sens<T: Scalar>(_x: &[T], _p: &[T], _v: &[T], y: &mut [T]) {
        y[0] = T::zero();
    }
    fn out_hess<T: Scalar>(
        _x: &[T],
        _p: &[T],
        a: &[T],
        _va: &[T],
        b: &[T],
        _vb: &[T],
        y: &mut [T],
    ) {
        y[0] = f::<T>(2.0) * a[0] * b[0];
    }
}

/// The Robertson problem, `p = (p0, p1, p2)` (normally `(0.04, 1e4, 3e7)`), `y(0) = (1, 0, 0)`:
/// ```text
/// y0' = -p0 y0 + p1 y1 y2
/// y1' =  p0 y0 - p1 y1 y2 - p2 y1^2
/// y2' =  p2 y1^2                      (ODE)
///   0 =  y0 + y1 + y2 - 1             (DAE: mass diag(1, 1, 0))
/// ```
pub struct Robertson<const DAE: bool>;

impl<const DAE: bool> HessModel for Robertson<DAE> {
    const N: usize = 3;
    const NP: usize = 3;
    const NOUT: usize = 0;

    fn rhs<T: Scalar>(x: &[T], p: &[T], y: &mut [T]) {
        y[0] = -p[0] * x[0] + p[1] * x[1] * x[2];
        y[1] = p[0] * x[0] - p[1] * x[1] * x[2] - p[2] * x[1] * x[1];
        y[2] = if DAE {
            x[0] + x[1] + x[2] - T::one()
        } else {
            p[2] * x[1] * x[1]
        };
    }
    fn rhs_jac<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        let two = f::<T>(2.0);
        y[0] = -p[0] * v[0] + p[1] * x[2] * v[1] + p[1] * x[1] * v[2];
        y[1] = p[0] * v[0] - (p[1] * x[2] + two * p[2] * x[1]) * v[1] - p[1] * x[1] * v[2];
        y[2] = if DAE {
            v[0] + v[1] + v[2]
        } else {
            two * p[2] * x[1] * v[1]
        };
    }
    fn rhs_sens<T: Scalar>(x: &[T], _p: &[T], v: &[T], y: &mut [T]) {
        y[0] = -x[0] * v[0] + x[1] * x[2] * v[1];
        y[1] = x[0] * v[0] - x[1] * x[2] * v[1] - x[1] * x[1] * v[2];
        y[2] = if DAE { T::zero() } else { x[1] * x[1] * v[2] };
    }
    fn rhs_hess<T: Scalar>(x: &[T], p: &[T], a: &[T], va: &[T], b: &[T], vb: &[T], y: &mut [T]) {
        let two = f::<T>(2.0);
        // the p0 x0 term
        let t0 = a[0] * vb[0] + b[0] * va[0];
        // the p1 x1 x2 term
        let t1 = p[1] * (a[1] * b[2] + a[2] * b[1])
            + vb[1] * (x[2] * a[1] + x[1] * a[2])
            + va[1] * (x[2] * b[1] + x[1] * b[2]);
        // the p2 x1^2 term
        let t2 = two * p[2] * a[1] * b[1] + two * x[1] * (a[1] * vb[2] + b[1] * va[2]);
        y[0] = -t0 + t1;
        y[1] = t0 - t1 - t2;
        y[2] = if DAE { T::zero() } else { t2 };
    }

    fn init<T: Scalar>(_p: &[T], y: &mut [T]) {
        y[0] = T::one();
        y[1] = T::zero();
        y[2] = T::zero();
    }
    fn init_sens<T: Scalar>(_p: &[T], _v: &[T], y: &mut [T]) {
        y.fill(T::zero());
    }
    fn init_hess<T: Scalar>(_p: &[T], _v1: &[T], _v2: &[T], y: &mut [T]) {
        y.fill(T::zero());
    }

    fn mass_diag<T: Scalar>() -> Option<Vec<T>> {
        DAE.then(|| vec![T::one(), T::one(), T::zero()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Check `rhs_hess` against central differences of `rhs_jac` and `rhs_sens`, for a few
    /// directions.
    fn check_rhs_hess<D: HessModel>(x: &[f64], p: &[f64]) {
        let (n, np) = (D::N, D::NP);
        let dir = |len: usize, s: f64| -> Vec<f64> {
            (0..len).map(|i| ((i as f64 + 1.0) * s).sin()).collect()
        };
        let (a, va, b, vb) = (dir(n, 0.7), dir(np, 1.3), dir(n, 2.1), dir(np, 0.4));
        // scale the parameter directions with the parameters
        let va: Vec<f64> = va.iter().zip(p).map(|(v, p)| v * p).collect();
        let vb: Vec<f64> = vb.iter().zip(p).map(|(v, p)| v * p).collect();
        let mut hess = vec![0.0; n];
        D::rhs_hess(x, p, &a, &va, &b, &vb, &mut hess);
        // d/de [f_x a + f_p va] at (x + e b, p + e vb)
        let first = |e: f64| {
            let xe: Vec<f64> = x.iter().zip(&b).map(|(x, b)| x + e * b).collect();
            let pe: Vec<f64> = p.iter().zip(&vb).map(|(p, v)| p + e * v).collect();
            let (mut j, mut s) = (vec![0.0; n], vec![0.0; n]);
            D::rhs_jac(&xe, &pe, &a, &mut j);
            D::rhs_sens(&xe, &pe, &va, &mut s);
            j.iter().zip(&s).map(|(j, s)| j + s).collect::<Vec<_>>()
        };
        let h = 1e-6;
        let (fp, fm) = (first(h), first(-h));
        for i in 0..n {
            let fd = (fp[i] - fm[i]) / (2.0 * h);
            let scale = fd.abs().max(hess[i].abs()).max(1.0);
            assert!(
                (fd - hess[i]).abs() < 1e-6 * scale,
                "row {i}: {} != {fd}",
                hess[i]
            );
        }
    }

    #[test]
    fn logistic_hessian_matches_finite_differences() {
        check_rhs_hess::<Logistic>(&[0.7], &[1.2, 2.0, 0.3]);
    }

    #[test]
    fn robertson_hessian_matches_finite_differences() {
        let x = [0.9, 3e-5, 0.1];
        check_rhs_hess::<Robertson<false>>(&x, &[0.04, 1e4, 3e7]);
        check_rhs_hess::<Robertson<true>>(&x, &[0.04, 1e4, 3e7]);
    }

    #[test]
    fn logistic_out_hessian() {
        let mut y = [0.0];
        Logistic::out_hess(
            &[0.7],
            &[1.0; 3],
            &[2.0],
            &[0.0; 3],
            &[3.0],
            &[0.0; 3],
            &mut y,
        );
        assert_eq!(y[0], 12.0);
    }
}
