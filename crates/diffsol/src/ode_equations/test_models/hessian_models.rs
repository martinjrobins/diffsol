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
//! - [LogisticReset]: [Logistic] with a root and a reset that depend on the state, the
//!   parameters and `t`.
//! - [LogisticDaeReset]: [Logistic] as a semi-explicit DAE with an algebraic state, with a root
//!   and a reset.
//! - [LogisticRoot]: [LogisticReset] with no reset, so a solve stops at the root.
//! - [LogisticResetQuad]: [LogisticReset] with the integral of its output as a second state,
//!   which the reset does not change. Its output is the integral, so a loss on the output at
//!   the last time is the integral of the output of [LogisticReset].
//!
//! The operators also give the adjoint traits (first order and forward-over-reverse second
//! order), from the same formulas: column `j` of a transpose is the forward formula along the
//! unit vector `e_j` (the models are small).
//!
//! A model can give a root function ([ModelRoot]) and a reset function ([ModelReset]). These
//! give exact time-mixed second derivatives ([NonLinearOpHessian::hess_time_mul_inplace] and
//! [NonLinearOpHessian::time_partial2_inplace]), so the tests of the second-order sensitivities
//! through events can use them as the reference.

use num_traits::Zero;
use std::marker::PhantomData;

use crate::{
    ConstantOp, ConstantOpHessian, ConstantOpSens, ConstantOpSensAdjoint,
    ConstantOpSensHessianAdjoint, LinearOp, LinearOpTranspose, Matrix, NonLinearOp,
    NonLinearOpAdjoint, NonLinearOpHessian, NonLinearOpHessianAdjoint, NonLinearOpJacobian,
    NonLinearOpSens, NonLinearOpSensAdjoint, NonLinearOpSensHessianAdjoint, OdeEquations,
    OdeEquationsRef, OdeSolverProblem, Op, Scalar, Vector,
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

    /// The number of root functions, or 0 for no root function.
    const NROOT: usize = 0;
    /// `r(x, p, t)`
    fn root<T: Scalar>(_x: &[T], _p: &[T], _t: T, _y: &mut [T]) {}
    /// `y = r_x v`
    fn root_jac<T: Scalar>(_x: &[T], _p: &[T], _t: T, _v: &[T], _y: &mut [T]) {}
    /// `y = r_p v`
    fn root_sens<T: Scalar>(_x: &[T], _p: &[T], _t: T, _v: &[T], _y: &mut [T]) {}
    /// `y = D²r[(a, va), (b, vb)]`
    fn root_hess<T: Scalar>(
        _x: &[T],
        _p: &[T],
        _t: T,
        _a: &[T],
        _va: &[T],
        _b: &[T],
        _vb: &[T],
        _y: &mut [T],
    ) {
    }
    /// `y = r_t`
    fn root_time<T: Scalar>(_x: &[T], _p: &[T], _t: T, _y: &mut [T]) {}
    /// `y = r_xt u + r_pt v`
    fn root_hess_time<T: Scalar>(_x: &[T], _p: &[T], _t: T, _u: &[T], _v: &[T], _y: &mut [T]) {}
    /// `y = r_tt`
    fn root_time2<T: Scalar>(_x: &[T], _p: &[T], _t: T, _y: &mut [T]) {}

    /// `true` if the root and the reset functions give the exact time-mixed second derivatives
    /// (`*_hess_time` and `*_time2`); `false` to use the finite-difference defaults of
    /// [NonLinearOpHessian].
    const EXACT_EVENT_TIME: bool = true;

    /// `true` if the model has a reset function (of size [Self::N]).
    const HAS_RESET: bool = false;
    /// `G(x, p, t)`
    fn reset<T: Scalar>(_x: &[T], _p: &[T], _t: T, _y: &mut [T]) {}
    /// `y = G_x v`
    fn reset_jac<T: Scalar>(_x: &[T], _p: &[T], _t: T, _v: &[T], _y: &mut [T]) {}
    /// `y = G_p v`
    fn reset_sens<T: Scalar>(_x: &[T], _p: &[T], _t: T, _v: &[T], _y: &mut [T]) {}
    /// `y = D²G[(a, va), (b, vb)]`
    fn reset_hess<T: Scalar>(
        _x: &[T],
        _p: &[T],
        _t: T,
        _a: &[T],
        _va: &[T],
        _b: &[T],
        _vb: &[T],
        _y: &mut [T],
    ) {
    }
    /// `y = G_t`
    fn reset_time<T: Scalar>(_x: &[T], _p: &[T], _t: T, _y: &mut [T]) {}
    /// `y = G_xt u + G_pt v`
    fn reset_hess_time<T: Scalar>(_x: &[T], _p: &[T], _t: T, _u: &[T], _v: &[T], _y: &mut [T]) {}
    /// `y = G_tt`
    fn reset_time2<T: Scalar>(_x: &[T], _p: &[T], _t: T, _y: &mut [T]) {}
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
model_op!(ModelRoot, D::NROOT);
model_op!(ModelReset, D::N);

/// The operator traits of an event function (root or reset) of a [HessModel], with exact
/// time derivatives, from the [HessModel] methods that the macro arguments name.
macro_rules! model_event_op {
    ($ty:ident, $f:ident, $time:ident, $jac:ident, $sens:ident, $hess:ident, $hess_time:ident, $time2:ident) => {
        impl<D: HessModel, M: Matrix> NonLinearOp for $ty<D, M> {
            fn call_inplace(&self, x: &M::V, t: M::T, y: &mut M::V) {
                let p = &self.p;
                y.for_each_batch_host([x], |y, [x], _| D::$f(x, p, t, y));
            }
            fn time_partial_inplace(&self, x: &M::V, t: M::T, y: &mut M::V) {
                let p = &self.p;
                y.for_each_batch_host([x], |y, [x], _| D::$time(x, p, t, y));
            }
        }

        impl<D: HessModel, M: Matrix> NonLinearOpJacobian for $ty<D, M> {
            fn jac_mul_inplace(&self, x: &M::V, t: M::T, v: &M::V, y: &mut M::V) {
                let p = &self.p;
                y.for_each_batch_host([x, v], |y, [x, v], _| D::$jac(x, p, t, v, y));
            }
        }

        impl<D: HessModel, M: Matrix> NonLinearOpSens for $ty<D, M> {
            fn sens_mul_inplace(&self, x: &M::V, t: M::T, v: &M::V, y: &mut M::V) {
                let p = &self.p;
                y.for_each_batch_host([x, v], |y, [x, v], _| D::$sens(x, p, t, v, y));
            }
        }

        impl<D: HessModel, M: Matrix> NonLinearOpHessian for $ty<D, M> {
            fn hess_mul_inplace(
                &self,
                x: &M::V,
                t: M::T,
                u1: &M::V,
                v1: &M::V,
                u2: &M::V,
                v2: &M::V,
                y: &mut M::V,
            ) {
                let p = &self.p;
                y.for_each_batch_host([x, u1, v1, u2, v2], |y, [x, a, va, b, vb], _| {
                    D::$hess(x, p, t, a, va, b, vb, y)
                });
            }
            fn hess_time_mul_inplace(&self, x: &M::V, t: M::T, u: &M::V, v: &M::V, y: &mut M::V) {
                if !D::EXACT_EVENT_TIME {
                    return crate::op::nonlinear_op::fd_hess_time_mul(self, x, t, u, v, y);
                }
                let p = &self.p;
                y.for_each_batch_host([x, u, v], |y, [x, u, v], _| D::$hess_time(x, p, t, u, v, y));
            }
            fn time_partial2_inplace(&self, x: &M::V, t: M::T, y: &mut M::V) {
                if !D::EXACT_EVENT_TIME {
                    return crate::op::nonlinear_op::fd_time_partial2(self, x, t, y);
                }
                let p = &self.p;
                y.for_each_batch_host([x], |y, [x], _| D::$time2(x, p, t, y));
            }
        }
    };
}
model_event_op!(
    ModelRoot,
    root,
    root_time,
    root_jac,
    root_sens,
    root_hess,
    root_hess_time,
    root_time2
);
model_event_op!(
    ModelReset,
    reset,
    reset_time,
    reset_jac,
    reset_sens,
    reset_hess,
    reset_hess_time,
    reset_time2
);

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

/// `y = -A^T λ` on one lane, where column `j` of `A` is `fwd(e_j)` (size `nout`) and `y` has
/// size `n_in`.
fn neg_transpose<T: Scalar>(
    n_in: usize,
    nout: usize,
    lambda: &[T],
    y: &mut [T],
    mut fwd: impl FnMut(&[T], &mut [T]),
) {
    let mut e = vec![T::zero(); n_in];
    let mut col = vec![T::zero(); nout];
    for j in 0..n_in {
        e.fill(T::zero());
        e[j] = T::one();
        col.fill(T::zero());
        fwd(&e, &mut col);
        y[j] = -(0..nout).fold(T::zero(), |acc, i| acc + lambda[i] * col[i]);
    }
}

/// The first-order adjoint traits of an operator with the forward formulas `$jac` (`F_x v`) and
/// `$sens` (`F_p v`), which take the arguments `(x, p, [t,] v, y)`.
macro_rules! model_adjoint {
    ($ty:ident, $nout:expr, |$x:ident, $p:ident, $t:ident, $v:ident, $y:ident| $jac:expr, $sens:expr) => {
        impl<D: HessModel, M: Matrix> NonLinearOpAdjoint for $ty<D, M> {
            fn jac_transpose_mul_inplace(&self, x: &M::V, $t: M::T, lambda: &M::V, y: &mut M::V) {
                let $p = &self.p;
                y.for_each_batch_host([x, lambda], |y, [$x, lambda], _| {
                    neg_transpose(D::N, $nout, lambda, y, |$v, $y| $jac)
                });
            }
        }
        impl<D: HessModel, M: Matrix> NonLinearOpSensAdjoint for $ty<D, M> {
            fn sens_transpose_mul_inplace(&self, x: &M::V, $t: M::T, lambda: &M::V, y: &mut M::V) {
                let $p = &self.p;
                y.for_each_batch_host([x, lambda], |y, [$x, lambda], _| {
                    neg_transpose(D::NP, $nout, lambda, y, |$v, $y| $sens)
                });
            }
        }
    };
}
model_adjoint!(
    ModelRhs,
    D::N,
    |x, p, _t, v, y| D::rhs_jac(x, p, v, y),
    D::rhs_sens(x, p, v, y)
);
model_adjoint!(
    ModelOut,
    D::NOUT,
    |x, p, _t, v, y| D::out_jac(x, p, v, y),
    D::out_sens(x, p, v, y)
);
model_adjoint!(
    ModelRoot,
    D::NROOT,
    |x, p, t, v, y| D::root_jac(x, p, t, v, y),
    D::root_sens(x, p, t, v, y)
);
model_adjoint!(
    ModelReset,
    D::N,
    |x, p, t, v, y| D::reset_jac(x, p, t, v, y),
    D::reset_sens(x, p, t, v, y)
);

/// The forward-over-reverse traits of an operator with the second derivative formula `$hess`
/// (`D²F[(a, va), (b, vb)]`, arguments `(x, p, a, va, b, vb, y)`).
macro_rules! model_hessian_adjoint {
    ($ty:ident, $nout:expr, $hess:ident) => {
        impl<D: HessModel, M: Matrix> NonLinearOpHessianAdjoint for $ty<D, M> {
            fn hess_transpose_mul_inplace(
                &self,
                x: &M::V,
                _t: M::T,
                lambda: &M::V,
                u: &M::V,
                v: &M::V,
                y: &mut M::V,
            ) {
                let p = &self.p;
                let zp = vec![M::T::zero(); D::NP];
                y.for_each_batch_host([x, lambda, u, v], |y, [x, lambda, u, v], _| {
                    neg_transpose(D::N, $nout, lambda, y, |e, out| {
                        D::$hess(x, p, e, &zp, u, v, out)
                    })
                });
            }
        }
        impl<D: HessModel, M: Matrix> NonLinearOpSensHessianAdjoint for $ty<D, M> {
            fn sens_hess_transpose_mul_inplace(
                &self,
                x: &M::V,
                _t: M::T,
                lambda: &M::V,
                u: &M::V,
                v: &M::V,
                y: &mut M::V,
            ) {
                let p = &self.p;
                let zx = vec![M::T::zero(); D::N];
                y.for_each_batch_host([x, lambda, u, v], |y, [x, lambda, u, v], _| {
                    neg_transpose(D::NP, $nout, lambda, y, |e, out| {
                        D::$hess(x, p, &zx, e, u, v, out)
                    })
                });
            }
        }
    };
}
model_hessian_adjoint!(ModelRhs, D::N, rhs_hess);
model_hessian_adjoint!(ModelOut, D::NOUT, out_hess);

/// The forward-over-reverse traits of a root or a reset operator, with the second derivative
/// formula `$hess` (arguments `(x, p, t, a, va, b, vb, y)`) and the time-mixed formula
/// `$hess_time` (`F_xt u + F_pt v`, arguments `(x, p, t, u, v, y)`).
macro_rules! model_event_hessian_adjoint {
    ($ty:ident, $nout:expr, $hess:ident, $hess_time:ident) => {
        impl<D: HessModel, M: Matrix> NonLinearOpHessianAdjoint for $ty<D, M> {
            fn hess_transpose_mul_inplace(
                &self,
                x: &M::V,
                t: M::T,
                lambda: &M::V,
                u: &M::V,
                v: &M::V,
                y: &mut M::V,
            ) {
                let p = &self.p;
                let zp = vec![M::T::zero(); D::NP];
                y.for_each_batch_host([x, lambda, u, v], |y, [x, lambda, u, v], _| {
                    neg_transpose(D::N, $nout, lambda, y, |e, out| {
                        D::$hess(x, p, t, e, &zp, u, v, out)
                    })
                });
            }
            fn hess_time_transpose_mul_inplace(
                &self,
                x: &M::V,
                t: M::T,
                lambda: &M::V,
                y: &mut M::V,
            ) {
                if !D::EXACT_EVENT_TIME {
                    return crate::op::nonlinear_op::central_time_difference(t, y, |t, y| {
                        self.jac_transpose_mul_inplace(x, t, lambda, y)
                    });
                }
                let p = &self.p;
                let zp = vec![M::T::zero(); D::NP];
                y.for_each_batch_host([x, lambda], |y, [x, lambda], _| {
                    neg_transpose(D::N, $nout, lambda, y, |e, out| {
                        D::$hess_time(x, p, t, e, &zp, out)
                    })
                });
            }
        }
        impl<D: HessModel, M: Matrix> NonLinearOpSensHessianAdjoint for $ty<D, M> {
            fn sens_hess_transpose_mul_inplace(
                &self,
                x: &M::V,
                t: M::T,
                lambda: &M::V,
                u: &M::V,
                v: &M::V,
                y: &mut M::V,
            ) {
                let p = &self.p;
                let zx = vec![M::T::zero(); D::N];
                y.for_each_batch_host([x, lambda, u, v], |y, [x, lambda, u, v], _| {
                    neg_transpose(D::NP, $nout, lambda, y, |e, out| {
                        D::$hess(x, p, t, &zx, e, u, v, out)
                    })
                });
            }
            fn sens_hess_time_transpose_mul_inplace(
                &self,
                x: &M::V,
                t: M::T,
                lambda: &M::V,
                y: &mut M::V,
            ) {
                if !D::EXACT_EVENT_TIME {
                    return crate::op::nonlinear_op::central_time_difference(t, y, |t, y| {
                        self.sens_transpose_mul_inplace(x, t, lambda, y)
                    });
                }
                let p = &self.p;
                let zx = vec![M::T::zero(); D::N];
                y.for_each_batch_host([x, lambda], |y, [x, lambda], _| {
                    neg_transpose(D::NP, $nout, lambda, y, |e, out| {
                        D::$hess_time(x, p, t, &zx, e, out)
                    })
                });
            }
        }
    };
}
model_event_hessian_adjoint!(ModelRoot, D::NROOT, root_hess, root_hess_time);
model_event_hessian_adjoint!(ModelReset, D::N, reset_hess, reset_hess_time);

impl<D: HessModel, M: Matrix> ConstantOpSensAdjoint for ModelInit<D, M> {
    fn sens_transpose_mul_inplace(&self, _t: M::T, lambda: &M::V, y: &mut M::V) {
        let p = &self.p;
        y.for_each_batch_host([lambda], |y, [lambda], _| {
            neg_transpose(D::NP, D::N, lambda, y, |v, out| D::init_sens(p, v, out))
        });
    }
}

impl<D: HessModel, M: Matrix> ConstantOpSensHessianAdjoint for ModelInit<D, M> {
    fn sens_hess_transpose_mul_inplace(&self, _t: M::T, lambda: &M::V, v: &M::V, y: &mut M::V) {
        let p = &self.p;
        y.for_each_batch_host([lambda, v], |y, [lambda, v], _| {
            neg_transpose(D::NP, D::N, lambda, y, |e, out| D::init_hess(p, e, v, out))
        });
    }
}

impl<D: HessModel, M: Matrix> LinearOpTranspose for ModelMass<D, M> {
    fn gemv_transpose_inplace(&self, x: &M::V, t: M::T, beta: M::T, y: &mut M::V) {
        // the mass matrix is diagonal
        self.gemv_inplace(x, t, beta, y);
    }
}

/// The equations of a [HessModel].
pub struct ModelEqn<D: HessModel, M: Matrix> {
    rhs: ModelRhs<D, M>,
    init: ModelInit<D, M>,
    out: ModelOut<D, M>,
    mass: ModelMass<D, M>,
    root: ModelRoot<D, M>,
    reset: ModelReset<D, M>,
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
    type Root = &'a ModelRoot<D, M>;
    type Init = &'a ModelInit<D, M>;
    type Out = &'a ModelOut<D, M>;
    type Reset = &'a ModelReset<D, M>;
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
    fn root(&self) -> Option<&ModelRoot<D, M>> {
        (D::NROOT > 0).then_some(&self.root)
    }
    fn reset(&self) -> Option<&ModelReset<D, M>> {
        D::HAS_RESET.then_some(&self.reset)
    }
    fn set_params(&mut self, p: &M::V) {
        let p = p.clone_as_vec();
        self.rhs.p.copy_from_slice(&p);
        self.init.p.copy_from_slice(&p);
        self.out.p.copy_from_slice(&p);
        self.root.p.copy_from_slice(&p);
        self.reset.p.copy_from_slice(&p);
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
        root: ModelRoot::new(&p, ctx.clone()),
        reset: ModelReset::new(&p, ctx.clone()),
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

/// [Logistic] (`p = (r, k, y0)`) with one root and a reset:
/// ```text
/// root:  r(x, p, t) = x² / k - k / 2 - r t x / 10
/// reset: G(x, p, t) = y0 x² / k · (1 + t² / 20)
/// ```
///
/// With `EXACT = false` ([LogisticResetFd]), the root and the reset use the finite-difference
/// defaults of the time-mixed second derivatives.
pub struct LogisticResetT<const EXACT: bool>;

/// [LogisticResetT] with exact time-mixed second derivatives.
pub type LogisticReset = LogisticResetT<true>;

/// [LogisticResetT] with the finite-difference time-mixed second derivatives.
pub type LogisticResetFd = LogisticResetT<false>;

impl<const EXACT: bool> HessModel for LogisticResetT<EXACT> {
    const N: usize = 1;
    const NP: usize = 3;
    const NOUT: usize = 1;
    const EXACT_EVENT_TIME: bool = EXACT;

    fn rhs<T: Scalar>(x: &[T], p: &[T], y: &mut [T]) {
        Logistic::rhs(x, p, y)
    }
    fn rhs_jac<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        Logistic::rhs_jac(x, p, v, y)
    }
    fn rhs_sens<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        Logistic::rhs_sens(x, p, v, y)
    }
    fn rhs_hess<T: Scalar>(x: &[T], p: &[T], a: &[T], va: &[T], b: &[T], vb: &[T], y: &mut [T]) {
        Logistic::rhs_hess(x, p, a, va, b, vb, y)
    }
    fn init<T: Scalar>(p: &[T], y: &mut [T]) {
        Logistic::init(p, y)
    }
    fn init_sens<T: Scalar>(p: &[T], v: &[T], y: &mut [T]) {
        Logistic::init_sens(p, v, y)
    }
    fn init_hess<T: Scalar>(p: &[T], v1: &[T], v2: &[T], y: &mut [T]) {
        Logistic::init_hess(p, v1, v2, y)
    }
    fn out<T: Scalar>(x: &[T], p: &[T], y: &mut [T]) {
        Logistic::out(x, p, y)
    }
    fn out_jac<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        Logistic::out_jac(x, p, v, y)
    }
    fn out_sens<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        Logistic::out_sens(x, p, v, y)
    }
    fn out_hess<T: Scalar>(x: &[T], p: &[T], a: &[T], va: &[T], b: &[T], vb: &[T], y: &mut [T]) {
        Logistic::out_hess(x, p, a, va, b, vb, y)
    }

    const NROOT: usize = 1;
    fn root<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        let (r, k, x) = (p[0], p[1], x[0]);
        y[0] = x * x / k - k / f(2.0) - r * t * x / f(10.0);
    }
    fn root_jac<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        let (r, k, x) = (p[0], p[1], x[0]);
        y[0] = (f::<T>(2.0) * x / k - r * t / f(10.0)) * v[0];
    }
    fn root_sens<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        let (k, x) = (p[1], x[0]);
        y[0] = -t * x / f(10.0) * v[0] - (x * x / (k * k) + f(0.5)) * v[1];
    }
    fn root_hess<T: Scalar>(
        x: &[T],
        p: &[T],
        t: T,
        a: &[T],
        va: &[T],
        b: &[T],
        vb: &[T],
        y: &mut [T],
    ) {
        let (k, x, a, b) = (p[1], x[0], a[0], b[0]);
        let two = f::<T>(2.0);
        let r_xx = two / k;
        let r_xr = -t / f(10.0);
        let r_xk = -two * x / (k * k);
        let r_kk = two * x * x / (k * k * k);
        y[0] = r_xx * a * b
            + r_xr * (a * vb[0] + b * va[0])
            + r_xk * (a * vb[1] + b * va[1])
            + r_kk * va[1] * vb[1];
    }
    fn root_time<T: Scalar>(x: &[T], p: &[T], _t: T, y: &mut [T]) {
        y[0] = -p[0] * x[0] / f(10.0);
    }
    fn root_hess_time<T: Scalar>(x: &[T], p: &[T], _t: T, u: &[T], v: &[T], y: &mut [T]) {
        y[0] = -(p[0] * u[0] + x[0] * v[0]) / f(10.0);
    }
    fn root_time2<T: Scalar>(_x: &[T], _p: &[T], _t: T, y: &mut [T]) {
        y[0] = T::zero();
    }

    const HAS_RESET: bool = true;
    fn reset<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        let (k, y0, x) = (p[1], p[2], x[0]);
        y[0] = y0 * x * x / k * reset_c(t);
    }
    fn reset_jac<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        let (k, y0, x) = (p[1], p[2], x[0]);
        y[0] = f::<T>(2.0) * y0 * x / k * reset_c(t) * v[0];
    }
    fn reset_sens<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        let (k, y0, x) = (p[1], p[2], x[0]);
        let c = reset_c(t);
        y[0] = -y0 * x * x * c / (k * k) * v[1] + x * x * c / k * v[2];
    }
    fn reset_hess<T: Scalar>(
        x: &[T],
        p: &[T],
        t: T,
        a: &[T],
        va: &[T],
        b: &[T],
        vb: &[T],
        y: &mut [T],
    ) {
        let (k, y0, x, a, b) = (p[1], p[2], x[0], a[0], b[0]);
        let (two, c) = (f::<T>(2.0), reset_c(t));
        let g_xx = two * y0 * c / k;
        let g_xk = -two * y0 * x * c / (k * k);
        let g_xy0 = two * x * c / k;
        let g_kk = two * y0 * x * x * c / (k * k * k);
        let g_ky0 = -x * x * c / (k * k);
        y[0] = g_xx * a * b
            + g_xk * (a * vb[1] + b * va[1])
            + g_xy0 * (a * vb[2] + b * va[2])
            + g_kk * va[1] * vb[1]
            + g_ky0 * (va[1] * vb[2] + va[2] * vb[1]);
    }
    fn reset_time<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        let (k, y0, x) = (p[1], p[2], x[0]);
        y[0] = y0 * x * x / k * reset_dc(t);
    }
    fn reset_hess_time<T: Scalar>(x: &[T], p: &[T], t: T, u: &[T], v: &[T], y: &mut [T]) {
        let (k, y0, x) = (p[1], p[2], x[0]);
        let dc = reset_dc(t);
        y[0] = f::<T>(2.0) * y0 * x * dc / k * u[0] - y0 * x * x * dc / (k * k) * v[1]
            + x * x * dc / k * v[2];
    }
    fn reset_time2<T: Scalar>(x: &[T], p: &[T], _t: T, y: &mut [T]) {
        let (k, y0, x) = (p[1], p[2], x[0]);
        y[0] = y0 * x * x / k / f(10.0);
    }
}

/// [LogisticReset] with the same root and no reset: a solve stops at the root.
pub struct LogisticRoot;

impl HessModel for LogisticRoot {
    const N: usize = 1;
    const NP: usize = 3;
    const NOUT: usize = 1;

    fn rhs<T: Scalar>(x: &[T], p: &[T], y: &mut [T]) {
        LogisticReset::rhs(x, p, y)
    }
    fn rhs_jac<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::rhs_jac(x, p, v, y)
    }
    fn rhs_sens<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::rhs_sens(x, p, v, y)
    }
    fn rhs_hess<T: Scalar>(x: &[T], p: &[T], a: &[T], va: &[T], b: &[T], vb: &[T], y: &mut [T]) {
        LogisticReset::rhs_hess(x, p, a, va, b, vb, y)
    }
    fn init<T: Scalar>(p: &[T], y: &mut [T]) {
        LogisticReset::init(p, y)
    }
    fn init_sens<T: Scalar>(p: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::init_sens(p, v, y)
    }
    fn init_hess<T: Scalar>(p: &[T], v1: &[T], v2: &[T], y: &mut [T]) {
        LogisticReset::init_hess(p, v1, v2, y)
    }
    fn out<T: Scalar>(x: &[T], p: &[T], y: &mut [T]) {
        LogisticReset::out(x, p, y)
    }
    fn out_jac<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::out_jac(x, p, v, y)
    }
    fn out_sens<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::out_sens(x, p, v, y)
    }
    fn out_hess<T: Scalar>(x: &[T], p: &[T], a: &[T], va: &[T], b: &[T], vb: &[T], y: &mut [T]) {
        LogisticReset::out_hess(x, p, a, va, b, vb, y)
    }

    const NROOT: usize = 1;
    fn root<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::root(x, p, t, y)
    }
    fn root_jac<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        LogisticReset::root_jac(x, p, t, v, y)
    }
    fn root_sens<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        LogisticReset::root_sens(x, p, t, v, y)
    }
    fn root_hess<T: Scalar>(
        x: &[T],
        p: &[T],
        t: T,
        a: &[T],
        va: &[T],
        b: &[T],
        vb: &[T],
        y: &mut [T],
    ) {
        LogisticReset::root_hess(x, p, t, a, va, b, vb, y)
    }
    fn root_time<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::root_time(x, p, t, y)
    }
    fn root_hess_time<T: Scalar>(x: &[T], p: &[T], t: T, u: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::root_hess_time(x, p, t, u, v, y)
    }
    fn root_time2<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::root_time2(x, p, t, y)
    }
}

/// [LogisticReset] with the integral `z` of its output `g(x) = x²` as a second state:
/// ```text
/// x' = r x (1 - x / k)    x(0) = y0
/// z' = x²                 z(0) = 0
/// root:   r(x, p, t) as [LogisticReset]
/// reset:  (G(x, p, t), z) with G of [LogisticReset]
/// output: z
/// ```
pub struct LogisticResetQuad;

impl HessModel for LogisticResetQuad {
    const N: usize = 2;
    const NP: usize = 3;
    const NOUT: usize = 1;

    fn rhs<T: Scalar>(x: &[T], p: &[T], y: &mut [T]) {
        LogisticReset::rhs(&x[..1], p, &mut y[..1]);
        y[1] = x[0] * x[0];
    }
    fn rhs_jac<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::rhs_jac(&x[..1], p, &v[..1], &mut y[..1]);
        y[1] = f::<T>(2.0) * x[0] * v[0];
    }
    fn rhs_sens<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::rhs_sens(&x[..1], p, v, &mut y[..1]);
        y[1] = T::zero();
    }
    fn rhs_hess<T: Scalar>(x: &[T], p: &[T], a: &[T], va: &[T], b: &[T], vb: &[T], y: &mut [T]) {
        LogisticReset::rhs_hess(&x[..1], p, &a[..1], va, &b[..1], vb, &mut y[..1]);
        y[1] = f::<T>(2.0) * a[0] * b[0];
    }
    fn init<T: Scalar>(p: &[T], y: &mut [T]) {
        LogisticReset::init(p, &mut y[..1]);
        y[1] = T::zero();
    }
    fn init_sens<T: Scalar>(p: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::init_sens(p, v, &mut y[..1]);
        y[1] = T::zero();
    }
    fn init_hess<T: Scalar>(p: &[T], v1: &[T], v2: &[T], y: &mut [T]) {
        LogisticReset::init_hess(p, v1, v2, &mut y[..1]);
        y[1] = T::zero();
    }
    fn out<T: Scalar>(x: &[T], _p: &[T], y: &mut [T]) {
        y[0] = x[1];
    }
    fn out_jac<T: Scalar>(_x: &[T], _p: &[T], v: &[T], y: &mut [T]) {
        y[0] = v[1];
    }
    fn out_sens<T: Scalar>(_x: &[T], _p: &[T], _v: &[T], y: &mut [T]) {
        y[0] = T::zero();
    }
    fn out_hess<T: Scalar>(
        _x: &[T],
        _p: &[T],
        _a: &[T],
        _va: &[T],
        _b: &[T],
        _vb: &[T],
        y: &mut [T],
    ) {
        y[0] = T::zero();
    }

    const NROOT: usize = 1;
    fn root<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::root(&x[..1], p, t, y)
    }
    fn root_jac<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        LogisticReset::root_jac(&x[..1], p, t, &v[..1], y)
    }
    fn root_sens<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        LogisticReset::root_sens(&x[..1], p, t, v, y)
    }
    fn root_hess<T: Scalar>(
        x: &[T],
        p: &[T],
        t: T,
        a: &[T],
        va: &[T],
        b: &[T],
        vb: &[T],
        y: &mut [T],
    ) {
        LogisticReset::root_hess(&x[..1], p, t, &a[..1], va, &b[..1], vb, y)
    }
    fn root_time<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::root_time(&x[..1], p, t, y)
    }
    fn root_hess_time<T: Scalar>(x: &[T], p: &[T], t: T, u: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::root_hess_time(&x[..1], p, t, &u[..1], v, y)
    }
    fn root_time2<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::root_time2(&x[..1], p, t, y)
    }

    const HAS_RESET: bool = true;
    fn reset<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::reset(&x[..1], p, t, &mut y[..1]);
        y[1] = x[1];
    }
    fn reset_jac<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        LogisticReset::reset_jac(&x[..1], p, t, &v[..1], &mut y[..1]);
        y[1] = v[1];
    }
    fn reset_sens<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        LogisticReset::reset_sens(&x[..1], p, t, v, &mut y[..1]);
        y[1] = T::zero();
    }
    fn reset_hess<T: Scalar>(
        x: &[T],
        p: &[T],
        t: T,
        a: &[T],
        va: &[T],
        b: &[T],
        vb: &[T],
        y: &mut [T],
    ) {
        LogisticReset::reset_hess(&x[..1], p, t, &a[..1], va, &b[..1], vb, &mut y[..1]);
        y[1] = T::zero();
    }
    fn reset_time<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::reset_time(&x[..1], p, t, &mut y[..1]);
        y[1] = T::zero();
    }
    fn reset_hess_time<T: Scalar>(x: &[T], p: &[T], t: T, u: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::reset_hess_time(&x[..1], p, t, &u[..1], v, &mut y[..1]);
        y[1] = T::zero();
    }
    fn reset_time2<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::reset_time2(&x[..1], p, t, &mut y[..1]);
        y[1] = T::zero();
    }
}

/// [Logistic] (`p = (r, k, y0)`) as a semi-explicit DAE, with the algebraic state `z = x² / k`
/// (mass diag(1, 0)), no output, and a root and a reset that depend on `z`:
/// ```text
/// x' = r (x - z)                  x(0) = y0
/// 0  = z - x² / k                 z(0) = y0² / k
/// root:  r(x, z, p, t) = z - k / 2 - r t x / 10
/// reset: G(x, z, p, t) = (y0 z (1 + t² / 20), z)
/// ```
/// On the constraint, `x` is the solution of [Logistic], and the root and the reset of `x` are
/// those of [LogisticReset].
pub struct LogisticDaeReset;

impl HessModel for LogisticDaeReset {
    const N: usize = 2;
    const NP: usize = 3;
    const NOUT: usize = 0;

    fn rhs<T: Scalar>(x: &[T], p: &[T], y: &mut [T]) {
        let (r, k) = (p[0], p[1]);
        y[0] = r * (x[0] - x[1]);
        y[1] = x[1] - x[0] * x[0] / k;
    }
    fn rhs_jac<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        let (r, k) = (p[0], p[1]);
        y[0] = r * (v[0] - v[1]);
        y[1] = v[1] - f::<T>(2.0) * x[0] / k * v[0];
    }
    fn rhs_sens<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        let k = p[1];
        y[0] = (x[0] - x[1]) * v[0];
        y[1] = x[0] * x[0] / (k * k) * v[1];
    }
    fn rhs_hess<T: Scalar>(x: &[T], p: &[T], a: &[T], va: &[T], b: &[T], vb: &[T], y: &mut [T]) {
        let (k, x) = (p[1], x[0]);
        let two = f::<T>(2.0);
        // r (x - z)
        y[0] = (a[0] - a[1]) * vb[0] + (b[0] - b[1]) * va[0];
        // -x² / k
        y[1] = -two / k * a[0] * b[0] + two * x / (k * k) * (a[0] * vb[1] + b[0] * va[1])
            - two * x * x / (k * k * k) * va[1] * vb[1];
    }

    fn init<T: Scalar>(p: &[T], y: &mut [T]) {
        let (k, y0) = (p[1], p[2]);
        y[0] = y0;
        y[1] = y0 * y0 / k;
    }
    fn init_sens<T: Scalar>(p: &[T], v: &[T], y: &mut [T]) {
        let (k, y0) = (p[1], p[2]);
        y[0] = v[2];
        y[1] = f::<T>(2.0) * y0 / k * v[2] - y0 * y0 / (k * k) * v[1];
    }
    fn init_hess<T: Scalar>(p: &[T], v1: &[T], v2: &[T], y: &mut [T]) {
        let (k, y0) = (p[1], p[2]);
        let two = f::<T>(2.0);
        y[0] = T::zero();
        y[1] = two / k * v1[2] * v2[2] - two * y0 / (k * k) * (v1[2] * v2[1] + v1[1] * v2[2])
            + two * y0 * y0 / (k * k * k) * v1[1] * v2[1];
    }

    fn mass_diag<T: Scalar>() -> Option<Vec<T>> {
        Some(vec![T::one(), T::zero()])
    }

    const NROOT: usize = 1;
    fn root<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        let (r, k) = (p[0], p[1]);
        y[0] = x[1] - k / f(2.0) - r * t * x[0] / f(10.0);
    }
    fn root_jac<T: Scalar>(_x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        y[0] = v[1] - p[0] * t / f(10.0) * v[0];
    }
    fn root_sens<T: Scalar>(x: &[T], _p: &[T], t: T, v: &[T], y: &mut [T]) {
        y[0] = -t * x[0] / f(10.0) * v[0] - v[1] / f(2.0);
    }
    fn root_hess<T: Scalar>(
        _x: &[T],
        _p: &[T],
        t: T,
        a: &[T],
        va: &[T],
        b: &[T],
        vb: &[T],
        y: &mut [T],
    ) {
        y[0] = -t / f(10.0) * (a[0] * vb[0] + b[0] * va[0]);
    }
    fn root_time<T: Scalar>(x: &[T], p: &[T], _t: T, y: &mut [T]) {
        y[0] = -p[0] * x[0] / f(10.0);
    }
    fn root_hess_time<T: Scalar>(x: &[T], p: &[T], _t: T, u: &[T], v: &[T], y: &mut [T]) {
        y[0] = -(p[0] * u[0] + x[0] * v[0]) / f(10.0);
    }
    fn root_time2<T: Scalar>(_x: &[T], _p: &[T], _t: T, y: &mut [T]) {
        y[0] = T::zero();
    }

    const HAS_RESET: bool = true;
    fn reset<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        y[0] = p[2] * x[1] * reset_c(t);
        y[1] = x[1];
    }
    fn reset_jac<T: Scalar>(_x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        y[0] = p[2] * reset_c(t) * v[1];
        y[1] = v[1];
    }
    fn reset_sens<T: Scalar>(x: &[T], _p: &[T], t: T, v: &[T], y: &mut [T]) {
        y[0] = x[1] * reset_c(t) * v[2];
        y[1] = T::zero();
    }
    fn reset_hess<T: Scalar>(
        _x: &[T],
        _p: &[T],
        t: T,
        a: &[T],
        va: &[T],
        b: &[T],
        vb: &[T],
        y: &mut [T],
    ) {
        y[0] = reset_c(t) * (a[1] * vb[2] + b[1] * va[2]);
        y[1] = T::zero();
    }
    fn reset_time<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        y[0] = p[2] * x[1] * reset_dc(t);
        y[1] = T::zero();
    }
    fn reset_hess_time<T: Scalar>(x: &[T], p: &[T], t: T, u: &[T], v: &[T], y: &mut [T]) {
        y[0] = reset_dc(t) * (p[2] * u[1] + x[1] * v[2]);
        y[1] = T::zero();
    }
    fn reset_time2<T: Scalar>(x: &[T], p: &[T], _t: T, y: &mut [T]) {
        y[0] = p[2] * x[1] / f(10.0);
        y[1] = T::zero();
    }
}

/// [LogisticReset] with the mass matrix `M = 2` and the rhs `2 r x (1 - x / k)`: the same
/// solution, root and reset, for the tests of the adjoint reset with a mass matrix (and no
/// algebraic states).
pub struct LogisticResetMass;

impl HessModel for LogisticResetMass {
    const N: usize = 1;
    const NP: usize = 3;
    const NOUT: usize = 1;

    fn rhs<T: Scalar>(x: &[T], p: &[T], y: &mut [T]) {
        LogisticReset::rhs(x, p, y);
        y[0] = f::<T>(2.0) * y[0];
    }
    fn rhs_jac<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::rhs_jac(x, p, v, y);
        y[0] = f::<T>(2.0) * y[0];
    }
    fn rhs_sens<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::rhs_sens(x, p, v, y);
        y[0] = f::<T>(2.0) * y[0];
    }
    fn rhs_hess<T: Scalar>(x: &[T], p: &[T], a: &[T], va: &[T], b: &[T], vb: &[T], y: &mut [T]) {
        LogisticReset::rhs_hess(x, p, a, va, b, vb, y);
        y[0] = f::<T>(2.0) * y[0];
    }
    fn init<T: Scalar>(p: &[T], y: &mut [T]) {
        LogisticReset::init(p, y)
    }
    fn init_sens<T: Scalar>(p: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::init_sens(p, v, y)
    }
    fn init_hess<T: Scalar>(p: &[T], v1: &[T], v2: &[T], y: &mut [T]) {
        LogisticReset::init_hess(p, v1, v2, y)
    }
    fn out<T: Scalar>(x: &[T], p: &[T], y: &mut [T]) {
        LogisticReset::out(x, p, y)
    }
    fn out_jac<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::out_jac(x, p, v, y)
    }
    fn out_sens<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::out_sens(x, p, v, y)
    }
    fn out_hess<T: Scalar>(x: &[T], p: &[T], a: &[T], va: &[T], b: &[T], vb: &[T], y: &mut [T]) {
        LogisticReset::out_hess(x, p, a, va, b, vb, y)
    }

    fn mass_diag<T: Scalar>() -> Option<Vec<T>> {
        Some(vec![f(2.0)])
    }

    const NROOT: usize = 1;
    fn root<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::root(x, p, t, y)
    }
    fn root_jac<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        LogisticReset::root_jac(x, p, t, v, y)
    }
    fn root_sens<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        LogisticReset::root_sens(x, p, t, v, y)
    }
    fn root_hess<T: Scalar>(
        x: &[T],
        p: &[T],
        t: T,
        a: &[T],
        va: &[T],
        b: &[T],
        vb: &[T],
        y: &mut [T],
    ) {
        LogisticReset::root_hess(x, p, t, a, va, b, vb, y)
    }
    fn root_time<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::root_time(x, p, t, y)
    }
    fn root_hess_time<T: Scalar>(x: &[T], p: &[T], t: T, u: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::root_hess_time(x, p, t, u, v, y)
    }
    fn root_time2<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::root_time2(x, p, t, y)
    }

    const HAS_RESET: bool = true;
    fn reset<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::reset(x, p, t, y)
    }
    fn reset_jac<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        LogisticReset::reset_jac(x, p, t, v, y)
    }
    fn reset_sens<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        LogisticReset::reset_sens(x, p, t, v, y)
    }
    fn reset_hess<T: Scalar>(
        x: &[T],
        p: &[T],
        t: T,
        a: &[T],
        va: &[T],
        b: &[T],
        vb: &[T],
        y: &mut [T],
    ) {
        LogisticReset::reset_hess(x, p, t, a, va, b, vb, y)
    }
    fn reset_time<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::reset_time(x, p, t, y)
    }
    fn reset_hess_time<T: Scalar>(x: &[T], p: &[T], t: T, u: &[T], v: &[T], y: &mut [T]) {
        LogisticReset::reset_hess_time(x, p, t, u, v, y)
    }
    fn reset_time2<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticReset::reset_time2(x, p, t, y)
    }
}

/// [LogisticDaeReset] with the same root and no reset: a solve stops at the root, which
/// depends on the algebraic state.
pub struct LogisticDaeRoot;

impl HessModel for LogisticDaeRoot {
    const N: usize = 2;
    const NP: usize = 3;
    const NOUT: usize = 0;

    fn rhs<T: Scalar>(x: &[T], p: &[T], y: &mut [T]) {
        LogisticDaeReset::rhs(x, p, y)
    }
    fn rhs_jac<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        LogisticDaeReset::rhs_jac(x, p, v, y)
    }
    fn rhs_sens<T: Scalar>(x: &[T], p: &[T], v: &[T], y: &mut [T]) {
        LogisticDaeReset::rhs_sens(x, p, v, y)
    }
    fn rhs_hess<T: Scalar>(x: &[T], p: &[T], a: &[T], va: &[T], b: &[T], vb: &[T], y: &mut [T]) {
        LogisticDaeReset::rhs_hess(x, p, a, va, b, vb, y)
    }
    fn init<T: Scalar>(p: &[T], y: &mut [T]) {
        LogisticDaeReset::init(p, y)
    }
    fn init_sens<T: Scalar>(p: &[T], v: &[T], y: &mut [T]) {
        LogisticDaeReset::init_sens(p, v, y)
    }
    fn init_hess<T: Scalar>(p: &[T], v1: &[T], v2: &[T], y: &mut [T]) {
        LogisticDaeReset::init_hess(p, v1, v2, y)
    }

    fn mass_diag<T: Scalar>() -> Option<Vec<T>> {
        LogisticDaeReset::mass_diag()
    }

    const NROOT: usize = 1;
    fn root<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticDaeReset::root(x, p, t, y)
    }
    fn root_jac<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        LogisticDaeReset::root_jac(x, p, t, v, y)
    }
    fn root_sens<T: Scalar>(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T]) {
        LogisticDaeReset::root_sens(x, p, t, v, y)
    }
    fn root_hess<T: Scalar>(
        x: &[T],
        p: &[T],
        t: T,
        a: &[T],
        va: &[T],
        b: &[T],
        vb: &[T],
        y: &mut [T],
    ) {
        LogisticDaeReset::root_hess(x, p, t, a, va, b, vb, y)
    }
    fn root_time<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticDaeReset::root_time(x, p, t, y)
    }
    fn root_hess_time<T: Scalar>(x: &[T], p: &[T], t: T, u: &[T], v: &[T], y: &mut [T]) {
        LogisticDaeReset::root_hess_time(x, p, t, u, v, y)
    }
    fn root_time2<T: Scalar>(x: &[T], p: &[T], t: T, y: &mut [T]) {
        LogisticDaeReset::root_time2(x, p, t, y)
    }
}

/// The time factor `c(t) = 1 + t² / 20` of the reset of [LogisticReset].
fn reset_c<T: Scalar>(t: T) -> T {
    T::one() + t * t / f(20.0)
}

/// `c'(t) = t / 10`
fn reset_dc<T: Scalar>(t: T) -> T {
    t / f(10.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ode_equations::test_models::hessian_check::{
            check_constant_op_hessian, check_nonlinear_op_hessian, check_nonlinear_op_hessian_fwd,
            check_nonlinear_op_hessian_time,
        },
        NalgebraMat, OdeEquationsImplicitHessian, OdeEquationsImplicitSecondOrderAdjoint,
    };

    /// The adjoint traits of the models (from the transposes of the forward formulas) against
    /// central differences of the first-order adjoint traits.
    #[test]
    fn adjoint_traits() {
        type M = NalgebraMat<f64>;
        fn is_second_order_adjoint<E: OdeEquationsImplicitSecondOrderAdjoint>(_: &E) {}
        let ctx = <M as crate::MatrixCommon>::C::default();
        for k in [1, 2] {
            let (x, p) = ([0.7], [1.2, 2.5, 0.3]);
            is_second_order_adjoint(&model_problem::<Logistic, M>(&p, 1e-6, 1e-6).eqn);
            let rhs = |p: &[f64]| ModelRhs::<Logistic, M>::new(p, ctx);
            check_nonlinear_op_hessian::<M, _>(rhs, &x, &p, k, 1e-6);
            let out = |p: &[f64]| ModelOut::<Logistic, M>::new(p, ctx);
            check_nonlinear_op_hessian::<M, _>(out, &x, &p, k, 1e-6);
            let init = |p: &[f64]| ModelInit::<Logistic, M>::new(p, ctx);
            check_constant_op_hessian::<M, _>(init, &p, k, 1e-6);

            let (x, p) = ([0.8, 1e-4, 0.2], [0.04, 1e4, 3e7]);
            let rhs = |p: &[f64]| ModelRhs::<Robertson<false>, M>::new(p, ctx);
            check_nonlinear_op_hessian::<M, _>(rhs, &x, &p, k, 1e-3);
        }
    }

    fn check_logistic_reset_events<M: Matrix>(tol: f64, tol_time: f64) {
        let (x, p) = ([0.7], [1.2, 2.5, 0.3]);
        let problem = model_problem::<LogisticReset, M>(&p, 1e-6, 1e-6);
        let eqn = &problem.eqn;
        assert!(eqn.root().is_some() && eqn.reset().is_some());
        let ctx = eqn.context().clone();
        for k in [1, 2] {
            let root = |p: &[M::T]| ModelRoot::<LogisticReset, M>::new(p, ctx.clone());
            check_nonlinear_op_hessian_fwd::<M, _>(root, &x, &p, k, tol);
            let reset = |p: &[M::T]| ModelReset::<LogisticReset, M>::new(p, ctx.clone());
            check_nonlinear_op_hessian_fwd::<M, _>(reset, &x, &p, k, tol);
            for time in [0.0, 1.7] {
                check_nonlinear_op_hessian_time::<M, _>(
                    &eqn.root().unwrap(),
                    &x,
                    time,
                    k,
                    tol_time,
                );
                check_nonlinear_op_hessian_time::<M, _>(
                    &eqn.reset().unwrap(),
                    &x,
                    time,
                    k,
                    tol_time,
                );
            }
        }
    }

    #[test]
    fn logistic_reset_events_match_finite_differences() {
        check_logistic_reset_events::<NalgebraMat<f64>>(1e-6, 1e-6);
    }

    #[test]
    fn logistic_dae_reset_matches_finite_differences() {
        type M = NalgebraMat<f64>;
        let (x, p) = ([0.7, 0.3], [1.2, 2.5, 0.3]);
        check_rhs_hess::<LogisticDaeReset>(&x, &p);
        let problem = model_problem::<LogisticDaeReset, M>(&p, 1e-6, 1e-6);
        let eqn = &problem.eqn;
        let ctx = *eqn.context();
        for k in [1, 2] {
            let root = |p: &[f64]| ModelRoot::<LogisticDaeReset, M>::new(p, ctx);
            check_nonlinear_op_hessian_fwd::<M, _>(root, &x, &p, k, 1e-6);
            let reset = |p: &[f64]| ModelReset::<LogisticDaeReset, M>::new(p, ctx);
            check_nonlinear_op_hessian_fwd::<M, _>(reset, &x, &p, k, 1e-6);
            for time in [0.0, 1.7] {
                let (root, reset) = (eqn.root().unwrap(), eqn.reset().unwrap());
                check_nonlinear_op_hessian_time::<M, _>(&root, &x, time, k, 1e-6);
                check_nonlinear_op_hessian_time::<M, _>(&reset, &x, time, k, 1e-6);
            }
        }
    }

    #[test]
    fn models_meet_hessian_trait() {
        fn assert_impl<E: OdeEquationsImplicitHessian>() {}
        assert_impl::<ModelEqn<LogisticReset, NalgebraMat<f64>>>();
        assert_impl::<ModelEqn<LogisticResetFd, NalgebraMat<f64>>>();
        assert_impl::<ModelEqn<LogisticDaeReset, NalgebraMat<f64>>>();
        assert_impl::<ModelEqn<Logistic, NalgebraMat<f64>>>();
    }

    #[test]
    fn models_without_events_have_no_root_or_reset() {
        let problem = model_problem::<Logistic, NalgebraMat<f64>>(&[1.2, 2.5, 0.3], 1e-6, 1e-6);
        assert!(problem.eqn.root().is_none() && problem.eqn.reset().is_none());
    }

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
