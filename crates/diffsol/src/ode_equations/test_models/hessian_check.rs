//! Test support: checks for implementations of the second-order operator traits.
//!
//! The checks compare each second-order method with a central finite difference of the
//! first-order method that it differentiates, for each of `K` directions. The second-order
//! method is called one time with all `K` directions in the lanes of its arguments and a single
//! lane for the state, so the checks also test the lane rule of the traits. A last check tests
//! the symmetry between the forward-over-forward and the forward-over-reverse methods.
//! [check_nonlinear_op_hessian_time] checks the time-mixed second derivatives in the same way,
//! with central differences in `t`.
//!
//! The checks are generic over the matrix type `M`, and all the arithmetic is in `M::T`. The step
//! and the tolerances scale with the machine epsilon of `M::T`.

use num_traits::{FromPrimitive, One, Signed, Zero};

use crate::{
    scale, ConstantOpHessian, ConstantOpSensHessianAdjoint, Context, Matrix, NonLinearOpHessian,
    NonLinearOpHessianAdjoint, NonLinearOpSensHessianAdjoint, Scalar, Vector, VectorView,
};

fn t<M: Matrix>(a: f64) -> M::T {
    M::T::from_f64(a).unwrap()
}

fn ctx<M: Matrix>(nlanes: usize) -> M::C {
    M::C::default().clone_with_nbatch(nlanes).unwrap()
}

/// A vector with one lane.
fn single<M: Matrix>(v: &[f64]) -> M::V {
    M::V::from_vec(v.iter().map(|&a| t::<M>(a)).collect(), ctx::<M>(1))
}

/// A test vector of `len` values for each of `k` lanes.
fn rand<M: Matrix>(len: usize, k: usize, seed: f64) -> M::V {
    M::V::rand(len, seed, ctx::<M>(k))
}

/// Lane `j` of `v`, as a vector with one lane.
fn lane<M: Matrix>(v: &M::V, j: usize) -> M::V {
    v.get_batch(j).into_owned()
}

/// The vector of `len` values for each of `k` lanes that `f` writes.
fn eval<M: Matrix>(len: usize, k: usize, f: impl FnOnce(&mut M::V)) -> M::V {
    let mut y = M::V::zeros(len, ctx::<M>(k));
    f(&mut y);
    y
}

/// Assert `|actual - expected| <= tol (1 + |expected|)` for each element.
fn assert_close<M: Matrix>(actual: &M::V, expected: &M::V, tol: M::T) {
    let expected = expected.clone_as_vec();
    let tol = expected
        .iter()
        .map(|e| tol * (M::T::one() + e.abs()))
        .collect();
    M::V::assert_eq_vec(actual.clone_as_vec(), expected, tol);
}

/// The two sides are the same sums of products in a different order, so they agree to a small
/// multiple of machine epsilon.
fn assert_symmetric<M: Matrix>(fwd: M::T, rev: M::T) {
    let tol = t::<M>(1e4) * M::T::EPSILON;
    assert!(
        (fwd - rev).abs() <= tol * (M::T::one() + fwd.abs()),
        "symmetry: forward {fwd}, reverse {rev}"
    );
}

/// Central difference along `(u, v)` at `(x, p)` of `f(x, p)`, the values of a first-order
/// method with one lane. The step `cbrt(epsilon)` balances the truncation and round-off errors of
/// a central difference.
fn central_difference<M: Matrix>(
    x: &M::V,
    p: &M::V,
    u: &M::V,
    v: &M::V,
    f: impl Fn(&M::V, &M::V) -> M::V,
) -> M::V {
    let eps = M::T::EPSILON.cbrt();
    let shifted = |a: &M::V, b: &M::V, e: M::T| {
        let mut s = a.clone();
        s.axpy(e, b, M::T::one());
        s
    };
    let plus = f(&shifted(x, u, eps), &shifted(p, v, eps));
    let minus = f(&shifted(x, u, -eps), &shifted(p, v, -eps));
    (plus - &minus) * scale(M::T::one() / (t::<M>(2.0) * eps))
}

/// Check [NonLinearOpHessian::hess_mul_inplace] of the operator that `make(p)` gives, at the
/// state `x` and the parameters `p`, for `k` directions. Use it for an operator that gives only
/// the forward-over-forward trait.
pub(crate) fn check_nonlinear_op_hessian_fwd<M, O>(
    make: impl Fn(&[M::T]) -> O,
    x: &[f64],
    p: &[f64],
    k: usize,
    tol: f64,
) where
    M: Matrix,
    O: NonLinearOpHessian<T = M::T, V = M::V>,
{
    let (x, p, tol) = (single::<M>(x), single::<M>(p), t::<M>(tol));
    let op = make(&p.clone_as_vec());
    let (n, nout, np) = (op.nstates(), op.nout(), op.nparams());
    let (u1, v1) = (rand::<M>(n, k, 0.37), rand::<M>(np, k, 0.53));
    let (u2, v2) = (rand::<M>(n, k, 0.71), rand::<M>(np, k, 0.89));
    let t0 = M::T::zero();

    // one call for all the directions, with a single lane for the state
    let hess = eval::<M>(nout, k, |y| {
        op.hess_mul_inplace(&x, t0, &u1, &v1, &u2, &v2, y)
    });

    for j in 0..k {
        let (u1, v1, u2, v2) = (
            lane::<M>(&u1, j),
            lane::<M>(&v1, j),
            lane::<M>(&u2, j),
            lane::<M>(&v2, j),
        );
        // d/de [J u1 + F_p v1] along (u2, v2)
        let expected = central_difference::<M>(&x, &p, &u2, &v2, |x, p| {
            let op = make(&p.clone_as_vec());
            let jac = eval::<M>(nout, 1, |y| op.jac_mul_inplace(x, t0, &u1, y));
            jac + eval::<M>(nout, 1, |y| op.sens_mul_inplace(x, t0, &v1, y))
        });
        assert_close::<M>(&lane::<M>(&hess, j), &expected, tol);
    }
}

/// Check the time-mixed second derivatives of `op` at the state `x` and the time `time`, for `k`
/// directions: [NonLinearOpHessian::hess_time_mul_inplace] against a central difference in `t`
/// of `F_x u + F_p v`, and [NonLinearOpHessian::time_partial2_inplace] against a central
/// difference in `t` of [crate::NonLinearOp::time_partial_inplace]. For an operator with exact
/// overrides, this checks the overrides; for the defaults, it checks the lane rule.
pub(crate) fn check_nonlinear_op_hessian_time<M, O>(
    op: &O,
    x: &[f64],
    time: f64,
    k: usize,
    tol: f64,
) where
    M: Matrix,
    O: NonLinearOpHessian<T = M::T, V = M::V>,
{
    let (x, time, tol) = (single::<M>(x), t::<M>(time), t::<M>(tol));
    let (n, nout, np) = (op.nstates(), op.nout(), op.nparams());
    let (u, v) = (rand::<M>(n, k, 0.41), rand::<M>(np, k, 0.67));
    let h = (M::T::one() + time.abs()) * M::T::EPSILON.cbrt();
    let inv_2h = M::T::one() / (h + h);

    // one call for all the directions, with a single lane for the state
    let hess_time = eval::<M>(nout, k, |y| op.hess_time_mul_inplace(&x, time, &u, &v, y));
    for j in 0..k {
        let (u, v) = (lane::<M>(&u, j), lane::<M>(&v, j));
        let first = |s: M::T| {
            let jac = eval::<M>(nout, 1, |y| op.jac_mul_inplace(&x, s, &u, y));
            jac + eval::<M>(nout, 1, |y| op.sens_mul_inplace(&x, s, &v, y))
        };
        let expected = (first(time + h) - &first(time - h)) * scale(inv_2h);
        assert_close::<M>(&lane::<M>(&hess_time, j), &expected, tol);
    }

    let tt = eval::<M>(nout, 1, |y| op.time_partial2_inplace(&x, time, y));
    let dt = |s: M::T| eval::<M>(nout, 1, |y| op.time_partial_inplace(&x, s, y));
    let expected = (dt(time + h) - &dt(time - h)) * scale(inv_2h);
    assert_close::<M>(&tt, &expected, tol);
}

/// Check the three nonlinear second-order traits of the operator that `make(p)` gives, at the
/// state `x` and the parameters `p`, for `k` directions.
pub(crate) fn check_nonlinear_op_hessian<M, O>(
    make: impl Fn(&[M::T]) -> O,
    x: &[f64],
    p: &[f64],
    k: usize,
    tol: f64,
) where
    M: Matrix,
    O: NonLinearOpHessian<T = M::T, V = M::V>
        + NonLinearOpHessianAdjoint
        + NonLinearOpSensHessianAdjoint,
{
    let (x, p, tol) = (single::<M>(x), single::<M>(p), t::<M>(tol));
    let op = make(&p.clone_as_vec());
    let (n, nout, np) = (op.nstates(), op.nout(), op.nparams());
    let (u1, v1) = (rand::<M>(n, k, 0.37), rand::<M>(np, k, 0.53));
    let (u2, v2) = (rand::<M>(n, k, 0.71), rand::<M>(np, k, 0.89));
    let lambda = rand::<M>(nout, k, 1.13);
    let t0 = M::T::zero();

    // one call for all the directions, with a single lane for the state
    let hess = eval::<M>(nout, k, |y| {
        op.hess_mul_inplace(&x, t0, &u1, &v1, &u2, &v2, y)
    });
    let hess_t = eval::<M>(n, k, |y| {
        op.hess_transpose_mul_inplace(&x, t0, &lambda, &u2, &v2, y)
    });
    let sens_hess_t = eval::<M>(np, k, |y| {
        op.sens_hess_transpose_mul_inplace(&x, t0, &lambda, &u2, &v2, y)
    });

    for j in 0..k {
        let (u1, v1, u2, v2) = (
            lane::<M>(&u1, j),
            lane::<M>(&v1, j),
            lane::<M>(&u2, j),
            lane::<M>(&v2, j),
        );
        let l = lane::<M>(&lambda, j);
        let (hess, hess_t) = (lane::<M>(&hess, j), lane::<M>(&hess_t, j));
        let sens_hess_t = lane::<M>(&sens_hess_t, j);

        // d/de [J u1 + F_p v1] along (u2, v2)
        let expected = central_difference::<M>(&x, &p, &u2, &v2, |x, p| {
            let op = make(&p.clone_as_vec());
            let jac = eval::<M>(nout, 1, |y| op.jac_mul_inplace(x, t0, &u1, y));
            jac + eval::<M>(nout, 1, |y| op.sens_mul_inplace(x, t0, &v1, y))
        });
        assert_close::<M>(&hess, &expected, tol);

        // d/de [-J^T λ] along (u2, v2)
        let expected = central_difference::<M>(&x, &p, &u2, &v2, |x, p| {
            eval::<M>(n, 1, |y| {
                make(&p.clone_as_vec()).jac_transpose_mul_inplace(x, t0, &l, y)
            })
        });
        assert_close::<M>(&hess_t, &expected, tol);

        // d/de [-F_p^T λ] along (u2, v2)
        let expected = central_difference::<M>(&x, &p, &u2, &v2, |x, p| {
            eval::<M>(np, 1, |y| {
                make(&p.clone_as_vec()).sens_transpose_mul_inplace(x, t0, &l, y)
            })
        });
        assert_close::<M>(&sens_hess_t, &expected, tol);

        // λ^T D²F[(u1,v1),(u2,v2)] = -(u1 . hess_transpose_mul + v1 . sens_hess_transpose_mul)
        let rev = u1.dot(&hess_t) + v1.dot(&sens_hess_t);
        assert_symmetric::<M>(l.dot(&hess), -rev);
    }
}

/// Check the two constant second-order traits of the operator that `make(p)` gives, at the
/// parameters `p`, for `k` directions.
pub(crate) fn check_constant_op_hessian<M, O>(
    make: impl Fn(&[M::T]) -> O,
    p: &[f64],
    k: usize,
    tol: f64,
) where
    M: Matrix,
    O: ConstantOpHessian<T = M::T, V = M::V> + ConstantOpSensHessianAdjoint,
{
    let (p, tol) = (single::<M>(p), t::<M>(tol));
    let op = make(&p.clone_as_vec());
    let (nout, np) = (op.nout(), op.nparams());
    let (v1, v2) = (rand::<M>(np, k, 0.37), rand::<M>(np, k, 0.53));
    let lambda = rand::<M>(nout, k, 0.71);
    let t0 = M::T::zero();
    // a constant op has no state: differentiate along the parameters only
    let empty = single::<M>(&[]);

    let hess = eval::<M>(nout, k, |y| op.hess_mul_inplace(t0, &v1, &v2, y));
    let sens_hess_t = eval::<M>(np, k, |y| {
        op.sens_hess_transpose_mul_inplace(t0, &lambda, &v2, y)
    });

    for j in 0..k {
        let (v1, v2, l) = (lane::<M>(&v1, j), lane::<M>(&v2, j), lane::<M>(&lambda, j));
        let (hess, sens_hess_t) = (lane::<M>(&hess, j), lane::<M>(&sens_hess_t, j));

        let expected = central_difference::<M>(&empty, &p, &empty, &v2, |_, p| {
            eval::<M>(nout, 1, |y| {
                make(&p.clone_as_vec()).sens_mul_inplace(t0, &v1, y)
            })
        });
        assert_close::<M>(&hess, &expected, tol);

        let expected = central_difference::<M>(&empty, &p, &empty, &v2, |_, p| {
            eval::<M>(np, 1, |y| {
                make(&p.clone_as_vec()).sens_transpose_mul_inplace(t0, &l, y)
            })
        });
        assert_close::<M>(&sens_hess_t, &expected, tol);

        assert_symmetric::<M>(l.dot(&hess), -v1.dot(&sens_hess_t));
    }
}
