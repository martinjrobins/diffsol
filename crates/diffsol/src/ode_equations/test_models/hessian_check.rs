//! Test support: checks for implementations of the second-order operator traits.
//!
//! The checks compare each second-order method with a central finite difference of the
//! first-order method that it differentiates, for each of `K` directions. The second-order
//! method is called one time with all `K` directions in the lanes of its arguments and a single
//! lane for the state, so the checks also test the lane rule of the traits. A last check tests
//! the symmetry between the forward-over-forward and the forward-over-reverse methods.
//!
//! The checks are generic over the matrix type `M`. They do the finite-difference arithmetic in
//! `f64`, and convert to and from `M::T` at the calls to the operator.

use num_traits::{FromPrimitive, ToPrimitive, Zero};

use crate::{
    ConstantOpHessian, ConstantOpSensHessianAdjoint, Context, Matrix, NonLinearOpHessian,
    NonLinearOpHessianAdjoint, NonLinearOpSensHessianAdjoint, Vector,
};

/// The relative step of the central differences.
const EPS: f64 = 1e-6;

fn ctx<M: Matrix>(nlanes: usize) -> M::C {
    M::C::default().clone_with_nbatch(nlanes).unwrap()
}

fn to_t<M: Matrix>(v: &[f64]) -> Vec<M::T> {
    v.iter().map(|&a| M::T::from_f64(a).unwrap()).collect()
}

fn to_f64<M: Matrix>(v: &M::V) -> Vec<f64> {
    v.clone_as_vec()
        .iter()
        .map(|a| a.to_f64().unwrap())
        .collect()
}

/// A vector with one lane.
fn single<M: Matrix>(v: &[f64]) -> M::V {
    M::V::from_vec(to_t::<M>(v), ctx::<M>(1))
}

/// A test vector of `len` values for each of `k` lanes.
fn rand<M: Matrix>(len: usize, k: usize, seed: f64) -> M::V {
    M::V::rand(len, seed, ctx::<M>(k))
}

/// The values that `f` writes into a vector of `len` zeros with `k` lanes.
fn eval<M: Matrix>(len: usize, k: usize, f: impl FnOnce(&mut M::V)) -> Vec<f64> {
    let mut y = M::V::zeros(len, ctx::<M>(k));
    f(&mut y);
    to_f64::<M>(&y)
}

fn lane(v: &[f64], len: usize, k: usize) -> &[f64] {
    &v[k * len..(k + 1) * len]
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn assert_close<M: Matrix>(actual: &[f64], expected: Vec<f64>, tol: f64) {
    let tol: Vec<f64> = expected.iter().map(|e| tol * (1.0 + e.abs())).collect();
    M::V::assert_eq_vec(to_t::<M>(actual), to_t::<M>(&expected), to_t::<M>(&tol));
}

fn assert_symmetric(fwd: f64, rev: f64) {
    assert!(
        (fwd - rev).abs() <= 1e-12 * (1.0 + fwd.abs()),
        "symmetry: forward {fwd}, reverse {rev}"
    );
}

/// Central difference along `(u, v)` at `(x, p)` of `f(x, p)`, the values of a first-order
/// method with one lane.
fn central_difference(
    x: &[f64],
    p: &[f64],
    u: &[f64],
    v: &[f64],
    f: impl Fn(&[f64], &[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let shifted = |a: &[f64], b: &[f64], e: f64| -> Vec<f64> {
        a.iter().zip(b).map(|(a, b)| a + e * b).collect()
    };
    let plus = f(&shifted(x, u, EPS), &shifted(p, v, EPS));
    let minus = f(&shifted(x, u, -EPS), &shifted(p, v, -EPS));
    plus.iter()
        .zip(&minus)
        .map(|(a, b)| (a - b) / (2.0 * EPS))
        .collect()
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
    let op = make(&to_t::<M>(p));
    let (n, nout, np) = (op.nstates(), op.nout(), op.nparams());
    let (u1, v1) = (rand::<M>(n, k, 0.37), rand::<M>(np, k, 0.53));
    let (u2, v2) = (rand::<M>(n, k, 0.71), rand::<M>(np, k, 0.89));
    let lambda = rand::<M>(nout, k, 1.13);
    let (xv, t) = (single::<M>(x), M::T::zero());

    // one call for all the directions, with a single lane for the state
    let hess = eval::<M>(nout, k, |y| {
        op.hess_mul_inplace(&xv, t, &u1, &v1, &u2, &v2, y)
    });
    let hess_t = eval::<M>(n, k, |y| {
        op.hess_transpose_mul_inplace(&xv, t, &lambda, &u2, &v2, y)
    });
    let sens_hess_t = eval::<M>(np, k, |y| {
        op.sens_hess_transpose_mul_inplace(&xv, t, &lambda, &u2, &v2, y)
    });

    let (u1, v1) = (to_f64::<M>(&u1), to_f64::<M>(&v1));
    let (u2, v2) = (to_f64::<M>(&u2), to_f64::<M>(&v2));
    let lambda = to_f64::<M>(&lambda);
    for j in 0..k {
        let (u1, v1) = (lane(&u1, n, j), lane(&v1, np, j));
        let (u2, v2) = (lane(&u2, n, j), lane(&v2, np, j));
        let l = lane(&lambda, nout, j);
        let (u1v, v1v, lv) = (single::<M>(u1), single::<M>(v1), single::<M>(l));
        let (hess, hess_t) = (lane(&hess, nout, j), lane(&hess_t, n, j));
        let sens_hess_t = lane(&sens_hess_t, np, j);

        // d/de [J u1 + F_p v1] along (u2, v2)
        let expected = central_difference(x, p, u2, v2, |x, p| {
            let (op, x) = (make(&to_t::<M>(p)), single::<M>(x));
            let jac = eval::<M>(nout, 1, |y| op.jac_mul_inplace(&x, t, &u1v, y));
            let sens = eval::<M>(nout, 1, |y| op.sens_mul_inplace(&x, t, &v1v, y));
            jac.iter().zip(sens).map(|(a, b)| a + b).collect()
        });
        assert_close::<M>(hess, expected, tol);

        // d/de [-J^T λ] along (u2, v2)
        let expected = central_difference(x, p, u2, v2, |x, p| {
            eval::<M>(n, 1, |y| {
                make(&to_t::<M>(p)).jac_transpose_mul_inplace(&single::<M>(x), t, &lv, y)
            })
        });
        assert_close::<M>(hess_t, expected, tol);

        // d/de [-F_p^T λ] along (u2, v2)
        let expected = central_difference(x, p, u2, v2, |x, p| {
            eval::<M>(np, 1, |y| {
                make(&to_t::<M>(p)).sens_transpose_mul_inplace(&single::<M>(x), t, &lv, y)
            })
        });
        assert_close::<M>(sens_hess_t, expected, tol);

        // λ^T D²F[(u1,v1),(u2,v2)] = -(u1 . hess_transpose_mul + v1 . sens_hess_transpose_mul)
        assert_symmetric(dot(l, hess), -(dot(u1, hess_t) + dot(v1, sens_hess_t)));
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
    let op = make(&to_t::<M>(p));
    let (nout, np) = (op.nout(), op.nparams());
    let (v1, v2) = (rand::<M>(np, k, 0.37), rand::<M>(np, k, 0.53));
    let lambda = rand::<M>(nout, k, 0.71);
    let t = M::T::zero();

    let hess = eval::<M>(nout, k, |y| op.hess_mul_inplace(t, &v1, &v2, y));
    let sens_hess_t = eval::<M>(np, k, |y| {
        op.sens_hess_transpose_mul_inplace(t, &lambda, &v2, y)
    });

    let (v1, v2) = (to_f64::<M>(&v1), to_f64::<M>(&v2));
    let lambda = to_f64::<M>(&lambda);
    for j in 0..k {
        let (v1, v2) = (lane(&v1, np, j), lane(&v2, np, j));
        let l = lane(&lambda, nout, j);
        let (v1v, lv) = (single::<M>(v1), single::<M>(l));
        let (hess, sens_hess_t) = (lane(&hess, nout, j), lane(&sens_hess_t, np, j));

        let expected = central_difference(&[], p, &[], v2, |_, p| {
            eval::<M>(nout, 1, |y| {
                make(&to_t::<M>(p)).sens_mul_inplace(t, &v1v, y)
            })
        });
        assert_close::<M>(hess, expected, tol);

        let expected = central_difference(&[], p, &[], v2, |_, p| {
            eval::<M>(np, 1, |y| {
                make(&to_t::<M>(p)).sens_transpose_mul_inplace(t, &lv, y)
            })
        });
        assert_close::<M>(sens_hess_t, expected, tol);

        assert_symmetric(dot(l, hess), -dot(v1, sens_hess_t));
    }
}
