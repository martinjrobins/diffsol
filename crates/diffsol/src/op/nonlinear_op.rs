use super::Op;
use crate::{scale, Matrix, Scalar, Vector};
use num_traits::{One, Signed, Zero};

// NonLinearOp is a trait that defines a nonlinear operator or function `F` that maps an input vector `x` to an output vector `y`, (i.e. `y = F(x, t)`).
// It extends the [Op] trait with methods for computing the operator and its Jacobian.
//
// The operator is defined by the [Self::call_inplace] method, which computes the function `F(x, t)` at a given state and time.
// The Jacobian is defined by the [Self::jac_mul_inplace] method, which computes the product of the Jacobian with a given vector `J(x, t) * v`.
pub trait NonLinearOp: Op {
    /// Compute the operator `F(x, t)` at a given state and time.
    fn call_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V);

    /// Compute the operator `F(x, t)` at a given state and time, and return the result.
    /// Use `[Self::call_inplace]` to for a non-allocating version.
    fn call(&self, x: &Self::V, t: Self::T) -> Self::V {
        let mut y = Self::V::zeros(self.nout(), self.context().clone());
        self.call_inplace(x, t, &mut y);
        y
    }

    /// Compute the partial time derivative `∂F/∂t(x, t)` and store it in `y`.
    ///
    /// The default implementation estimates the derivative using a central finite difference
    /// at the supplied state and time. The step is `h = (1 + |t|) * EPSILON^(1/3)`, which balances
    /// the truncation and round-off errors of a central difference. Override this method to
    /// supply an exact value.
    fn time_partial_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
        central_time_difference(t, y, |t, y| self.call_inplace(x, t, y));
    }

    /// Compute the partial time derivative `∂F/∂t(x, t)` and return it.
    /// Use [Self::time_partial_inplace] for a non-allocating version.
    fn time_partial(&self, x: &Self::V, t: Self::T) -> Self::V {
        let mut y = Self::V::zeros(self.nout(), self.context().clone());
        self.time_partial_inplace(x, t, &mut y);
        y
    }
}

pub trait NonLinearOpSens: NonLinearOp {
    /// Compute the product of the gradient of F wrt a parameter vector p with a given vector `J_p(x, t) * v`.
    /// Note that the vector v is of size nparams() and the result is of size nstates().
    fn sens_mul_inplace(&self, _x: &Self::V, _t: Self::T, _v: &Self::V, _y: &mut Self::V);

    /// Compute the product of the partial gradient of F wrt a parameter vector p with a given vector `\parial F/\partial p(x, t) * v`, and return the result.
    /// Use `[Self::sens_mul_inplace]` to for a non-allocating version.
    fn sens_mul(&self, x: &Self::V, t: Self::T, v: &Self::V) -> Self::V {
        let mut y = Self::V::zeros(self.nstates(), self.context().clone());
        self.sens_mul_inplace(x, t, v, &mut y);
        y
    }

    /// Compute the gradient of the operator wrt a parameter vector p and store it in the matrix `y`.
    /// `y` should have been previously initialised using the output of [Self::sens_sparsity].
    /// The default implementation of this method computes the gradient using [Self::sens_mul_inplace],
    /// but it can be overriden for more efficient implementations.
    fn sens_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        self._default_sens_inplace(x, t, y);
    }

    /// Default implementation of the gradient computation (this is the default for [Self::sens_inplace]).
    fn _default_sens_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        let mut v = Self::V::zeros(self.nparams(), self.context().clone());
        let mut col = Self::V::zeros(self.nout(), self.context().clone());
        for j in 0..self.nparams() {
            v.fill_index(j, Self::T::one());
            self.sens_mul_inplace(x, t, &v, &mut col);
            y.set_column(j, &col);
            v.fill_index(j, Self::T::zero());
        }
    }

    /// Compute the gradient of the operator wrt a parameter vector p and return it.
    /// See [Self::sens_inplace] for a non-allocating version.
    fn sens(&self, x: &Self::V, t: Self::T) -> Self::M {
        let n = self.nstates();
        let m = self.nparams();
        let mut y = Self::M::new_from_sparsity(n, m, self.sens_sparsity(), self.context().clone());
        self.sens_inplace(x, t, &mut y);
        y
    }
    fn sens_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        None
    }
}
pub trait NonLinearOpSensAdjoint: NonLinearOp {
    /// Compute the product of the negative tramspose of the gradient of F wrt a parameter vector p with a given vector `-J_p(x, t)^T * v`.
    fn sens_transpose_mul_inplace(&self, _x: &Self::V, _t: Self::T, _v: &Self::V, _y: &mut Self::V);

    /// Compute the negative transpose of the gradient of the operator wrt a parameter vector p and return it.
    /// See [Self::sens_adjoint_inplace] for a non-allocating version.
    fn sens_adjoint(&self, x: &Self::V, t: Self::T) -> Self::M {
        let n = self.nparams();
        let m = self.nout();
        let mut y =
            Self::M::new_from_sparsity(n, m, self.sens_adjoint_sparsity(), self.context().clone());
        self.sens_adjoint_inplace(x, t, &mut y);
        y
    }

    /// Compute the negative transpose of the gradient of the operator wrt a parameter vector p and store it in the matrix `y`.
    /// `y` should have been previously initialised using the output of [Self::sens_adjoint_sparsity].
    /// The default implementation of this method computes the gradient using [Self::sens_transpose_mul_inplace],
    /// but it can be overriden for more efficient implementations.
    fn sens_adjoint_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        self._default_sens_adjoint_inplace(x, t, y);
    }

    /// Default implementation of the gradient computation (this is the default for [Self::sens_adjoint_inplace]).
    fn _default_sens_adjoint_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        let mut v = Self::V::zeros(self.nout(), self.context().clone());
        let mut col = Self::V::zeros(self.nparams(), self.context().clone());
        for j in 0..self.nout() {
            v.fill_index(j, Self::T::one());
            self.sens_transpose_mul_inplace(x, t, &v, &mut col);
            y.set_column(j, &col);
            v.fill_index(j, Self::T::zero());
        }
    }

    fn sens_adjoint_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        None
    }
}
pub trait NonLinearOpAdjoint: NonLinearOp {
    /// Compute the product of the transpose of the Jacobian with a given vector `-J(x, t)^T * v`.
    /// The default implementation fails with a panic, as this method is not implemented by default
    /// and should be implemented by the user if needed.
    fn jac_transpose_mul_inplace(&self, _x: &Self::V, _t: Self::T, _v: &Self::V, _y: &mut Self::V);

    /// Compute the Adjoint matrix `-J^T(x, t)` of the operator and store it in the matrix `y`.
    /// `y` should have been previously initialised using the output of [`Self::adjoint_sparsity`].
    /// The default implementation of this method computes the Jacobian using [Self::jac_transpose_mul_inplace],
    /// but it can be overriden for more efficient implementations.
    fn adjoint_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        self._default_adjoint_inplace(x, t, y);
    }

    /// Default implementation of the Adjoint computation (this is the default for [Self::adjoint_inplace]).
    fn _default_adjoint_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        // one column per output, each of them a state vector
        let mut v = Self::V::zeros(self.nout(), self.context().clone());
        let mut col = Self::V::zeros(self.nstates(), self.context().clone());
        for j in 0..self.nout() {
            v.fill_index(j, Self::T::one());
            self.jac_transpose_mul_inplace(x, t, &v, &mut col);
            y.set_column(j, &col);
            v.fill_index(j, Self::T::zero());
        }
    }

    /// Compute the Adjoint matrix `-J^T(x, t)` of the operator and return it.
    /// See [Self::adjoint_inplace] for a non-allocating version.
    fn adjoint(&self, x: &Self::V, t: Self::T) -> Self::M {
        // `-J^T` maps outputs to states: square for the rhs, but not for an out operator
        let mut y = Self::M::new_from_sparsity(
            self.nstates(),
            self.nout(),
            self.adjoint_sparsity(),
            self.context().clone(),
        );
        self.adjoint_inplace(x, t, &mut y);
        y
    }
    /// Return sparsity information (if available)
    fn adjoint_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        None
    }
}
pub trait NonLinearOpJacobian: NonLinearOp {
    /// Compute the product of the Jacobian with a given vector `J(x, t) * v`.
    fn jac_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V);

    /// Compute the product of the Jacobian with a given vector `J(x, t) * v`, and return the result.
    /// Use `[Self::jac_mul_inplace]` to for a non-allocating version.
    fn jac_mul(&self, x: &Self::V, t: Self::T, v: &Self::V) -> Self::V {
        let mut y = Self::V::zeros(self.nstates(), self.context().clone());
        self.jac_mul_inplace(x, t, v, &mut y);
        y
    }

    /// Compute the Jacobian matrix `J(x, t)` of the operator and return it.
    /// See [Self::jacobian_inplace] for a non-allocating version.
    fn jacobian(&self, x: &Self::V, t: Self::T) -> Self::M {
        let n = self.nstates();
        let mut y =
            Self::M::new_from_sparsity(n, n, self.jacobian_sparsity(), self.context().clone());
        self.jacobian_inplace(x, t, &mut y);
        y
    }

    /// Return sparsity information (if available)
    fn jacobian_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        None
    }

    /// Compute the Jacobian matrix `J(x, t)` of the operator and store it in the matrix `y`.
    /// `y` should have been previously initialised using the output of [Self::jacobian_sparsity].
    /// The default implementation of this method computes the Jacobian using [Self::jac_mul_inplace],
    /// but it can be overriden for more efficient implementations.
    fn jacobian_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        self._default_jacobian_inplace(x, t, y);
    }

    /// Default implementation of the Jacobian computation (this is the default for [Self::jacobian_inplace]).
    fn _default_jacobian_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        let mut v = Self::V::zeros(self.nstates(), self.context().clone());
        let mut col = Self::V::zeros(self.nout(), self.context().clone());
        for j in 0..self.nstates() {
            v.fill_index(j, Self::T::one());
            self.jac_mul_inplace(x, t, &v, &mut col);
            y.set_column(j, &col);
            v.fill_index(j, Self::T::zero());
        }
    }
}

/// Second derivatives of the operator `F(x, p, t)`, in forward-over-forward mode.
///
/// Use this trait for second-order forward sensitivities. All derivatives are partial
/// derivatives at a fixed time `t`.
///
/// The directions `u1`, `v1`, `u2`, `v2` and the result `y` can hold several directions for each
/// lane of `x`. See the [lane rule for directions](crate#lanes-of-directions).
pub trait NonLinearOpHessian: NonLinearOpJacobian + NonLinearOpSens {
    /// Compute the second derivative of `F` along the two directions `(u1, v1)` and `(u2, v2)` in
    /// `(x, p)` space, and store it in `y`:
    ///
    /// `y = F_xx[u1, u2] + F_xp[u1, v2] + F_xp[u2, v1] + F_pp[v1, v2]`
    ///
    /// The state directions `u1` and `u2` have size [Op::nstates], the parameter directions `v1`
    /// and `v2` have size [Op::nparams], and `y` has size [Op::nout].
    #[allow(clippy::too_many_arguments)]
    fn hess_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        u1: &Self::V,
        v1: &Self::V,
        u2: &Self::V,
        v2: &Self::V,
        y: &mut Self::V,
    );

    /// Compute the second derivative of `F` along `(u1, v1)` and `(u2, v2)`, and return it. The
    /// result has the lanes of `u1`. Use [Self::hess_mul_inplace] for a non-allocating version.
    fn hess_mul(
        &self,
        x: &Self::V,
        t: Self::T,
        u1: &Self::V,
        v1: &Self::V,
        u2: &Self::V,
        v2: &Self::V,
    ) -> Self::V {
        let mut y = Self::V::zeros(self.nout(), u1.context().clone());
        self.hess_mul_inplace(x, t, u1, v1, u2, v2, &mut y);
        y
    }

    /// Compute `y = F_xt u + F_pt v`, the time derivative of `F_x u + F_p v`.
    ///
    /// `u` has size [Op::nstates], `v` has size [Op::nparams], and `y` has size [Op::nout]. The
    /// default implementation is a central difference in `t` of [NonLinearOpJacobian::jac_mul_inplace]
    /// plus [NonLinearOpSens::sens_mul_inplace], with the step `h = (1 + |t|) * EPSILON^(1/3)`.
    /// Override this method to supply an exact value.
    fn hess_time_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        fd_hess_time_mul(self, x, t, u, v, y);
    }

    /// Compute `F_xt u + F_pt v` and return it. The result has the lanes of `u`. Use
    /// [Self::hess_time_mul_inplace] for a non-allocating version.
    fn hess_time_mul(&self, x: &Self::V, t: Self::T, u: &Self::V, v: &Self::V) -> Self::V {
        let mut y = Self::V::zeros(self.nout(), u.context().clone());
        self.hess_time_mul_inplace(x, t, u, v, &mut y);
        y
    }

    /// Compute the second partial time derivative `y = F_tt(x, t)`.
    ///
    /// The default implementation is the central second difference
    /// `(F(t + h) - 2 F(t) + F(t - h)) / h²`, with the step `h = (1 + |t|) * EPSILON^(1/4)`,
    /// which balances the truncation and round-off errors. Override this method to supply an
    /// exact value.
    fn time_partial2_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
        fd_time_partial2(self, x, t, y);
    }

    /// Compute `F_tt(x, t)` and return it. Use [Self::time_partial2_inplace] for a
    /// non-allocating version.
    fn time_partial2(&self, x: &Self::V, t: Self::T) -> Self::V {
        let mut y = Self::V::zeros(self.nout(), x.context().clone());
        self.time_partial2_inplace(x, t, &mut y);
        y
    }
}

/// Set `y` to the central difference `(F(t + h) - F(t - h)) / 2h` of `eval(t, F)`, with the step
/// `h = (1 + |t|) * EPSILON^(1/3)`, which balances the truncation and round-off errors. This is
/// the default time partial derivative of [NonLinearOp::time_partial_inplace] and
/// [crate::LinearOp::time_partial_inplace]. `y` gives the size and the lanes of `F`.
pub(crate) fn central_time_difference<V: Vector>(
    t: V::T,
    y: &mut V,
    mut eval: impl FnMut(V::T, &mut V),
) {
    let h = (V::T::one() + t.abs()) * V::T::EPSILON.cbrt();
    let mut y_minus = V::zeros(y.len(), y.context().clone());
    eval(t + h, y);
    eval(t - h, &mut y_minus);
    *y -= &y_minus;
    *y *= scale(V::T::one() / (h + h));
}

/// The default of [NonLinearOpHessian::hess_time_mul_inplace]: a central difference in `t` of
/// `F_x u + F_p v`.
pub(crate) fn fd_hess_time_mul<O>(op: &O, x: &O::V, t: O::T, u: &O::V, v: &O::V, y: &mut O::V)
where
    O: NonLinearOpJacobian + NonLinearOpSens + ?Sized,
{
    let h = (O::T::one() + t.abs()) * O::T::EPSILON.cbrt();
    let ctx = y.context().clone();
    let mut tmp = O::V::zeros(op.nout(), ctx.clone());
    let mut minus = O::V::zeros(op.nout(), ctx);
    // y = (F_x u + F_p v)(t + h)
    op.jac_mul_inplace(x, t + h, u, y);
    op.sens_mul_inplace(x, t + h, v, &mut tmp);
    *y += &tmp;
    // minus = (F_x u + F_p v)(t - h)
    op.jac_mul_inplace(x, t - h, u, &mut minus);
    op.sens_mul_inplace(x, t - h, v, &mut tmp);
    minus += &tmp;
    *y -= &minus;
    *y *= scale(O::T::one() / (h + h));
}

/// The default of [NonLinearOpHessian::time_partial2_inplace]: the central second difference
/// `(F(t + h) - 2 F(t) + F(t - h)) / h²`.
pub(crate) fn fd_time_partial2<O>(op: &O, x: &O::V, t: O::T, y: &mut O::V)
where
    O: NonLinearOp + ?Sized,
{
    let h = (O::T::one() + t.abs()) * O::T::EPSILON.sqrt().sqrt();
    let ctx = y.context().clone();
    let mut mid = O::V::zeros(op.nout(), ctx.clone());
    let mut minus = O::V::zeros(op.nout(), ctx);
    op.call_inplace(x, t + h, y);
    op.call_inplace(x, t, &mut mid);
    op.call_inplace(x, t - h, &mut minus);
    *y += &minus;
    y.axpy(-(O::T::one() + O::T::one()), &mid, O::T::one());
    *y *= scale(O::T::one() / (h * h));
}

/// The state part of the second derivatives of the operator `F(x, p, t)`, in
/// forward-over-reverse mode.
///
/// This is the derivative of the adjoint product `-F_x^T λ` along a direction `(u, v)` in
/// `(x, p)` space. Use it for second-order adjoints. The sign is the same as for
/// [NonLinearOpAdjoint::jac_transpose_mul_inplace].
/// The adjoint `lambda`, the directions `u` and `v`, and the result `y` can hold several
/// directions for each lane of `x`. See the [lane rule for directions](crate#lanes-of-directions).
pub trait NonLinearOpHessianAdjoint: NonLinearOpAdjoint {
    /// Compute `y = -(F_xx[u] + F_xp[v])^T λ` and store it in `y`.
    ///
    /// `lambda` has size [Op::nout], `u` and `y` have size [Op::nstates], and `v` has size
    /// [Op::nparams].
    fn hess_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    );

    /// Compute `y = -F_xt^T λ`, the time derivative of
    /// [NonLinearOpAdjoint::jac_transpose_mul_inplace].
    ///
    /// `lambda` has size [Op::nout] and `y` has size [Op::nstates]. The default implementation
    /// is a central difference in `t`, with the step `h = (1 + |t|) * EPSILON^(1/3)`. Override
    /// this method to supply an exact value.
    fn hess_time_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        y: &mut Self::V,
    ) {
        central_time_difference(t, y, |t, y| self.jac_transpose_mul_inplace(x, t, lambda, y));
    }
}

/// The parameter part of the second derivatives of the operator `F(x, p, t)`, in
/// forward-over-reverse mode.
///
/// This is the derivative of the adjoint product `-F_p^T λ` along a direction `(u, v)` in
/// `(x, p)` space. Use it for second-order adjoints. The sign is the same as for
/// [NonLinearOpSensAdjoint::sens_transpose_mul_inplace]. The lanes are the same as for
/// [NonLinearOpHessianAdjoint]; see the [lane rule for directions](crate#lanes-of-directions).
pub trait NonLinearOpSensHessianAdjoint: NonLinearOpSensAdjoint {
    /// Compute `y = -(F_px[u] + F_pp[v])^T λ` and store it in `y`.
    ///
    /// `lambda` has size [Op::nout], `u` has size [Op::nstates], and `v` and `y` have size
    /// [Op::nparams].
    fn sens_hess_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    );

    /// Compute `y = -F_pt^T λ`, the time derivative of
    /// [NonLinearOpSensAdjoint::sens_transpose_mul_inplace].
    ///
    /// `lambda` has size [Op::nout] and `y` has size [Op::nparams]. The default implementation
    /// is a central difference in `t`, with the step `h = (1 + |t|) * EPSILON^(1/3)`. Override
    /// this method to supply an exact value.
    fn sens_hess_time_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        y: &mut Self::V,
    ) {
        central_time_difference(t, y, |t, y| {
            self.sens_transpose_mul_inplace(x, t, lambda, y)
        });
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        context::nalgebra::NalgebraContext, matrix::dense_nalgebra_serial::NalgebraMat,
        DenseMatrix, NonLinearOp, NonLinearOpAdjoint, NonLinearOpHessian, NonLinearOpJacobian,
        NonLinearOpSens, NonLinearOpSensAdjoint, Op, Vector,
    };

    type M = NalgebraMat<f64>;

    struct FakeNonLinearOp {
        ctx: NalgebraContext,
    }

    struct TimeDependentFakeNonLinearOp {
        ctx: NalgebraContext,
    }

    impl Op for FakeNonLinearOp {
        type T = f64;
        type V = crate::NalgebraVec<f64>;
        type M = M;
        type C = NalgebraContext;

        fn context(&self) -> &Self::C {
            &self.ctx
        }
        fn nstates(&self) -> usize {
            2
        }
        fn nout(&self) -> usize {
            2
        }
        fn nparams(&self) -> usize {
            2
        }
    }

    impl NonLinearOp for FakeNonLinearOp {
        fn call_inplace(&self, x: &Self::V, _t: Self::T, y: &mut Self::V) {
            y.copy_from(&Self::V::from_vec(
                vec![
                    2.0 * x.get_index(0) + 3.0 * x.get_index(1),
                    -x.get_index(0) + 4.0 * x.get_index(1),
                ],
                NalgebraContext::default(),
            ));
        }
    }

    impl Op for TimeDependentFakeNonLinearOp {
        type T = f64;
        type V = crate::NalgebraVec<f64>;
        type M = M;
        type C = NalgebraContext;

        fn context(&self) -> &Self::C {
            &self.ctx
        }
        fn nstates(&self) -> usize {
            2
        }
        fn nout(&self) -> usize {
            2
        }
        fn nparams(&self) -> usize {
            0
        }
    }

    impl NonLinearOp for TimeDependentFakeNonLinearOp {
        fn call_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
            y.copy_from(&Self::V::from_vec(
                vec![
                    2.0 * x.get_index(0) + t,
                    -x.get_index(0) + 4.0 * x.get_index(1) - 3.0 * t,
                ],
                NalgebraContext::default(),
            ));
        }
    }

    impl NonLinearOpJacobian for FakeNonLinearOp {
        fn jac_mul_inplace(&self, _x: &Self::V, _t: Self::T, v: &Self::V, y: &mut Self::V) {
            y.copy_from(&Self::V::from_vec(
                vec![
                    2.0 * v.get_index(0) + 3.0 * v.get_index(1),
                    -v.get_index(0) + 4.0 * v.get_index(1),
                ],
                NalgebraContext::default(),
            ));
        }
    }

    impl NonLinearOpAdjoint for FakeNonLinearOp {
        fn jac_transpose_mul_inplace(
            &self,
            _x: &Self::V,
            _t: Self::T,
            v: &Self::V,
            y: &mut Self::V,
        ) {
            y.copy_from(&Self::V::from_vec(
                vec![
                    -2.0 * v.get_index(0) + v.get_index(1),
                    -3.0 * v.get_index(0) - 4.0 * v.get_index(1),
                ],
                NalgebraContext::default(),
            ));
        }
    }

    impl NonLinearOpSens for FakeNonLinearOp {
        fn sens_mul_inplace(&self, _x: &Self::V, _t: Self::T, v: &Self::V, y: &mut Self::V) {
            y.copy_from(&Self::V::from_vec(
                vec![
                    v.get_index(0) + 2.0 * v.get_index(1),
                    3.0 * v.get_index(0) + 4.0 * v.get_index(1),
                ],
                NalgebraContext::default(),
            ));
        }
    }

    impl NonLinearOpSensAdjoint for FakeNonLinearOp {
        fn sens_transpose_mul_inplace(
            &self,
            _x: &Self::V,
            _t: Self::T,
            v: &Self::V,
            y: &mut Self::V,
        ) {
            y.copy_from(&Self::V::from_vec(
                vec![
                    -v.get_index(0) - 3.0 * v.get_index(1),
                    -2.0 * v.get_index(0) - 4.0 * v.get_index(1),
                ],
                NalgebraContext::default(),
            ));
        }
    }

    #[test]
    fn nonlinear_op_default_helpers_construct_expected_vectors_and_matrices() {
        let op = FakeNonLinearOp {
            ctx: NalgebraContext::default(),
        };
        let x = crate::NalgebraVec::from_vec(vec![1.0, 2.0], NalgebraContext::default());
        let v = crate::NalgebraVec::from_vec(vec![3.0, -1.0], NalgebraContext::default());

        op.call(&x, 0.0).assert_eq_st(
            &crate::NalgebraVec::from_vec(vec![8.0, 7.0], NalgebraContext::default()),
            1e-12,
        );
        op.jac_mul(&x, 0.0, &v).assert_eq_st(
            &crate::NalgebraVec::from_vec(vec![3.0, -7.0], NalgebraContext::default()),
            1e-12,
        );
        op.sens_mul(&x, 0.0, &v).assert_eq_st(
            &crate::NalgebraVec::from_vec(vec![1.0, 5.0], NalgebraContext::default()),
            1e-12,
        );

        let jac = op.jacobian(&x, 0.0);
        assert_eq!(jac.get_index(0, 0), 2.0);
        assert_eq!(jac.get_index(1, 0), -1.0);
        assert_eq!(jac.get_index(0, 1), 3.0);
        assert_eq!(jac.get_index(1, 1), 4.0);

        let adj = op.adjoint(&x, 0.0);
        assert_eq!(adj.get_index(0, 0), -2.0);
        assert_eq!(adj.get_index(1, 0), -3.0);
        assert_eq!(adj.get_index(0, 1), 1.0);
        assert_eq!(adj.get_index(1, 1), -4.0);

        let sens = op.sens(&x, 0.0);
        assert_eq!(sens.get_index(0, 0), 1.0);
        assert_eq!(sens.get_index(1, 0), 3.0);
        assert_eq!(sens.get_index(0, 1), 2.0);
        assert_eq!(sens.get_index(1, 1), 4.0);

        let sens_adj = op.sens_adjoint(&x, 0.0);
        assert_eq!(sens_adj.get_index(0, 0), -1.0);
        assert_eq!(sens_adj.get_index(1, 0), -2.0);
        assert_eq!(sens_adj.get_index(0, 1), -3.0);
        assert_eq!(sens_adj.get_index(1, 1), -4.0);
    }

    #[test]
    fn nonlinear_op_time_partial_default_helper_uses_finite_differences() {
        let op = TimeDependentFakeNonLinearOp {
            ctx: NalgebraContext::default(),
        };
        let x = crate::NalgebraVec::from_vec(vec![1.0, 2.0], NalgebraContext::default());

        op.time_partial(&x, 0.5).assert_eq_st(
            &crate::NalgebraVec::from_vec(vec![1.0, -3.0], NalgebraContext::default()),
            1e-8,
        );

        let mut y = crate::NalgebraVec::zeros(2, NalgebraContext::default());
        op.time_partial_inplace(&x, 0.5, &mut y);
        y.assert_eq_st(
            &crate::NalgebraVec::from_vec(vec![1.0, -3.0], NalgebraContext::default()),
            1e-8,
        );
    }

    /// `F(x, p, t) = sin(t) x ∘ p`, with the finite-difference defaults for the time-mixed
    /// second derivatives.
    struct SinTimeOp {
        ctx: NalgebraContext,
        p: [f64; 2],
    }

    impl Op for SinTimeOp {
        type T = f64;
        type V = crate::NalgebraVec<f64>;
        type M = M;
        type C = NalgebraContext;

        fn context(&self) -> &Self::C {
            &self.ctx
        }
        fn nstates(&self) -> usize {
            2
        }
        fn nout(&self) -> usize {
            2
        }
        fn nparams(&self) -> usize {
            2
        }
    }

    impl NonLinearOp for SinTimeOp {
        fn call_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
            for (i, &p) in self.p.iter().enumerate() {
                y.set_index(i, t.sin() * x.get_index(i) * p);
            }
        }
    }

    impl NonLinearOpJacobian for SinTimeOp {
        fn jac_mul_inplace(&self, _x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
            for (i, &p) in self.p.iter().enumerate() {
                y.set_index(i, t.sin() * v.get_index(i) * p);
            }
        }
    }

    impl NonLinearOpSens for SinTimeOp {
        fn sens_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
            for i in 0..2 {
                y.set_index(i, t.sin() * x.get_index(i) * v.get_index(i));
            }
        }
    }

    impl NonLinearOpHessian for SinTimeOp {
        fn hess_mul_inplace(
            &self,
            _x: &Self::V,
            t: Self::T,
            u1: &Self::V,
            v1: &Self::V,
            u2: &Self::V,
            v2: &Self::V,
            y: &mut Self::V,
        ) {
            for i in 0..2 {
                let d = u1.get_index(i) * v2.get_index(i) + u2.get_index(i) * v1.get_index(i);
                y.set_index(i, t.sin() * d);
            }
        }
    }

    #[test]
    fn nonlinear_op_hessian_time_defaults_use_finite_differences() {
        let op = SinTimeOp {
            ctx: NalgebraContext::default(),
            p: [1.5, -0.5],
        };
        let ctx = NalgebraContext::default();
        let x = crate::NalgebraVec::from_vec(vec![1.0, 2.0], ctx);
        let u = crate::NalgebraVec::from_vec(vec![0.3, -0.7], ctx);
        let v = crate::NalgebraVec::from_vec(vec![-1.1, 0.4], ctx);
        let t: f64 = 0.8;

        // F_xt u + F_pt v = cos(t) (u ∘ p + x ∘ v)
        let expected: Vec<f64> = (0..2)
            .map(|i| t.cos() * (u.get_index(i) * op.p[i] + x.get_index(i) * v.get_index(i)))
            .collect();
        op.hess_time_mul(&x, t, &u, &v)
            .assert_eq_st(&crate::NalgebraVec::from_vec(expected, ctx), 1e-7);

        // F_tt = -sin(t) x ∘ p
        let expected: Vec<f64> = (0..2)
            .map(|i| -t.sin() * x.get_index(i) * op.p[i])
            .collect();
        op.time_partial2(&x, t)
            .assert_eq_st(&crate::NalgebraVec::from_vec(expected, ctx), 1e-5);
    }
}
