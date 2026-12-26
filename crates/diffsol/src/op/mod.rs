use crate::{
    ConstantOp, ConstantOpHessian, ConstantOpSens, ConstantOpSensAdjoint,
    ConstantOpSensHessianAdjoint, Context, LinearOp, LinearOpTranspose, Matrix, NonLinearOp,
    NonLinearOpAdjoint, NonLinearOpHessian, NonLinearOpHessianAdjoint, NonLinearOpSens,
    NonLinearOpSensAdjoint, NonLinearOpSensHessianAdjoint, Scalar, Vector,
};

use nonlinear_op::NonLinearOpJacobian;
use serde::Serialize;

pub mod bdf;
pub mod closure;
#[cfg(feature = "autodiff")]
pub mod closure_autodiff;
pub mod closure_no_jac;
pub mod closure_with_adjoint;
pub mod closure_with_sens;
pub mod constant_closure;
#[cfg(feature = "autodiff")]
pub mod constant_closure_autodiff;
pub mod constant_closure_with_adjoint;
pub mod constant_closure_with_sens;
pub mod constant_op;
pub mod init;
pub mod linear_closure;
#[cfg(feature = "autodiff")]
pub mod linear_closure_autodiff;
pub mod linear_closure_with_adjoint;
pub mod linear_op;
pub mod linearise;
pub mod nonlinear_op;
pub mod sdirk;
pub mod stoch;
pub mod unit;

/// A generic operator trait.
///
/// Op is a trait for operators that, given a paramter vector `p`, operates on an input vector `x` to produce an output vector `y`.
/// It defines the number of states (i.e. length of `x`), the number of outputs (i.e. length of `y`), and number of parameters (i.e. length of `p`) of the operator.
/// It also defines the type of the scalar, vector, and matrices used in the operator.
pub trait Op {
    type T: Scalar;
    type V: Vector<T = Self::T, C = Self::C>;
    type M: Matrix<T = Self::T, V = Self::V, C = Self::C>;
    type C: Context;

    /// return the context of the operator
    fn context(&self) -> &Self::C;

    /// Return the number of input states of the operator.
    fn nstates(&self) -> usize;

    /// Return the number of outputs of the operator.
    fn nout(&self) -> usize;

    /// Return the number of parameters of the operator.
    fn nparams(&self) -> usize;

    /// Return statistics about the operator (e.g. how many times it was called, how many times the jacobian was computed, etc.)
    fn statistics(&self) -> OpStatistics {
        OpStatistics::default()
    }
}

/// A wrapper for an operator that parameterises it with a parameter vector.
pub struct ParameterisedOp<'a, C: Op> {
    pub op: &'a C,
    pub p: &'a C::V,
}

impl<'a, C: Op> ParameterisedOp<'a, C> {
    pub fn new(op: &'a C, p: &'a C::V) -> Self {
        Self { op, p }
    }
}

/// trait interface for operators used in the [builder pattern](crate::OdeBuilder)
pub trait BuilderOp: Op {
    fn set_nstates(&mut self, nstates: usize);
    fn set_nparams(&mut self, nparams: usize);
    fn set_nout(&mut self, nout: usize);
    fn calculate_sparsity(&mut self, y0: &Self::V, t0: Self::T, p: &Self::V);
    /// Compute the sparsity of whichever transposed or parameter Jacobians this operator
    /// supports i.e. for the  augmented (sensitivity and adjoint) equations.
    ///
    /// Unlike [`Self::calculate_sparsity`] this leaves the state Jacobian's pattern alone, so it
    /// is safe to call on operators whose state Jacobian is only ever used matrix-free.
    fn calculate_augmented_sparsity(&mut self, _y0: &Self::V, _t0: Self::T, _p: &Self::V) {}
}

impl<C: Op> Op for ParameterisedOp<'_, C> {
    type V = C::V;
    type T = C::T;
    type M = C::M;
    type C = C::C;
    fn nstates(&self) -> usize {
        self.op.nstates()
    }
    fn nout(&self) -> usize {
        self.op.nout()
    }
    fn nparams(&self) -> usize {
        self.op.nparams()
    }
    fn statistics(&self) -> OpStatistics {
        self.op.statistics()
    }
    fn context(&self) -> &Self::C {
        self.op.context()
    }
}

/// Useful statistics about an operator.
#[derive(Default, Clone, Serialize, Debug)]
pub struct OpStatistics {
    /// number of times the operator was called
    pub number_of_calls: usize,
    /// number of times the jacobian-vector product was computed
    pub number_of_jac_muls: usize,
    /// number of times the jacobian matrix was evaluated (SUNDIALS/CVODE `nje`)
    pub number_of_matrix_evals: usize,
    /// number of times the adjoint jacobian-vector product was computed
    pub number_of_jac_adj_muls: usize,
}

impl OpStatistics {
    pub fn new() -> Self {
        Self {
            number_of_jac_muls: 0,
            number_of_calls: 0,
            number_of_matrix_evals: 0,
            number_of_jac_adj_muls: 0,
        }
    }

    pub fn increment_call(&mut self) {
        self.number_of_calls += 1;
    }

    pub fn increment_jac_mul(&mut self) {
        self.number_of_jac_muls += 1;
    }

    pub fn increment_jac_adj_mul(&mut self) {
        self.number_of_jac_adj_muls += 1;
    }

    pub fn increment_matrix(&mut self) {
        self.number_of_matrix_evals += 1;
    }
}

impl<C: Op> Op for &C {
    type T = C::T;
    type V = C::V;
    type M = C::M;
    type C = C::C;
    fn nstates(&self) -> usize {
        C::nstates(*self)
    }
    fn nout(&self) -> usize {
        C::nout(*self)
    }
    fn nparams(&self) -> usize {
        C::nparams(*self)
    }
    fn statistics(&self) -> OpStatistics {
        C::statistics(*self)
    }
    fn context(&self) -> &Self::C {
        C::context(*self)
    }
}

impl<C: Op> Op for &mut C {
    type T = C::T;
    type V = C::V;
    type M = C::M;
    type C = C::C;
    fn nstates(&self) -> usize {
        C::nstates(*self)
    }
    fn nout(&self) -> usize {
        C::nout(*self)
    }
    fn nparams(&self) -> usize {
        C::nparams(*self)
    }
    fn statistics(&self) -> OpStatistics {
        C::statistics(*self)
    }
    fn context(&self) -> &Self::C {
        C::context(*self)
    }
}

impl<C: NonLinearOp> NonLinearOp for &C {
    fn call_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
        C::call_inplace(*self, x, t, y)
    }
    fn time_partial_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
        C::time_partial_inplace(*self, x, t, y)
    }
}

impl<C: NonLinearOpJacobian> NonLinearOpJacobian for &C {
    fn jac_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        C::jac_mul_inplace(*self, x, t, v, y)
    }
    fn jacobian_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        C::jacobian_inplace(*self, x, t, y)
    }
    fn jacobian_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        C::jacobian_sparsity(*self)
    }
}

impl<C: NonLinearOpAdjoint> NonLinearOpAdjoint for &C {
    fn adjoint_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        C::adjoint_inplace(*self, x, t, y)
    }
    fn adjoint_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        C::adjoint_sparsity(*self)
    }
    fn jac_transpose_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        C::jac_transpose_mul_inplace(*self, x, t, v, y)
    }
}

impl<C: NonLinearOpSens> NonLinearOpSens for &C {
    fn sens_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        C::sens_mul_inplace(*self, x, t, v, y)
    }
    fn sens_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        C::sens_inplace(*self, x, t, y)
    }

    fn sens_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        C::sens_sparsity(*self)
    }
}

impl<C: NonLinearOpSensAdjoint> NonLinearOpSensAdjoint for &C {
    fn sens_transpose_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        C::sens_transpose_mul_inplace(*self, x, t, v, y)
    }
    fn sens_adjoint_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        C::sens_adjoint_inplace(*self, x, t, y)
    }
    fn sens_adjoint_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        C::sens_adjoint_sparsity(*self)
    }
}

impl<C: NonLinearOpHessian> NonLinearOpHessian for &C {
    fn hess_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        u1: &Self::V,
        v1: &Self::V,
        u2: &Self::V,
        v2: &Self::V,
        y: &mut Self::V,
    ) {
        C::hess_mul_inplace(*self, x, t, u1, v1, u2, v2, y)
    }
    fn hess_time_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        C::hess_time_mul_inplace(*self, x, t, u, v, y)
    }
    fn time_partial2_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
        C::time_partial2_inplace(*self, x, t, y)
    }
}

impl<C: NonLinearOpHessianAdjoint> NonLinearOpHessianAdjoint for &C {
    fn hess_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        C::hess_transpose_mul_inplace(*self, x, t, lambda, u, v, y)
    }
    fn hess_time_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        y: &mut Self::V,
    ) {
        C::hess_time_transpose_mul_inplace(*self, x, t, lambda, y)
    }
}

impl<C: NonLinearOpSensHessianAdjoint> NonLinearOpSensHessianAdjoint for &C {
    fn sens_hess_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        C::sens_hess_transpose_mul_inplace(*self, x, t, lambda, u, v, y)
    }
    fn sens_hess_time_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        y: &mut Self::V,
    ) {
        C::sens_hess_time_transpose_mul_inplace(*self, x, t, lambda, y)
    }
}

impl<C: LinearOp> LinearOp for &C {
    fn gemv_inplace(&self, x: &Self::V, t: Self::T, beta: Self::T, y: &mut Self::V) {
        C::gemv_inplace(*self, x, t, beta, y)
    }
    fn time_partial_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
        C::time_partial_inplace(*self, x, t, y)
    }
    fn sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        C::sparsity(*self)
    }
    fn matrix_inplace(&self, t: Self::T, y: &mut Self::M) {
        C::matrix_inplace(*self, t, y)
    }
}

impl<C: LinearOpTranspose> LinearOpTranspose for &C {
    fn gemv_transpose_inplace(&self, x: &Self::V, t: Self::T, beta: Self::T, y: &mut Self::V) {
        C::gemv_transpose_inplace(*self, x, t, beta, y)
    }
    fn transpose_inplace(&self, t: Self::T, y: &mut Self::M) {
        C::transpose_inplace(*self, t, y)
    }
    fn transpose_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        C::transpose_sparsity(*self)
    }
}

impl<C: ConstantOp> ConstantOp for &C {
    fn call_inplace(&self, t: Self::T, y: &mut Self::V) {
        C::call_inplace(*self, t, y)
    }
}

impl<C: ConstantOpSens> ConstantOpSens for &C {
    fn sens_mul_inplace(&self, t: Self::T, v: &Self::V, y: &mut Self::V) {
        C::sens_mul_inplace(*self, t, v, y)
    }
    fn sens_inplace(&self, t: Self::T, y: &mut Self::M) {
        C::sens_inplace(*self, t, y)
    }
    fn sens_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        C::sens_sparsity(*self)
    }
}

impl<C: ConstantOpSensAdjoint> ConstantOpSensAdjoint for &C {
    fn sens_transpose_mul_inplace(&self, t: Self::T, v: &Self::V, y: &mut Self::V) {
        C::sens_transpose_mul_inplace(*self, t, v, y)
    }
    fn sens_adjoint_inplace(&self, t: Self::T, y: &mut Self::M) {
        C::sens_adjoint_inplace(*self, t, y)
    }
    fn sens_adjoint_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        C::sens_adjoint_sparsity(*self)
    }
}

impl<C: ConstantOpHessian> ConstantOpHessian for &C {
    fn hess_mul_inplace(&self, t: Self::T, v1: &Self::V, v2: &Self::V, y: &mut Self::V) {
        C::hess_mul_inplace(*self, t, v1, v2, y)
    }
}

impl<C: ConstantOpSensHessianAdjoint> ConstantOpSensHessianAdjoint for &C {
    fn sens_hess_transpose_mul_inplace(
        &self,
        t: Self::T,
        lambda: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        C::sens_hess_transpose_mul_inplace(*self, t, lambda, v, y)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use crate::{
        context::nalgebra::NalgebraContext, matrix::dense_nalgebra_serial::NalgebraMat, ConstantOp,
        ConstantOpSens, ConstantOpSensAdjoint, LinearOp, LinearOpTranspose, NonLinearOp,
        NonLinearOpAdjoint, NonLinearOpJacobian, NonLinearOpSens, NonLinearOpSensAdjoint, Vector,
    };

    use super::{Op, OpStatistics, ParameterisedOp};

    type M = NalgebraMat<f64>;

    struct ForwardingOp {
        ctx: NalgebraContext,
        stats: RefCell<OpStatistics>,
    }

    impl ForwardingOp {
        fn new() -> Self {
            Self {
                ctx: NalgebraContext::default(),
                stats: RefCell::new(OpStatistics::new()),
            }
        }
    }

    impl Op for ForwardingOp {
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
        fn statistics(&self) -> OpStatistics {
            self.stats.borrow().clone()
        }
    }

    impl NonLinearOp for ForwardingOp {
        fn call_inplace(&self, x: &Self::V, _t: Self::T, y: &mut Self::V) {
            self.stats.borrow_mut().increment_call();
            y.copy_from(x);
        }
        fn time_partial_inplace(&self, _x: &Self::V, _t: Self::T, y: &mut Self::V) {
            y.copy_from(&Self::V::from_vec(vec![5.0, -6.0], self.ctx));
        }
    }

    impl NonLinearOpJacobian for ForwardingOp {
        fn jac_mul_inplace(&self, _x: &Self::V, _t: Self::T, v: &Self::V, y: &mut Self::V) {
            self.stats.borrow_mut().increment_jac_mul();
            y.copy_from(v);
        }
    }

    impl NonLinearOpAdjoint for ForwardingOp {
        fn jac_transpose_mul_inplace(
            &self,
            _x: &Self::V,
            _t: Self::T,
            v: &Self::V,
            y: &mut Self::V,
        ) {
            self.stats.borrow_mut().increment_jac_adj_mul();
            y.copy_from(v);
        }
    }

    impl NonLinearOpSens for ForwardingOp {
        fn sens_mul_inplace(&self, _x: &Self::V, _t: Self::T, _v: &Self::V, y: &mut Self::V) {
            y.fill(0.0);
        }
    }

    impl NonLinearOpSensAdjoint for ForwardingOp {
        fn sens_transpose_mul_inplace(
            &self,
            _x: &Self::V,
            _t: Self::T,
            _v: &Self::V,
            y: &mut Self::V,
        ) {
            y.fill(0.0);
        }
    }

    impl LinearOp for ForwardingOp {
        fn gemv_inplace(&self, x: &Self::V, _t: Self::T, beta: Self::T, y: &mut Self::V) {
            self.stats.borrow_mut().increment_call();
            y.axpy(1.0, x, beta);
        }
    }

    impl LinearOpTranspose for ForwardingOp {
        fn gemv_transpose_inplace(&self, x: &Self::V, _t: Self::T, beta: Self::T, y: &mut Self::V) {
            self.stats.borrow_mut().increment_jac_adj_mul();
            y.axpy(1.0, x, beta);
        }
    }

    impl ConstantOp for ForwardingOp {
        fn call_inplace(&self, _t: Self::T, y: &mut Self::V) {
            self.stats.borrow_mut().increment_call();
            y.copy_from(&Self::V::from_vec(vec![1.0, 2.0], self.ctx));
        }
    }

    impl ConstantOpSens for ForwardingOp {
        fn sens_mul_inplace(&self, _t: Self::T, _v: &Self::V, y: &mut Self::V) {
            y.fill(0.0);
        }
    }

    impl ConstantOpSensAdjoint for ForwardingOp {
        fn sens_transpose_mul_inplace(&self, _t: Self::T, _v: &Self::V, y: &mut Self::V) {
            y.fill(0.0);
        }
    }

    #[test]
    fn op_statistics_increment_methods_update_counters() {
        let mut stats = OpStatistics::new();
        stats.increment_call();
        stats.increment_jac_mul();
        stats.increment_jac_adj_mul();
        stats.increment_matrix();
        assert_eq!(stats.number_of_calls, 1);
        assert_eq!(stats.number_of_jac_muls, 1);
        assert_eq!(stats.number_of_jac_adj_muls, 1);
        assert_eq!(stats.number_of_matrix_evals, 1);
    }

    #[test]
    fn parameterised_op_and_reference_forwarding_delegate_to_inner_operator() {
        let op = ForwardingOp::new();
        let p = crate::NalgebraVec::from_vec(vec![1.0, 2.0], NalgebraContext::default());
        let pop = ParameterisedOp::new(&op, &p);
        assert_eq!(pop.nstates(), 2);
        assert_eq!(pop.nout(), 2);
        assert_eq!(pop.nparams(), 2);

        let x = crate::NalgebraVec::from_vec(vec![3.0, 4.0], NalgebraContext::default());
        let mut y = crate::NalgebraVec::zeros(2, NalgebraContext::default());
        NonLinearOp::call_inplace(&&op, &x, 0.0, &mut y);
        y.assert_eq_st(&x, 1e-12);

        // the override must pass through the &C wrapper, not fall back to finite differences
        let expected_dt = crate::NalgebraVec::from_vec(vec![5.0, -6.0], NalgebraContext::default());
        NonLinearOp::time_partial_inplace(&&op, &x, 0.0, &mut y);
        y.assert_eq_st(&expected_dt, 1e-12);
        NonLinearOp::time_partial(&&op, &x, 0.0).assert_eq_st(&expected_dt, 1e-12);
        NonLinearOp::time_partial(&op, &x, 0.0).assert_eq_st(&expected_dt, 1e-12);

        op.jac_mul_inplace(&x, 0.0, &x, &mut y);
        y.assert_eq_st(&x, 1e-12);

        op.jac_transpose_mul_inplace(&x, 0.0, &x, &mut y);
        y.assert_eq_st(&x, 1e-12);

        NonLinearOpSens::sens_mul_inplace(&&op, &x, 0.0, &x, &mut y);
        y.assert_eq_st(
            &crate::NalgebraVec::zeros(2, NalgebraContext::default()),
            1e-12,
        );

        NonLinearOpSensAdjoint::sens_transpose_mul_inplace(&&op, &x, 0.0, &x, &mut y);
        y.assert_eq_st(
            &crate::NalgebraVec::zeros(2, NalgebraContext::default()),
            1e-12,
        );

        op.gemv_inplace(&x, 0.0, 0.0, &mut y);
        y.assert_eq_st(&x, 1e-12);

        op.gemv_transpose_inplace(&x, 0.0, 0.0, &mut y);
        y.assert_eq_st(&x, 1e-12);

        let mut y_const = crate::NalgebraVec::zeros(2, NalgebraContext::default());
        <&ForwardingOp as ConstantOp>::call_inplace(&&op, 0.0, &mut y_const);
        y_const.assert_eq_st(
            &crate::NalgebraVec::from_vec(vec![1.0, 2.0], NalgebraContext::default()),
            1e-12,
        );

        let op_ref_stats = pop.statistics();
        assert!(op_ref_stats.number_of_calls >= 1);

        let op_mut = ForwardingOp::new();
        assert_eq!(op_mut.nstates(), 2);
        assert_eq!(op_mut.nout(), 2);
        assert_eq!(op_mut.nparams(), 2);
    }
}
