use crate::{matrix::sparsity::MatrixSparsityRef, Context, IndexType, Matrix, Scalar, Vector};

/// A linear operator `A` for use with the [crate::LinearSolver] trait.
///
/// This is a minimal, time-unaware description of a linear operator: it can
/// report its shape and context, materialise itself as a matrix, and optionally
/// provide a sparsity pattern. It is deliberately decoupled from the richer,
/// time-aware operator traits in the `diffsol` crate.
///
/// A solver for `Ax = b` uses [Self::sparsity] to set up the matrix storage and
/// [Self::matrix_inplace] to populate the matrix `A` prior to factorisation.
pub trait LinearOp {
    type T: Scalar;
    type V: Vector<T = Self::T, C = Self::C>;
    type M: Matrix<T = Self::T, V = Self::V, C = Self::C>;
    type C: Context;

    /// Number of rows of the operator (i.e. length of the output vector `y`).
    fn nrows(&self) -> IndexType;

    /// Number of columns of the operator (i.e. length of the input vector `x`).
    fn ncols(&self) -> IndexType;

    /// The context associated with this operator.
    fn context(&self) -> &Self::C;

    /// Compute the matrix representation of the operator `A` and store it in `y`.
    ///
    /// `y` is assumed to have been initialised with the sparsity pattern
    /// returned by [Self::sparsity].
    fn matrix_inplace(&self, y: &mut Self::M);

    /// The sparsity pattern of the operator's matrix, or `None` if dense.
    fn sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        None
    }
}

/// A [LinearOp] for a fixed matrix `A`, so that a linear solver can factorise a matrix that is
/// already assembled (see [crate::LinearSolver::set_matrix]).
pub struct MatrixLinearOp<'a, M: Matrix>(pub &'a M);

impl<M: Matrix> LinearOp for MatrixLinearOp<'_, M> {
    type T = M::T;
    type V = M::V;
    type M = M;
    type C = M::C;

    fn nrows(&self) -> IndexType {
        self.0.nrows()
    }

    fn ncols(&self) -> IndexType {
        self.0.ncols()
    }

    fn context(&self) -> &Self::C {
        self.0.context()
    }

    fn matrix_inplace(&self, y: &mut Self::M) {
        y.copy_from(self.0);
    }

    fn sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.sparsity().map(|s| s.to_owned())
    }
}
