use std::{cell::UnsafeCell, rc::Rc};

#[cfg(target_pointer_width = "32")]
use suitesparse_sys::{
    klu_analyze, klu_common, klu_defaults, klu_factor, klu_free_numeric, klu_free_symbolic,
    klu_numeric, klu_solve, klu_symbolic, klu_tsolve,
};

#[cfg(target_pointer_width = "32")]
type KluIndextype = i32;

#[cfg(target_pointer_width = "64")]
use suitesparse_sys::{
    klu_l_analyze as klu_analyze, klu_l_common as klu_common, klu_l_defaults as klu_defaults,
    klu_l_factor as klu_factor, klu_l_free_numeric as klu_free_numeric,
    klu_l_free_symbolic as klu_free_symbolic, klu_l_numeric as klu_numeric,
    klu_l_solve as klu_solve, klu_l_symbolic as klu_symbolic, klu_l_tsolve as klu_tsolve,
};

#[cfg(target_pointer_width = "64")]
type KluIndextype = i64;

use crate::context::broadcast_batch;
use crate::{
    error::LaError, linear_solver::LinearSolver, linear_solver_error, vector::Vector, Context,
    FaerSparseMat, FaerVec, LinearOp, Matrix,
};

trait MatrixKLU: Matrix<T = f64> {
    fn column_pointers(&self) -> *const KluIndextype;
    fn row_indices(&self) -> *const KluIndextype;
    fn values_ptr(&mut self, batch: usize) -> *mut f64;
    fn nbatches(&self) -> usize;
}

impl MatrixKLU for FaerSparseMat<f64> {
    fn column_pointers(&self) -> *const KluIndextype {
        self.data[0].symbolic().col_ptr().as_ptr() as *const KluIndextype
    }

    fn row_indices(&self) -> *const KluIndextype {
        self.data[0].symbolic().row_idx().as_ptr() as *const KluIndextype
    }

    fn values_ptr(&mut self, batch: usize) -> *mut f64 {
        self.data[batch].val_mut().as_mut_ptr()
    }

    fn nbatches(&self) -> usize {
        self.data.len()
    }
}

trait VectorKLU: Vector {
    fn values_mut_ptr(&mut self, batch: usize) -> *mut f64;
}

impl VectorKLU for FaerVec<f64> {
    fn values_mut_ptr(&mut self, batch: usize) -> *mut f64 {
        self.data.col_as_slice_mut(batch).as_mut_ptr()
    }
}

struct KluSymbolic {
    inner: *mut klu_symbolic,
    common: KluCommon,
}

impl KluSymbolic {
    fn try_from_matrix(mat: &impl MatrixKLU, common: KluCommon) -> Result<Self, LaError> {
        let n = mat.nrows() as i64;
        // SAFETY: the column pointers and row indices are the CSC arrays of `mat`, which has `n`
        // columns. KLU only reads them during the call, and `common` is a valid `klu_common`
        let inner = unsafe {
            klu_analyze(
                n,
                mat.column_pointers() as *mut KluIndextype,
                mat.row_indices() as *mut KluIndextype,
                common.as_ptr(),
            )
        };
        if inner.is_null() {
            return Err(linear_solver_error!(KluFailedToAnalyze));
        };
        Ok(Self { inner, common })
    }
}

impl Drop for KluSymbolic {
    fn drop(&mut self) {
        // SAFETY: `inner` came from `klu_analyze` with `common`, and is freed only here
        unsafe {
            klu_free_symbolic(&mut self.inner, self.common.as_ptr());
        }
    }
}

struct KluNumeric {
    inner: *mut klu_numeric,
    common: KluCommon,
}

impl KluNumeric {
    fn try_from_raw(
        symbolic: &mut KluSymbolic,
        col_ptrs: *mut KluIndextype,
        row_indices: *mut KluIndextype,
        values: *mut f64,
    ) -> Result<Self, LaError> {
        // SAFETY: the caller gives the CSC arrays of the matrix that `symbolic` analyzed. KLU only
        // reads them during the call, and `symbolic.common` is a valid `klu_common`
        let inner = unsafe {
            klu_factor(
                col_ptrs,
                row_indices,
                values,
                symbolic.inner,
                symbolic.common.as_ptr(),
            )
        };
        if inner.is_null() {
            return Err(linear_solver_error!(KluFailedToFactorize));
        };
        Ok(Self {
            inner,
            common: symbolic.common.clone(),
        })
    }
}

impl Drop for KluNumeric {
    fn drop(&mut self) {
        // SAFETY: `inner` came from `klu_factor` with `common`, and is freed only here
        unsafe {
            klu_free_numeric(&mut self.inner, self.common.as_ptr());
        }
    }
}

/// The settings of KLU. The factors share them with the solver, because they need them to be freed,
/// and the address does not change when the solver moves.
#[derive(Clone)]
struct KluCommon(Rc<UnsafeCell<klu_common>>);

impl Default for KluCommon {
    fn default() -> Self {
        let mut inner = klu_common::default();
        // SAFETY: `inner` is a valid, writable `klu_common`
        unsafe { klu_defaults(&mut inner) };
        Self(Rc::new(UnsafeCell::new(inner)))
    }
}

impl KluCommon {
    /// Only KLU reads and writes the settings, during a call, so there are no references to them.
    fn as_ptr(&self) -> *mut klu_common {
        self.0.get()
    }
}

pub struct KLU<M>
where
    M: Matrix,
{
    klu_common: KluCommon,
    klu_symbolic: Option<KluSymbolic>,
    klu_numeric: Vec<KluNumeric>,
    matrix: Option<M>,
}

impl<M> Default for KLU<M>
where
    M: Matrix,
{
    fn default() -> Self {
        Self {
            klu_common: KluCommon::default(),
            klu_numeric: Vec::new(),
            klu_symbolic: None,
            matrix: None,
        }
    }
}

impl<M> LinearSolver<M> for KLU<M>
where
    M: MatrixKLU,
    M::V: VectorKLU,
{
    fn set_linearisation<C: LinearOp<T = M::T, V = M::V, M = M, C = M::C>>(
        &mut self,
        op: &C,
    ) -> Result<(), LaError> {
        // drop the old factors first, so that after an error a solve does not use them
        self.klu_numeric.clear();
        let matrix = self.matrix.as_mut().expect("Matrix not set");
        op.matrix_inplace(matrix);
        // `set_sparsity` stores no symbolic factors if the analysis failed
        let Some(symbolic) = self.klu_symbolic.as_mut() else {
            return Err(linear_solver_error!(KluFailedToAnalyze));
        };
        let col_ptrs = matrix.column_pointers() as *mut KluIndextype;
        let row_indices = matrix.row_indices() as *mut KluIndextype;
        for batch in 0..matrix.nbatches() {
            match KluNumeric::try_from_raw(
                symbolic,
                col_ptrs,
                row_indices,
                matrix.values_ptr(batch),
            ) {
                Ok(numeric) => self.klu_numeric.push(numeric),
                Err(e) => {
                    // keep no partial factors: a solve would broadcast them over all batches
                    self.klu_numeric.clear();
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    fn solve_in_place(&self, x: &mut M::V) -> Result<(), LaError> {
        self.solve_impl(x, false)
    }

    fn solve_transpose_in_place(&self, x: &mut M::V) -> Result<(), LaError> {
        self.solve_impl(x, true)
    }

    fn set_sparsity<C: LinearOp<T = M::T, V = M::V, M = M, C = M::C>>(&mut self, op: &C) {
        let ncols = op.ncols();
        let nrows = op.nrows();
        let matrix = C::M::new_from_sparsity(nrows, ncols, op.sparsity(), op.context().clone());
        // the old factors belong to the old symbolic object, so never use them with the new one
        self.klu_numeric.clear();
        self.klu_symbolic = KluSymbolic::try_from_matrix(&matrix, self.klu_common.clone()).ok();
        self.matrix = Some(matrix);
    }
}

impl<M> KLU<M>
where
    M: Matrix,
{
    fn solve_impl(&self, x: &mut M::V, transpose: bool) -> Result<(), LaError>
    where
        M: MatrixKLU,
        M::V: VectorKLU,
    {
        if self.klu_numeric.is_empty() {
            return Err(linear_solver_error!(LuNotInitialized));
        }
        let klu_symbolic = self.klu_symbolic.as_ref().unwrap();
        let n = self.matrix.as_ref().unwrap().nrows() as KluIndextype;
        let x_nbatch = x.context().nbatch();
        let nlu = self.klu_numeric.len();
        x.context().assert_broadcastable_into(nlu, "klu_solve");
        let solve = if transpose { klu_tsolve } else { klu_solve };
        for batch in 0..x_nbatch {
            // SAFETY: the symbolic and numeric objects are valid factorizations of the `n` by `n`
            // matrix, and `x.values_mut_ptr(batch)` points to the `n` values of lane `batch` of
            // `x`, which is mutably borrowed during the call
            unsafe {
                solve(
                    klu_symbolic.inner,
                    self.klu_numeric[broadcast_batch(batch, nlu, x_nbatch)].inner,
                    n,
                    1,
                    x.values_mut_ptr(batch),
                    self.klu_common.as_ptr(),
                )
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FaerSparseMat, LinearSolver, Vector};

    #[test]
    fn test_klu_identity() {
        let mut s = KLU::<FaerSparseMat<f64>>::default();
        let op = crate::linear_solver::tests::diagonal_op::<FaerSparseMat<f64>>(2.0);
        s.set_sparsity(&op);
        s.set_linearisation(&op).unwrap();
        let b = FaerVec::from_vec(vec![2.0, 4.0], Default::default());
        let x = s.solve(&b).unwrap();
        x.assert_eq_eps(
            &FaerVec::from_vec(vec![1.0, 2.0], Default::default()),
            100.0,
        );
    }

    #[test]
    fn test_singular_klu() {
        crate::linear_solver::tests::test_singular_lu_solve::<
            FaerSparseMat<f64>,
            KLU<FaerSparseMat<f64>>,
        >(Default::default());
    }

    #[test]
    fn test_transpose_klu() {
        crate::linear_solver::tests::test_transpose_lu_solve::<
            FaerSparseMat<f64>,
            KLU<FaerSparseMat<f64>>,
        >(crate::FaerContext::with_nbatch(2));
    }

    #[test]
    fn test_grouped_klu() {
        crate::linear_solver::tests::test_grouped_lu_solve::<
            FaerSparseMat<f64>,
            KLU<FaerSparseMat<f64>>,
        >(crate::FaerContext::with_nbatch(2));
    }

    #[test]
    #[should_panic(expected = "incompatible nbatch")]
    fn test_narrow_state_klu() {
        crate::linear_solver::tests::test_narrow_state_lu_solve::<
            FaerSparseMat<f64>,
            KLU<FaerSparseMat<f64>>,
        >(crate::FaerContext::with_nbatch(2));
    }
}
