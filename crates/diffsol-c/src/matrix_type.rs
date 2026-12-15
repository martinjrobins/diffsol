// Matrix type Python enum

use diffsol::{FaerScalar, Matrix, NalgebraScalar};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Enumerates the possible matrix types for diffsol
///
/// :attr nalgebra_dense: dense matrix using nalgebra crate (<https://nalgebra.rs/>)
/// :attr faer_dense: dense matrix using faer crate (<https://faer.veganb.tw/>)
/// :attr faer_sparse: sparse matrix using faer crate (<https://faer.veganb.tw/>)
/// :attr cuda_dense: dense matrix in CUDA device memory (needs the `cuda` feature)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MatrixType {
    NalgebraDense,
    FaerDense,
    FaerSparse,
    /// A dense matrix on the CUDA device `device`.
    CudaDense {
        device: usize,
    },
}

/// The runtime [MatrixType] of a diffsol matrix type.
pub(crate) trait MatrixKind: Matrix {
    /// The matrix type of a matrix with the context `ctx`.
    fn matrix_type(ctx: &Self::C) -> MatrixType;
}

impl<T: NalgebraScalar> MatrixKind for diffsol::NalgebraMat<T> {
    fn matrix_type(_: &Self::C) -> MatrixType {
        MatrixType::NalgebraDense
    }
}

impl<T: FaerScalar> MatrixKind for diffsol::FaerMat<T> {
    fn matrix_type(_: &Self::C) -> MatrixType {
        MatrixType::FaerDense
    }
}

impl<T: FaerScalar> MatrixKind for diffsol::FaerSparseMat<T> {
    fn matrix_type(_: &Self::C) -> MatrixType {
        MatrixType::FaerSparse
    }
}

#[cfg(feature = "cuda")]
impl<T: diffsol::ScalarCuda> MatrixKind for diffsol::CudaMat<T> {
    fn matrix_type(ctx: &Self::C) -> MatrixType {
        MatrixType::CudaDense {
            device: ctx.ordinal(),
        }
    }
}

impl MatrixType {
    pub(crate) fn get_name(&self) -> &str {
        match self {
            MatrixType::NalgebraDense => "nalgebra_dense",
            MatrixType::FaerDense => "faer_dense",
            MatrixType::FaerSparse => "faer_sparse",
            MatrixType::CudaDense { .. } => "cuda_dense",
        }
    }
}
