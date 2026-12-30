//! DiffSL equations: the [OdeWrapper] constructors, the solver factories, and the
//! [SolveEqn] impls for each code generation backend.

#[cfg(feature = "diffsl-external-dynamic")]
use std::path::PathBuf;

#[cfg(any(feature = "external", feature = "diffsl-external-dynamic"))]
use diffsol::DiffSlHostBackend;
use diffsol::{
    error::DiffsolError, matrix::Matrix, DefaultDenseMatrix, DiffSl, DiffSlBackend, DiffSlEmit,
    DiffSlLoad, ObjectModule, Vector,
};
#[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
use diffsol::{DiffSlCompile, DiffSlCompileOptions, OdeBuilder};

use crate::error::{unsupported, DiffsolRtError};
#[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
use crate::jit::JitBackendType;
use crate::linear_solver_type::LinearSolverType;
use crate::matrix_type::MatrixType;
use crate::ode::OdeWrapper;
use crate::ode_callbacks::batch_context;
use crate::ode_solver_type::OdeSolverType;
#[cfg(feature = "external")]
use crate::scalar_type::ExternalScalar;
use crate::scalar_type::{Scalar, ScalarType};
use crate::solve::{GenericSolve, Solve};
use crate::solve_eqn::{EqnRequirement, SolveEqn};

/// A [`GenericSolve`] over DiffSL equations compiled with the code generation backend `CG`.
pub(crate) type DiffSlSolve<M, CG> = GenericSolve<M, DiffSl<M, CG>>;

impl OdeWrapper {
    /// Construct an ODE solver backed by externally-provided DiffSL symbols.
    #[cfg(feature = "external")]
    pub fn new_external(
        rhs_state_deps: Vec<(usize, usize)>,
        rhs_input_deps: Vec<(usize, usize)>,
        mass_state_deps: Vec<(usize, usize)>,
        scalar_type: ScalarType,
        matrix_type: MatrixType,
        linear_solver: LinearSolverType,
        ode_solver: OdeSolverType,
    ) -> Result<Self, DiffsolRtError> {
        let solve = solve_factory_external(
            rhs_state_deps,
            rhs_input_deps,
            mass_state_deps,
            matrix_type,
            scalar_type,
        )?;
        Self::build(
            String::new(),
            scalar_type,
            solve,
            None,
            linear_solver,
            ode_solver,
        )
    }

    /// Construct an ODE solver backed by DiffSL symbols loaded from a dynamic library.
    #[cfg(feature = "diffsl-external-dynamic")]
    #[allow(clippy::too_many_arguments)]
    pub fn new_external_dynamic(
        path: impl Into<std::path::PathBuf>,
        rhs_state_deps: Vec<(usize, usize)>,
        rhs_input_deps: Vec<(usize, usize)>,
        mass_state_deps: Vec<(usize, usize)>,
        scalar_type: ScalarType,
        matrix_type: MatrixType,
        linear_solver: LinearSolverType,
        ode_solver: OdeSolverType,
    ) -> Result<Self, DiffsolRtError> {
        let solve = solve_factory_external_dynamic(
            path.into(),
            rhs_state_deps,
            rhs_input_deps,
            mass_state_deps,
            matrix_type,
            scalar_type,
        )?;
        Self::build(
            String::new(),
            scalar_type,
            solve,
            None,
            linear_solver,
            ode_solver,
        )
    }

    /// Construct an ODE solver by JIT-compiling DiffSL code immediately.
    ///
    /// With `second_order`, the second derivatives are also compiled, for
    /// [Self::solve_fwd_sens2], [Self::solve_adjoint2_fwd], [Self::solve_continuous_adjoint2] and
    /// [Self::solve_vjp2_fwd].
    /// This makes the compilation slower, and only the LLVM backend supports it.
    ///
    /// The solver integrates `nbatch` lanes (independent copies of the system, each with its own
    /// parameters and state) together. `nbatch` must be at least 1. If it is more than 1, all
    /// lanes must stop at the same times: the `stop` tensor of the code cannot depend on the
    /// state, and the parameters that it depends on must be the same in every lane. The `reset`
    /// tensor can be different in each lane.
    ///
    /// With [MatrixType::CudaDense], which needs the LLVM backend and the `cuda` feature, the
    /// model also runs on the GPU.
    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    #[allow(clippy::too_many_arguments)]
    pub fn new_jit(
        code: &str,
        jit_backend: JitBackendType,
        scalar_type: ScalarType,
        matrix_type: MatrixType,
        linear_solver: LinearSolverType,
        ode_solver: OdeSolverType,
        second_order: bool,
        nbatch: usize,
    ) -> Result<Self, DiffsolRtError> {
        let solve = solve_factory_jit(
            code,
            jit_backend,
            matrix_type,
            scalar_type,
            second_order,
            nbatch,
        )?;
        Self::build(
            code.to_owned(),
            scalar_type,
            solve,
            Some(jit_backend),
            linear_solver,
            ode_solver,
        )
    }
}

/// Evaluate `$solve` with the type `$m` set to the matrix type for the runtime values
/// `$matrix_type` and `$scalar_type`, and box the result as a [Solve].
macro_rules! solve_for_matrix_type {
    // also with the CUDA matrix type, and with `$ctx` set to the context with `$nbatch` lanes
    ($matrix_type:expr, $scalar_type:expr, $nbatch:expr, |$m:ident, $ctx:ident| $solve:expr) => {
        match ($matrix_type, $scalar_type) {
            #[cfg(feature = "cuda")]
            (MatrixType::CudaDense { device }, scalar_type) => {
                let $ctx = crate::ode_callbacks::cuda_context(device, $nbatch)?;
                match scalar_type {
                    ScalarType::F32 => {
                        type $m = diffsol::CudaMat<f32>;
                        Ok(Box::new($solve) as Box<dyn Solve>)
                    }
                    ScalarType::F64 => {
                        type $m = diffsol::CudaMat<f64>;
                        Ok(Box::new($solve) as Box<dyn Solve>)
                    }
                }
            }
            (matrix_type, scalar_type) => solve_for_matrix_type!(matrix_type, scalar_type, |$m| {
                let $ctx = batch_context($nbatch)?;
                $solve
            }),
        }
    };
    ($matrix_type:expr, $scalar_type:expr, |$m:ident| $solve:expr) => {
        solve_for_matrix_type!(@arms $matrix_type, $scalar_type, $m, $solve, {
            NalgebraDense, F32 => diffsol::NalgebraMat<f32>;
            NalgebraDense, F64 => diffsol::NalgebraMat<f64>;
            FaerDense, F32 => diffsol::FaerMat<f32>;
            FaerDense, F64 => diffsol::FaerMat<f64>;
            FaerSparse, F32 => diffsol::FaerSparseMat<f32>;
            FaerSparse, F64 => diffsol::FaerSparseMat<f64>;
        })
    };
    (@arms $matrix_type:expr, $scalar_type:expr, $m:ident, $solve:expr, {
        $($matrix:ident, $scalar:ident => $ty:ty;)*
    }) => {
        match ($matrix_type, $scalar_type) {
            $((MatrixType::$matrix, ScalarType::$scalar) => {
                type $m = $ty;
                Ok(Box::new($solve) as Box<dyn Solve>)
            })*
            (MatrixType::CudaDense { .. }, _) => unsupported(CUDA_UNSUPPORTED),
        }
    };
}

// Public factory method for generating an instance based on matrix type
#[cfg(feature = "external")]
pub(crate) fn solve_factory_external(
    rhs_state_deps: Vec<(usize, usize)>,
    rhs_input_deps: Vec<(usize, usize)>,
    mass_state_deps: Vec<(usize, usize)>,
    matrix_type: MatrixType,
    scalar_type: ScalarType,
) -> Result<Box<dyn Solve>, DiffsolRtError> {
    // the C ABI only carries the rhs and mass patterns; the out, reset and stop operators' are
    // left empty, which is the same "no non-zeros" contract the other lists already use
    let deps = diffsol::DiffSlDeps {
        rhs_state: rhs_state_deps,
        rhs_input: rhs_input_deps,
        mass_state: mass_state_deps,
        ..Default::default()
    };
    let solve: Box<dyn Solve> = match matrix_type {
        MatrixType::NalgebraDense => match scalar_type {
            #[cfg(feature = "diffsl-external-f32")]
            ScalarType::F32 => Box::new(DiffSlSolve::<
                diffsol::NalgebraMat<f32>,
                diffsl::ExternalModule<f32>,
            >::from_external(deps, false)?),
            #[cfg(feature = "diffsl-external-f64")]
            ScalarType::F64 => Box::new(DiffSlSolve::<
                diffsol::NalgebraMat<f64>,
                diffsl::ExternalModule<f64>,
            >::from_external(deps, false)?),
            _ => return unsupported("Unsupported scalar type for NalgebraDense"),
        },
        MatrixType::FaerDense => match scalar_type {
            #[cfg(feature = "diffsl-external-f32")]
            ScalarType::F32 => Box::new(DiffSlSolve::<
                diffsol::FaerMat<f32>,
                diffsl::ExternalModule<f32>,
            >::from_external(deps, false)?),
            #[cfg(feature = "diffsl-external-f64")]
            ScalarType::F64 => Box::new(DiffSlSolve::<
                diffsol::FaerMat<f64>,
                diffsl::ExternalModule<f64>,
            >::from_external(deps, false)?),
            _ => return unsupported("Unsupported scalar type for FaerDense"),
        },
        MatrixType::FaerSparse => match scalar_type {
            #[cfg(feature = "diffsl-external-f32")]
            ScalarType::F32 => Box::new(DiffSlSolve::<
                diffsol::FaerSparseMat<f32>,
                diffsl::ExternalModule<f32>,
            >::from_external(deps, false)?),
            #[cfg(feature = "diffsl-external-f64")]
            ScalarType::F64 => Box::new(DiffSlSolve::<
                diffsol::FaerSparseMat<f64>,
                diffsl::ExternalModule<f64>,
            >::from_external(deps, false)?),
            _ => return unsupported("Unsupported scalar type for FaerSparse"),
        },
        MatrixType::CudaDense { .. } => return unsupported(CUDA_UNSUPPORTED),
    };
    Ok(solve)
}

#[cfg(feature = "diffsl-external-dynamic")]
pub(crate) fn solve_factory_external_dynamic(
    path: PathBuf,
    rhs_state_deps: Vec<(usize, usize)>,
    rhs_input_deps: Vec<(usize, usize)>,
    mass_state_deps: Vec<(usize, usize)>,
    matrix_type: MatrixType,
    scalar_type: ScalarType,
) -> Result<Box<dyn Solve>, DiffsolRtError> {
    // see `solve_factory_external`: the C ABI carries only the rhs and mass patterns
    let deps = diffsol::DiffSlDeps {
        rhs_state: rhs_state_deps,
        rhs_input: rhs_input_deps,
        mass_state: mass_state_deps,
        ..Default::default()
    };
    solve_for_matrix_type!(matrix_type, scalar_type, |M| {
        type Module = diffsl::ExternalDynModule<<M as diffsol::MatrixCommon>::T>;
        DiffSlSolve::<M, Module>::from_external_dynamic(path, deps, false)?
    })
}

#[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
pub(crate) fn solve_factory_jit(
    code: &str,
    jit_backend: JitBackendType,
    matrix_type: MatrixType,
    scalar_type: ScalarType,
    second_order: bool,
    nbatch: usize,
) -> Result<Box<dyn Solve>, DiffsolRtError> {
    match jit_backend {
        #[cfg(feature = "diffsl-cranelift")]
        JitBackendType::Cranelift if second_order => unsupported(
            "`second_order` is not supported by the Cranelift backend, please use the LLVM backend",
        ),
        #[cfg(feature = "diffsl-cranelift")]
        JitBackendType::Cranelift => solve_for_matrix_type!(matrix_type, scalar_type, |M| {
            DiffSlSolve::<M, diffsol::CraneliftJitModule>::compile(
                code,
                second_order,
                batch_context(nbatch)?,
            )?
        }),
        #[cfg(feature = "diffsl-llvm")]
        JitBackendType::Llvm => {
            solve_for_matrix_type!(matrix_type, scalar_type, nbatch, |M, ctx| {
                DiffSlSolve::<M, diffsol::LlvmModule>::compile(code, second_order, ctx)?
            })
        }
    }
}

#[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
impl<M, CG> DiffSlSolve<M, CG>
where
    M: Matrix<T: Scalar>,
    M::V: Vector + DefaultDenseMatrix,
    CG: DiffSlCompile<M::V>,
    DiffSl<M, CG>: SolveEqn,
{
    fn compile(code: &str, second_order: bool, ctx: M::C) -> Result<Self, DiffsolRtError> {
        let options = DiffSlCompileOptions {
            second_order,
            ..Default::default()
        };
        let problem = OdeBuilder::<M>::new()
            .context(ctx)
            .diffsl_options(options)
            .build_from_diffsl::<CG>(code)?;
        problem.eqn.check_stop_lanes()?;
        Ok(GenericSolve { problem })
    }
}

pub(crate) fn solve_factory_from_serialized_diffsl(
    serialized_diffsl: &[u8],
    matrix_type: MatrixType,
    scalar_type: ScalarType,
    nbatch: usize,
) -> Result<Box<dyn Solve>, DiffsolRtError> {
    solve_for_matrix_type!(matrix_type, scalar_type, nbatch, |M, ctx| {
        DiffSlSolve::<M, ObjectModule>::from_serialized_diffsl(serialized_diffsl, ctx)?
    })
}

#[cfg(feature = "external")]
impl<M> DiffSlSolve<M, diffsl::ExternalModule<M::T>>
where
    M: Matrix<T: ExternalScalar>,
    M::V: Vector + DefaultDenseMatrix,
    diffsl::ExternalModule<M::T>: DiffSlHostBackend<M::V>,
{
    pub fn from_external(
        deps: diffsol::DiffSlDeps,
        include_sensitivities: bool,
    ) -> Result<Self, DiffsolRtError> {
        let eqn = DiffSl::<M, diffsl::ExternalModule<M::T>>::from_external(
            M::C::default(),
            deps,
            include_sensitivities,
        )?;
        Self::from_eqn(eqn)
    }
}

#[cfg(feature = "diffsl-external-dynamic")]
impl<M> DiffSlSolve<M, diffsl::ExternalDynModule<M::T>>
where
    M: Matrix<T: Scalar>,
    M::V: Vector + DefaultDenseMatrix,
    diffsl::ExternalDynModule<M::T>: DiffSlHostBackend<M::V>,
{
    pub fn from_external_dynamic(
        path: impl Into<PathBuf>,
        deps: diffsol::DiffSlDeps,
        include_sensitivities: bool,
    ) -> Result<Self, DiffsolRtError> {
        let eqn = DiffSl::<M, diffsl::ExternalDynModule<M::T>>::from_external_dynamic(
            path,
            M::C::default(),
            deps,
            include_sensitivities,
        )?;
        Self::from_eqn(eqn)
    }
}

impl<M> DiffSlSolve<M, ObjectModule>
where
    M: Matrix<T: Scalar>,
    M::V: Vector + DefaultDenseMatrix,
    ObjectModule: DiffSlLoad<M::V> + DiffSlEmit<M::V>,
{
    pub fn from_serialized_diffsl(
        serialized_diffsl: &[u8],
        ctx: M::C,
    ) -> Result<Self, DiffsolRtError> {
        let mut deserializer = serde_json::Deserializer::from_slice(serialized_diffsl);
        let eqn = DiffSl::<M, ObjectModule>::deserialize_with_context(&mut deserializer, ctx)
            .map_err(|e| DiffsolRtError::from(DiffsolError::Other(e.to_string())))?;
        Self::from_eqn(eqn)
    }
}

fn serialize_json<T: serde::Serialize>(eqn: &T) -> Result<Vec<u8>, DiffsolRtError> {
    serde_json::to_vec(eqn).map_err(|e| DiffsolRtError::from(DiffsolError::Other(e.to_string())))
}

/// The message for DiffSL equations with no second derivatives.
const NO_SECOND_ORDER: &str =
    "Second-order sensitivities and adjoints are only supported for DiffSL equations that the LLVM backend compiled with `second_order`";

/// The requirement check of DiffSL equations, which is the same for each backend.
/// `second_order` is whether the equations have the second derivatives.
fn check_diffsl_requirement(
    requirement: EqnRequirement,
    second_order: bool,
) -> Result<(), DiffsolRtError> {
    // sensitivity analysis of DiffSL equations is not supported on Windows
    let needs_sens = !matches!(requirement, EqnRequirement::Solve(_));
    if needs_sens && cfg!(target_os = "windows") {
        return Err(DiffsolError::Other(
            "Sensitivity analysis is not supported on Windows, please use a linux or macOS system."
                .to_string(),
        )
        .into());
    }
    let needs_second_order = matches!(
        requirement,
        EqnRequirement::FwdSens2 | EqnRequirement::Adjoint2 { .. } | EqnRequirement::Vjp2(_)
    );
    if needs_second_order && !second_order {
        return unsupported(NO_SECOND_ORDER);
    }
    Ok(())
}

/// Implement [`SolveEqn`] for `DiffSl<M, $cg>`, where the scalar type of `M` satisfies
/// `$scalar`. The serialization depends on the backend `$cg`, so each backend gives its own
/// `serialized` body, with `$eqn` the equations.
macro_rules! impl_solve_eqn_for_diffsl {
    ($cg:ty: $backend:ident, $scalar:path, |$eqn:ident| $serialized:expr) => {
        impl<M> SolveEqn for DiffSl<M, $cg>
        where
            M: Matrix<T: $scalar>,
            M::V: Vector + DefaultDenseMatrix,
            $cg: $backend<M::V>,
        {
            fn serialized(&self) -> Result<Vec<u8>, DiffsolRtError> {
                let $eqn = self;
                $serialized
            }

            fn check_requirement(&self, requirement: EqnRequirement) -> Result<(), DiffsolRtError> {
                check_diffsl_requirement(requirement, self.supports_second_order())
            }

            fn check_params(&self) -> Result<(), DiffsolRtError> {
                Ok(self.check_stop_lanes()?)
            }
        }
    };
}

#[cfg(feature = "diffsl-llvm")]
impl_solve_eqn_for_diffsl!(diffsol::LlvmModule: DiffSlEmit, Scalar, |eqn| serialize_json(eqn));

impl_solve_eqn_for_diffsl!(diffsol::ObjectModule: DiffSlEmit, Scalar, |eqn| serialize_json(eqn));

#[cfg(feature = "diffsl-cranelift")]
impl_solve_eqn_for_diffsl!(diffsol::CraneliftJitModule: DiffSlBackend, Scalar, |_eqn| unsupported(
    "ODE serialization is not supported for Cranelift-backed solvers"
));

#[cfg(feature = "external")]
impl_solve_eqn_for_diffsl!(diffsl::ExternalModule<M::T>: DiffSlBackend, ExternalScalar, |_eqn| {
    unsupported("ODE serialization is only supported for JIT-backed solvers")
});

#[cfg(feature = "diffsl-external-dynamic")]
impl_solve_eqn_for_diffsl!(diffsl::ExternalDynModule<M::T>: DiffSlBackend, Scalar, |_eqn| unsupported(
    "ODE serialization is only supported for JIT-backed solvers"
));

#[cfg(all(test, any(feature = "diffsl-cranelift", feature = "diffsl-llvm")))]
mod tests {
    use diffsol::MatrixCommon;
    use diffsol::{Context, DiffSlCompile, OdeBuilder, OdeEquations, Vector};

    #[cfg(feature = "diffsl-llvm")]
    use crate::test_support::{hybrid_logistic_state_dr, logistic_state_dr};
    use crate::{
        linear_solver_type::LinearSolverType,
        matrix_type::MatrixType,
        ode_solver_type::OdeSolverType,
        scalar_type::ScalarType,
        test_support::{
            assert_close, hybrid_logistic_diffsl_code, hybrid_logistic_state, lane_f64,
            lane_matrix, logistic_diffsl_code, logistic_state, two_param_logistic_diffsl_code,
            vector_tensor, LOGISTIC_X0,
        },
    };

    use super::{solve_factory_jit, DiffSlSolve};
    use crate::jit::JitBackendType;

    use crate::solve::{GenericSolve, Solve};
    use crate::solve_eqn::SolveEqn;

    fn make_generic_solve<T, CG>() -> DiffSlSolve<diffsol::NalgebraMat<T>, CG>
    where
        T: crate::scalar_type::Scalar + diffsol::NalgebraScalar,
        CG: DiffSlCompile<<diffsol::NalgebraMat<T> as MatrixCommon>::V>,
        diffsol::DiffSl<diffsol::NalgebraMat<T>, CG>: SolveEqn,
        diffsol::NalgebraMat<T>: diffsol::matrix::Matrix,
        <diffsol::NalgebraMat<T> as MatrixCommon>::T: crate::scalar_type::Scalar,
        <diffsol::NalgebraMat<T> as MatrixCommon>::V: diffsol::DefaultDenseMatrix,
    {
        let problem = OdeBuilder::<diffsol::NalgebraMat<T>>::new()
            .build_from_diffsl::<CG>(logistic_diffsl_code())
            .unwrap();
        GenericSolve { problem }
    }

    fn assert_factory_supports_all_matrix_and_scalar_types(
        jit_backend: JitBackendType,
        second_order: bool,
    ) {
        for matrix_type in [
            MatrixType::NalgebraDense,
            MatrixType::FaerDense,
            MatrixType::FaerSparse,
        ] {
            for scalar_type in [ScalarType::F32, ScalarType::F64] {
                assert!(solve_factory_jit(
                    logistic_diffsl_code(),
                    jit_backend,
                    matrix_type,
                    scalar_type,
                    second_order,
                    1,
                )
                .is_ok());
            }
        }
    }

    fn assert_solve_metadata_and_helpers<T, CG>(tol: f64)
    where
        T: crate::scalar_type::Scalar + diffsol::NalgebraScalar,
        CG: DiffSlCompile<<diffsol::NalgebraMat<T> as MatrixCommon>::V>,
        diffsol::DiffSl<diffsol::NalgebraMat<T>, CG>: SolveEqn,
        diffsol::NalgebraMat<T>: diffsol::matrix::Matrix,
        <diffsol::NalgebraMat<T> as MatrixCommon>::T: crate::scalar_type::Scalar,
        <diffsol::NalgebraMat<T> as MatrixCommon>::V: diffsol::DefaultDenseMatrix,
        DiffSlSolve<diffsol::NalgebraMat<T>, CG>: Solve,
    {
        let mut solve = make_generic_solve::<T, CG>();
        assert_eq!(solve.matrix_type(), MatrixType::NalgebraDense);
        assert_eq!(solve.nstates(), 1);
        assert_eq!(solve.nparams(), 1);
        assert_eq!(solve.nout(), 1);
        assert!(!solve.has_stop());
        assert!(solve.check(LinearSolverType::Default).is_ok());
        assert!(solve.check(LinearSolverType::Lu).is_ok());
        assert!(solve.check(LinearSolverType::Klu).is_err());

        solve.set_atol(1e-5);
        solve.set_rtol(1e-4);
        assert_close(solve.atol(), 1e-5, tol, "solve atol");
        assert_close(solve.rtol(), 1e-4, tol, "solve rtol");
        solve.set_t0(0.125);
        solve.set_h0(0.25);
        solve.set_integrate_out(true);
        assert_close(solve.t0(), 0.125, tol, "solve t0");
        assert_close(solve.h0(), 0.25, tol, "solve h0");
        assert!(solve.integrate_out());

        solve.set_sens_rtol(Some(1e-3));
        solve.set_sens_atol(Some(1e-4));
        solve.set_out_rtol(Some(2e-3));
        solve.set_out_atol(Some(2e-4));
        solve.set_param_rtol(Some(3e-3));
        solve.set_param_atol(Some(3e-4));
        assert_close(solve.sens_rtol().unwrap(), 1e-3, tol, "solve sens rtol");
        assert_close(solve.sens_atol().unwrap(), 1e-4, tol, "solve sens atol");
        assert_close(solve.out_rtol().unwrap(), 2e-3, tol, "solve out rtol");
        assert_close(solve.out_atol().unwrap(), 2e-4, tol, "solve out atol");
        assert_close(solve.param_rtol().unwrap(), 3e-3, tol, "solve param rtol");
        assert_close(solve.param_atol().unwrap(), 3e-4, tol, "solve param atol");

        solve.set_sens_rtol(None);
        solve.set_sens_atol(None);
        solve.set_out_rtol(None);
        solve.set_out_atol(None);
        solve.set_param_rtol(None);
        solve.set_param_atol(None);
        assert_eq!(solve.sens_rtol(), None);
        assert_eq!(solve.sens_atol(), None);
        assert_eq!(solve.out_rtol(), None);
        assert_eq!(solve.out_atol(), None);
        assert_eq!(solve.param_rtol(), None);
        assert_eq!(solve.param_atol(), None);

        let y0 = lane_f64(&solve.y0(vector_tensor(&[2.0]).view()).unwrap(), 0);
        assert_eq!(y0.len(), 1);
        assert_close(y0[0], LOGISTIC_X0, tol, "y0[0]");

        let rhs = lane_f64(
            &solve
                .rhs(
                    vector_tensor(&[2.0]).view(),
                    0.0,
                    vector_tensor(&[0.25]).view(),
                )
                .unwrap(),
            0,
        );
        assert_eq!(rhs.len(), 1);
        assert_close(rhs[0], 0.375, tol, "solve rhs");

        let jac_mul = lane_f64(
            &solve
                .rhs_jac_mul(
                    vector_tensor(&[2.0]).view(),
                    0.0,
                    vector_tensor(&[0.25]).view(),
                    vector_tensor(&[3.0]).view(),
                )
                .unwrap(),
            0,
        );
        assert_eq!(jac_mul.len(), 1);
        assert_close(jac_mul[0], 3.0, tol, "solve rhs jac mul");
    }

    fn assert_solve_runtime_paths<T, CG>(tol: f64)
    where
        T: crate::scalar_type::Scalar + diffsol::NalgebraScalar,
        CG: DiffSlCompile<<diffsol::NalgebraMat<T> as MatrixCommon>::V>,
        diffsol::DiffSl<diffsol::NalgebraMat<T>, CG>: SolveEqn,
        diffsol::NalgebraMat<T>: diffsol::matrix::Matrix,
        <diffsol::NalgebraMat<T> as MatrixCommon>::T: crate::scalar_type::Scalar,
        <diffsol::NalgebraMat<T> as MatrixCommon>::V: diffsol::DefaultDenseMatrix,
        DiffSlSolve<diffsol::NalgebraMat<T>, CG>: Solve,
    {
        let mut solve = make_generic_solve::<T, CG>();
        let soln = solve
            .solve(
                OdeSolverType::Bdf,
                LinearSolverType::Lu,
                vector_tensor(&[2.0]).view(),
                1.0,
            )
            .unwrap();
        let ts = lane_f64(&soln.clone().get_ts(), 0);
        let ys = lane_matrix(&soln.clone().get_ys(), 0);
        assert_close(*ts.last().unwrap(), 1.0, tol, "solve final time");
        assert_close(
            ys[(0, ts.len() - 1)],
            logistic_state(LOGISTIC_X0, 2.0, 1.0),
            tol,
            "solve final value",
        );

        let mut solve = make_generic_solve::<T, CG>();
        let dense = solve
            .solve_dense(
                OdeSolverType::Tsit45,
                LinearSolverType::Lu,
                vector_tensor(&[2.0]).view(),
                vector_tensor(&[0.25, 0.5, 1.0]).view(),
            )
            .unwrap();
        let ts = lane_f64(&dense.clone().get_ts(), 0);
        let ys = lane_matrix(&dense.clone().get_ys(), 0);
        assert_eq!(ts, vec![0.25, 0.5, 1.0]);
        for (i, &t) in ts.iter().enumerate() {
            assert_close(
                ys[(0, i)],
                logistic_state(LOGISTIC_X0, 2.0, t),
                tol,
                &format!("solve_dense[{i}]"),
            );
        }

        let mut solve = make_generic_solve::<T, CG>();
        let err = match solve.solve(
            OdeSolverType::Bdf,
            LinearSolverType::Default,
            vector_tensor(&[]).view(),
            1.0,
        ) {
            Ok(_) => panic!("expected parameter count mismatch"),
            Err(err) => err,
        };
        assert!(err
            .to_string()
            .contains("params: Expected 1 values in each lane, got 0"));

        let hybrid_problem = OdeBuilder::<diffsol::NalgebraMat<T>>::new()
            .build_from_diffsl::<CG>(hybrid_logistic_diffsl_code())
            .unwrap();
        let mut hybrid_solve = GenericSolve {
            problem: hybrid_problem,
        };
        let hybrid = hybrid_solve
            .solve(
                OdeSolverType::Bdf,
                LinearSolverType::Lu,
                vector_tensor(&[2.0]).view(),
                2.0,
            )
            .unwrap();
        let hybrid_ts = lane_f64(&hybrid.clone().get_ts(), 0);
        let hybrid_ys = lane_matrix(&hybrid.clone().get_ys(), 0);
        assert_close(*hybrid_ts.last().unwrap(), 2.0, tol, "solve final time");
        assert_close(
            hybrid_ys[(0, hybrid_ts.len() - 1)],
            hybrid_logistic_state(2.0, 2.0),
            tol,
            "solve final value",
        );

        let hybrid_problem = OdeBuilder::<diffsol::NalgebraMat<T>>::new()
            .build_from_diffsl::<CG>(hybrid_logistic_diffsl_code())
            .unwrap();
        let mut hybrid_solve = GenericSolve {
            problem: hybrid_problem,
        };
        let hybrid_dense = hybrid_solve
            .solve_dense(
                OdeSolverType::Tsit45,
                LinearSolverType::Lu,
                vector_tensor(&[2.0]).view(),
                vector_tensor(&[0.5, 1.0, 1.5, 2.0]).view(),
            )
            .unwrap();
        let hybrid_dense_ts = lane_f64(&hybrid_dense.clone().get_ts(), 0);
        let hybrid_dense_ys = lane_matrix(&hybrid_dense.clone().get_ys(), 0);
        assert_eq!(hybrid_dense_ts, vec![0.5, 1.0, 1.5, 2.0]);
        for (i, &t) in hybrid_dense_ts.iter().enumerate() {
            assert_close(
                hybrid_dense_ys[(0, i)],
                hybrid_logistic_state(2.0, t),
                tol,
                &format!("solve_dense[{i}]"),
            );
        }
    }

    #[cfg(feature = "diffsl-llvm")]
    fn assert_solve_sensitivity_paths() {
        let t_eval = [0.25, 0.5, 1.0];

        let mut solve = make_generic_solve::<f64, diffsol::LlvmModule>();
        let sens = solve
            .solve_fwd_sens(
                OdeSolverType::Bdf,
                LinearSolverType::Lu,
                vector_tensor(&[2.0]).view(),
                vector_tensor(&t_eval).view(),
                None,
            )
            .unwrap();
        let sens_values = sens.clone().get_sens();
        assert_eq!(sens_values.len(), 1);
        let sens_matrix = lane_matrix(&sens_values.into_iter().next().unwrap(), 0);
        for (i, &t) in t_eval.iter().enumerate() {
            assert_close(
                sens_matrix[(0, i)],
                logistic_state_dr(LOGISTIC_X0, 2.0, t),
                5e-4,
                &format!("solve_fwd_sens[{i}]"),
            );
        }

        let hybrid_problem = OdeBuilder::<diffsol::NalgebraMat<f64>>::new()
            .build_from_diffsl::<diffsol::LlvmModule>(hybrid_logistic_diffsl_code())
            .unwrap();
        let mut solve = GenericSolve {
            problem: hybrid_problem,
        };
        let hybrid_sens = solve
            .solve_fwd_sens(
                OdeSolverType::Bdf,
                LinearSolverType::Lu,
                vector_tensor(&[2.0]).view(),
                vector_tensor(&t_eval).view(),
                None,
            )
            .unwrap();
        let sens_values = hybrid_sens.clone().get_sens();
        let sens_matrix = lane_matrix(&sens_values.into_iter().next().unwrap(), 0);
        for (i, &t) in t_eval.iter().enumerate() {
            assert_close(
                sens_matrix[(0, i)],
                hybrid_logistic_state_dr(2.0, t),
                5e-4,
                &format!("solve_fwd_sens[{i}]"),
            );
        }
    }

    #[cfg(feature = "diffsl-cranelift")]
    fn assert_sens_atol_round_trips_with_multiple_params() {
        // one lane for all the parameters, so that it agrees with any number of directions
        let problem = OdeBuilder::<diffsol::NalgebraMat<f64>>::new()
            .build_from_diffsl::<diffsol::CraneliftJitModule>(two_param_logistic_diffsl_code())
            .unwrap();
        let mut solve = GenericSolve { problem };
        assert_eq!(solve.nparams(), 2);

        solve.set_sens_atol(Some(1e-4));
        let sens_atol = solve.problem.sens_atol.as_ref().unwrap();
        assert_eq!(sens_atol.context().nbatch(), 1);
        assert_eq!(sens_atol.len(), solve.nstates());
        assert_close(solve.sens_atol().unwrap(), 1e-4, 1e-12, "sens atol");
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn solve_factory_supports_all_jit_matrix_and_scalar_types_for_llvm() {
        assert_factory_supports_all_matrix_and_scalar_types(JitBackendType::Llvm, true);
    }

    #[cfg(feature = "diffsl-cranelift")]
    #[test]
    fn solve_factory_supports_all_jit_matrix_and_scalar_types_for_cranelift() {
        assert_factory_supports_all_matrix_and_scalar_types(JitBackendType::Cranelift, false);
    }

    #[cfg(feature = "diffsl-cranelift")]
    #[test]
    fn solve_trait_helpers_and_runtime_paths_for_cranelift() {
        assert_solve_metadata_and_helpers::<f64, diffsol::CraneliftJitModule>(1e-12);
        assert_solve_runtime_paths::<f64, diffsol::CraneliftJitModule>(5e-4);
        assert_solve_metadata_and_helpers::<f32, diffsol::CraneliftJitModule>(5e-3);
        assert_solve_runtime_paths::<f32, diffsol::CraneliftJitModule>(5e-3);
    }

    #[cfg(feature = "diffsl-cranelift")]
    #[test]
    fn sens_atol_round_trips_with_multiple_params_for_cranelift() {
        assert_sens_atol_round_trips_with_multiple_params();
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn solve_trait_helpers_and_runtime_paths_for_llvm() {
        assert_solve_metadata_and_helpers::<f64, diffsol::LlvmModule>(1e-12);
        assert_solve_runtime_paths::<f64, diffsol::LlvmModule>(5e-4);
        assert_solve_metadata_and_helpers::<f32, diffsol::LlvmModule>(5e-3);
        assert_solve_runtime_paths::<f32, diffsol::LlvmModule>(5e-3);
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn solve_trait_sensitivity_paths_for_llvm() {
        assert_solve_sensitivity_paths();
    }

    #[cfg(feature = "diffsl-cranelift")]
    #[test]
    fn setup_problem_validates_parameter_count_for_cranelift() {
        let mut solve = make_generic_solve::<f64, diffsol::CraneliftJitModule>();
        let err = solve.setup_problem(vector_tensor(&[]).view()).unwrap_err();
        assert!(err
            .to_string()
            .contains("params: Expected 1 values in each lane, got 0"));

        solve.setup_problem(vector_tensor(&[2.0]).view()).unwrap();
        let mut params = solve.problem.context().vector_zeros(1);
        solve.problem.eqn.get_params(&mut params);
        assert_eq!(params.get_index(0), 2.0);
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn setup_problem_validates_parameter_count_for_llvm() {
        let mut solve = make_generic_solve::<f64, diffsol::LlvmModule>();
        let err = solve.setup_problem(vector_tensor(&[]).view()).unwrap_err();
        assert!(err
            .to_string()
            .contains("params: Expected 1 values in each lane, got 0"));

        solve.setup_problem(vector_tensor(&[2.0]).view()).unwrap();
        let mut params = solve.problem.context().vector_zeros(1);
        solve.problem.eqn.get_params(&mut params);
        assert_eq!(params.get_index(0), 2.0);
    }

    #[test]
    fn diffsl_factories_reject_the_cuda_matrix_type() {
        use super::*;
        let cuda = MatrixType::CudaDense { device: 0 };
        let check = |result: Result<Box<dyn Solve>, DiffsolRtError>| {
            let err = result.err().expect("cuda_dense must be rejected");
            assert!(err.to_string().contains(CUDA_UNSUPPORTED), "{err}");
        };
        #[cfg(feature = "diffsl-cranelift")]
        check(solve_factory_jit(
            "",
            JitBackendType::Cranelift,
            cuda,
            ScalarType::F64,
            false,
            1,
        ));
        #[cfg(all(feature = "diffsl-llvm", not(feature = "cuda")))]
        check(solve_factory_jit(
            "",
            JitBackendType::Llvm,
            cuda,
            ScalarType::F64,
            false,
            1,
        ));
        #[cfg(not(feature = "cuda"))]
        check(solve_factory_from_serialized_diffsl(
            &[],
            cuda,
            ScalarType::F64,
            1,
        ));
        #[cfg(feature = "diffsl-external-dynamic")]
        check(solve_factory_external_dynamic(
            PathBuf::from("missing"),
            vec![],
            vec![],
            vec![],
            cuda,
            ScalarType::F64,
        ));
    }
}

const CUDA_UNSUPPORTED: &str = "DiffSL models with the cuda_dense matrix type need the LLVM JIT backend and the `cuda` feature";
