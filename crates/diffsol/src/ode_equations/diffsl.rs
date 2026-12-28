use core::panic;
#[cfg(feature = "diffsl-external-dynamic")]
use diffsl::ExternalDynModule;
use num_traits::Zero;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::any::TypeId;
use std::cell::{RefCell, RefMut};
#[cfg(feature = "diffsl-external-dynamic")]
use std::path::PathBuf;

#[cfg(feature = "diffsl-external")]
use diffsl::execution::external::{ExternSymbols, ExternalModule};
use diffsl::{
    discretise::DiscreteModel,
    execution::{
        module::{
            CodegenModule, CodegenModuleCompile, CodegenModuleEmit, CodegenModuleJit,
            CodegenModuleLink,
        },
        scalar::Scalar as DiffSlScalar,
    },
    parser::parse_ds_string,
    Compiler, ObjectModule,
};

use crate::{
    error::DiffsolError, jacobian::JacobianColoring, matrix::sparsity::MatrixSparsity,
    op::nonlinear_op::NonLinearOpJacobian, ConstantOp, ConstantOpHessian, ConstantOpSens,
    ConstantOpSensAdjoint, ConstantOpSensHessianAdjoint, Context, LinearOp, LinearOpTranspose,
    Matrix, NonLinearOp, NonLinearOpAdjoint, NonLinearOpHessian, NonLinearOpHessianAdjoint,
    NonLinearOpSens, NonLinearOpSensAdjoint, NonLinearOpSensHessianAdjoint, OdeEquations,
    OdeEquationsRef, Op, Vector,
};

/// Context for the ODE equations specified using the [DiffSL language](https://martinjrobins.github.io/diffsl/).
///
/// This contains the compiled code and the data structures needed to evaluate the ODE equations.
pub struct DiffSlContext<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> {
    compiler: Compiler<CG, M::T>,
    data: RefCell<Vec<M::T>>,
    ddata: RefCell<Vec<M::T>>,
    sens_data: RefCell<Vec<M::T>>,
    tmp: RefCell<M::V>,
    tmp2: RefCell<M::V>,
    tmp_root: RefCell<M::V>,
    tmp2_root: RefCell<M::V>,
    tmp_out: RefCell<M::V>,
    tmp2_out: RefCell<M::V>,
    // extra scratch for the second-order functions: full size only if the module has them,
    // else size 0
    ddata_t: RefCell<Vec<M::T>>,
    tmp3: RefCell<M::V>,
    tmp4: RefCell<M::V>,
    tmp5: RefCell<M::V>,
    tmp3_out: RefCell<M::V>,
    tmp4_out: RefCell<M::V>,
    tmp3_root: RefCell<M::V>,
    tmp4_root: RefCell<M::V>,
    nstates: usize,
    nroots: usize,
    nparams: usize,
    model_index: u32,
    has_mass: bool,
    has_root: bool,
    has_reset: bool,
    has_out: bool,
    nout: usize,
    ctx: M::C,
    deps: DiffSlDeps,
}

/// The dependency lists the DiffSL compiler reports for a model, one per Jacobian block.
///
/// Each list holds the `(row, col)` indices of the structurally non-zero entries, and becomes the
/// sparsity pattern of the corresponding operator's Jacobian. They are only used when `M` is
/// sparse; a dense matrix ignores them, so an empty list is fine there.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DiffSlDeps {
    /// `df/dy`, the RHS Jacobian
    pub rhs_state: Vec<(usize, usize)>,
    /// `df/dp`, the RHS parameter Jacobian
    pub rhs_input: Vec<(usize, usize)>,
    /// `dM/dy`, the mass matrix
    pub mass_state: Vec<(usize, usize)>,
    /// `du0/dp`, the initial condition's parameter Jacobian
    pub state0_input: Vec<(usize, usize)>,
    /// `dg/dy`, the output Jacobian
    pub out_state: Vec<(usize, usize)>,
    /// `dg/dp`, the output's parameter Jacobian
    pub out_input: Vec<(usize, usize)>,
    /// `dreset/dp`, the reset operator's parameter Jacobian
    pub reset_input: Vec<(usize, usize)>,
    /// `dstop/dp`, the root operator's parameter Jacobian
    pub stop_input: Vec<(usize, usize)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DiffSlExternalObject {
    scalar_type: DiffSlExternalScalarType,
    object: Vec<u8>,
    deps: DiffSlDeps,
    include_sensitivities: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum DiffSlExternalScalarType {
    F32,
    F64,
}

fn diffsl_external_scalar_type<T: DiffSlScalar>() -> Result<DiffSlExternalScalarType, DiffsolError>
{
    if TypeId::of::<T>() == TypeId::of::<f32>() {
        Ok(DiffSlExternalScalarType::F32)
    } else if TypeId::of::<T>() == TypeId::of::<f64>() {
        Ok(DiffSlExternalScalarType::F64)
    } else {
        Err(DiffsolError::Other(format!(
            "DiffSl external object does not support scalar type {}",
            std::any::type_name::<T>()
        )))
    }
}

/// The compile options of [DiffSlContext::new].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiffSlCompileOptions {
    /// The number of threads to use for code generation: 0 for automatic, 1 for
    /// single-threaded (the default), or the number of threads.
    pub nthreads: usize,
    /// If `true`, also compile the second-order derivative functions
    pub second_order: bool,
}

impl Default for DiffSlCompileOptions {
    fn default() -> Self {
        Self {
            nthreads: 1,
            second_order: false,
        }
    }
}

fn compiler_mode(nthreads: usize) -> diffsl::execution::compiler::CompilerMode {
    match nthreads {
        0 => diffsl::execution::compiler::CompilerMode::MultiThreaded(None),
        1 => diffsl::execution::compiler::CompilerMode::SingleThreaded,
        _ => diffsl::execution::compiler::CompilerMode::MultiThreaded(Some(nthreads)),
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> DiffSlContext<M, CG> {
    /// Copy the parameters `p` into `data` and compute the input-dependent tensors again.
    fn apply_inputs(&self, p: &[M::T]) {
        let mut data = self.data.borrow_mut();
        self.compiler
            .set_inputs(p, data.as_mut_slice(), self.model_index);
        let mut dummy = vec![M::T::zero(); self.nstates];
        self.compiler
            .set_u0(dummy.as_mut_slice(), data.as_mut_slice());
    }

    fn new_common(
        compiler: Compiler<CG, M::T>,
        deps: DiffSlDeps,
        ctx: M::C,
    ) -> Result<Self, DiffsolError> {
        let (nstates, nparams, nout, _ndata, nroots, has_mass, has_reset) = compiler.get_dims();
        let has_root = nroots > 0;
        let has_out = nout > 0;
        let data = RefCell::new(compiler.get_new_data());
        let ddata = RefCell::new(compiler.get_new_data());
        let sens_data = RefCell::new(compiler.get_new_data());
        // scratch buffers are unbatched, so they broadcast into whatever lane count an op is
        // called at (a single buffer shared by every lane, written and read within one lane)
        let ctx1 = ctx.clone_with_nbatch(1)?;
        let tmp = RefCell::new(M::V::zeros(nstates, ctx1.clone()));
        let tmp2 = RefCell::new(M::V::zeros(nstates, ctx1.clone()));
        let tmp_root = RefCell::new(M::V::zeros(nroots, ctx1.clone()));
        let tmp2_root = RefCell::new(M::V::zeros(nroots, ctx1.clone()));
        let tmp_out = RefCell::new(M::V::zeros(nout, ctx1.clone()));
        let tmp2_out = RefCell::new(M::V::zeros(nout, ctx1.clone()));
        let (n2, nout2, nroots2, ndata2) = if compiler.supports_second_order_autodiff() {
            (nstates, nout, nroots, compiler.data_len())
        } else {
            (0, 0, 0, 0)
        };
        let ddata_t = RefCell::new(vec![M::T::zero(); ndata2]);
        let tmp3 = RefCell::new(M::V::zeros(n2, ctx1.clone()));
        let tmp4 = RefCell::new(M::V::zeros(n2, ctx1.clone()));
        let tmp5 = RefCell::new(M::V::zeros(n2, ctx1.clone()));
        let tmp3_out = RefCell::new(M::V::zeros(nout2, ctx1.clone()));
        let tmp4_out = RefCell::new(M::V::zeros(nout2, ctx1.clone()));
        let tmp3_root = RefCell::new(M::V::zeros(nroots2, ctx1.clone()));
        let tmp4_root = RefCell::new(M::V::zeros(nroots2, ctx1));
        let model_index = 0;

        Ok(Self {
            compiler,
            data,
            ddata,
            sens_data,
            nparams,
            nstates,
            tmp,
            tmp2,
            tmp_root,
            tmp2_root,
            tmp_out,
            tmp2_out,
            ddata_t,
            tmp3,
            tmp4,
            tmp5,
            tmp3_out,
            tmp4_out,
            tmp3_root,
            tmp4_root,
            nroots,
            nout,
            has_mass,
            has_root,
            has_reset,
            has_out,
            ctx,
            deps,
            model_index,
        })
    }
}

#[cfg(feature = "diffsl-external-dynamic")]
impl<M: Matrix<T: DiffSlScalar>> DiffSlContext<M, ExternalDynModule<M::T>> {
    pub fn new_external_dynamic(
        path: impl Into<PathBuf>,
        nthreads: usize,
        deps: DiffSlDeps,
        ctx: M::C,
    ) -> Result<Self, DiffsolError> {
        let mode = compiler_mode(nthreads);
        let module = ExternalDynModule::new(path)
            .map_err(|e| DiffsolError::DiffslCompilerError(e.to_string()))?;
        let compiler = Compiler::from_codegen_module(module, mode)
            .map_err(|e| DiffsolError::DiffslCompilerError(e.to_string()))?;

        Self::new_common(compiler, deps, ctx)
    }
}

#[cfg(feature = "diffsl-external")]
impl<M: Matrix<T: DiffSlScalar + ExternSymbols>> DiffSlContext<M, ExternalModule<M::T>> {
    pub fn new_external(
        nthreads: usize,
        deps: DiffSlDeps,
        ctx: M::C,
    ) -> Result<Self, DiffsolError> {
        let mode = compiler_mode(nthreads);
        let module = ExternalModule::default();
        let compiler = Compiler::from_codegen_module(module, mode)
            .map_err(|e| DiffsolError::DiffslCompilerError(e.to_string()))?;

        Self::new_common(compiler, deps, ctx)
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModuleLink + CodegenModuleJit> DiffSlContext<M, CG> {
    fn new_from_object(
        object: Vec<u8>,
        nthreads: usize,
        deps: DiffSlDeps,
        ctx: M::C,
    ) -> Result<Self, DiffsolError> {
        let mode = compiler_mode(nthreads);
        let compiler = Compiler::from_object_file(object.clone(), mode)
            .map_err(|e| DiffsolError::DiffslCompilerError(e.to_string()))?;

        Self::new_common(compiler, deps, ctx)
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModuleCompile + CodegenModuleJit> DiffSlContext<M, CG> {
    /// Create a new context for the ODE equations specified using the [DiffSL language](https://martinjrobins.github.io/diffsl/).
    /// The input parameters are not initialized and must be set using the [OdeEquations::set_params] function before solving the ODE.
    ///
    /// # Arguments
    ///
    /// * `text` - The text of the ODE equations in the DiffSL language.
    /// * `options` - The compile options: the number of threads and if the second-order
    ///   derivative functions are compiled. See [DiffSlCompileOptions].
    /// * `ctx` - The context for vectors and matrices.
    ///
    pub fn new(text: &str, options: DiffSlCompileOptions, ctx: M::C) -> Result<Self, DiffsolError> {
        let options = diffsl::execution::compiler::CompilerOptions {
            mode: compiler_mode(options.nthreads),
            second_order: options.second_order,
            ..Default::default()
        };
        let model =
            parse_ds_string(text).map_err(|e| DiffsolError::DiffslParserError(e.to_string()))?;
        let mut model = DiscreteModel::build("diffsol", &model)
            .map_err(|e| DiffsolError::DiffslCompilerError(e.as_error_message(text)))?;
        let compiler = Compiler::from_discrete_model(&model, options, Some(text))
            .map_err(|e| DiffsolError::DiffslCompilerError(e.to_string()))?;
        let deps = DiffSlDeps {
            rhs_state: model.take_rhs_state_deps(),
            rhs_input: model.take_rhs_input_deps(),
            mass_state: model.take_mass_state_deps(),
            state0_input: model.take_state0_input_deps(),
            out_state: model.take_out_state_deps(),
            out_input: model.take_out_input_deps(),
            reset_input: model.take_reset_input_deps(),
            stop_input: model.take_stop_input_deps(),
        };

        Self::new_common(compiler, deps, ctx)
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModuleJit + CodegenModuleCompile> Default
    for DiffSlContext<M, CG>
{
    fn default() -> Self {
        Self::new(
            "
            u { y = 1 }
            F { -y }
            out { y }
        ",
            DiffSlCompileOptions::default(),
            M::C::default(),
        )
        .unwrap()
    }
}

/// DiffSl implementation of ODE equations. This uses the [DiffSL language](https://martinjrobins.github.io/diffsl/) to specify the ODE equations.
///
/// The DiffSL code is compiled into the [DiffSlContext] which is used to evaluate the ODE equations. After compilation,
/// if the matrix type is sparse, the sparsity patterns of the Jacobians are extracted from the compiled code for use in the ODE solver.
pub struct DiffSl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> {
    context: DiffSlContext<M, CG>,
    include_sensitivities: bool,
    mass_sparsity: Option<M::Sparsity>,
    mass_coloring: Option<JacobianColoring<M>>,
    mass_transpose_sparsity: Option<M::Sparsity>,
    mass_transpose_coloring: Option<JacobianColoring<M>>,
    rhs_sparsity: Option<M::Sparsity>,
    rhs_coloring: Option<JacobianColoring<M>>,
    rhs_adjoint_sparsity: Option<M::Sparsity>,
    rhs_adjoint_coloring: Option<JacobianColoring<M>>,
    rhs_sens_sparsity: Option<M::Sparsity>,
    rhs_sens_coloring: Option<JacobianColoring<M>>,
    rhs_sens_adjoint_sparsity: Option<M::Sparsity>,
    rhs_sens_adjoint_coloring: Option<JacobianColoring<M>>,
    init_sens_sparsity: Option<M::Sparsity>,
    init_sens_coloring: Option<JacobianColoring<M>>,
    out_sparsity: Option<M::Sparsity>,
    out_coloring: Option<JacobianColoring<M>>,
    out_adjoint_sparsity: Option<M::Sparsity>,
    out_adjoint_coloring: Option<JacobianColoring<M>>,
    out_sens_sparsity: Option<M::Sparsity>,
    out_sens_coloring: Option<JacobianColoring<M>>,
    out_sens_adjoint_sparsity: Option<M::Sparsity>,
    out_sens_adjoint_coloring: Option<JacobianColoring<M>>,
    reset_sens_sparsity: Option<M::Sparsity>,
    root_sens_sparsity: Option<M::Sparsity>,
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> DiffSl<M, CG> {
    /// Whether the compiled module has the second-order derivative functions, which the
    /// second-order sensitivities and adjoints need (see [DiffSlCompileOptions::second_order]).
    pub fn supports_second_order(&self) -> bool {
        self.context.compiler.supports_second_order_autodiff()
    }

    /// Create a `DiffSl` instance from a pre-compiled `DiffSlContext`.
    ///
    /// This function extracts the sparsity patterns and Jacobian colorings from the compiled
    /// context if the matrix type is sparse. The sparsity patterns are used by ODE solvers
    /// to efficiently compute Jacobians using finite differences with coloring.
    ///
    /// # Arguments
    ///
    /// * `context` - A pre-compiled DiffSL context containing the compiled code
    /// * `include_sensitivities` - Whether to extract sparsity patterns for sensitivity computations.
    ///   If `true`, extracts sparsity patterns for forward and adjoint sensitivities. Set to `true`
    ///   if you plan to compute sensitivities or adjoints.
    ///
    /// # Returns
    ///
    /// A new `DiffSl` instance with sparsity patterns extracted (if applicable).
    ///
    /// # Note
    ///
    /// For dense matrices, this function simply wraps the context without extracting sparsity patterns.
    pub fn from_context(context: DiffSlContext<M, CG>, include_sensitivities: bool) -> Self {
        let mut ret = Self {
            context,
            include_sensitivities,
            mass_coloring: None,
            mass_sparsity: None,
            mass_transpose_coloring: None,
            mass_transpose_sparsity: None,
            rhs_coloring: None,
            rhs_sparsity: None,
            rhs_adjoint_coloring: None,
            rhs_adjoint_sparsity: None,
            rhs_sens_coloring: None,
            rhs_sens_sparsity: None,
            rhs_sens_adjoint_coloring: None,
            rhs_sens_adjoint_sparsity: None,
            init_sens_sparsity: None,
            init_sens_coloring: None,
            out_sparsity: None,
            out_coloring: None,
            out_adjoint_sparsity: None,
            out_adjoint_coloring: None,
            out_sens_sparsity: None,
            out_sens_coloring: None,
            out_sens_adjoint_sparsity: None,
            out_sens_adjoint_coloring: None,
            reset_sens_sparsity: None,
            root_sens_sparsity: None,
        };
        if M::is_sparse() {
            let op = ret.rhs();
            let ctx = op.context().clone();
            let n = op.nstates();
            let nparams = op.nparams();

            let non_zeros = ret.context.deps.rhs_state.as_slice();

            let sparsity = M::Sparsity::try_from_indices(n, n, non_zeros.to_vec())
                .expect("invalid sparsity pattern");
            let coloring = JacobianColoring::new(&sparsity, non_zeros, ctx.clone());
            ret.rhs_coloring = Some(coloring);
            ret.rhs_sparsity = Some(sparsity);

            let non_zeros = non_zeros.iter().map(|(i, j)| (*j, *i)).collect::<Vec<_>>();
            let sparsity = M::Sparsity::try_from_indices(n, n, non_zeros.clone())
                .expect("invalid sparsity pattern");
            let coloring = JacobianColoring::new(&sparsity, &non_zeros, ctx.clone());
            ret.rhs_adjoint_sparsity = Some(sparsity);
            ret.rhs_adjoint_coloring = Some(coloring);

            if nparams > 0 && include_sensitivities {
                let non_zeros = ret.context.deps.rhs_input.as_slice();

                let sparsity = M::Sparsity::try_from_indices(n, nparams, non_zeros.to_vec())
                    .expect("invalid sparsity pattern");
                let coloring = JacobianColoring::new(&sparsity, non_zeros, ctx.clone());
                ret.rhs_sens_coloring = Some(coloring);
                ret.rhs_sens_sparsity = Some(sparsity);

                let non_zeros = non_zeros.iter().map(|(i, j)| (*j, *i)).collect::<Vec<_>>();
                let sparsity = M::Sparsity::try_from_indices(nparams, n, non_zeros.clone())
                    .expect("invalid sparsity pattern");
                let coloring = JacobianColoring::new(&sparsity, &non_zeros, ctx.clone());
                ret.rhs_sens_adjoint_sparsity = Some(sparsity);
                ret.rhs_sens_adjoint_coloring = Some(coloring);
            }

            let non_zeros = ret.context.deps.mass_state.as_slice();
            if let Some(op) = ret.mass() {
                let ctx = op.context().clone();
                let sparsity = M::Sparsity::try_from_indices(n, n, non_zeros.to_vec())
                    .expect("invalid sparsity pattern");
                let coloring = JacobianColoring::new(&sparsity, non_zeros, op.context().clone());
                ret.mass_coloring = Some(coloring);
                ret.mass_sparsity = Some(sparsity);

                let non_zeros = non_zeros.iter().map(|(i, j)| (*j, *i)).collect::<Vec<_>>();
                let sparsity = M::Sparsity::try_from_indices(n, n, non_zeros.clone())
                    .expect("invalid sparsity pattern");
                let coloring = JacobianColoring::new(&sparsity, &non_zeros, ctx);
                ret.mass_transpose_sparsity = Some(sparsity);
                ret.mass_transpose_coloring = Some(coloring);
            }

            let nout = ret.context.nout;
            if ret.context.has_out {
                let non_zeros = ret.context.deps.out_state.as_slice();
                let sparsity = M::Sparsity::try_from_indices(nout, n, non_zeros.to_vec())
                    .expect("invalid sparsity pattern");
                let coloring = JacobianColoring::new(&sparsity, non_zeros, ctx.clone());
                ret.out_sparsity = Some(sparsity);
                ret.out_coloring = Some(coloring);

                let non_zeros = non_zeros.iter().map(|(i, j)| (*j, *i)).collect::<Vec<_>>();
                let sparsity = M::Sparsity::try_from_indices(n, nout, non_zeros.clone())
                    .expect("invalid sparsity pattern");
                let coloring = JacobianColoring::new(&sparsity, &non_zeros, ctx.clone());
                ret.out_adjoint_sparsity = Some(sparsity);
                ret.out_adjoint_coloring = Some(coloring);
            }

            if nparams > 0 && include_sensitivities {
                let non_zeros = ret.context.deps.state0_input.as_slice();
                let sparsity = M::Sparsity::try_from_indices(n, nparams, non_zeros.to_vec())
                    .expect("invalid sparsity pattern");
                let coloring = JacobianColoring::new(&sparsity, non_zeros, ctx.clone());
                ret.init_sens_sparsity = Some(sparsity);
                ret.init_sens_coloring = Some(coloring);

                if ret.context.has_out {
                    let non_zeros = ret.context.deps.out_input.as_slice();
                    let sparsity = M::Sparsity::try_from_indices(nout, nparams, non_zeros.to_vec())
                        .expect("invalid sparsity pattern");
                    let coloring = JacobianColoring::new(&sparsity, non_zeros, ctx.clone());
                    ret.out_sens_sparsity = Some(sparsity);
                    ret.out_sens_coloring = Some(coloring);

                    let non_zeros = non_zeros.iter().map(|(i, j)| (*j, *i)).collect::<Vec<_>>();
                    let sparsity = M::Sparsity::try_from_indices(nparams, nout, non_zeros.clone())
                        .expect("invalid sparsity pattern");
                    let coloring = JacobianColoring::new(&sparsity, &non_zeros, ctx.clone());
                    ret.out_sens_adjoint_sparsity = Some(sparsity);
                    ret.out_sens_adjoint_coloring = Some(coloring);
                }

                if ret.context.has_reset {
                    let non_zeros = ret.context.deps.reset_input.as_slice();
                    ret.reset_sens_sparsity = Some(
                        M::Sparsity::try_from_indices(n, nparams, non_zeros.to_vec())
                            .expect("invalid sparsity pattern"),
                    );
                }

                if ret.context.has_root {
                    let nroots = ret.context.nroots;
                    let non_zeros = ret.context.deps.stop_input.as_slice();
                    ret.root_sens_sparsity = Some(
                        M::Sparsity::try_from_indices(nroots, nparams, non_zeros.to_vec())
                            .expect("invalid sparsity pattern"),
                    );
                }
            }
        }
        ret
    }

    /// Set the active DiffSL model index together with parameters.
    ///
    /// This updates the compiler input block and then recomputes constants via `set_u0`.
    pub fn set_params_and_model(&mut self, p: &M::V, model_index: u32) {
        self.context.model_index = model_index;
        self.context.apply_inputs(&p.clone_as_vec());
    }
}

#[cfg(feature = "diffsl-external-dynamic")]
impl<M: Matrix<T: DiffSlScalar>> DiffSl<M, ExternalDynModule<M::T>> {
    /// Create a `DiffSl` instance using externally-provided functions & sparsity patterns.
    ///
    /// # Arguments
    ///
    /// * `path` - The path to the external dynamic library
    /// * `ctx` - The computational context for vector and matrix operations (e.g., CPU, GPU)
    /// * `deps` - Sparsity patterns for the operators' Jacobians, as `(row, col)` pairs. Every list
    ///   can be left empty if M is dense; see [DiffSlDeps].
    /// * `include_sensitivities` - Whether to set up sparsity patterns for sensitivity computations.
    ///   If `true`, enables forward and adjoint sensitivity analysis. Set to `false` to skip
    ///   sensitivity setup for better memory efficiency when sensitivities are not needed.
    ///
    /// # Returns
    ///
    /// A new `DiffSl` instance with Jacobian colorings configured for efficient matrix computation,
    /// or an error if the context creation fails.
    pub fn from_external_dynamic(
        path: impl Into<PathBuf>,
        ctx: M::C,
        deps: DiffSlDeps,
        include_sensitivities: bool,
    ) -> Result<Self, DiffsolError> {
        let context =
            DiffSlContext::<M, ExternalDynModule<M::T>>::new_external_dynamic(path, 1, deps, ctx)?;
        Ok(Self::from_context(context, include_sensitivities))
    }
}

#[cfg(feature = "diffsl-external")]
impl<M: Matrix<T: DiffSlScalar + ExternSymbols>> DiffSl<M, ExternalModule<M::T>> {
    /// Create a `DiffSl` instance using externally-provided functions & sparsity patterns.
    ///
    /// # Arguments
    ///
    /// * `ctx` - The computational context for vector and matrix operations (e.g., CPU, GPU)
    /// * `deps` - Sparsity patterns for the operators' Jacobians, as `(row, col)` pairs. Every list
    ///   can be left empty if M is dense; see [DiffSlDeps].
    /// * `include_sensitivities` - Whether to set up sparsity patterns for sensitivity computations.
    ///   If `true`, enables forward and adjoint sensitivity analysis. Set to `false` to skip
    ///   sensitivity setup for better memory efficiency when sensitivities are not needed.
    ///
    /// # Returns
    ///
    /// A new `DiffSl` instance with Jacobian colorings configured for efficient matrix computation,
    /// or an error if the context creation fails.
    pub fn from_external(
        ctx: M::C,
        deps: DiffSlDeps,
        include_sensitivities: bool,
    ) -> Result<Self, DiffsolError> {
        let context = DiffSlContext::<M, ExternalModule<M::T>>::new_external(1, deps, ctx)?;
        Ok(Self::from_context(context, include_sensitivities))
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModuleJit + CodegenModuleCompile> DiffSl<M, CG> {
    /// Compile DiffSL code into ODE equations.
    ///
    /// This is a convenience function that creates a new `DiffSlContext` from the provided code
    /// and then calls `from_context` to create the `DiffSl` instance. For more control over
    /// the compilation process (e.g., number of threads), create the context directly using
    /// `DiffSlContext::new` and then call `from_context`.
    ///
    /// # Arguments
    ///
    /// * `code` - The DiffSL code defining the ODE system
    /// * `ctx` - The context for creating vectors and matrices (typically `Default::default()`)
    /// * `include_sensitivities` - Whether to extract sparsity patterns for sensitivity computations.
    ///   Set to `true` if you plan to compute sensitivities or adjoints.
    ///
    /// # Returns
    ///
    /// A new `DiffSl` instance that implements `OdeEquations` and can be used with ODE solvers.
    ///
    /// # Errors
    ///
    /// Returns an error if the DiffSL code cannot be parsed or compiled.
    pub fn compile(
        code: &str,
        ctx: M::C,
        include_sensitivities: bool,
    ) -> Result<Self, DiffsolError> {
        let context = DiffSlContext::<M, CG>::new(code, DiffSlCompileOptions::default(), ctx)?;
        Ok(Self::from_context(context, include_sensitivities))
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule + CodegenModuleEmit> DiffSl<M, CG> {
    fn to_external_object(&self) -> Result<DiffSlExternalObject, DiffsolError> {
        let object = self
            .context
            .compiler
            .module()
            .to_object()
            .map_err(|e| DiffsolError::DiffslCompilerError(e.to_string()))?;
        Ok(DiffSlExternalObject {
            scalar_type: diffsl_external_scalar_type::<M::T>()?,
            object,
            deps: self.context.deps.clone(),
            include_sensitivities: self.include_sensitivities,
        })
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> DiffSl<M, CG>
where
    CG: CodegenModuleLink + CodegenModuleJit,
{
    fn from_external_object(
        external_object: DiffSlExternalObject,
        ctx: M::C,
    ) -> Result<Self, DiffsolError> {
        let expected_scalar_type = diffsl_external_scalar_type::<M::T>()?;
        if external_object.scalar_type != expected_scalar_type {
            return Err(DiffsolError::Other(format!(
                "DiffSl external object scalar type mismatch: object is {:?}, requested {:?}",
                external_object.scalar_type, expected_scalar_type
            )));
        }
        let context = DiffSlContext::<M, CG>::new_from_object(
            external_object.object,
            1,
            external_object.deps,
            ctx,
        )?;
        Ok(Self::from_context(
            context,
            external_object.include_sensitivities,
        ))
    }
}

#[cfg(feature = "diffsl-llvm")]
impl<M: Matrix<T: DiffSlScalar>> Serialize for DiffSl<M, crate::LlvmModule> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.to_external_object()
            .map_err(serde::ser::Error::custom)?
            .serialize(serializer)
    }
}

impl<M: Matrix<T: DiffSlScalar>> Serialize for DiffSl<M, ObjectModule> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.to_external_object()
            .map_err(serde::ser::Error::custom)?
            .serialize(serializer)
    }
}

impl<'de, M: Matrix<T: DiffSlScalar>> Deserialize<'de> for DiffSl<M, ObjectModule> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let payload = DiffSlExternalObject::deserialize(deserializer)?;
        Self::from_external_object(payload, M::C::default()).map_err(serde::de::Error::custom)
    }
}

pub struct DiffSlRoot<'a, M: Matrix<T: DiffSlScalar>, CG: CodegenModule>(&'a DiffSl<M, CG>);
pub struct DiffSlReset<'a, M: Matrix<T: DiffSlScalar>, CG: CodegenModule>(&'a DiffSl<M, CG>);
pub struct DiffSlOut<'a, M: Matrix<T: DiffSlScalar>, CG: CodegenModule>(&'a DiffSl<M, CG>);
pub struct DiffSlRhs<'a, M: Matrix<T: DiffSlScalar>, CG: CodegenModule>(&'a DiffSl<M, CG>);
pub struct DiffSlMass<'a, M: Matrix<T: DiffSlScalar>, CG: CodegenModule>(&'a DiffSl<M, CG>);
pub struct DiffSlInit<'a, M: Matrix<T: DiffSlScalar>, CG: CodegenModule>(&'a DiffSl<M, CG>);

macro_rules! impl_op_for_diffsl {
    ($name:ident) => {
        impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> Op for $name<'_, M, CG> {
            type M = M;
            type T = M::T;
            type V = M::V;
            type C = M::C;

            fn nstates(&self) -> usize {
                self.0.context.nstates
            }
            #[allow(clippy::misnamed_getters)]
            fn nout(&self) -> usize {
                self.0.context.nstates
            }
            fn nparams(&self) -> usize {
                self.0.context.nparams
            }
            fn context(&self) -> &Self::C {
                &self.0.context.ctx
            }
        }
    };
}

impl_op_for_diffsl!(DiffSlRhs);
impl_op_for_diffsl!(DiffSlMass);

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> Op for DiffSlInit<'_, M, CG> {
    type M = M;
    type T = M::T;
    type V = M::V;
    type C = M::C;

    fn nstates(&self) -> usize {
        self.0.context.nstates
    }
    #[allow(clippy::misnamed_getters)]
    fn nout(&self) -> usize {
        self.0.context.nstates
    }
    fn nparams(&self) -> usize {
        self.0.context.nparams
    }
    fn context(&self) -> &Self::C {
        &self.0.context.ctx
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> Op for DiffSlRoot<'_, M, CG> {
    type M = M;
    type T = M::T;
    type V = M::V;
    type C = M::C;

    fn nstates(&self) -> usize {
        self.0.context.nstates
    }
    #[allow(clippy::misnamed_getters)]
    fn nout(&self) -> usize {
        self.0.context.nroots
    }
    fn nparams(&self) -> usize {
        self.0.context.nparams
    }
    fn context(&self) -> &Self::C {
        &self.0.context.ctx
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> Op for DiffSlReset<'_, M, CG> {
    type M = M;
    type T = M::T;
    type V = M::V;
    type C = M::C;

    fn nstates(&self) -> usize {
        self.0.context.nstates
    }
    #[allow(clippy::misnamed_getters)]
    fn nout(&self) -> usize {
        self.0.context.nstates
    }
    fn nparams(&self) -> usize {
        self.0.context.nparams
    }
    fn context(&self) -> &Self::C {
        &self.0.context.ctx
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> Op for DiffSlOut<'_, M, CG> {
    type M = M;
    type T = M::T;
    type V = M::V;
    type C = M::C;

    fn nstates(&self) -> usize {
        self.0.context.nstates
    }
    fn nout(&self) -> usize {
        self.0.context.nout
    }
    fn nparams(&self) -> usize {
        self.0.context.nparams
    }
    fn context(&self) -> &Self::C {
        &self.0.context.ctx
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> ConstantOp for DiffSlInit<'_, M, CG> {
    fn call_inplace(&self, _t: Self::T, y: &mut Self::V) {
        y.for_each_batch_host([], |y, _, _| {
            self.0
                .context
                .compiler
                .set_u0(y, self.0.context.data.borrow_mut().as_mut_slice());
        });
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> ConstantOpSens for DiffSlInit<'_, M, CG> {
    fn sens_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.init_sens_sparsity.clone()
    }

    fn sens_inplace(&self, t: Self::T, y: &mut Self::M) {
        if let Some(coloring) = &self.0.init_sens_coloring {
            coloring.constant_sens_inplace(self, t, y);
        } else {
            self._default_sens_inplace(t, y);
        }
    }

    fn sens_mul_inplace(&self, _t: Self::T, v: &Self::V, y: &mut Self::V) {
        let tmp = self.0.context.tmp.borrow();
        y.for_each_batch_host([v, &tmp], |y, [v, tmp], _| {
            self.0.context.compiler.set_inputs(
                v,
                self.0.context.sens_data.borrow_mut().as_mut_slice(),
                self.0.context.model_index,
            );
            self.0.context.compiler.set_u0_sgrad(
                tmp,
                y,
                self.0.context.data.borrow_mut().as_mut_slice(),
                self.0.context.sens_data.borrow_mut().as_mut_slice(),
            );
        });
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> ConstantOpSensAdjoint
    for DiffSlInit<'_, M, CG>
{
    fn sens_transpose_mul_inplace(&self, _t: Self::T, v: &Self::V, y: &mut Self::V) {
        let tmp = self.0.context.tmp.borrow();
        let mut tmp2 = self.0.context.tmp2.borrow_mut();
        <M::V as Vector>::for_each_batch_mut_host(
            [y, &mut tmp2],
            [v, &tmp],
            |[y, tmp2], [v, tmp], _| {
                // copy v to tmp2
                tmp2.copy_from_slice(v);
                // zero out sens_data
                self.0.context.sens_data.borrow_mut().fill(M::T::zero());
                self.0.context.compiler.set_u0_rgrad(
                    tmp,
                    tmp2,
                    self.0.context.data.borrow_mut().as_mut_slice(),
                    self.0.context.sens_data.borrow_mut().as_mut_slice(),
                );
                self.0
                    .context
                    .compiler
                    .get_inputs(y, self.0.context.sens_data.borrow().as_slice());
                // negate y
                for yi in y.iter_mut() {
                    *yi = -*yi;
                }
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOp for DiffSlRoot<'_, M, CG> {
    fn call_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
        y.for_each_batch_host([x], |y, [x], _| {
            self.0.context.compiler.calc_stop(
                t,
                x,
                self.0.context.data.borrow_mut().as_mut_slice(),
                y,
            );
        });
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpJacobian for DiffSlRoot<'_, M, CG> {
    fn jac_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let stop = self.0.context.tmp_root.borrow();
        y.for_each_batch_host([x, v, &stop], |y, [x, v, stop], _| {
            // the parameter tangents must be zero: a second-order call leaves a seed in ddata
            self.0.context.ddata.borrow_mut().fill(M::T::zero());
            self.0.context.compiler.calc_stop_grad(
                t,
                x,
                v,
                self.0.context.data.borrow_mut().as_mut_slice(),
                self.0.context.ddata.borrow_mut().as_mut_slice(),
                stop,
                y,
            );
        });
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpAdjoint for DiffSlRoot<'_, M, CG> {
    fn jac_transpose_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let stop = self.0.context.tmp_root.borrow();
        let mut tmp2_root = self.0.context.tmp2_root.borrow_mut();
        <M::V as Vector>::for_each_batch_mut_host(
            [y, &mut tmp2_root],
            [x, v, &stop],
            |[y, tmp2_root], [x, v, stop], _| {
                tmp2_root.copy_from_slice(v);
                self.0.context.ddata.borrow_mut().fill(M::T::zero());
                y.fill(M::T::zero());
                self.0.context.compiler.calc_stop_rgrad(
                    t,
                    x,
                    y,
                    self.0.context.data.borrow_mut().as_mut_slice(),
                    self.0.context.ddata.borrow_mut().as_mut_slice(),
                    stop,
                    tmp2_root,
                );
                for yi in y.iter_mut() {
                    *yi = -*yi;
                }
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpSens for DiffSlRoot<'_, M, CG> {
    fn sens_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.root_sens_sparsity.clone()
    }

    fn sens_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let stop = self.0.context.tmp_root.borrow();
        y.for_each_batch_host([x, v, &stop], |y, [x, v, stop], _| {
            self.0.context.compiler.set_inputs(
                v,
                self.0.context.sens_data.borrow_mut().as_mut_slice(),
                self.0.context.model_index,
            );
            self.0.context.compiler.calc_stop_sgrad(
                t,
                x,
                self.0.context.data.borrow_mut().as_mut_slice(),
                self.0.context.sens_data.borrow_mut().as_mut_slice(),
                stop,
                y,
            );
        });
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpSensAdjoint
    for DiffSlRoot<'_, M, CG>
{
    fn sens_transpose_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let stop = self.0.context.tmp_root.borrow();
        let mut tmp2_root = self.0.context.tmp2_root.borrow_mut();
        <M::V as Vector>::for_each_batch_mut_host(
            [y, &mut tmp2_root],
            [x, v, &stop],
            |[y, tmp2_root], [x, v, stop], _| {
                tmp2_root.copy_from_slice(v);
                self.0.context.sens_data.borrow_mut().fill(M::T::zero());
                self.0.context.compiler.calc_stop_srgrad(
                    t,
                    x,
                    self.0.context.data.borrow_mut().as_mut_slice(),
                    self.0.context.sens_data.borrow_mut().as_mut_slice(),
                    stop,
                    tmp2_root,
                );
                self.0
                    .context
                    .compiler
                    .get_inputs(y, self.0.context.sens_data.borrow().as_slice());
                for yi in y.iter_mut() {
                    *yi = -*yi;
                }
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOp for DiffSlReset<'_, M, CG> {
    fn call_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
        y.for_each_batch_host([x], |y, [x], _| {
            self.0
                .context
                .compiler
                .reset(t, x, self.0.context.data.borrow_mut().as_mut_slice(), y);
        });
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpJacobian for DiffSlReset<'_, M, CG> {
    fn jac_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let tmp = self.0.context.tmp.borrow();
        y.for_each_batch_host([x, v, &tmp], |y, [x, v, tmp], _| {
            self.0.context.ddata.borrow_mut().fill(M::T::zero());
            self.0.context.compiler.reset_grad(
                t,
                x,
                v,
                self.0.context.data.borrow_mut().as_mut_slice(),
                self.0.context.ddata.borrow_mut().as_mut_slice(),
                tmp,
                y,
            );
        });
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpAdjoint for DiffSlReset<'_, M, CG> {
    fn jac_transpose_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let tmp = self.0.context.tmp.borrow();
        let mut tmp2 = self.0.context.tmp2.borrow_mut();
        <M::V as Vector>::for_each_batch_mut_host(
            [y, &mut tmp2],
            [x, v, &tmp],
            |[y, tmp2], [x, v, tmp], _| {
                // copy v to tmp2
                tmp2.copy_from_slice(v);
                // zero out ddata
                self.0.context.ddata.borrow_mut().fill(M::T::zero());
                // zero y
                y.fill(M::T::zero());
                self.0.context.compiler.reset_rgrad(
                    t,
                    x,
                    y,
                    self.0.context.data.borrow_mut().as_mut_slice(),
                    self.0.context.ddata.borrow_mut().as_mut_slice(),
                    tmp,
                    tmp2,
                );
                // negate y
                for yi in y.iter_mut() {
                    *yi = -*yi;
                }
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpSens for DiffSlReset<'_, M, CG> {
    fn sens_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.reset_sens_sparsity.clone()
    }

    fn sens_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let tmp = self.0.context.tmp.borrow();
        y.for_each_batch_host([x, v, &tmp], |y, [x, v, tmp], _| {
            self.0.context.compiler.set_inputs(
                v,
                self.0.context.sens_data.borrow_mut().as_mut_slice(),
                self.0.context.model_index,
            );
            self.0.context.compiler.reset_sgrad(
                t,
                x,
                self.0.context.data.borrow_mut().as_mut_slice(),
                self.0.context.sens_data.borrow_mut().as_mut_slice(),
                tmp,
                y,
            );
        });
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpSensAdjoint
    for DiffSlReset<'_, M, CG>
{
    fn sens_transpose_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let tmp = self.0.context.tmp.borrow();
        let mut tmp2 = self.0.context.tmp2.borrow_mut();
        <M::V as Vector>::for_each_batch_mut_host(
            [y, &mut tmp2],
            [x, v, &tmp],
            |[y, tmp2], [x, v, tmp], _| {
                // copy v to tmp2
                tmp2.copy_from_slice(v);
                // zero out sens_data
                self.0.context.sens_data.borrow_mut().fill(M::T::zero());
                self.0.context.compiler.reset_srgrad(
                    t,
                    x,
                    self.0.context.data.borrow_mut().as_mut_slice(),
                    self.0.context.sens_data.borrow_mut().as_mut_slice(),
                    tmp,
                    tmp2,
                );
                // get inputs
                self.0
                    .context
                    .compiler
                    .get_inputs(y, self.0.context.sens_data.borrow().as_slice());
                // negate y
                for yi in y.iter_mut() {
                    *yi = -*yi;
                }
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOp for DiffSlOut<'_, M, CG> {
    fn call_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
        y.for_each_batch_host([x], |y, [x], _| {
            self.0.context.compiler.calc_out(
                t,
                x,
                self.0.context.data.borrow_mut().as_mut_slice(),
                y,
            );
        });
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpJacobian for DiffSlOut<'_, M, CG> {
    fn jacobian_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.out_sparsity.clone()
    }

    fn jacobian_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        if let Some(coloring) = &self.0.out_coloring {
            coloring.jacobian_inplace(self, x, t, y);
        } else {
            self._default_jacobian_inplace(x, t, y);
        }
    }

    fn jac_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let tmp_out = self.0.context.tmp_out.borrow();
        y.for_each_batch_host([x, v, &tmp_out], |y, [x, v, tmp_out], _| {
            // init ddata with all zero except for out
            let mut ddata = self.0.context.ddata.borrow_mut();
            ddata.fill(M::T::zero());
            self.0.context.compiler.calc_out_grad(
                t,
                x,
                v,
                self.0.context.data.borrow_mut().as_mut_slice(),
                ddata.as_mut_slice(),
                tmp_out,
                y,
            );
        });
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpAdjoint for DiffSlOut<'_, M, CG> {
    fn adjoint_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.out_adjoint_sparsity.clone()
    }

    fn adjoint_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        if let Some(coloring) = &self.0.out_adjoint_coloring {
            coloring.adjoint_inplace(self, x, t, y);
        } else {
            self._default_adjoint_inplace(x, t, y);
        }
    }

    fn jac_transpose_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let tmp_out = self.0.context.tmp_out.borrow();
        let mut tmp2_out = self.0.context.tmp2_out.borrow_mut();
        <M::V as Vector>::for_each_batch_mut_host(
            [y, &mut tmp2_out],
            [x, v, &tmp_out],
            |[y, tmp2_out], [x, v, tmp_out], _| {
                // init ddata with all zero except for out
                let mut ddata = self.0.context.ddata.borrow_mut();
                ddata.fill(M::T::zero());
                tmp2_out.copy_from_slice(v);
                // zero y
                y.fill(M::T::zero());
                self.0.context.compiler.calc_out_rgrad(
                    t,
                    x,
                    y,
                    self.0.context.data.borrow_mut().as_mut_slice(),
                    ddata.as_mut_slice(),
                    tmp_out,
                    tmp2_out,
                );
                // negate y
                for yi in y.iter_mut() {
                    *yi = -*yi;
                }
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpSens for DiffSlOut<'_, M, CG> {
    fn sens_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.out_sens_sparsity.clone()
    }

    fn sens_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        if let Some(coloring) = &self.0.out_sens_coloring {
            coloring.sens_inplace(self, x, t, y);
        } else {
            self._default_sens_inplace(x, t, y);
        }
    }

    fn sens_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let tmp_out = self.0.context.tmp_out.borrow();
        y.for_each_batch_host([x, v, &tmp_out], |y, [x, v, tmp_out], _| {
            // set inputs for sens_data
            self.0.context.compiler.set_inputs(
                v,
                self.0.context.sens_data.borrow_mut().as_mut_slice(),
                self.0.context.model_index,
            );
            self.0.context.compiler.calc_out_sgrad(
                t,
                x,
                self.0.context.data.borrow_mut().as_mut_slice(),
                self.0.context.sens_data.borrow_mut().as_mut_slice(),
                tmp_out,
                y,
            );
        });
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpSensAdjoint
    for DiffSlOut<'_, M, CG>
{
    fn sens_adjoint_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.out_sens_adjoint_sparsity.clone()
    }

    fn sens_adjoint_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        if let Some(coloring) = &self.0.out_sens_adjoint_coloring {
            coloring.sens_adjoint_inplace(self, x, t, y);
        } else {
            self._default_sens_adjoint_inplace(x, t, y);
        }
    }

    fn sens_transpose_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let tmp_out = self.0.context.tmp_out.borrow();
        let mut tmp2_out = self.0.context.tmp2_out.borrow_mut();
        <M::V as Vector>::for_each_batch_mut_host(
            [y, &mut tmp2_out],
            [x, v, &tmp_out],
            |[y, tmp2_out], [x, v, tmp_out], _| {
                let mut sens_data = self.0.context.sens_data.borrow_mut();
                // set outputs for sens_data (zero everything except for out)
                sens_data.fill(M::T::zero());
                tmp2_out.copy_from_slice(v);
                self.0.context.compiler.calc_out_srgrad(
                    t,
                    x,
                    self.0.context.data.borrow_mut().as_mut_slice(),
                    sens_data.as_mut_slice(),
                    tmp_out,
                    tmp2_out,
                );
                // set y to the result in inputs
                self.0.context.compiler.get_inputs(y, sens_data.as_slice());
                // negate y
                for yi in y.iter_mut() {
                    *yi = -*yi;
                }
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOp for DiffSlRhs<'_, M, CG> {
    fn call_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
        y.for_each_batch_host([x], |y, [x], _| {
            self.0
                .context
                .compiler
                .rhs(t, x, self.0.context.data.borrow_mut().as_mut_slice(), y);
        });
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpJacobian for DiffSlRhs<'_, M, CG> {
    fn jac_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let tmp = self.0.context.tmp.borrow();
        y.for_each_batch_host([x, v, &tmp], |y, [x, v, tmp], _| {
            self.0.context.ddata.borrow_mut().fill(M::T::zero());
            self.0.context.compiler.rhs_grad(
                t,
                x,
                v,
                self.0.context.data.borrow_mut().as_mut_slice(),
                self.0.context.ddata.borrow_mut().as_mut_slice(),
                tmp,
                y,
            );
        });
    }

    fn jacobian_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        if let Some(coloring) = &self.0.rhs_coloring {
            coloring.jacobian_inplace(self, x, t, y);
        } else {
            self._default_jacobian_inplace(x, t, y);
        }
    }
    fn jacobian_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.rhs_sparsity.clone()
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpAdjoint for DiffSlRhs<'_, M, CG> {
    fn jac_transpose_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let tmp = self.0.context.tmp.borrow();
        let mut tmp2 = self.0.context.tmp2.borrow_mut();
        <M::V as Vector>::for_each_batch_mut_host(
            [y, &mut tmp2],
            [x, v, &tmp],
            |[y, tmp2], [x, v, tmp], _| {
                // copy v to tmp2
                tmp2.copy_from_slice(v);
                // zero out ddata
                self.0.context.ddata.borrow_mut().fill(M::T::zero());
                // zero y
                y.fill(M::T::zero());
                self.0.context.compiler.rhs_rgrad(
                    t,
                    x,
                    y,
                    self.0.context.data.borrow_mut().as_mut_slice(),
                    self.0.context.ddata.borrow_mut().as_mut_slice(),
                    tmp,
                    tmp2,
                );
                // negate y
                for yi in y.iter_mut() {
                    *yi = -*yi;
                }
            },
        );
    }
    fn adjoint_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        // if we have a rhs_coloring and no rhs_adjoint_coloring, user has not called prep_adjoint
        // fail here
        if self.0.rhs_coloring.is_some() && self.0.rhs_adjoint_coloring.is_none() {
            panic!("Adjoint not prepared. Call prep_adjoint before calling adjoint_inplace");
        }
        if let Some(coloring) = &self.0.rhs_adjoint_coloring {
            coloring.adjoint_inplace(self, x, t, y);
        } else {
            self._default_adjoint_inplace(x, t, y);
        }
    }
    fn adjoint_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.rhs_adjoint_sparsity.clone()
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpSens for DiffSlRhs<'_, M, CG> {
    fn sens_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let tmp = self.0.context.tmp.borrow();
        y.for_each_batch_host([x, v, &tmp], |y, [x, v, tmp], _| {
            self.0.context.compiler.set_inputs(
                v,
                self.0.context.sens_data.borrow_mut().as_mut_slice(),
                self.0.context.model_index,
            );
            self.0.context.compiler.rhs_sgrad(
                t,
                x,
                self.0.context.data.borrow_mut().as_mut_slice(),
                self.0.context.sens_data.borrow_mut().as_mut_slice(),
                tmp,
                y,
            );
        });
    }
    fn sens_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        if let Some(coloring) = &self.0.rhs_sens_coloring {
            coloring.sens_inplace(self, x, t, y);
        } else {
            self._default_sens_inplace(x, t, y);
        }
    }
    fn sens_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.rhs_sens_sparsity.clone()
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpSensAdjoint
    for DiffSlRhs<'_, M, CG>
{
    fn sens_transpose_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        // todo: would rhs_srgrad ever use rr? I don't think so, but need to check
        let tmp = self.0.context.tmp.borrow();
        let mut tmp2 = self.0.context.tmp2.borrow_mut();
        <M::V as Vector>::for_each_batch_mut_host(
            [y, &mut tmp2],
            [x, v, &tmp],
            |[y, tmp2], [x, v, tmp], _| {
                // copy v to tmp2
                tmp2.copy_from_slice(v);
                // zero out sens_data
                self.0.context.sens_data.borrow_mut().fill(M::T::zero());
                self.0.context.compiler.rhs_srgrad(
                    t,
                    x,
                    self.0.context.data.borrow_mut().as_mut_slice(),
                    self.0.context.sens_data.borrow_mut().as_mut_slice(),
                    tmp,
                    tmp2,
                );
                // get inputs
                self.0
                    .context
                    .compiler
                    .get_inputs(y, self.0.context.sens_data.borrow().as_slice());
                // negate y
                for yi in y.iter_mut() {
                    *yi = -*yi;
                }
            },
        );
    }
    fn sens_adjoint_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
        if let Some(coloring) = &self.0.rhs_sens_adjoint_coloring {
            coloring.sens_adjoint_inplace(self, x, t, y);
        } else {
            self._default_sens_adjoint_inplace(x, t, y);
        }
    }
    fn sens_adjoint_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.rhs_sens_adjoint_sparsity.clone()
    }
}

/// Set `dst = -src`. The second-order adjoint results are linear in the adjoint seed, so a
/// negated seed gives the sign of [NonLinearOpAdjoint::jac_transpose_mul_inplace].
fn copy_negated<T: DiffSlScalar>(dst: &mut [T], src: &[T]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d = -*s;
    }
}

/// Helpers for the second-order derivatives, with the functions that diffsl compiles when
/// [DiffSlCompileOptions::second_order] is `true`. The trait impls call the functions one lane
/// at a time, and the lanes of `x` broadcast over the lanes of the other arguments (see the
/// [lane rule for directions](crate#lanes-of-directions)).
impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> DiffSlContext<M, CG> {
    /// Check that the module has the second-order functions, and borrow the data-sized
    /// buffers `[data, ddata, data_t, ddata_t]`.
    fn second_order_data(&self) -> [RefMut<'_, Vec<M::T>>; 4] {
        assert!(
            self.compiler.supports_second_order_autodiff(),
            "module does not support second-order autograd: create the DiffSlContext with \
             DiffSlCompileOptions {{ second_order: true, .. }} and the LLVM backend"
        );
        [
            self.data.borrow_mut(),
            self.ddata.borrow_mut(),
            self.sens_data.borrow_mut(),
            self.ddata_t.borrow_mut(),
        ]
    }

    /// Set `buf` to the data-sized seed of the parameter direction `v`. `set_inputs` is a
    /// linear copy, so this is also its derivative.
    fn seed_inputs(&self, v: &[M::T], buf: &mut [M::T]) {
        buf.fill(M::T::zero());
        self.compiler.set_inputs(v, buf, self.model_index);
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpHessian for DiffSlRhs<'_, M, CG> {
    /// `y = F_xx[u1,u2] + F_xp[u1,v2] + F_xp[u2,v1] + F_pp[v1,v2]`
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
        let c = &self.0.context;
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        let (mut rr, mut rr_t, mut drr) =
            (c.tmp.borrow_mut(), c.tmp2.borrow_mut(), c.tmp3.borrow_mut());
        // a read-only input of the function, the same for every lane
        let mut dyy_t = c.tmp4.borrow_mut();
        dyy_t.fill(M::T::zero());
        M::V::for_each_batch_mut_host(
            [y, &mut rr, &mut rr_t, &mut drr],
            [x, u1, v1, u2, v2, &dyy_t],
            |[y, rr, rr_t, drr], [x, u1, v1, u2, v2, dyy_t], _| {
                c.seed_inputs(v1, &mut ddata);
                c.seed_inputs(v2, &mut data_t);
                ddata_t.fill(M::T::zero());
                c.compiler.rhs_grad_grad(
                    t,
                    x,
                    u2,
                    u1,
                    dyy_t,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                    rr,
                    rr_t,
                    drr,
                    y,
                );
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpHessianAdjoint
    for DiffSlRhs<'_, M, CG>
{
    /// `y = -(F_xx[u] + F_xp[v])^T λ`
    fn hess_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        let c = &self.0.context;
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        let (mut rr, mut rr_t) = (c.tmp.borrow_mut(), c.tmp2.borrow_mut());
        let (mut drr, mut drr_t) = (c.tmp3.borrow_mut(), c.tmp4.borrow_mut());
        let mut dyy = c.tmp5.borrow_mut();
        M::V::for_each_batch_mut_host(
            [y, &mut rr, &mut rr_t, &mut drr, &mut drr_t, &mut dyy],
            [x, lambda, u, v],
            |[y, rr, rr_t, drr, drr_t, dyy], [x, lambda, u, v], _| {
                c.seed_inputs(v, &mut data_t);
                // the reverse-mode outputs are accumulators
                dyy.fill(M::T::zero());
                y.fill(M::T::zero());
                ddata.fill(M::T::zero());
                ddata_t.fill(M::T::zero());
                copy_negated(drr, lambda);
                drr_t.fill(M::T::zero());
                c.compiler.rhs_rgrad_grad(
                    t,
                    x,
                    u,
                    dyy,
                    y,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                    rr,
                    rr_t,
                    drr,
                    drr_t,
                );
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpSensHessianAdjoint
    for DiffSlRhs<'_, M, CG>
{
    /// `y = -(F_px[u] + F_pp[v])^T λ`
    fn sens_hess_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        let c = &self.0.context;
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        let (mut rr, mut rr_t) = (c.tmp.borrow_mut(), c.tmp2.borrow_mut());
        let (mut drr, mut drr_t) = (c.tmp3.borrow_mut(), c.tmp4.borrow_mut());
        M::V::for_each_batch_mut_host(
            [y, &mut rr, &mut rr_t, &mut drr, &mut drr_t],
            [x, lambda, u, v],
            |[y, rr, rr_t, drr, drr_t], [x, lambda, u, v], _| {
                c.seed_inputs(v, &mut data_t);
                ddata.fill(M::T::zero());
                ddata_t.fill(M::T::zero());
                copy_negated(drr, lambda);
                drr_t.fill(M::T::zero());
                c.compiler.rhs_srgrad_grad(
                    t,
                    x,
                    u,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                    rr,
                    rr_t,
                    drr,
                    drr_t,
                );
                c.compiler.get_inputs(y, ddata_t.as_slice());
            },
        );
    }
}

// `OdeEquations::out` gives a `DiffSlOut` only if the model has an `out` tensor, so the
// `calc_out_*` functions are never called for a model with no outputs

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpHessian for DiffSlOut<'_, M, CG> {
    /// `y = G_xx[u1,u2] + G_xp[u1,v2] + G_xp[u2,v1] + G_pp[v1,v2]`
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
        let c = &self.0.context;
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        let (mut out, mut out_t, mut dout) = (
            c.tmp_out.borrow_mut(),
            c.tmp2_out.borrow_mut(),
            c.tmp3_out.borrow_mut(),
        );
        // a read-only input of the function, the same for every lane
        let mut dyy_t = c.tmp.borrow_mut();
        dyy_t.fill(M::T::zero());
        M::V::for_each_batch_mut_host(
            [y, &mut out, &mut out_t, &mut dout],
            [x, u1, v1, u2, v2, &dyy_t],
            |[y, out, out_t, dout], [x, u1, v1, u2, v2, dyy_t], _| {
                c.seed_inputs(v1, &mut ddata);
                c.seed_inputs(v2, &mut data_t);
                ddata_t.fill(M::T::zero());
                c.compiler.calc_out_grad_grad(
                    t,
                    x,
                    u2,
                    u1,
                    dyy_t,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                    out,
                    out_t,
                    dout,
                    y,
                );
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpHessianAdjoint
    for DiffSlOut<'_, M, CG>
{
    /// `y = -(G_xx[u] + G_xp[v])^T λ`
    fn hess_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        let c = &self.0.context;
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        let (mut out, mut out_t) = (c.tmp_out.borrow_mut(), c.tmp2_out.borrow_mut());
        let (mut dout, mut dout_t) = (c.tmp3_out.borrow_mut(), c.tmp4_out.borrow_mut());
        let mut dyy = c.tmp.borrow_mut();
        M::V::for_each_batch_mut_host(
            [y, &mut out, &mut out_t, &mut dout, &mut dout_t, &mut dyy],
            [x, lambda, u, v],
            |[y, out, out_t, dout, dout_t, dyy], [x, lambda, u, v], _| {
                c.seed_inputs(v, &mut data_t);
                // the reverse-mode outputs are accumulators
                dyy.fill(M::T::zero());
                y.fill(M::T::zero());
                ddata.fill(M::T::zero());
                ddata_t.fill(M::T::zero());
                copy_negated(dout, lambda);
                dout_t.fill(M::T::zero());
                c.compiler.calc_out_rgrad_grad(
                    t,
                    x,
                    u,
                    dyy,
                    y,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                    out,
                    out_t,
                    dout,
                    dout_t,
                );
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpSensHessianAdjoint
    for DiffSlOut<'_, M, CG>
{
    /// `y = -(G_px[u] + G_pp[v])^T λ`
    fn sens_hess_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        let c = &self.0.context;
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        let (mut out, mut out_t) = (c.tmp_out.borrow_mut(), c.tmp2_out.borrow_mut());
        let (mut dout, mut dout_t) = (c.tmp3_out.borrow_mut(), c.tmp4_out.borrow_mut());
        M::V::for_each_batch_mut_host(
            [y, &mut out, &mut out_t, &mut dout, &mut dout_t],
            [x, lambda, u, v],
            |[y, out, out_t, dout, dout_t], [x, lambda, u, v], _| {
                c.seed_inputs(v, &mut data_t);
                ddata.fill(M::T::zero());
                ddata_t.fill(M::T::zero());
                copy_negated(dout, lambda);
                dout_t.fill(M::T::zero());
                c.compiler.calc_out_srgrad_grad(
                    t,
                    x,
                    u,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                    out,
                    out_t,
                    dout,
                    dout_t,
                );
                c.compiler.get_inputs(y, ddata_t.as_slice());
            },
        );
    }
}

// `OdeEquations::reset` gives a `DiffSlReset` only if the model has a reset tensor, and the
// `reset_*` functions return at once if the reset output is empty

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpHessian for DiffSlReset<'_, M, CG> {
    /// `y = G_xx[u1,u2] + G_xp[u1,v2] + G_xp[u2,v1] + G_pp[v1,v2]`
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
        let c = &self.0.context;
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        let (mut reset, mut reset_t, mut dreset) =
            (c.tmp.borrow_mut(), c.tmp2.borrow_mut(), c.tmp3.borrow_mut());
        // a read-only input of the function, the same for every lane
        let mut dyy_t = c.tmp4.borrow_mut();
        dyy_t.fill(M::T::zero());
        M::V::for_each_batch_mut_host(
            [y, &mut reset, &mut reset_t, &mut dreset],
            [x, u1, v1, u2, v2, &dyy_t],
            |[y, reset, reset_t, dreset], [x, u1, v1, u2, v2, dyy_t], _| {
                c.seed_inputs(v1, &mut ddata);
                c.seed_inputs(v2, &mut data_t);
                ddata_t.fill(M::T::zero());
                c.compiler.reset_grad_grad(
                    t,
                    x,
                    u2,
                    u1,
                    dyy_t,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                    reset,
                    reset_t,
                    dreset,
                    y,
                );
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpHessianAdjoint
    for DiffSlReset<'_, M, CG>
{
    /// `y = -(G_xx[u] + G_xp[v])^T λ`
    fn hess_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        let c = &self.0.context;
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        let (mut reset, mut reset_t) = (c.tmp.borrow_mut(), c.tmp2.borrow_mut());
        let (mut dreset, mut dreset_t) = (c.tmp3.borrow_mut(), c.tmp4.borrow_mut());
        let mut dyy = c.tmp5.borrow_mut();
        M::V::for_each_batch_mut_host(
            [
                y,
                &mut reset,
                &mut reset_t,
                &mut dreset,
                &mut dreset_t,
                &mut dyy,
            ],
            [x, lambda, u, v],
            |[y, reset, reset_t, dreset, dreset_t, dyy], [x, lambda, u, v], _| {
                c.seed_inputs(v, &mut data_t);
                // the reverse-mode outputs are accumulators
                dyy.fill(M::T::zero());
                y.fill(M::T::zero());
                ddata.fill(M::T::zero());
                ddata_t.fill(M::T::zero());
                copy_negated(dreset, lambda);
                dreset_t.fill(M::T::zero());
                c.compiler.reset_rgrad_grad(
                    t,
                    x,
                    u,
                    dyy,
                    y,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                    reset,
                    reset_t,
                    dreset,
                    dreset_t,
                );
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpSensHessianAdjoint
    for DiffSlReset<'_, M, CG>
{
    /// `y = -(G_px[u] + G_pp[v])^T λ`
    fn sens_hess_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        let c = &self.0.context;
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        let (mut reset, mut reset_t) = (c.tmp.borrow_mut(), c.tmp2.borrow_mut());
        let (mut dreset, mut dreset_t) = (c.tmp3.borrow_mut(), c.tmp4.borrow_mut());
        M::V::for_each_batch_mut_host(
            [y, &mut reset, &mut reset_t, &mut dreset, &mut dreset_t],
            [x, lambda, u, v],
            |[y, reset, reset_t, dreset, dreset_t], [x, lambda, u, v], _| {
                c.seed_inputs(v, &mut data_t);
                ddata.fill(M::T::zero());
                ddata_t.fill(M::T::zero());
                copy_negated(dreset, lambda);
                dreset_t.fill(M::T::zero());
                c.compiler.reset_srgrad_grad(
                    t,
                    x,
                    u,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                    reset,
                    reset_t,
                    dreset,
                    dreset_t,
                );
                c.compiler.get_inputs(y, ddata_t.as_slice());
            },
        );
    }
}

// `OdeEquations::root` gives a `DiffSlRoot` only if the model has a stop tensor, so the
// `calc_stop_*` functions are never called for a model with no stop function. The stop output
// has `nroots` rows, so it uses the root-sized buffers.

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpHessian for DiffSlRoot<'_, M, CG> {
    /// `y = r_xx[u1,u2] + r_xp[u1,v2] + r_xp[u2,v1] + r_pp[v1,v2]`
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
        let c = &self.0.context;
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        let (mut stop, mut stop_t, mut dstop) = (
            c.tmp_root.borrow_mut(),
            c.tmp2_root.borrow_mut(),
            c.tmp3_root.borrow_mut(),
        );
        // a read-only input of the function, the same for every lane
        let mut dyy_t = c.tmp.borrow_mut();
        dyy_t.fill(M::T::zero());
        M::V::for_each_batch_mut_host(
            [y, &mut stop, &mut stop_t, &mut dstop],
            [x, u1, v1, u2, v2, &dyy_t],
            |[y, stop, stop_t, dstop], [x, u1, v1, u2, v2, dyy_t], _| {
                c.seed_inputs(v1, &mut ddata);
                c.seed_inputs(v2, &mut data_t);
                ddata_t.fill(M::T::zero());
                c.compiler.calc_stop_grad_grad(
                    t,
                    x,
                    u2,
                    u1,
                    dyy_t,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                    stop,
                    stop_t,
                    dstop,
                    y,
                );
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpHessianAdjoint
    for DiffSlRoot<'_, M, CG>
{
    /// `y = -(r_xx[u] + r_xp[v])^T λ`
    fn hess_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        let c = &self.0.context;
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        let (mut stop, mut stop_t) = (c.tmp_root.borrow_mut(), c.tmp2_root.borrow_mut());
        let (mut dstop, mut dstop_t) = (c.tmp3_root.borrow_mut(), c.tmp4_root.borrow_mut());
        let mut dyy = c.tmp.borrow_mut();
        M::V::for_each_batch_mut_host(
            [
                y,
                &mut stop,
                &mut stop_t,
                &mut dstop,
                &mut dstop_t,
                &mut dyy,
            ],
            [x, lambda, u, v],
            |[y, stop, stop_t, dstop, dstop_t, dyy], [x, lambda, u, v], _| {
                c.seed_inputs(v, &mut data_t);
                // the reverse-mode outputs are accumulators
                dyy.fill(M::T::zero());
                y.fill(M::T::zero());
                ddata.fill(M::T::zero());
                ddata_t.fill(M::T::zero());
                copy_negated(dstop, lambda);
                dstop_t.fill(M::T::zero());
                c.compiler.calc_stop_rgrad_grad(
                    t,
                    x,
                    u,
                    dyy,
                    y,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                    stop,
                    stop_t,
                    dstop,
                    dstop_t,
                );
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> NonLinearOpSensHessianAdjoint
    for DiffSlRoot<'_, M, CG>
{
    /// `y = -(r_px[u] + r_pp[v])^T λ`
    fn sens_hess_transpose_mul_inplace(
        &self,
        x: &Self::V,
        t: Self::T,
        lambda: &Self::V,
        u: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        let c = &self.0.context;
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        let (mut stop, mut stop_t) = (c.tmp_root.borrow_mut(), c.tmp2_root.borrow_mut());
        let (mut dstop, mut dstop_t) = (c.tmp3_root.borrow_mut(), c.tmp4_root.borrow_mut());
        M::V::for_each_batch_mut_host(
            [y, &mut stop, &mut stop_t, &mut dstop, &mut dstop_t],
            [x, lambda, u, v],
            |[y, stop, stop_t, dstop, dstop_t], [x, lambda, u, v], _| {
                c.seed_inputs(v, &mut data_t);
                ddata.fill(M::T::zero());
                ddata_t.fill(M::T::zero());
                copy_negated(dstop, lambda);
                dstop_t.fill(M::T::zero());
                c.compiler.calc_stop_srgrad_grad(
                    t,
                    x,
                    u,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                    stop,
                    stop_t,
                    dstop,
                    dstop_t,
                );
                c.compiler.get_inputs(y, ddata_t.as_slice());
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> ConstantOpHessian for DiffSlInit<'_, M, CG> {
    /// `y = y0_pp[v1, v2]`
    fn hess_mul_inplace(&self, _t: Self::T, v1: &Self::V, v2: &Self::V, y: &mut Self::V) {
        let c = &self.0.context;
        let (mut yy, mut yy_t, mut dyy) =
            (c.tmp.borrow_mut(), c.tmp2.borrow_mut(), c.tmp3.borrow_mut());
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        M::V::for_each_batch_mut_host(
            [y, &mut yy, &mut yy_t, &mut dyy],
            [v1, v2],
            |[y, yy, yy_t, dyy], [v1, v2], _| {
                c.seed_inputs(v1, &mut ddata);
                c.seed_inputs(v2, &mut data_t);
                ddata_t.fill(M::T::zero());
                c.compiler.set_u0_grad_grad(
                    yy,
                    yy_t,
                    dyy,
                    y,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                );
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> ConstantOpSensHessianAdjoint
    for DiffSlInit<'_, M, CG>
{
    /// `y = -(y0_pp[v])^T λ`
    fn sens_hess_transpose_mul_inplace(
        &self,
        _t: Self::T,
        lambda: &Self::V,
        v: &Self::V,
        y: &mut Self::V,
    ) {
        let c = &self.0.context;
        let (mut yy, mut yy_t) = (c.tmp.borrow_mut(), c.tmp2.borrow_mut());
        let (mut dyy, mut dyy_t) = (c.tmp3.borrow_mut(), c.tmp4.borrow_mut());
        let [mut data, mut ddata, mut data_t, mut ddata_t] = c.second_order_data();
        M::V::for_each_batch_mut_host(
            [y, &mut yy, &mut yy_t, &mut dyy, &mut dyy_t],
            [lambda, v],
            |[y, yy, yy_t, dyy, dyy_t], [lambda, v], _| {
                c.seed_inputs(v, &mut data_t);
                ddata.fill(M::T::zero());
                ddata_t.fill(M::T::zero());
                copy_negated(dyy, lambda);
                dyy_t.fill(M::T::zero());
                c.compiler.set_u0_rgrad_grad(
                    yy,
                    yy_t,
                    dyy,
                    dyy_t,
                    data.as_mut_slice(),
                    data_t.as_mut_slice(),
                    ddata.as_mut_slice(),
                    ddata_t.as_mut_slice(),
                );
                c.compiler.get_inputs(y, ddata_t.as_slice());
            },
        );
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> LinearOp for DiffSlMass<'_, M, CG> {
    fn gemv_inplace(&self, x: &Self::V, t: Self::T, beta: Self::T, y: &mut Self::V) {
        let mut tmp = self.0.context.tmp.borrow_mut();
        <M::V as Vector>::for_each_batch_mut_host([y, &mut tmp], [x], |[y, tmp], [x], _| {
            self.0.context.compiler.mass(
                t,
                x,
                self.0.context.data.borrow_mut().as_mut_slice(),
                tmp,
            );

            // y = tmp + beta * y
            for (y, tmp) in y.iter_mut().zip(tmp.iter()) {
                *y = *tmp + beta * *y;
            }
        });
    }

    fn matrix_inplace(&self, t: Self::T, y: &mut Self::M) {
        if let Some(coloring) = &self.0.mass_coloring {
            coloring.matrix_inplace(self, t, y);
        } else {
            self._default_matrix_inplace(t, y);
        }
    }
    fn sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.mass_sparsity.clone()
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> LinearOpTranspose for DiffSlMass<'_, M, CG> {
    fn gemv_transpose_inplace(&self, x: &Self::V, t: Self::T, beta: Self::T, y: &mut Self::V) {
        let mut tmp = self.0.context.tmp.borrow_mut();
        <M::V as Vector>::for_each_batch_mut_host([y, &mut tmp], [x], |[y, tmp], [x], _| {
            // scale y by beta
            for y in y.iter_mut() {
                *y *= beta;
            }

            // copy x to tmp
            tmp.copy_from_slice(x);

            // zero out ddata
            self.0.context.ddata.borrow_mut().fill(M::T::zero());

            // y += M^T x + beta * y
            self.0.context.compiler.mass_rgrad(
                t,
                y,
                self.0.context.data.borrow_mut().as_mut_slice(),
                self.0.context.ddata.borrow_mut().as_mut_slice(),
                tmp,
            );
        });
    }

    fn transpose_inplace(&self, t: Self::T, y: &mut Self::M) {
        if let Some(coloring) = &self.0.mass_transpose_coloring {
            coloring.transpose_inplace(self, t, y);
        } else {
            self._default_transpose_inplace(t, y);
        }
    }
    fn transpose_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.0.mass_transpose_sparsity.clone()
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> Op for DiffSl<M, CG> {
    type M = M;
    type T = M::T;
    type V = M::V;
    type C = M::C;

    fn nstates(&self) -> usize {
        self.context.nstates
    }
    fn nout(&self) -> usize {
        if self.context.has_out {
            self.context.nout
        } else {
            self.context.nstates
        }
    }
    fn nparams(&self) -> usize {
        self.context.nparams
    }
    fn context(&self) -> &Self::C {
        &self.context.ctx
    }
}

impl<'a, M: Matrix<T: DiffSlScalar>, CG: CodegenModule> OdeEquationsRef<'a> for DiffSl<M, CG> {
    type Mass = DiffSlMass<'a, M, CG>;
    type Rhs = DiffSlRhs<'a, M, CG>;
    type Root = DiffSlRoot<'a, M, CG>;
    type Init = DiffSlInit<'a, M, CG>;
    type Out = DiffSlOut<'a, M, CG>;
    type Reset = DiffSlReset<'a, M, CG>;
}

impl<M: Matrix<T: DiffSlScalar>, CG: CodegenModule> OdeEquations for DiffSl<M, CG> {
    fn rhs(&self) -> DiffSlRhs<'_, M, CG> {
        DiffSlRhs(self)
    }

    fn mass(&self) -> Option<DiffSlMass<'_, M, CG>> {
        self.context.has_mass.then_some(DiffSlMass(self))
    }

    fn root(&self) -> Option<DiffSlRoot<'_, M, CG>> {
        self.context.has_root.then_some(DiffSlRoot(self))
    }

    fn init(&self) -> DiffSlInit<'_, M, CG> {
        DiffSlInit(self)
    }

    fn out(&self) -> Option<DiffSlOut<'_, M, CG>> {
        self.context.has_out.then_some(DiffSlOut(self))
    }

    fn reset(&self) -> Option<DiffSlReset<'_, M, CG>> {
        self.context.has_reset.then_some(DiffSlReset(self))
    }

    fn set_params(&mut self, p: &Self::V) {
        // `set_params` preserves the current model index.
        self.set_params_and_model(p, self.context.model_index);
    }

    fn set_model_index(&mut self, m: usize) {
        self.context.model_index = m as u32;
        let mut p = M::V::zeros(self.nparams(), self.context.ctx.clone());
        self.get_params(&mut p);
        self.set_params_and_model(&p, self.context.model_index);
    }

    fn get_params(&self, p: &mut Self::V) {
        p.for_each_batch_host([], |p, _, _| {
            self.context
                .compiler
                .get_inputs(p, self.context.data.borrow().as_slice());
        });
    }
}

#[cfg(test)]
mod tests {
    use diffsl::execution::{
        module::{CodegenModuleCompile, CodegenModuleJit},
        scalar::Scalar as DiffSlScalar,
    };
    #[cfg(feature = "diffsl-llvm")]
    use diffsl::ObjectModule;

    use crate::{
        matrix::MatrixRef, ConstantOp, Context, DefaultDenseMatrix, DefaultSolver, Matrix,
        NonLinearOpAdjoint, NonLinearOpSens, NonLinearOpSensAdjoint, OdeEquations, Vector,
        VectorRef,
    };
    // Re-imports only needed for certain cfg-gated test paths.
    // Keep as public (but unused) for those feature combinations.
    #[allow(unused_imports)]
    use crate::{
        op::{
            linear_op::LinearOp,
            nonlinear_op::{NonLinearOp, NonLinearOpJacobian},
        },
        scalar::Scalar,
        DenseMatrix, DiffSlCompileOptions, DiffSlContext, DiffsolError, OdeBuilder,
        OdeSolverMethod, VectorView,
    };
    #[allow(unused_imports)]
    use num_traits::ToPrimitive;

    use super::DiffSl;
    use num_traits::{FromPrimitive, One, Zero};
    use paste::paste;
    #[cfg(feature = "diffsl-llvm")]
    use serde_json;

    /// Macro to generate test functions for all combinations of backend (cranelift/llvm) and scalar type (f32/f64)
    ///
    /// Usage: `generate_tests!(test_name, generic_test_function);`
    ///
    /// This will generate 4 test functions:
    /// - {test_name}_cranelift_f64
    /// - {test_name}_cranelift_f32
    /// - {test_name}_llvm_f64
    /// - {test_name}_llvm_f32
    ///
    /// Example:
    /// ```
    /// fn my_test<M: CodegenModuleCompile + CodegenModuleJit, T: Scalar>() { ... }
    /// generate_tests!(my_test);
    /// ```
    macro_rules! generate_tests {
        ($test_fn:ident) => {
            generate_tests!(@impl $test_fn, cranelift_dense_f64, crate::CraneliftJitModule, crate::NalgebraMat<f64>, "diffsl-cranelift");
            generate_tests!(@impl $test_fn, cranelift_sparse_f64, crate::CraneliftJitModule, crate::FaerSparseMat<f64>, "diffsl-cranelift");
            generate_tests!(@impl $test_fn, cranelift_dense_f32, crate::CraneliftJitModule, crate::NalgebraMat<f32>, "diffsl-cranelift");
            generate_tests!(@impl $test_fn, cranelift_sparse_f32, crate::CraneliftJitModule, crate::FaerSparseMat<f32>, "diffsl-cranelift");
            generate_tests!(@impl $test_fn, llvm_dense_f64, crate::LlvmModule, crate::NalgebraMat<f64>, "diffsl-llvm");
            generate_tests!(@impl $test_fn, llvm_sparse_f64, crate::LlvmModule, crate::FaerSparseMat<f64>, "diffsl-llvm");
            generate_tests!(@impl $test_fn, llvm_dense_f32, crate::LlvmModule, crate::NalgebraMat<f32>, "diffsl-llvm");
            generate_tests!(@impl $test_fn, llvm_sparse_f32, crate::LlvmModule, crate::FaerSparseMat<f32>, "diffsl-llvm");
        };
        (@impl $test_fn:ident, $variant:ident, $module:ty, $matrix:ty, $feature:literal) => {
            paste! {
                #[cfg(feature = $feature)]
                #[test]
                fn [<$test_fn _ $variant>]() {
                    $test_fn::<$module, $matrix>();
                }
            }
        };
    }

    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    generate_tests!(diffsl_logistic_growth);
    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    generate_tests!(diffsl_logistic_growth_with_model_index);
    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    generate_tests!(diffsl_reset_call_and_jac_mul);
    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    generate_tests!(diffsl_context_handles_thread_modes);
    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    generate_tests!(diffsl_context_reports_parser_and_compiler_errors);
    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    generate_tests!(diffsl_root_and_output_operators_work);

    // Sensitivity and reverse-mode (adjoint) require LLVM — Cranelift supports neither.
    macro_rules! generate_tests_llvm_only {
        ($test_fn:ident) => {
            generate_tests!(@impl $test_fn, llvm_dense_f64, crate::LlvmModule, crate::NalgebraMat<f64>, "diffsl-llvm");
            generate_tests!(@impl $test_fn, llvm_sparse_f64, crate::LlvmModule, crate::FaerSparseMat<f64>, "diffsl-llvm");
        };
    }

    generate_tests_llvm_only!(diffsl_mass_transpose_non_symmetric);
    generate_tests_llvm_only!(diffsl_reset_sens_and_adjoint_gradients);
    generate_tests_llvm_only!(diffsl_root_sens_gradients);
    generate_tests_llvm_only!(diffsl_out_adjoint_nonlinear);
    generate_tests_llvm_only!(diffsl_out_adjoint_full_solve);
    generate_tests_llvm_only!(test_adjoint_fwd_sens_consistency_out_mass_alg);
    generate_tests_llvm_only!(test_adjoint_fwd_sens_consistency_out_mass);
    generate_tests_llvm_only!(test_adjoint_fwd_sens_consistency_out);
    generate_tests_llvm_only!(test_adjoint_fwd_sens_consistency_no_out_mass_alg);
    generate_tests_llvm_only!(test_adjoint_fwd_sens_consistency_no_out_mass);
    generate_tests_llvm_only!(test_adjoint_fwd_sens_consistency_no_out);
    generate_tests_llvm_only!(test_adjoint_fwd_sens_consistency_alg_output);
    generate_tests_llvm_only!(test_adjoint_fwd_sens_consistency_out_mass_alg_diff);
    generate_tests_llvm_only!(test_adjoint_fwd_sens_consistency_out_mass_alg_param_out);
    /// Tests forward evaluation and Jacobian-vector product for DiffSlReset.
    /// Runs on all backends (Cranelift + LLVM).
    ///
    /// Model: reset_i { 2 * y + a, z + a }  with a=3, (y,z)=(3,2), t=0.
    ///   J = d(reset)/d(x) = [[2, 0], [0, 1]]
    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    fn diffsl_reset_call_and_jac_mul<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        let text = "
            in { a = 1 }
            u_i {
                y = a,
                z = 2,
            }
            F_i {
                y,
                z,
            }
            reset_i {
                2 * y + a,
                z + a,
            }
            stop_i {
                y - 0.5,
            }
            out_i {
                y,
                z,
            }
        ";

        let ctx = M::C::default();
        let a = M::T::from_f64(3.0).unwrap();
        let p = ctx.vector_from_vec(vec![a]);
        let mut eqn = DiffSl::<M, CG>::compile(text, ctx.clone(), false).unwrap();
        eqn.set_params(&p);

        // x = (y, z) = (a, 2) = (3, 2) after set_params
        let x = eqn.init().call(M::T::zero());
        let t = M::T::zero();
        let reset_op = eqn.reset().expect("model must have a reset operator");

        // reset(x, t) = [2*3+3, 2+3] = [9, 5]
        let reset_val = reset_op.call(&x, t);
        let reset_expected = ctx.vector_from_vec(vec![
            M::T::from_f64(9.0).unwrap(),
            M::T::from_f64(5.0).unwrap(),
        ]);
        reset_val.assert_eq_st(&reset_expected, M::T::from_f64(1e-10).unwrap());

        // jac_mul: J*v, J=[[2,0],[0,1]], v=[3,-1] => [6,-1]
        let v = ctx.vector_from_vec(vec![M::T::from_f64(3.0).unwrap(), -M::T::one()]);
        let mut y = ctx.vector_from_vec(vec![M::T::zero(), M::T::zero()]);
        reset_op.jac_mul_inplace(&x, t, &v, &mut y);
        let jac_mul_expected =
            ctx.vector_from_vec(vec![M::T::from_f64(6.0).unwrap(), -M::T::one()]);
        y.assert_eq_st(&jac_mul_expected, M::T::from_f64(1e-10).unwrap());
    }

    /// Tests sensitivity and adjoint gradient products for DiffSlReset.
    /// Requires LLVM — Cranelift does not compile sensitivity or reverse-mode autograd.
    ///
    /// Model: reset_i { 2 * y + a, z + a }  with a=3, (y,z)=(3,2), t=0.
    ///   d(reset)/d(a) = [1, 1]
    ///   J^T = [[2, 0], [0, 1]] (diagonal, same as J)
    ///
    /// Note: jac_transpose_mul and sens_transpose_mul return negated values
    ///       (same convention as rhs adjoint).
    #[allow(dead_code)]
    fn diffsl_reset_sens_and_adjoint_gradients<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        let text = "
            in { a = 1 }
            u_i {
                y = a,
                z = 2,
            }
            F_i {
                y,
                z,
            }
            reset_i {
                2 * y + a,
                z + a,
            }
            stop_i {
                y - 0.5,
            }
            out_i {
                y,
                z,
            }
        ";

        let ctx = M::C::default();
        let a = M::T::from_f64(3.0).unwrap();
        let p = ctx.vector_from_vec(vec![a]);
        let mut eqn = DiffSl::<M, CG>::compile(text, ctx.clone(), false).unwrap();
        eqn.set_params(&p);

        let x = eqn.init().call(M::T::zero());
        let t = M::T::zero();
        let reset_op = eqn.reset().expect("model must have a reset operator");

        let v = ctx.vector_from_vec(vec![M::T::from_f64(3.0).unwrap(), -M::T::one()]);

        // sens_mul: (d_reset/d_a)*vp, d/da=[1,1], vp=[2] => [2,2]
        let vp = ctx.vector_from_vec(vec![M::T::from_f64(2.0).unwrap()]);
        let mut y = ctx.vector_from_vec(vec![M::T::zero(), M::T::zero()]);
        reset_op.sens_mul_inplace(&x, t, &vp, &mut y);
        let sens_expected = ctx.vector_from_vec(vec![
            M::T::from_f64(2.0).unwrap(),
            M::T::from_f64(2.0).unwrap(),
        ]);
        y.assert_eq_st(&sens_expected, M::T::from_f64(1e-10).unwrap());

        // jac_transpose_mul: -J^T*v, J=[[2,0],[0,1]], v=[3,-1] => -[6,-1] = [-6,1]
        let mut y = ctx.vector_from_vec(vec![M::T::zero(), M::T::zero()]);
        reset_op.jac_transpose_mul_inplace(&x, t, &v, &mut y);
        let jac_adj_expected =
            ctx.vector_from_vec(vec![M::T::from_f64(-6.0).unwrap(), M::T::one()]);
        y.assert_eq_st(&jac_adj_expected, M::T::from_f64(1e-10).unwrap());

        // sens_transpose_mul: -(d_reset/d_a)^T*v = -(1*3 + 1*(-1)) = -2
        let mut y_p = ctx.vector_from_vec(vec![M::T::zero()]);
        reset_op.sens_transpose_mul_inplace(&x, t, &v, &mut y_p);
        let sens_adj_expected = ctx.vector_from_vec(vec![M::T::from_f64(-2.0).unwrap()]);
        y_p.assert_eq_st(&sens_adj_expected, M::T::from_f64(1e-10).unwrap());
    }

    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    fn diffsl_logistic_growth<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        let text = "
            in_i { r = 1, k = 1 }
            u_i {
                y = 0.1,
                z = 0,
            }
            dudt_i {
                dydt = 0,
                dzdt = 0,
            }
            M_i {
                dydt,
                0,
            }
            F_i {
                (r * y) * (1 - (y / k)),
                (2 * y) - z,
            }
            out_i {
                3 * y,
                4 * z,
            }
        ";

        let k = M::T::one();
        let r = M::T::one();
        let ctx = M::C::default();
        let context =
            DiffSlContext::<M, CG>::new(text, DiffSlCompileOptions::default(), ctx.clone())
                .unwrap();
        let p = ctx.vector_from_vec(vec![r, k]);
        let mut eqn = DiffSl::from_context(context, false);
        eqn.set_params(&p);

        // test that the initial values look ok
        let y0 = M::T::from_f64(0.1).unwrap();
        let init = eqn.init().call(M::T::zero());
        let init_expect = ctx.vector_from_vec(vec![y0, M::T::zero()]);
        init.assert_eq_st(&init_expect, M::T::from_f64(1e-10).unwrap());
        let rhs = eqn.rhs().call(&init, M::T::zero());
        let rhs_expect = ctx.vector_from_vec(vec![
            r * y0 * (M::T::one() - y0 / k),
            M::T::from_f64(2.0).unwrap() * y0,
        ]);
        rhs.assert_eq_st(&rhs_expect, M::T::from_f64(1e-10).unwrap());
        let v = ctx.vector_from_vec(vec![M::T::one(), M::T::one()]);
        let rhs_jac = eqn.rhs().jac_mul(&init, M::T::zero(), &v);
        let rhs_jac_expect =
            ctx.vector_from_vec(vec![r * (M::T::one() - y0 / k) - r * y0 / k, M::T::one()]);
        rhs_jac.assert_eq_st(&rhs_jac_expect, M::T::from_f64(1e-10).unwrap());
        let mut mass_y = ctx.vector_from_vec(vec![M::T::zero(), M::T::zero()]);
        let v = ctx.vector_from_vec(vec![M::T::one(), M::T::one()]);
        eqn.mass()
            .unwrap()
            .call_inplace(&v, M::T::zero(), &mut mass_y);
        let mass_y_expect = ctx.vector_from_vec(vec![M::T::one(), M::T::zero()]);
        mass_y.assert_eq_st(&mass_y_expect, M::T::from_f64(1e-10).unwrap());

        // solver a bit and check the state and output
        let atol = 1e-4;
        let rtol = 1e-4;
        let problem = OdeBuilder::<M>::new()
            .p([r.to_f64().unwrap(), k.to_f64().unwrap()])
            .atol([atol])
            .rtol(rtol)
            .build_from_eqn(eqn)
            .unwrap();
        let mut solver = problem.bdf::<<M as DefaultSolver>::LS>().unwrap();
        let t = M::T::one();
        let (ys, ts, _stop_reason) = solver.solve(t).unwrap();
        for (i, t) in ts.iter().enumerate() {
            let y_expect = k / (M::T::one() + (k - y0) * (-r * *t).exp() / y0);
            let z_expect = M::T::from_f64(2.0).unwrap() * y_expect;
            let expected_out = ctx.vector_from_vec(vec![
                M::T::from_f64(3.0).unwrap() * y_expect,
                M::T::from_f64(4.0).unwrap() * z_expect,
            ]);
            ys.column(i).into_owned().assert_eq_norm(
                &expected_out,
                &problem.atol,
                problem.rtol,
                M::T::from_f64(10.0).unwrap(),
            );
        }

        // do it again with some explicit t_evals
        let t_evals = vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0];
        let t_evals = t_evals
            .into_iter()
            .map(|t| M::T::from_f64(t).unwrap())
            .collect::<Vec<_>>();
        let mut solver = problem.bdf::<<M as DefaultSolver>::LS>().unwrap();
        let (ys, _stop_reason) = solver.solve_dense(&t_evals).unwrap();
        for (i, t) in t_evals.iter().enumerate() {
            let y_expect = k / (M::T::one() + (k - y0) * (-r * *t).exp() / y0);
            let z_expect = M::T::from_f64(2.0).unwrap() * y_expect;
            let expected_out = ctx.vector_from_vec(vec![
                M::T::from_f64(3.0).unwrap() * y_expect,
                M::T::from_f64(4.0).unwrap() * z_expect,
            ]);
            ys.column(i).into_owned().assert_eq_norm(
                &expected_out,
                &problem.atol,
                problem.rtol,
                M::T::from_f64(10.0).unwrap(),
            );
        }
    }

    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    fn diffsl_context_handles_thread_modes<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >() {
        let text = "
            in_i { r = 1 }
            u_i { y = 0.1 }
            F_i { r * y }
            out_i { y }
        ";

        for nthreads in [0, 1, 4] {
            let context = DiffSlContext::<M, CG>::new(
                text,
                DiffSlCompileOptions {
                    nthreads,
                    ..Default::default()
                },
                M::C::default(),
            )
            .unwrap();
            assert_eq!(context.nstates, 1);
            assert_eq!(context.nparams, 1);
            assert_eq!(context.nout, 1);
            assert!(!context.has_mass);
            assert!(!context.has_root);
            assert!(!context.has_reset);
            assert!(context.has_out);
        }
    }

    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    fn diffsl_context_reports_parser_and_compiler_errors<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >() {
        let parser_err = match DiffSlContext::<M, CG>::new(
            "this is not diffsl",
            DiffSlCompileOptions::default(),
            M::C::default(),
        ) {
            Ok(_) => panic!("expected parser error"),
            Err(err) => err,
        };
        assert!(matches!(parser_err, DiffsolError::DiffslParserError(_)));

        let compiler_err = match DiffSlContext::<M, CG>::new(
            "
                u_i { y = 1 }
                F_i { missing_symbol }
            ",
            DiffSlCompileOptions::default(),
            M::C::default(),
        ) {
            Ok(_) => panic!("expected compiler error"),
            Err(err) => err,
        };
        assert!(matches!(compiler_err, DiffsolError::DiffslCompilerError(_)));
    }

    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    fn diffsl_root_and_output_operators_work<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        let text = "
            in_i { a = 1 }
            u_i {
                y = a,
                z = 2,
            }
            F_i {
                y,
                z,
            }
            stop_i {
                y - 0.5,
            }
            reset_i {
                2 * y + a,
                z + a,
            }
            out_i {
                3 * y,
                4 * z,
            }
        ";

        let ctx = M::C::default();
        let mut eqn = DiffSl::<M, CG>::compile(text, ctx.clone(), false).unwrap();
        let p = ctx.vector_from_vec(vec![M::T::from_f64(3.0).unwrap()]);
        eqn.set_params(&p);

        let x = eqn.init().call(M::T::zero());
        let root = eqn.root().unwrap().call(&x, M::T::zero());
        root.assert_eq_st(
            &ctx.vector_from_vec(vec![M::T::from_f64(2.5).unwrap()]),
            M::T::from_f64(1e-10).unwrap(),
        );

        let root_op = eqn.root().unwrap();
        let v = ctx.vector_from_vec(vec![M::T::from_f64(2.0).unwrap(), -M::T::one()]);
        let mut root_jvp = ctx.vector_from_vec(vec![M::T::zero()]);
        root_op.jac_mul_inplace(&x, M::T::zero(), &v, &mut root_jvp);
        root_jvp.assert_eq_st(
            &ctx.vector_from_vec(vec![M::T::from_f64(2.0).unwrap()]),
            M::T::from_f64(1e-10).unwrap(),
        );

        let out = eqn.out().unwrap().call(&x, M::T::zero());
        out.assert_eq_st(
            &ctx.vector_from_vec(vec![
                M::T::from_f64(9.0).unwrap(),
                M::T::from_f64(8.0).unwrap(),
            ]),
            M::T::from_f64(1e-10).unwrap(),
        );
    }

    #[allow(dead_code)]
    fn diffsl_root_sens_gradients<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        let text = "
            in_i { a = 1 }
            u_i {
                y = a,
                z = 2,
            }
            F_i {
                y,
                z,
            }
            stop_i {
                y + a - 0.5,
            }
        ";

        let ctx = M::C::default();
        let mut eqn = DiffSl::<M, CG>::compile(text, ctx.clone(), false).unwrap();
        let p = ctx.vector_from_vec(vec![M::T::from_f64(3.0).unwrap()]);
        eqn.set_params(&p);

        let x = eqn.init().call(M::T::zero());
        let root_op = eqn.root().expect("model must have a root operator");
        let vp = ctx.vector_from_vec(vec![M::T::from_f64(2.0).unwrap()]);
        let mut y = ctx.vector_from_vec(vec![M::T::zero()]);

        root_op.sens_mul_inplace(&x, M::T::zero(), &vp, &mut y);
        y.assert_eq_st(
            &ctx.vector_from_vec(vec![M::T::from_f64(2.0).unwrap()]),
            M::T::from_f64(1e-10).unwrap(),
        );

        let v = ctx.vector_from_vec(vec![M::T::from_f64(3.0).unwrap()]);
        let mut y_x = ctx.vector_from_vec(vec![M::T::zero(), M::T::zero()]);
        root_op.jac_transpose_mul_inplace(&x, M::T::zero(), &v, &mut y_x);
        y_x.assert_eq_st(
            &ctx.vector_from_vec(vec![-M::T::from_f64(3.0).unwrap(), M::T::zero()]),
            M::T::from_f64(1e-10).unwrap(),
        );

        let mut y_p = ctx.vector_from_vec(vec![M::T::zero()]);
        root_op.sens_transpose_mul_inplace(&x, M::T::zero(), &v, &mut y_p);
        y_p.assert_eq_st(
            &ctx.vector_from_vec(vec![-M::T::from_f64(3.0).unwrap()]),
            M::T::from_f64(1e-10).unwrap(),
        );
    }

    /// Tests adjoint gradient (jac_transpose_mul_inplace) for DiffSlOut with a non-linear
    /// output function.
    /// The mass matrix and its transpose, built with their colorings for sparse matrices, are
    /// correct when the mass matrix is not symmetric.
    #[allow(dead_code)]
    fn diffsl_mass_transpose_non_symmetric<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        let text = "
            u_i { x = 1, v = 1 }
            dudt_i { dxdt = 0, dvdt = 0 }
            M_i { dxdt + 2 * dvdt, 3 * dvdt }
            F_i { -x, -v }
        ";
        use crate::LinearOpTranspose;
        let ctx = M::C::default();
        let eqn = DiffSl::<M, CG>::compile(text, ctx.clone(), true).unwrap();
        let mass = eqn.mass().expect("model must have a mass matrix");
        let dense = |m: &M| {
            let mut d = [[0.0; 2]; 2];
            let (indices, values) = m.triplet_iter();
            for ((i, j), v) in indices.zip(values) {
                d[i][j] += v.to_f64().unwrap();
            }
            d
        };
        let m = mass.matrix(M::T::zero());
        assert_eq!(dense(&m), [[1.0, 2.0], [0.0, 3.0]]);
        let mut mt = M::new_from_sparsity(2, 2, mass.transpose_sparsity(), ctx);
        mass.transpose_inplace(M::T::zero(), &mut mt);
        assert_eq!(dense(&mt), [[1.0, 0.0], [2.0, 3.0]]);
    }

    #[allow(dead_code)]
    fn diffsl_out_adjoint_nonlinear<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        let text = "
            in_i { a = 1 }
            u_i {
                y = 3,
                z = 2,
            }
            F_i {
                y,
                z,
            }
            out_i {
                2 * y * y,
                3 * z,
            }
        ";

        let ctx = M::C::default();
        let p = ctx.vector_from_vec(vec![M::T::one()]);
        let mut eqn = DiffSl::<M, CG>::compile(text, ctx.clone(), false).unwrap();
        eqn.set_params(&p);

        let out_op = eqn.out().expect("model must have an output operator");

        // x = (y, z) = (3, 2) after set_params
        let x = eqn.init().call(M::T::zero());
        let t = M::T::zero();

        // forward output
        let out_val = out_op.call(&x, t);
        let out_expected = ctx.vector_from_vec(vec![
            M::T::from_f64(18.0).unwrap(),
            M::T::from_f64(6.0).unwrap(),
        ]);
        out_val.assert_eq_st(&out_expected, M::T::from_f64(1e-10).unwrap());

        // jac_transpose_mul: -J^T*v, J=[[12,0],[0,3]], v=[1,1] => -[12,3] = [-12,-3]
        let v = ctx.vector_from_vec(vec![M::T::one(), M::T::one()]);
        let mut y = ctx.vector_from_vec(vec![M::T::zero(), M::T::zero()]);
        out_op.jac_transpose_mul_inplace(&x, t, &v, &mut y);
        let jac_adj_expected = ctx.vector_from_vec(vec![
            M::T::from_f64(-12.0).unwrap(),
            M::T::from_f64(-3.0).unwrap(),
        ]);
        y.assert_eq_st(&jac_adj_expected, M::T::from_f64(1e-10).unwrap());
    }

    /// Tests a full adjoint solve (forward + backward pass) with DiffSL and a
    /// non-linear output function. Verifies that the adjoint equations correctly
    /// use the wrapper's `calc_out_rgrad` / `calc_out_srgrad` paths for output
    /// adjoint operator computations.
    ///
    /// Model: dx/dt = -k*x, x(0)=3, out=[2*x*x]
    /// The integral G = ∫ out dt is analytically 9*(1 - exp(-2k))/k.
    /// For k=1, tf=1: dG/dk ≈ -5.346.
    ///
    /// Requires LLVM — Cranelift does not compile reverse-mode autograd.
    #[allow(dead_code)]
    fn diffsl_out_adjoint_full_solve<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        use crate::ode_solver::adjoint::AdjointOdeSolverMethod;
        use crate::ode_solver::state::OdeSolverState;
        use crate::Op;
        use num_traits::Signed;

        let text = "
            in { k = 1 }
            u { x = 3 }
            F { -k * x }
            out { 2 * x * x }
        ";

        let problem = OdeBuilder::<M>::new()
            .p([1.0])
            .rtol(1e-6)
            .atol([1e-6])
            .sens_rtol(1e-6)
            .sens_atol([1e-6])
            .param_rtol(1e-6)
            .param_atol([1e-6])
            .integrate_out(true)
            .build_from_diffsl::<CG>(text)
            .unwrap();

        let final_time = M::T::from_f64(1.0).unwrap();

        // forward solve with checkpointing
        let mut s = problem.bdf::<M::LS>().unwrap();
        let (checkpointer, _y, _t, _stop_reason) =
            s.solve_with_checkpointing(final_time, None).unwrap();

        // build and run adjoint backward pass (empty dgdu = integral of output)
        let adjoint_solver = problem
            .bdf_solver_adjoint::<M::LS, _>(checkpointer, Some(s), Some(problem.eqn.nout()))
            .unwrap();
        let (adj_state, _) = adjoint_solver
            .solve_adjoint_backwards_pass(&[], &[])
            .unwrap();

        let common = adj_state.into_common();
        let sg = common.sg;

        // dG/dk for G = ∫ 2*x² dt with x(t)=3*exp(-k*t), k=1, t_f=1:
        //   G = 18*(1-exp(-2k))/(2k) = 9*(1-exp(-2k))/k
        //   dG/dk = 9*(3*exp(-2k) - 1)/k² ≈ -5.346 at k=1
        let expected = M::T::from_f64(-5.346).unwrap();
        // channel 0 of the batched adjoint output sensitivities
        let grad = sg.get_batch(0).get_index(0);
        let tol = M::T::from_f64(1e-1).unwrap();
        assert!(
            (grad - expected).abs() < tol,
            "adjoint gradient {} differs from expected {}",
            grad,
            expected
        );
    }

    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    fn diffsl_logistic_growth_with_model_index<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        let text = "
            r_i {
                1,
                2,
                4,
            }
            u_i {
                y = 0.1,
            }
            reset_i {
                y,
            }
            stop_i {
                y - 0.5,
            }
            F_i {
                r_i[N] * y,
            }
        ";

        let ctx = M::C::default();
        let mut eqn = DiffSl::<M, CG>::compile(text, ctx.clone(), false).unwrap();
        let t = M::T::zero();
        let y = eqn.init().call(t);
        let tol = M::T::from_f64(1e-10).unwrap();
        let one_tenth = M::T::from_f64(0.1).unwrap();
        let p = ctx.vector_from_vec(Vec::<M::T>::new());

        let rhs_model_0 = eqn.rhs().call(&y, t);
        let rhs_model_0_expected =
            ctx.vector_from_vec(vec![M::T::from_f64(1.0).unwrap() * one_tenth]);
        rhs_model_0.assert_eq_st(&rhs_model_0_expected, tol);

        eqn.set_model_index(1);
        let rhs_model_1 = eqn.rhs().call(&y, t);
        let rhs_model_1_expected =
            ctx.vector_from_vec(vec![M::T::from_f64(2.0).unwrap() * one_tenth]);
        rhs_model_1.assert_eq_st(&rhs_model_1_expected, tol);

        eqn.set_model_index(2);
        let rhs_model_2 = eqn.rhs().call(&y, t);
        let rhs_model_2_expected =
            ctx.vector_from_vec(vec![M::T::from_f64(4.0).unwrap() * one_tenth]);
        rhs_model_2.assert_eq_st(&rhs_model_2_expected, tol);

        // set_params preserves the current model index.
        eqn.set_params(&p);
        let rhs_after_set_params = eqn.rhs().call(&y, t);
        rhs_after_set_params.assert_eq_st(&rhs_model_2_expected, tol);
    }

    #[cfg(feature = "diffsl-llvm")]
    fn serialization_test_model() -> &'static str {
        "
            in_i { a = 1, b = 2 }
            u_i {
                y = a,
                z = 2,
            }
            dudt_i {
                dydt = 0,
                dzdt = 0,
            }
            M_i {
                dydt,
                0,
            }
            F_i {
                a * y + b,
                z + a,
            }
            stop_i {
                y + a - 0.5,
            }
            reset_i {
                2 * y + a,
                z + a,
            }
            out_i {
                3 * y,
                4 * z,
            }
        "
    }

    #[cfg(feature = "diffsl-llvm")]
    fn assert_object_roundtrip<M>(include_sensitivities: bool)
    where
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        let ctx = M::C::default();
        let p = ctx.vector_from_vec(vec![
            M::T::from_f64(3.0).unwrap(),
            M::T::from_f64(5.0).unwrap(),
        ]);
        let mut compiled = DiffSl::<M, crate::LlvmModule>::compile(
            serialization_test_model(),
            ctx.clone(),
            include_sensitivities,
        )
        .unwrap();
        compiled.set_params(&p);
        let deps = compiled.context.deps.clone();

        let t = M::T::zero();
        let x_compiled = compiled.init().call(t);
        let rhs_compiled = compiled.rhs().call(&x_compiled, t);
        let v = ctx.vector_from_vec(vec![M::T::one(), M::T::one()]);
        let mut mass_compiled = ctx.vector_from_vec(vec![M::T::zero(), M::T::zero()]);
        compiled
            .mass()
            .unwrap()
            .call_inplace(&v, t, &mut mass_compiled);
        let root_compiled = compiled.root().unwrap().call(&x_compiled, t);
        let out_compiled = compiled.out().unwrap().call(&x_compiled, t);
        let reset_compiled = compiled.reset().unwrap().call(&x_compiled, t);
        let external_object = compiled.to_external_object().unwrap();
        let mut imported =
            DiffSl::<M, ObjectModule>::from_external_object(external_object, ctx.clone()).unwrap();
        imported.set_params(&p);

        let x_imported = imported.init().call(t);
        x_imported.assert_eq_st(&x_compiled, M::T::from_f64(1e-10).unwrap());
        let rhs_imported = imported.rhs().call(&x_imported, t);
        rhs_imported.assert_eq_st(&rhs_compiled, M::T::from_f64(1e-10).unwrap());
        let mut mass_imported = ctx.vector_from_vec(vec![M::T::zero(), M::T::zero()]);
        imported
            .mass()
            .unwrap()
            .call_inplace(&v, t, &mut mass_imported);
        mass_imported.assert_eq_st(&mass_compiled, M::T::from_f64(1e-10).unwrap());
        let root_imported = imported.root().unwrap().call(&x_imported, t);
        root_imported.assert_eq_st(&root_compiled, M::T::from_f64(1e-10).unwrap());
        let out_imported = imported.out().unwrap().call(&x_imported, t);
        out_imported.assert_eq_st(&out_compiled, M::T::from_f64(1e-10).unwrap());
        let reset_imported = imported.reset().unwrap().call(&x_imported, t);
        reset_imported.assert_eq_st(&reset_compiled, M::T::from_f64(1e-10).unwrap());

        assert_eq!(imported.context.deps.rhs_state, deps.rhs_state);
        assert_eq!(imported.context.deps.rhs_input, deps.rhs_input);
        assert_eq!(imported.context.deps.mass_state, deps.mass_state);
        assert_eq!(imported.context.deps.state0_input, deps.state0_input);
        assert_eq!(imported.context.deps.out_state, deps.out_state);
        assert_eq!(imported.context.deps.out_input, deps.out_input);
        assert_eq!(imported.context.deps.reset_input, deps.reset_input);
        assert_eq!(imported.context.deps.stop_input, deps.stop_input);
        assert_eq!(imported.include_sensitivities, include_sensitivities);
    }

    #[cfg(feature = "diffsl-llvm")]
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86_64"),
        ignore = "from_external_object is unsupported on Intel macOS due to unsupported relocations"
    )]
    #[test]
    fn diffsl_external_object_roundtrip_sparse_f64() {
        type M = crate::FaerSparseMat<f64>;

        let ctx = <M as crate::matrix::MatrixCommon>::C::default();
        let compiled =
            DiffSl::<M, crate::LlvmModule>::compile(serialization_test_model(), ctx, true).unwrap();
        let external_object = compiled.to_external_object().unwrap();
        let deps = external_object.deps.clone();
        let include_sensitivities = external_object.include_sensitivities;

        assert!(!deps.rhs_state.is_empty());
        assert!(!deps.mass_state.is_empty());
        assert!(!deps.out_state.is_empty());
        assert!(include_sensitivities);

        assert_object_roundtrip::<M>(include_sensitivities);

        let mut imported = DiffSl::<M, ObjectModule>::from_external_object(
            external_object,
            <M as crate::matrix::MatrixCommon>::C::default(),
        )
        .unwrap();
        let p = <M as crate::matrix::MatrixCommon>::C::default().vector_from_vec(vec![3.0, 5.0]);
        imported.set_params(&p);
        assert!(imported.rhs().jacobian_sparsity().is_some());
        assert!(imported.mass().unwrap().sparsity().is_some());
        assert!(imported.rhs_sens_sparsity.is_some());
        assert!(imported.init_sens_sparsity.is_some());
        assert!(imported.out_sparsity.is_some());
        assert!(imported.out_adjoint_sparsity.is_some());
        assert!(imported.out_sens_sparsity.is_some());
        assert!(imported.out_sens_adjoint_sparsity.is_some());
        // the deps ride through the object, so the colorings are rebuilt on the far side too
        assert!(imported.init_sens_coloring.is_some());
        assert!(imported.out_coloring.is_some());
        assert!(imported.out_adjoint_coloring.is_some());
        assert!(imported.out_sens_coloring.is_some());
        assert!(imported.out_sens_adjoint_coloring.is_some());
    }

    #[cfg(feature = "diffsl-llvm")]
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86_64"),
        ignore = "from_external_object is unsupported on Intel macOS due to unsupported relocations"
    )]
    #[test]
    fn diffsl_external_object_roundtrip_dense_f64() {
        type M = crate::NalgebraMat<f64>;

        assert_object_roundtrip::<M>(false);
    }

    #[cfg(feature = "diffsl-llvm")]
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86_64"),
        ignore = "from_external_object is unsupported on Intel macOS due to unsupported relocations"
    )]
    #[test]
    fn diffsl_serde_roundtrip_object_module_f64() {
        type M = crate::FaerSparseMat<f64>;

        let ctx = <M as crate::matrix::MatrixCommon>::C::default();
        let p = ctx.vector_from_vec(vec![3.0, 5.0]);
        let compiled =
            DiffSl::<M, crate::LlvmModule>::compile(serialization_test_model(), ctx, true).unwrap();
        let external_object = compiled.to_external_object().unwrap();
        let deps = external_object.deps.clone();

        let mut imported =
            DiffSl::<M, ObjectModule>::from_external_object(external_object, ctx).unwrap();
        imported.set_params(&p);

        let encoded = serde_json::to_string(&imported).unwrap();
        let mut decoded: DiffSl<M, ObjectModule> = serde_json::from_str(&encoded).unwrap();
        decoded.set_params(&p);

        let t = 0.0;
        let x_imported = imported.init().call(t);
        let x_decoded = decoded.init().call(t);
        x_decoded.assert_eq_st(&x_imported, 1e-10);

        let rhs_imported = imported.rhs().call(&x_imported, t);
        let rhs_decoded = decoded.rhs().call(&x_decoded, t);
        rhs_decoded.assert_eq_st(&rhs_imported, 1e-10);

        assert_eq!(decoded.context.deps.rhs_state, deps.rhs_state);
        assert_eq!(decoded.context.deps.rhs_input, deps.rhs_input);
        assert_eq!(decoded.context.deps.mass_state, deps.mass_state);
        assert_eq!(decoded.context.deps.state0_input, deps.state0_input);
        assert_eq!(decoded.context.deps.out_state, deps.out_state);
        assert_eq!(decoded.context.deps.out_input, deps.out_input);
        assert_eq!(decoded.context.deps.reset_input, deps.reset_input);
        assert_eq!(decoded.context.deps.stop_input, deps.stop_input);
        assert!(decoded.rhs().jacobian_sparsity().is_some());
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn diffsl_to_external_object_preserves_deps_after_from_context_f64() {
        type M = crate::FaerSparseMat<f64>;

        let context = DiffSlContext::<M, crate::LlvmModule>::new(
            serialization_test_model(),
            DiffSlCompileOptions::default(),
            <M as crate::matrix::MatrixCommon>::C::default(),
        )
        .unwrap();
        let expected = context.deps.clone();
        let eqn = DiffSl::from_context(context, true);

        let external_object = eqn.to_external_object().unwrap();
        let deps = external_object.deps;
        let include_sensitivities = external_object.include_sensitivities;

        assert_eq!(deps.rhs_state, expected.rhs_state);
        assert_eq!(deps.rhs_input, expected.rhs_input);
        assert_eq!(deps.mass_state, expected.mass_state);
        assert_eq!(deps.state0_input, expected.state0_input);
        assert_eq!(deps.out_state, expected.out_state);
        assert_eq!(deps.out_input, expected.out_input);
        assert_eq!(deps.reset_input, expected.reset_input);
        assert_eq!(deps.stop_input, expected.stop_input);
        assert!(include_sensitivities);
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn diffsl_from_external_object_rejects_scalar_type_mismatch() {
        type Mf64 = crate::FaerSparseMat<f64>;
        type Mf32 = crate::FaerSparseMat<f32>;

        let external_object = DiffSl::<Mf64, crate::LlvmModule>::compile(
            serialization_test_model(),
            <Mf64 as crate::matrix::MatrixCommon>::C::default(),
            true,
        )
        .unwrap()
        .to_external_object()
        .unwrap();

        let err = match DiffSl::<Mf32, ObjectModule>::from_external_object(
            external_object,
            <Mf32 as crate::matrix::MatrixCommon>::C::default(),
        ) {
            Ok(_) => panic!("expected scalar type mismatch"),
            Err(err) => err,
        };

        assert!(matches!(err, DiffsolError::Other(_)));
        assert!(err.to_string().contains("scalar type mismatch"));
    }

    /// Helper: forward sens and adjoint sens must agree for a given DiffSL code.
    /// Uses forward sensitivity via `bdf_sens` and adjoint via `bdf_solver_adjoint`
    /// with discrete cost (dgdu = ones, integrate_out=false). The total forward
    /// sensitivity sum is compared to sg[0] from the adjoint backward pass.
    #[allow(dead_code)]
    fn test_adjoint_fwd_sens_consistency<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >(
        code: &str,
    ) where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        use crate::matrix::MatrixCommon;
        use crate::ode_solver::adjoint::AdjointOdeSolverMethod;
        use crate::ode_solver::method::OdeSolverMethod;
        use crate::ode_solver::sensitivities::SensitivitiesOdeSolverMethod;
        use crate::ode_solver::state::OdeSolverState;
        use crate::Op;

        let t_vals_f64 = [0.0, 0.5, 1.0, 1.5, 2.0];
        let t_vals: Vec<M::T> = t_vals_f64
            .iter()
            .map(|&t| M::T::from_f64(t).unwrap())
            .collect();
        let atol_val = M::T::from_f64(1e-6).unwrap();
        let rtol_val = M::T::from_f64(1e-6).unwrap();

        // --- Forward sensitivity ---
        let problem_fs = OdeBuilder::<M>::new()
            .p([0.72])
            .rtol(1e-6)
            .atol([1e-6, 1e-6])
            .build_from_diffsl::<CG>(code)
            .unwrap();
        let mut fs_solver = problem_fs.bdf_sens::<M::LS>().unwrap();
        let (_y, sens, _stop) = fs_solver.solve_dense_sensitivities(&t_vals).unwrap();

        let nparams = problem_fs.eqn.nparams();
        let ctx = problem_fs.eqn.context().clone();
        let mut fwd_vec = M::V::zeros(nparams, ctx.clone());
        for (p, sens_mat) in sens.iter().enumerate() {
            let mut col_sum = M::T::zero();
            let ncols = sens_mat.ncols();
            let nrows = sens_mat.nrows();
            for j in 0..ncols {
                for i in 0..nrows {
                    col_sum += sens_mat.get_index(i, j);
                }
            }
            fwd_vec.set_index(p, col_sum);
        }

        // --- Adjoint (discrete cost, integrate_out=false) ---
        let problem_a = OdeBuilder::<M>::new()
            .p([0.72])
            .rtol(1e-6)
            .atol([1e-6, 1e-6])
            .param_rtol(1e-6)
            .param_atol([1e-6])
            .integrate_out(false)
            .build_from_diffsl::<CG>(code)
            .unwrap();
        let nout = problem_a.eqn.nout();
        let nt = t_vals.len();

        let mut fwd_solver = problem_a.bdf::<M::LS>().unwrap();
        let (checkpointer, _y, _stop_reason) = fwd_solver
            .solve_dense_with_checkpointing(&t_vals, None)
            .unwrap();

        let adjoint_solver = problem_a
            .bdf_solver_adjoint::<M::LS, _>(checkpointer, Some(fwd_solver), Some(1))
            .unwrap();

        let dgdu_grid = <M::V as DefaultDenseMatrix>::M::from_vec(
            nout,
            nt,
            vec![M::T::one(); nout * nt],
            ctx.clone(),
        );
        let (state, _) = adjoint_solver
            .solve_adjoint_backwards_pass(&t_vals, &[&dgdu_grid])
            .unwrap();

        let atol = M::V::from_element(nparams, atol_val, ctx.clone());
        state.as_ref().sg.get_batch(0).into_owned().assert_eq_norm(
            &fwd_vec,
            &atol,
            rtol_val,
            M::T::from_f64(5000.0).unwrap(),
        );
    }

    /// out + mass + algebraic (parameter in algebraic constraint)
    #[allow(dead_code)]
    fn test_adjoint_fwd_sens_consistency_out_mass_alg<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        test_adjoint_fwd_sens_consistency::<CG, M>(
            r#"
            in { p = 0.72 }
            c0_i { (0:1): 1.0 }
            c1_i { (0:1): 0.7 }
            c2_i { (0:1): 1.116 }
            u_i { x = c0_i, v = c1_i }
            dudt_i { dxdt = 0, dvdt = 0 }
            M_i { 2 * dxdt_i, 0 }
            F_i {
              (-(p * x_i)),
              (v_i - (x_i / p))
            }
            out_i { v_i }
        "#,
        );
    }

    /// out + mass, no algebraic
    #[allow(dead_code)]
    fn test_adjoint_fwd_sens_consistency_out_mass<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        test_adjoint_fwd_sens_consistency::<CG, M>(
            r#"
            in { p = 0.72 }
            c0_i { (0:1): 1.0 }
            c1_i { (0:1): 0.7 }
            u_i { x = c0_i, v = c1_i }
            dudt_i { dxdt = 0, dvdt = 0 }
            M_i { 2 * dxdt_i, dvdt_i }
            F_i {
              (-(p * x_i)),
              (v_i - x_i)
            }
            out_i { v_i }
        "#,
        );
    }

    /// out, no mass
    #[allow(dead_code)]
    fn test_adjoint_fwd_sens_consistency_out<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        test_adjoint_fwd_sens_consistency::<CG, M>(
            r#"
            in { p = 0.72 }
            c0_i { (0:1): 1.0 }
            c1_i { (0:1): 0.7 }
            u_i { x = c0_i, v = c1_i }
            dudt_i { dxdt = 0, dvdt = 0 }
            F_i {
              (-(p * x_i)),
              (v_i - x_i)
            }
            out_i { v_i }
        "#,
        );
    }

    /// no out, mass + algebraic
    #[allow(dead_code)]
    fn test_adjoint_fwd_sens_consistency_no_out_mass_alg<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        test_adjoint_fwd_sens_consistency::<CG, M>(
            r#"
            in { p = 0.72 }
            c0_i { (0:1): 1.0 }
            c1_i { (0:1): 0.7 }
            c2_i { (0:1): 1.116 }
            u_i { x = c0_i, v = c1_i }
            dudt_i { dxdt = 0, dvdt = 0 }
            M_i { 2 * dxdt_i, 0 }
            F_i {
              (-(p * x_i)),
              (v_i - (x_i / p))
            }
        "#,
        );
    }

    /// no out, mass, no algebraic
    #[allow(dead_code)]
    fn test_adjoint_fwd_sens_consistency_no_out_mass<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        test_adjoint_fwd_sens_consistency::<CG, M>(
            r#"
            in { p = 0.72 }
            c0_i { (0:1): 1.0 }
            c1_i { (0:1): 0.7 }
            u_i { x = c0_i, v = c1_i }
            dudt_i { dxdt = 0, dvdt = 0 }
            M_i { 2 * dxdt_i, dvdt_i }
            F_i {
              (-(p * x_i)),
              (v_i - x_i)
            }
        "#,
        );
    }

    /// no out, no mass
    #[allow(dead_code)]
    fn test_adjoint_fwd_sens_consistency_no_out<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        test_adjoint_fwd_sens_consistency::<CG, M>(
            r#"
            in { p = 0.72 }
            c0_i { (0:1): 1.0 }
            c1_i { (0:1): 0.7 }
            u_i { x = c0_i, v = c1_i }
            dudt_i { dxdt = 0, dvdt = 0 }
            F_i {
              (-(p * x_i)),
              (v_i - x_i)
            }
        "#,
        );
    }

    /// Algebraic-only output, parameter only in differential equation.
    /// Tests `out { z }` where z is an algebraic state variable.
    #[allow(dead_code)]
    fn test_adjoint_fwd_sens_consistency_alg_output<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        test_adjoint_fwd_sens_consistency::<CG, M>(
            r#"
            in { k = 1 }
            u_i { x = 1, z = 1 }
            dudt_i { dxdt = 0, dzdt = 0 }
            M_i { dxdt, 0 }
            F_i { -k * x, x - z }
            out_i { z }
        "#,
        );
    }

    /// out + mass + algebraic, output on differential state.
    /// Tests the full `v_d - A_da * A_aa^{-1} * v_a` accumulation
    /// where both terms are non-zero.
    #[allow(dead_code)]
    fn test_adjoint_fwd_sens_consistency_out_mass_alg_diff<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        test_adjoint_fwd_sens_consistency::<CG, M>(
            r#"
            in { p = 0.72 }
            c0_i { (0:1): 1.0 }
            c1_i { (0:1): 0.7 }
            c2_i { (0:1): 1.116 }
            u_i { x = c0_i, v = c1_i }
            dudt_i { dxdt = 0, dvdt = 0 }
            M_i { 2 * dxdt_i, 0 }
            F_i {
              (-(p * x_i)),
              (v_i - (x_i / p))
            }
            out_i { x_i }
        "#,
        );
    }

    /// out + mass + algebraic, parameter appears in output function.
    /// Tests non-zero `G_p^T · dgdu` contribution.
    #[allow(dead_code)]
    fn test_adjoint_fwd_sens_consistency_out_mass_alg_param_out<
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: Matrix<V: DefaultDenseMatrix, T: DiffSlScalar> + DefaultSolver,
    >()
    where
        for<'b> &'b M::V: VectorRef<M::V>,
        for<'b> &'b M: MatrixRef<M>,
    {
        test_adjoint_fwd_sens_consistency::<CG, M>(
            r#"
            in { p = 0.72 }
            c0_i { (0:1): 1.0 }
            c1_i { (0:1): 0.7 }
            c2_i { (0:1): 1.116 }
            u_i { x = c0_i, v = c1_i }
            dudt_i { dxdt = 0, dvdt = 0 }
            M_i { 2 * dxdt_i, 0 }
            F_i {
              (-(p * x_i)),
              (v_i - (x_i / p))
            }
            out_i { x_i + p * v_i }
        "#,
        );
    }

    /// Tests of the second-order traits (`NonLinearOpHessian`, ...) of the DiffSL ops.
    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    mod second_order {
        use diffsl::execution::{
            module::{CodegenModuleCompile, CodegenModuleJit},
            scalar::Scalar as DiffSlScalar,
        };
        use num_traits::{One, Zero};
        use paste::paste;

        use super::super::{DiffSl, DiffSlCompileOptions, DiffSlContext};
        #[cfg(feature = "diffsl-llvm")]
        use crate::{
            ode_equations::test_models::hessian_check::{
                check_constant_op_hessian, check_nonlinear_op_hessian,
            },
            OdeEquationsImplicitHessian, OdeEquationsImplicitSecondOrderAdjoint,
        };
        use crate::{Matrix, NonLinearOpHessian, OdeEquations, Vector};

        const LOGISTIC: &str = "
            in_i { r = 1, k = 1 }
            u_i { y = 0.1 * k * k }
            F_i { r * y * (1 - y / k) }
            out_i { r * y * y, k * y }
        ";

        #[cfg(feature = "diffsl-llvm")]
        const ROBERTSON: &str = "
            in_i { k1 = 0.04, k2 = 10000, k3 = 30000000 }
            u_i { x = 1, y = 0, z = 0 }
            F_i {
                -k1 * x + k2 * y * z,
                k1 * x - k2 * y * z - k3 * y * y,
                k3 * y * y,
            }
        ";

        #[cfg(feature = "diffsl-llvm")]
        // nonlinear input-dependent data tensors: the parameter terms through `a` and `b` must
        // be in the second derivatives
        const NONLINEAR_DATA: &str = "
            in_i { p1 = 0.5, p2 = 1.5 }
            a { p1 * p1 * p2 }
            b { exp(p2) / (1 + p1) }
            u_i { x = a * b, y = sin(p1) }
            F_i { a * x * y - b * x, sin(x) * b + a * y * y }
            out_i { a * x * x, b * y + x * y }
        ";

        #[cfg(feature = "diffsl-llvm")]
        // a root and a reset that are nonlinear in the state, the parameters and `t`
        const EVENTS: &str = "
            in_i { p1 = 0.5, p2 = 1.5 }
            a { p1 * p1 * p2 }
            u_i { x = 1, y = p2 }
            F_i { -a * x * y, p1 * x - y }
            stop_i { x * y * p2 - sin(t) * p1, a * y * y - t * t * x }
            reset_i { p1 * x * x + t * y, exp(p2 * y) / (1 + t * x) }
        ";

        fn compile<CG, M>(code: &str, options: DiffSlCompileOptions) -> DiffSl<M, CG>
        where
            CG: CodegenModuleJit + CodegenModuleCompile,
            M: Matrix<T: DiffSlScalar>,
        {
            let context = DiffSlContext::<M, CG>::new(code, options, M::C::default()).unwrap();
            DiffSl::from_context(context, true)
        }

        fn second_order() -> DiffSlCompileOptions {
            DiffSlCompileOptions {
                second_order: true,
                ..Default::default()
            }
        }

        #[cfg(feature = "diffsl-llvm")]
        fn diffsl_second_order_matches_finite_differences<
            CG: CodegenModuleJit + CodegenModuleCompile,
            M: Matrix<T: DiffSlScalar>,
        >() {
            const TOL: f64 = 1e-6;
            let models: [(&str, &[f64], &[f64], bool); 3] = [
                (LOGISTIC, &[0.4], &[1.2, 2.5], true),
                (ROBERTSON, &[0.9, 1e-3, 0.1], &[0.04, 1e4, 3e7], false),
                (NONLINEAR_DATA, &[0.7, -0.4], &[0.8, 1.3], true),
            ];
            for (code, x, p, has_out) in models {
                let eqn = compile::<CG, M>(code, second_order());
                assert!(eqn.context.compiler.supports_second_order_autodiff());
                assert_eq!(eqn.out().is_some(), has_out);
                // the check helpers compute the second-order values before their finite
                // differences change the parameters again, so `make` can share `eqn`
                for k in [1, 2] {
                    let rhs = |p: &[M::T]| {
                        eqn.context.apply_inputs(p);
                        eqn.rhs()
                    };
                    check_nonlinear_op_hessian::<M, _>(rhs, x, p, k, TOL);
                    if has_out {
                        let out = |p: &[M::T]| {
                            eqn.context.apply_inputs(p);
                            eqn.out().unwrap()
                        };
                        check_nonlinear_op_hessian::<M, _>(out, x, p, k, TOL);
                    }
                    let init = |p: &[M::T]| {
                        eqn.context.apply_inputs(p);
                        eqn.init()
                    };
                    check_constant_op_hessian::<M, _>(init, p, k, TOL);
                }
            }
        }
        generate_tests_llvm_only!(diffsl_second_order_matches_finite_differences);

        #[cfg(feature = "diffsl-llvm")]
        fn diffsl_reset_root_second_order_matches_finite_differences<
            CG: CodegenModuleJit + CodegenModuleCompile,
            M: Matrix<T: DiffSlScalar>,
        >() {
            const TOL: f64 = 1e-6;
            let (x, p) = (&[0.7, 0.4], &[0.8, 1.3]);
            let eqn = compile::<CG, M>(EVENTS, second_order());
            assert!(eqn.root().is_some() && eqn.reset().is_some());
            for k in [1, 2] {
                let reset = |p: &[M::T]| {
                    eqn.context.apply_inputs(p);
                    eqn.reset().unwrap()
                };
                check_nonlinear_op_hessian::<M, _>(reset, x, p, k, TOL);
                let root = |p: &[M::T]| {
                    eqn.context.apply_inputs(p);
                    eqn.root().unwrap()
                };
                check_nonlinear_op_hessian::<M, _>(root, x, p, k, TOL);
            }
        }
        generate_tests_llvm_only!(diffsl_reset_root_second_order_matches_finite_differences);

        /// The finite-difference defaults of the time-mixed second derivatives of the reset and
        /// the root of [EVENTS], against the exact values.
        #[cfg(feature = "diffsl-llvm")]
        fn diffsl_reset_root_time_mixed<
            CG: CodegenModuleJit + CodegenModuleCompile,
            M: Matrix<T: DiffSlScalar>,
        >() {
            use num_traits::{FromPrimitive, Signed};
            let (x, y, p1, p2, t) = (0.7_f64, 0.4_f64, 0.8_f64, 1.3_f64, 0.6_f64);
            let (u, v) = ([0.3, -0.9], [1.1, -0.5]);
            let eqn = compile::<CG, M>(EVENTS, second_order());
            let ctx = M::C::default();
            let vec = |a: &[f64]| {
                M::V::from_vec(
                    a.iter().map(|&a| M::T::from_f64(a).unwrap()).collect(),
                    ctx.clone(),
                )
            };
            eqn.context.apply_inputs(&vec(&[p1, p2]).clone_as_vec());
            let (xv, uv, vv) = (vec(&[x, y]), vec(&u), vec(&v));
            let tt = M::T::from_f64(t).unwrap();
            let check = |actual: M::V, expected: [f64; 2], tol: f64| {
                let expected = vec(&expected);
                let tol: Vec<M::T> = expected
                    .clone_as_vec()
                    .iter()
                    .map(|e| M::T::from_f64(tol).unwrap() * (M::T::one() + e.abs()))
                    .collect();
                M::V::assert_eq_vec(actual.clone_as_vec(), expected.clone_as_vec(), tol);
            };

            // stop: s0 = x y p2 - sin(t) p1, s1 = a y² - t² x
            let root = eqn.root().unwrap();
            check(
                root.hess_time_mul(&xv, tt, &uv, &vv),
                [-t.cos() * v[0], -2.0 * t * u[0]],
                1e-7,
            );
            check(root.time_partial2(&xv, tt), [t.sin() * p1, -2.0 * x], 1e-5);

            // reset: g0 = p1 x² + t y, g1 = exp(p2 y) / (1 + t x)
            let (e, d) = ((p2 * y).exp(), 1.0 + t * x);
            let g1_xt = -e * (1.0 - t * x) / (d * d * d);
            let g1_yt = -p2 * e * x / (d * d);
            let g1_p2t = -y * e * x / (d * d);
            let reset = eqn.reset().unwrap();
            check(
                reset.hess_time_mul(&xv, tt, &uv, &vv),
                [u[1], g1_xt * u[0] + g1_yt * u[1] + g1_p2t * v[1]],
                1e-7,
            );
            check(
                reset.time_partial2(&xv, tt),
                [0.0, 2.0 * e * x * x / (d * d * d)],
                1e-5,
            );
        }
        generate_tests_llvm_only!(diffsl_reset_root_time_mixed);

        /// The second-order sensitivities through several resets (at t ≈ 0.605, 1.222, 1.827)
        /// of a DiffSL model are those of the same hand-written model, `LogisticReset`, which
        /// the tests of the second-order sensitivities check against finite differences.
        #[cfg(feature = "diffsl-llvm")]
        #[test]
        fn diffsl_second_order_sensitivities_through_resets() {
            use crate::{
                ode_equations::test_models::hessian_models::{model_problem, LogisticReset},
                DefaultSolver, DenseMatrix, OdeBuilder, Sensitivities2OdeSolverMethod,
            };
            type M = crate::NalgebraMat<f64>;
            type Ls = <M as DefaultSolver>::LS;
            const CODE: &str = "
                in_i { r = 2.0, k = 2.0, y0 = 1.0 }
                u_i { y = y0 }
                F_i { r * y * (1 - y / k) }
                stop_i { y * y / k - k / 2 - r * t * y / 10 }
                reset_i { y0 * y * y / k * (1 + t * t / 20) }
                out_i { y * y }
            ";
            let p = [2.0, 2.0, 1.0];
            let t_eval = [0.3, 0.9, 1.5, 2.1];
            let diffsl = OdeBuilder::<M>::new()
                .p(p.to_vec())
                .rtol(1e-10)
                .atol([1e-10])
                .build_from_eqn(compile::<crate::LlvmModule, M>(CODE, second_order()))
                .unwrap();
            let model = model_problem::<LogisticReset, M>(&p, 1e-10, 1e-10);
            let (_, _, actual, _) = diffsl
                .bdf_sens2::<Ls>()
                .unwrap()
                .solve_dense_second_order_sensitivities(&t_eval)
                .unwrap();
            let (_, _, expected, _) = model
                .bdf_sens2::<Ls>()
                .unwrap()
                .solve_dense_second_order_sensitivities(&t_eval)
                .unwrap();
            assert_eq!(actual.len(), expected.len());
            for (pair, (a, e)) in actual.iter().zip(&expected).enumerate() {
                for i in 0..t_eval.len() {
                    let (a, e) = (a.column(i)[0], e.column(i)[0]);
                    assert!(
                        (a - e).abs() <= 1e-6 * e.abs().max(1.0),
                        "pair {pair}, time {i}: {a} != {e}"
                    );
                }
            }
        }

        #[cfg(feature = "diffsl-llvm")]
        #[test]
        fn diffsl_meets_second_order_equations_traits() {
            fn assert_impl<
                E: OdeEquationsImplicitHessian + OdeEquationsImplicitSecondOrderAdjoint,
            >() {
            }
            assert_impl::<DiffSl<crate::NalgebraMat<f64>, crate::LlvmModule>>();
            assert_impl::<DiffSl<crate::FaerSparseMat<f64>, crate::LlvmModule>>();
        }

        #[cfg(feature = "diffsl-llvm")]
        #[test]
        fn diffsl_second_order_threaded_is_error() {
            let options = DiffSlCompileOptions {
                nthreads: 2,
                ..second_order()
            };
            let err = DiffSlContext::<crate::NalgebraMat<f64>, crate::LlvmModule>::new(
                ROBERTSON,
                options,
                Default::default(),
            )
            .err()
            .expect("a threaded second-order compile must fail");
            assert!(err
                .to_string()
                .contains("second-order autodiff is not supported for multi-threaded models"));
        }

        fn diffsl_second_order_not_compiled_panics<
            CG: CodegenModuleJit + CodegenModuleCompile,
            M: Matrix<T: DiffSlScalar>,
        >(
            options: DiffSlCompileOptions,
        ) {
            let eqn = compile::<CG, M>(LOGISTIC, options);
            assert!(!eqn.context.compiler.supports_second_order_autodiff());
            let ctx = M::C::default();
            let v = |n: usize| M::V::from_element(n, M::T::one(), ctx.clone());
            let (x, u, p) = (v(1), v(1), v(2));
            let mut y = v(1);
            eqn.rhs()
                .hess_mul_inplace(&x, M::T::zero(), &u, &p, &u, &p, &mut y);
        }

        #[cfg(feature = "diffsl-llvm")]
        #[test]
        #[should_panic(expected = "module does not support second-order autograd")]
        fn diffsl_second_order_default_options_panics() {
            diffsl_second_order_not_compiled_panics::<crate::LlvmModule, crate::NalgebraMat<f64>>(
                DiffSlCompileOptions::default(),
            );
        }

        #[cfg(feature = "diffsl-cranelift")]
        #[test]
        #[should_panic(expected = "module does not support second-order autograd")]
        fn diffsl_second_order_cranelift_panics() {
            diffsl_second_order_not_compiled_panics::<
                crate::CraneliftJitModule,
                crate::NalgebraMat<f64>,
            >(second_order());
        }
    }
}
