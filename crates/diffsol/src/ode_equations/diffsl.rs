#[cfg(feature = "diffsl-external-dynamic")]
use diffsl::ExternalDynModule;
use num_traits::{One, Zero};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::any::TypeId;
use std::cell::{RefCell, RefMut};
#[cfg(feature = "diffsl-external-dynamic")]
use std::path::PathBuf;

#[cfg(feature = "diffsl-external")]
use diffsl::execution::external::{ExternSymbols, ExternalModule};
use diffsl::{
    discretise::DiscreteModel, execution::scalar::Scalar as DiffSlScalar, parser::parse_ds_string,
    ObjectModule,
};

#[cfg(any(feature = "diffsl-external", feature = "diffsl-external-dynamic"))]
use super::diffsl_backend::{compiler_error, compiler_mode, DiffSlHostBackend};
use super::diffsl_backend::{
    DiffSlBackend, DiffSlCompile, DiffSlEmit, DiffSlFunctions, DiffSlLoad, DiffSlObject,
};
use crate::{
    error::DiffsolError, jacobian::JacobianColoring, matrix::sparsity::MatrixSparsity,
    op::nonlinear_op::NonLinearOpJacobian, scale, ConstantOp, ConstantOpHessian, ConstantOpSens,
    ConstantOpSensAdjoint, ConstantOpSensHessianAdjoint, Context, LinearOp, LinearOpTranspose,
    Matrix, NonLinearOp, NonLinearOpAdjoint, NonLinearOpHessian, NonLinearOpHessianAdjoint,
    NonLinearOpSens, NonLinearOpSensAdjoint, NonLinearOpSensHessianAdjoint, OdeEquations,
    OdeEquationsRef, Op, Vector,
};
#[cfg(any(feature = "diffsl-external", feature = "diffsl-external-dynamic"))]
use diffsl::Compiler;

/// Context for the ODE equations specified using the [DiffSL language](https://martinjrobins.github.io/diffsl/).
///
/// This contains the compiled code and the data structures needed to evaluate the ODE equations.
pub struct DiffSlContext<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> {
    compiler: CG::Functions,
    // the inputs and the computed tensors of the model, with the lanes of `ctx`
    data: RefCell<M::V>,
    // one entry for each lane count of the calls so far
    work: RefCell<Vec<Work<M::V>>>,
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

/// Scratch buffers for the calls that write a given number of lanes. The buffers that only the
/// second-order functions use have size 0 if the module does not have these functions.
struct Work<V> {
    ddata: V,
    data_t: V,
    ddata_t: V,
    dyy: V,
    // `[res, res_t, dres, dres_t]` for the results with the size of the states, outputs and roots.
    // `dres` of a first-order function is the second one.
    state: [V; 4],
    out: [V; 4],
    root: [V; 4],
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
    /// `dstop/dy`, the root operator's Jacobian, or `None` if it is not known. It is not a
    /// sparsity pattern of the solver: only [DiffSl::check_stop_lanes] uses it.
    #[serde(default)]
    pub stop_state: Option<Vec<(usize, usize)>>,
    /// `dstop/dp`, the root operator's parameter Jacobian
    pub stop_input: Vec<(usize, usize)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DiffSlExternalObject<O> {
    scalar_type: DiffSlExternalScalarType,
    object: O,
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

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> DiffSlContext<M, CG> {
    /// Copy the parameters `p` into `data` and compute the input-dependent tensors again.
    fn apply_inputs(&self, p: &M::V) {
        self.ctx
            .assert_broadcastable_into(p.context().nbatch(), "DiffSl::set_params");
        let mut data = self.data.borrow_mut();
        self.compiler.set_inputs(self.model_index, &mut data, p);
        let mut u0 = M::V::zeros(self.nstates, self.ctx.clone());
        self.compiler.set_u0(&mut u0, &mut data);
    }

    fn new_common(
        compiler: CG::Functions,
        deps: DiffSlDeps,
        ctx: M::C,
    ) -> Result<Self, DiffsolError> {
        let (nstates, nparams, nout, ndata, nroots, has_mass, has_reset) = compiler.dims();
        let nbatch = ctx.nbatch();
        ndata
            .checked_mul(nbatch)
            .and_then(|n| n.checked_mul(size_of::<M::T>()))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| {
                DiffsolError::Other(format!("nbatch {nbatch} is too large for this model"))
            })?;
        Ok(Self {
            compiler,
            data: RefCell::new(M::V::zeros(ndata, ctx.clone())),
            work: RefCell::new(Vec::new()),
            nstates,
            nroots,
            nparams,
            model_index: 0,
            has_mass,
            has_root: nroots > 0,
            has_reset,
            has_out: nout > 0,
            nout,
            ctx,
            deps,
        })
    }
}

#[cfg(feature = "diffsl-external-dynamic")]
impl<M: Matrix<T: DiffSlScalar>> DiffSlContext<M, ExternalDynModule<M::T>>
where
    ExternalDynModule<M::T>: DiffSlHostBackend<M::V>,
{
    pub fn new_external_dynamic(
        path: impl Into<PathBuf>,
        nthreads: usize,
        deps: DiffSlDeps,
        ctx: M::C,
    ) -> Result<Self, DiffsolError> {
        let mode = compiler_mode(nthreads);
        let module = ExternalDynModule::new(path).map_err(compiler_error)?;
        let compiler = Compiler::from_codegen_module(module, mode).map_err(compiler_error)?;

        Self::new_common(compiler, deps, ctx)
    }
}

#[cfg(feature = "diffsl-external")]
impl<M: Matrix<T: DiffSlScalar + ExternSymbols>> DiffSlContext<M, ExternalModule<M::T>>
where
    ExternalModule<M::T>: DiffSlHostBackend<M::V>,
{
    pub fn new_external(
        nthreads: usize,
        deps: DiffSlDeps,
        ctx: M::C,
    ) -> Result<Self, DiffsolError> {
        let mode = compiler_mode(nthreads);
        let module = ExternalModule::default();
        let compiler = Compiler::from_codegen_module(module, mode).map_err(compiler_error)?;

        Self::new_common(compiler, deps, ctx)
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlCompile<M::V>> DiffSlContext<M, CG> {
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
        let model =
            parse_ds_string(text).map_err(|e| DiffsolError::DiffslParserError(e.to_string()))?;
        let mut model = DiscreteModel::build("diffsol", &model)
            .map_err(|e| DiffsolError::DiffslCompilerError(e.as_error_message(text)))?;
        let compiler = CG::compile(&model, options, &ctx, text)?;
        let deps = DiffSlDeps {
            rhs_state: model.take_rhs_state_deps(),
            rhs_input: model.take_rhs_input_deps(),
            mass_state: model.take_mass_state_deps(),
            state0_input: model.take_state0_input_deps(),
            out_state: model.take_out_state_deps(),
            out_input: model.take_out_input_deps(),
            reset_input: model.take_reset_input_deps(),
            stop_state: Some(model.take_stop_state_deps()),
            stop_input: model.take_stop_input_deps(),
        };

        Self::new_common(compiler, deps, ctx)
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlCompile<M::V>> Default for DiffSlContext<M, CG> {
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
pub struct DiffSl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> {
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

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> DiffSl<M, CG> {
    /// Whether the compiled module has the second-order derivative functions, which the
    /// second-order sensitivities and adjoints need (see [DiffSlCompileOptions::second_order]).
    pub fn supports_second_order(&self) -> bool {
        self.context.compiler.has_second_order()
    }

    /// Check that all the batch lanes reach the roots of the `stop` tensor at the same times,
    /// which the solvers need. The `reset` tensor can be different in each lane.
    ///
    /// # Errors
    /// With more than one lane, returns an error if `stop` depends on the state, or on a parameter
    /// that is not the same in every lane, or if [DiffSlDeps::stop_state] is not known.
    pub fn check_stop_lanes(&self) -> Result<(), DiffsolError> {
        let nbatch = self.context.ctx.nbatch();
        if nbatch == 1 || !self.context.has_root {
            return Ok(());
        }
        let err = match &self.context.deps.stop_state {
            Some(deps) if deps.is_empty() => None,
            Some(_) => Some(
                "With more than one lane, the 'stop' tensor of a DiffSL model cannot depend on \
                 the state, because all lanes must stop at the same times",
            ),
            None => Some(
                "With more than one lane, the dependencies of the 'stop' tensor must be known: \
                 set `DiffSlDeps::stop_state`",
            ),
        };
        if let Some(err) = err {
            return Err(DiffsolError::Other(err.to_string()));
        }
        if self.context.deps.stop_input.is_empty() {
            return Ok(());
        }
        let nparams = self.context.nparams;
        let mut params = M::V::zeros(nparams, self.context.ctx.clone());
        self.get_params(&mut params);
        let params = params.clone_as_vec();
        for &(_, i) in &self.context.deps.stop_input {
            if (1..nbatch).any(|b| params[b * nparams + i] != params[i]) {
                return Err(DiffsolError::Other(format!(
                    "The 'stop' tensor of the DiffSL model depends on parameter {i}, so this \
                     parameter must be the same in every lane"
                )));
            }
        }
        Ok(())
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
        self.context.apply_inputs(p);
    }
}

#[cfg(feature = "diffsl-external-dynamic")]
impl<M: Matrix<T: DiffSlScalar>> DiffSl<M, ExternalDynModule<M::T>>
where
    ExternalDynModule<M::T>: DiffSlHostBackend<M::V>,
{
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
impl<M: Matrix<T: DiffSlScalar + ExternSymbols>> DiffSl<M, ExternalModule<M::T>>
where
    ExternalModule<M::T>: DiffSlHostBackend<M::V>,
{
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

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlCompile<M::V>> DiffSl<M, CG> {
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

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlEmit<M::V>> DiffSl<M, CG> {
    fn to_external_object(
        &self,
    ) -> Result<DiffSlExternalObject<DiffSlObject<M::V, CG>>, DiffsolError> {
        let object = CG::to_object(&self.context.compiler)?;
        Ok(DiffSlExternalObject {
            scalar_type: diffsl_external_scalar_type::<M::T>()?,
            object,
            deps: self.context.deps.clone(),
            include_sensitivities: self.include_sensitivities,
        })
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlLoad<M::V>> DiffSl<M, CG> {
    fn from_external_object(
        external_object: DiffSlExternalObject<DiffSlObject<M::V, CG>>,
        ctx: M::C,
    ) -> Result<Self, DiffsolError> {
        let expected_scalar_type = diffsl_external_scalar_type::<M::T>()?;
        if external_object.scalar_type != expected_scalar_type {
            return Err(DiffsolError::Other(format!(
                "DiffSl external object scalar type mismatch: object is {:?}, requested {:?}",
                external_object.scalar_type, expected_scalar_type
            )));
        }
        let compiler = CG::load(external_object.object, &ctx)?;
        let context = DiffSlContext::new_common(compiler, external_object.deps, ctx)?;
        Ok(Self::from_context(
            context,
            external_object.include_sensitivities,
        ))
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlEmit<M::V>> Serialize for DiffSl<M, CG> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.to_external_object()
            .map_err(serde::ser::Error::custom)?
            .serialize(serializer)
    }
}

impl<M: Matrix<T: DiffSlScalar>> DiffSl<M, ObjectModule>
where
    ObjectModule: DiffSlLoad<M::V>,
{
    /// Deserialize the equations, with the vectors and the batch lanes of `ctx`.
    ///
    /// Equations that were compiled for a CUDA device can be loaded on any device with compute
    /// capability 7.0 or later. They do not need LLVM.
    pub fn deserialize_with_context<'de, D>(deserializer: D, ctx: M::C) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let payload = DiffSlExternalObject::deserialize(deserializer)?;
        Self::from_external_object(payload, ctx).map_err(serde::de::Error::custom)
    }
}

impl<'de, M: Matrix<T: DiffSlScalar>> Deserialize<'de> for DiffSl<M, ObjectModule>
where
    ObjectModule: DiffSlLoad<M::V>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::deserialize_with_context(deserializer, M::C::default())
    }
}

pub struct DiffSlRoot<'a, M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>>(&'a DiffSl<M, CG>);
pub struct DiffSlReset<'a, M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>>(&'a DiffSl<M, CG>);
pub struct DiffSlOut<'a, M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>>(&'a DiffSl<M, CG>);
pub struct DiffSlRhs<'a, M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>>(&'a DiffSl<M, CG>);
pub struct DiffSlMass<'a, M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>>(&'a DiffSl<M, CG>);
pub struct DiffSlInit<'a, M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>>(&'a DiffSl<M, CG>);

macro_rules! impl_op_for_diffsl {
    ($name:ident, $nout:ident) => {
        impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> Op for $name<'_, M, CG> {
            type M = M;
            type T = M::T;
            type V = M::V;
            type C = M::C;

            fn nstates(&self) -> usize {
                self.0.context.nstates
            }
            #[allow(clippy::misnamed_getters)]
            fn nout(&self) -> usize {
                self.0.context.$nout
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

impl_op_for_diffsl!(DiffSlRhs, nstates);
impl_op_for_diffsl!(DiffSlMass, nstates);
impl_op_for_diffsl!(DiffSlInit, nstates);
impl_op_for_diffsl!(DiffSlReset, nstates);
impl_op_for_diffsl!(DiffSlRoot, nroots);
impl_op_for_diffsl!(DiffSlOut, nout);

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> DiffSlContext<M, CG> {
    /// The model data, for a call that writes the lanes of `y`.
    fn data(&self, y: &M::V) -> RefMut<'_, M::V> {
        y.context()
            .assert_broadcastable_into(self.ctx.nbatch(), "DiffSl");
        self.data.borrow_mut()
    }

    /// The scratch buffers with the lanes of `y`.
    fn work(&self, y: &M::V) -> RefMut<'_, Work<M::V>> {
        let ctx = y.context();
        RefMut::map(self.work.borrow_mut(), |work| {
            let i = work
                .iter()
                .position(|w| w.ddata.context().nbatch() == ctx.nbatch())
                .unwrap_or_else(|| {
                    work.push(self.new_work(ctx));
                    work.len() - 1
                });
            &mut work[i]
        })
    }

    fn new_work(&self, ctx: &M::C) -> Work<M::V> {
        let zeros = |n| M::V::zeros(n, ctx.clone());
        let (_, _, _, ndata, ..) = self.compiler.dims();
        let second_order = self.compiler.has_second_order();
        let if_second_order = |n| zeros(if second_order { n } else { 0 });
        let results = |n| [zeros(n), zeros(n), if_second_order(n), if_second_order(n)];
        Work {
            ddata: zeros(ndata),
            data_t: if_second_order(ndata),
            ddata_t: if_second_order(ndata),
            dyy: if_second_order(self.nstates),
            state: results(self.nstates),
            out: results(self.nout),
            root: results(self.nroots),
        }
    }

    /// As [Self::work], and check that the module has the second-order functions.
    fn second_order_work(&self, y: &M::V) -> RefMut<'_, Work<M::V>> {
        assert!(
            self.compiler.has_second_order(),
            "module does not support second-order autograd: create the DiffSlContext with \
             DiffSlCompileOptions {{ second_order: true, .. }} and the LLVM backend"
        );
        self.work(y)
    }

    /// Set `buf` to the data-sized seed of the parameter direction `v`. `set_inputs` is a
    /// linear copy, so this is also its derivative.
    fn seed_inputs(&self, v: &M::V, buf: &mut M::V) {
        buf.fill(M::T::zero());
        self.compiler.set_inputs(self.model_index, buf, v);
    }
}

fn negate<V: Vector>(y: &mut V) {
    *y *= scale(-V::T::one());
}

/// Set `dst = -src`. The second-order adjoint results are linear in the adjoint seed, so a
/// negated seed gives the sign of [NonLinearOpAdjoint::jac_transpose_mul_inplace].
fn copy_negated<V: Vector>(dst: &mut V, src: &V) {
    dst.copy_from(src);
    negate(dst);
}

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> ConstantOp for DiffSlInit<'_, M, CG> {
    fn call_inplace(&self, _t: Self::T, y: &mut Self::V) {
        let c = &self.0.context;
        let mut data = c.data(y);
        c.compiler.set_u0(y, &mut data);
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> ConstantOpSens for DiffSlInit<'_, M, CG> {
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
        let c = &self.0.context;
        let (mut data, mut work) = (c.data(y), c.work(y));
        let Work { ddata, state, .. } = &mut *work;
        // `*_sgrad` computes all the other tangents
        c.compiler.set_inputs(c.model_index, ddata, v);
        c.compiler.set_u0_sgrad(y, &mut data, ddata, &state[0]);
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> ConstantOpSensAdjoint
    for DiffSlInit<'_, M, CG>
{
    fn sens_transpose_mul_inplace(&self, _t: Self::T, v: &Self::V, y: &mut Self::V) {
        let c = &self.0.context;
        let (mut data, mut work) = (c.data(y), c.work(y));
        let Work { ddata, state, .. } = &mut *work;
        let [yy, dyy, ..] = state;
        ddata.fill(M::T::zero());
        dyy.copy_from(v);
        c.compiler.set_u0_rgrad(dyy, &mut data, ddata, yy);
        c.compiler.get_inputs(y, ddata);
        negate(y);
    }
}

/// Implement the operator traits of `$op` with the functions of its DiffSL tensor. `$res` is the
/// field of [Work] with the buffers of the size of the tensor. The blocks have the methods for the
/// matrices of each trait.
macro_rules! impl_nonlinear_op {
    (
        $op:ident, $res:ident,
        $call:ident,
        $grad:ident { $($jacobian:tt)* },
        $rgrad:ident { $($adjoint:tt)* },
        $sgrad:ident { $($sens:tt)* },
        $srgrad:ident { $($sens_adjoint:tt)* },
        $grad_grad:ident, $rgrad_grad:ident, $srgrad_grad:ident $(,)?
    ) => {
        impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> NonLinearOp for $op<'_, M, CG> {
            fn call_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
                let c = &self.0.context;
                let mut data = c.data(y);
                c.compiler.$call(t, y, &mut data, x);
            }
        }

        impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> NonLinearOpJacobian
            for $op<'_, M, CG>
        {
            $($jacobian)*

            fn jac_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
                let c = &self.0.context;
                let (mut data, mut work) = (c.data(y), c.work(y));
                let Work { ddata, $res, .. } = &mut *work;
                // the parameter tangents must be zero
                ddata.fill(M::T::zero());
                c.compiler.$grad(t, y, &mut data, ddata, x, v, &$res[0]);
            }
        }

        impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> NonLinearOpAdjoint
            for $op<'_, M, CG>
        {
            $($adjoint)*

            fn jac_transpose_mul_inplace(
                &self,
                x: &Self::V,
                t: Self::T,
                v: &Self::V,
                y: &mut Self::V,
            ) {
                let c = &self.0.context;
                let (mut data, mut work) = (c.data(y), c.work(y));
                let Work { ddata, $res, .. } = &mut *work;
                let [res, dres, ..] = $res;
                dres.copy_from(v);
                // the reverse-mode outputs are accumulators
                ddata.fill(M::T::zero());
                y.fill(M::T::zero());
                c.compiler.$rgrad(t, y, &mut data, ddata, dres, x, res);
                negate(y);
            }
        }

        impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> NonLinearOpSens
            for $op<'_, M, CG>
        {
            $($sens)*

            fn sens_mul_inplace(&self, x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
                let c = &self.0.context;
                let (mut data, mut work) = (c.data(y), c.work(y));
                let Work { ddata, $res, .. } = &mut *work;
                // `*_sgrad` computes all the other tangents
                c.compiler.set_inputs(c.model_index, ddata, v);
                c.compiler.$sgrad(t, y, &mut data, ddata, x, &$res[0]);
            }
        }

        impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> NonLinearOpSensAdjoint
            for $op<'_, M, CG>
        {
            $($sens_adjoint)*

            fn sens_transpose_mul_inplace(
                &self,
                x: &Self::V,
                t: Self::T,
                v: &Self::V,
                y: &mut Self::V,
            ) {
                let c = &self.0.context;
                let (mut data, mut work) = (c.data(y), c.work(y));
                let Work { ddata, $res, .. } = &mut *work;
                let [res, dres, ..] = $res;
                dres.copy_from(v);
                ddata.fill(M::T::zero());
                c.compiler.$srgrad(t, dres, &mut data, ddata, x, res);
                c.compiler.get_inputs(y, ddata);
                negate(y);
            }
        }

        impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> NonLinearOpHessian
            for $op<'_, M, CG>
        {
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
                let (mut data, mut work) = (c.data(y), c.second_order_work(y));
                let Work { ddata, data_t, ddata_t, dyy: dyy_t, $res, .. } = &mut *work;
                let [res, res_t, dres, _] = $res;
                c.seed_inputs(v1, ddata);
                c.seed_inputs(v2, data_t);
                ddata_t.fill(M::T::zero());
                dyy_t.fill(M::T::zero());
                c.compiler.$grad_grad(
                    t, y, &mut data, data_t, ddata, ddata_t, res_t, dres, x, u2, u1, dyy_t, res,
                );
            }
        }

        impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> NonLinearOpHessianAdjoint
            for $op<'_, M, CG>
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
                let (mut data, mut work) = (c.data(y), c.second_order_work(y));
                let Work { ddata, data_t, ddata_t, dyy, $res, .. } = &mut *work;
                let [res, res_t, dres, dres_t] = $res;
                c.seed_inputs(v, data_t);
                // the reverse-mode outputs are accumulators
                for buf in [&mut *dyy, &mut *y, &mut *ddata, &mut *ddata_t, &mut *dres_t] {
                    buf.fill(M::T::zero());
                }
                copy_negated(dres, lambda);
                c.compiler.$rgrad_grad(
                    t, y, dyy, &mut data, data_t, ddata, ddata_t, res_t, dres, dres_t, x, u, res,
                );
            }
        }

        impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> NonLinearOpSensHessianAdjoint
            for $op<'_, M, CG>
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
                let (mut data, mut work) = (c.data(y), c.second_order_work(y));
                let Work { ddata, data_t, ddata_t, $res, .. } = &mut *work;
                let [res, res_t, dres, dres_t] = $res;
                c.seed_inputs(v, data_t);
                for buf in [&mut *ddata, &mut *ddata_t, &mut *dres_t] {
                    buf.fill(M::T::zero());
                }
                copy_negated(dres, lambda);
                c.compiler.$srgrad_grad(
                    t, dres_t, &mut data, data_t, ddata, ddata_t, res_t, dres, x, u, res,
                );
                c.compiler.get_inputs(y, ddata_t);
            }
        }
    };
}

// `OdeEquations` gives a `DiffSlOut`, `DiffSlReset` or `DiffSlRoot` only if the model has the
// matching tensor, so these functions are never called for a model without it

impl_nonlinear_op! {
    DiffSlRhs, state,
    rhs,
    rhs_grad {
        fn jacobian_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
            self.0.rhs_sparsity.clone()
        }

        fn jacobian_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
            if let Some(coloring) = &self.0.rhs_coloring {
                coloring.jacobian_inplace(self, x, t, y);
            } else {
                self._default_jacobian_inplace(x, t, y);
            }
        }
    },
    rhs_rgrad {
        fn adjoint_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
            self.0.rhs_adjoint_sparsity.clone()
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
    },
    rhs_sgrad {
        fn sens_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
            self.0.rhs_sens_sparsity.clone()
        }

        fn sens_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
            if let Some(coloring) = &self.0.rhs_sens_coloring {
                coloring.sens_inplace(self, x, t, y);
            } else {
                self._default_sens_inplace(x, t, y);
            }
        }
    },
    rhs_srgrad {
        fn sens_adjoint_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
            self.0.rhs_sens_adjoint_sparsity.clone()
        }

        fn sens_adjoint_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::M) {
            if let Some(coloring) = &self.0.rhs_sens_adjoint_coloring {
                coloring.sens_adjoint_inplace(self, x, t, y);
            } else {
                self._default_sens_adjoint_inplace(x, t, y);
            }
        }
    },
    rhs_grad_grad, rhs_rgrad_grad, rhs_srgrad_grad,
}

impl_nonlinear_op! {
    DiffSlOut, out,
    calc_out,
    calc_out_grad {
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
    },
    calc_out_rgrad {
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
    },
    calc_out_sgrad {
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
    },
    calc_out_srgrad {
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
    },
    calc_out_grad_grad, calc_out_rgrad_grad, calc_out_srgrad_grad,
}

impl_nonlinear_op! {
    DiffSlReset, state,
    reset,
    reset_grad {},
    reset_rgrad {},
    reset_sgrad {
        fn sens_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
            self.0.reset_sens_sparsity.clone()
        }
    },
    reset_srgrad {},
    reset_grad_grad, reset_rgrad_grad, reset_srgrad_grad,
}

impl_nonlinear_op! {
    DiffSlRoot, root,
    calc_stop,
    calc_stop_grad {},
    calc_stop_rgrad {},
    calc_stop_sgrad {
        fn sens_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
            self.0.root_sens_sparsity.clone()
        }
    },
    calc_stop_srgrad {},
    calc_stop_grad_grad, calc_stop_rgrad_grad, calc_stop_srgrad_grad,
}

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> ConstantOpHessian
    for DiffSlInit<'_, M, CG>
{
    /// `y = y0_pp[v1, v2]`
    fn hess_mul_inplace(&self, _t: Self::T, v1: &Self::V, v2: &Self::V, y: &mut Self::V) {
        let c = &self.0.context;
        let (mut data, mut work) = (c.data(y), c.second_order_work(y));
        let Work {
            ddata,
            data_t,
            ddata_t,
            state,
            ..
        } = &mut *work;
        let [yy, yy_t, dyy, _] = state;
        c.seed_inputs(v1, ddata);
        c.seed_inputs(v2, data_t);
        ddata_t.fill(M::T::zero());
        c.compiler
            .set_u0_grad_grad(y, yy_t, dyy, &mut data, data_t, ddata, ddata_t, yy);
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> ConstantOpSensHessianAdjoint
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
        let (mut data, mut work) = (c.data(y), c.second_order_work(y));
        let Work {
            ddata,
            data_t,
            ddata_t,
            state,
            ..
        } = &mut *work;
        let [yy, yy_t, dyy, dyy_t] = state;
        c.seed_inputs(v, data_t);
        for buf in [&mut *ddata, &mut *ddata_t, &mut *dyy_t] {
            buf.fill(M::T::zero());
        }
        copy_negated(dyy, lambda);
        c.compiler
            .set_u0_rgrad_grad(dyy_t, yy_t, dyy, &mut data, data_t, ddata, ddata_t, yy);
        c.compiler.get_inputs(y, ddata_t);
    }
}

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> LinearOp for DiffSlMass<'_, M, CG> {
    fn gemv_inplace(&self, x: &Self::V, t: Self::T, beta: Self::T, y: &mut Self::V) {
        let c = &self.0.context;
        let (mut data, mut work) = (c.data(y), c.work(y));
        let mx = &mut work.state[0];
        c.compiler.mass(t, mx, &mut data, x);
        y.axpy(M::T::one(), mx, beta);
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

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> LinearOpTranspose
    for DiffSlMass<'_, M, CG>
{
    fn gemv_transpose_inplace(&self, x: &Self::V, t: Self::T, beta: Self::T, y: &mut Self::V) {
        let c = &self.0.context;
        let (mut data, mut work) = (c.data(y), c.work(y));
        let Work { ddata, state, .. } = &mut *work;
        let dmv = &mut state[0];
        dmv.copy_from(x);
        ddata.fill(M::T::zero());
        // mass_rgrad adds M^T x to y
        *y *= scale(beta);
        c.compiler.mass_rgrad(t, y, &mut data, ddata, dmv);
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

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> Op for DiffSl<M, CG> {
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

impl<'a, M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> OdeEquationsRef<'a>
    for DiffSl<M, CG>
{
    type Mass = DiffSlMass<'a, M, CG>;
    type Rhs = DiffSlRhs<'a, M, CG>;
    type Root = DiffSlRoot<'a, M, CG>;
    type Init = DiffSlInit<'a, M, CG>;
    type Out = DiffSlOut<'a, M, CG>;
    type Reset = DiffSlReset<'a, M, CG>;
}

impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlBackend<M::V>> OdeEquations for DiffSl<M, CG> {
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
        let data = self.context.data(p);
        self.context.compiler.get_inputs(p, &data);
    }
}

#[cfg(test)]
mod tests {
    use diffsl::execution::scalar::Scalar as DiffSlScalar;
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

    use super::{DiffSl, DiffSlCompile};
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        crate::LlvmModule: crate::DiffSlCompile<M::V> + crate::DiffSlEmit<M::V>,
        ObjectModule: crate::DiffSlLoad<M::V>,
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
        let encoded = serde_json::to_string(&compiled).unwrap();
        let mut deserializer = serde_json::Deserializer::from_str(&encoded);
        let mut imported =
            DiffSl::<M, ObjectModule>::deserialize_with_context(&mut deserializer, ctx.clone())
                .unwrap();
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
        assert_eq!(imported.context.deps.stop_state, deps.stop_state);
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

    #[cfg(all(feature = "cuda", feature = "diffsl-llvm"))]
    #[test]
    fn diffsl_external_object_roundtrip_cuda() {
        assert_object_roundtrip::<crate::CudaMat<f64>>(true);
        assert_object_roundtrip::<crate::CudaMat<f32>>(true);
    }

    #[cfg(all(feature = "cuda", feature = "diffsl-llvm"))]
    #[test]
    fn cuda_and_host_objects_are_not_interchangeable() {
        type Cuda = crate::CudaMat<f64>;
        type Host = crate::NalgebraMat<f64>;
        let code = serialization_test_model();
        let cuda =
            DiffSl::<Cuda, crate::LlvmModule>::compile(code, Default::default(), false).unwrap();
        let host =
            DiffSl::<Host, crate::LlvmModule>::compile(code, Default::default(), false).unwrap();
        let cuda = serde_json::to_string(&cuda).unwrap();
        let host = serde_json::to_string(&host).unwrap();
        assert!(serde_json::from_str::<DiffSl<Cuda, ObjectModule>>(&cuda).is_ok());
        assert!(serde_json::from_str::<DiffSl<Host, ObjectModule>>(&cuda).is_err());
        assert!(serde_json::from_str::<DiffSl<Cuda, ObjectModule>>(&host).is_err());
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        CG: DiffSlCompile<M::V>,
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
        use diffsl::execution::scalar::Scalar as DiffSlScalar;
        use num_traits::{One, Zero};
        use paste::paste;

        use super::super::{DiffSl, DiffSlCompile, DiffSlCompileOptions, DiffSlContext};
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
            CG: DiffSlCompile<M::V>,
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
            CG: DiffSlCompile<M::V>,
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
                assert!(eqn.supports_second_order());
                assert_eq!(eqn.out().is_some(), has_out);
                // the check helpers compute the second-order values before their finite
                // differences change the parameters again, so `make` can share `eqn`
                for k in [1, 2] {
                    let rhs = |p: &[M::T]| {
                        eqn.context
                            .apply_inputs(&M::V::from_slice(p, M::C::default()));
                        eqn.rhs()
                    };
                    check_nonlinear_op_hessian::<M, _>(rhs, x, p, k, TOL);
                    if has_out {
                        let out = |p: &[M::T]| {
                            eqn.context
                                .apply_inputs(&M::V::from_slice(p, M::C::default()));
                            eqn.out().unwrap()
                        };
                        check_nonlinear_op_hessian::<M, _>(out, x, p, k, TOL);
                    }
                    let init = |p: &[M::T]| {
                        eqn.context
                            .apply_inputs(&M::V::from_slice(p, M::C::default()));
                        eqn.init()
                    };
                    check_constant_op_hessian::<M, _>(init, p, k, TOL);
                }
            }
        }
        generate_tests_llvm_only!(diffsl_second_order_matches_finite_differences);

        #[cfg(feature = "diffsl-llvm")]
        fn diffsl_reset_root_second_order_matches_finite_differences<
            CG: DiffSlCompile<M::V>,
            M: Matrix<T: DiffSlScalar>,
        >() {
            const TOL: f64 = 1e-6;
            let (x, p) = (&[0.7, 0.4], &[0.8, 1.3]);
            let eqn = compile::<CG, M>(EVENTS, second_order());
            assert!(eqn.root().is_some() && eqn.reset().is_some());
            for k in [1, 2] {
                let reset = |p: &[M::T]| {
                    eqn.context
                        .apply_inputs(&M::V::from_slice(p, M::C::default()));
                    eqn.reset().unwrap()
                };
                check_nonlinear_op_hessian::<M, _>(reset, x, p, k, TOL);
                let root = |p: &[M::T]| {
                    eqn.context
                        .apply_inputs(&M::V::from_slice(p, M::C::default()));
                    eqn.root().unwrap()
                };
                check_nonlinear_op_hessian::<M, _>(root, x, p, k, TOL);
            }
        }
        generate_tests_llvm_only!(diffsl_reset_root_second_order_matches_finite_differences);

        /// The finite-difference defaults of the time-mixed second derivatives of the reset and
        /// the root of [EVENTS], against the exact values.
        #[cfg(feature = "diffsl-llvm")]
        fn diffsl_reset_root_time_mixed<CG: DiffSlCompile<M::V>, M: Matrix<T: DiffSlScalar>>() {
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
            eqn.context.apply_inputs(&vec(&[p1, p2]));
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

        fn diffsl_second_order_not_compiled_panics<
            CG: DiffSlCompile<M::V>,
            M: Matrix<T: DiffSlScalar>,
        >(
            options: DiffSlCompileOptions,
        ) {
            let eqn = compile::<CG, M>(LOGISTIC, options);
            assert!(!eqn.supports_second_order());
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
    /// Tests of batched DiffSL ops, with different parameters in each lane.
    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    mod batched {
        use diffsl::execution::scalar::Scalar as DiffSlScalar;
        use num_traits::{FromPrimitive, One, Zero};
        use paste::paste;

        use super::super::{DiffSl, DiffSlCompile, DiffSlCompileOptions, DiffSlContext};
        use crate::{
            ConstantOp, Context, LinearOp, Matrix, NonLinearOp, NonLinearOpJacobian, OdeEquations,
            Vector,
        };
        #[cfg(feature = "diffsl-llvm")]
        use crate::{
            ConstantOpHessian, ConstantOpSensAdjoint, ConstantOpSensHessianAdjoint,
            LinearOpTranspose, NonLinearOpAdjoint, NonLinearOpHessian, NonLinearOpHessianAdjoint,
            NonLinearOpSensAdjoint, NonLinearOpSensHessianAdjoint,
        };
        #[cfg(feature = "diffsl-llvm")]
        use crate::{ConstantOpSens, NonLinearOpSens};

        const NBATCH: usize = 3;
        const T: f64 = 0.6;
        // all the tensors depend on the state and on `a`, which depends on the parameters
        const MODEL: &str = "
            in_i { p1 = 0.5, p2 = 1.5 }
            a { p1 * p1 * p2 }
            u_i { x = a, y = sin(p2) }
            dudt_i { dxdt = 0, dydt = 0 }
            M_i { a * dxdt + dydt, p2 * dydt }
            F_i { -a * x * y, p1 * x - y * y }
            stop_i { x * y * p2 - sin(t) * p1, a * y * y - t * t * x, a * x * x }
            reset_i { a * x * x + t * y, exp(p2 * y) / (1 + t * x) }
            out_i { a * x * x * y }
        ";

        fn stop_lanes_are_checked<CG: DiffSlCompile<M::V>, M: Matrix<T: DiffSlScalar>>() {
            let check = |stop: &str, known: bool, p: [f64; 2]| {
                let code =
                    format!("in_i {{ a = 1 }} u_i {{ y = 1 }} F_i {{ -y }} stop_i {{ {stop} }}");
                let p = p.map(|p| M::T::from_f64(p).unwrap());
                let p = vector::<M>(&p, 1, &M::C::default());
                let mut context =
                    DiffSlContext::<M, CG>::new(&code, Default::default(), p.context().clone())
                        .unwrap();
                if !known {
                    context.deps.stop_state = None;
                }
                let mut eqn = DiffSl::from_context(context, false);
                eqn.set_params(&p);
                eqn.check_stop_lanes().map_err(|e| e.to_string())
            };
            check("t - 0.5", true, [1.0, 2.0]).unwrap();
            check("t - a", true, [1.0, 1.0]).unwrap();
            let err = check("t - a", true, [1.0, 2.0]).unwrap_err();
            assert!(err.contains("parameter 0"), "{err}");
            let err = check("y - 0.5", true, [1.0, 1.0]).unwrap_err();
            assert!(err.contains("cannot depend on the state"), "{err}");
            let err = check("t - 0.5", false, [1.0, 1.0]).unwrap_err();
            assert!(err.contains("must be known"), "{err}");
        }
        generate_tests!(stop_lanes_are_checked);

        /// `n` values for each of `nlanes` lanes, all different.
        fn values<M: Matrix>(n: usize, nlanes: usize, seed: usize) -> Vec<M::T> {
            (0..n * nlanes)
                .map(|i| M::T::from_f64(0.4 + ((7 * i + 3 * seed) as f64).sin() * 0.3).unwrap())
                .collect()
        }

        fn vector<M: Matrix>(values: &[M::T], n: usize, ctx: &M::C) -> M::V {
            let ctx = ctx.clone_with_nbatch(values.len() / n).unwrap();
            M::V::from_vec(values.to_vec(), ctx)
        }

        struct Check<M: Matrix<T: DiffSlScalar>, CG: DiffSlCompile<M::V>> {
            batched: DiffSl<M, CG>,
            single: Vec<DiffSl<M, CG>>,
        }

        impl<M: Matrix<T: DiffSlScalar>, CG: DiffSlCompile<M::V>> Check<M, CG> {
            fn new(options: DiffSlCompileOptions) -> Self {
                let ctx = M::C::default();
                let p = values::<M>(2, NBATCH, 0);
                let compile = |p: &[M::T]| {
                    let p = vector::<M>(p, 2, &ctx);
                    let context = DiffSlContext::new(MODEL, options, p.context().clone()).unwrap();
                    let mut eqn = DiffSl::from_context(context, true);
                    eqn.set_params(&p);
                    let mut actual = M::V::zeros(2, p.context().clone());
                    eqn.get_params(&mut actual);
                    assert_eq!(actual.clone_as_vec(), p.clone_as_vec());
                    eqn
                };
                Self {
                    batched: compile(&p),
                    single: p.chunks(2).map(compile).collect(),
                }
            }

            /// Check `f(eqn, x, dirs, y)` against the same call for each lane. `dirs` are the
            /// sizes of the directions, each with `k` lanes for each lane of the state.
            fn run(
                &self,
                name: &str,
                k: usize,
                ny: usize,
                dirs: &[usize],
                f: impl Fn(&DiffSl<M, CG>, &M::V, &[M::V], &mut M::V),
            ) {
                let ctx = M::C::default();
                let x = values::<M>(2, NBATCH, 1);
                let v: Vec<_> = dirs
                    .iter()
                    .enumerate()
                    .map(|(i, &n)| values::<M>(n, NBATCH * k, 2 + i))
                    .collect();
                let call = |eqn: &DiffSl<M, CG>, x: &[M::T], v: &[Vec<M::T>]| {
                    let x = vector::<M>(x, 2, &ctx);
                    let v: Vec<_> = v
                        .iter()
                        .zip(dirs)
                        .map(|(v, &n)| vector::<M>(v, n, &ctx))
                        .collect();
                    let nlanes = v.first().unwrap_or(&x).context().nbatch();
                    // the result must not depend on the initial values of `y`
                    let mut y = vector::<M>(&values::<M>(ny, nlanes, 9), ny, &ctx);
                    if name.starts_with("mass") {
                        y.fill(M::T::from_f64(0.5).unwrap());
                    }
                    f(eqn, &x, &v, &mut y);
                    y
                };
                let actual = call(&self.batched, &x, &v);
                let mut expected = Vec::new();
                for lane in 0..NBATCH * k {
                    let b = lane / k;
                    let v: Vec<_> = v
                        .iter()
                        .zip(dirs)
                        .map(|(v, n)| v[lane * n..(lane + 1) * n].to_vec())
                        .collect();
                    expected.extend(call(&self.single[b], &x[2 * b..2 * b + 2], &v).clone_as_vec());
                }
                println!("{name}, k = {k}");
                let tol = <M::T as crate::Scalar>::EPSILON * M::T::from_f64(1e3).unwrap();
                let expected = vector::<M>(&expected, ny, &ctx);
                let atol = M::V::from_element(ny, tol, ctx.clone());
                actual.assert_eq_norm(&expected, &atol, tol, M::T::one());
            }
        }

        fn t<M: Matrix>() -> M::T {
            M::T::from_f64(T).unwrap()
        }

        fn batched_forward_ops_match_single_lanes<CG, M>()
        where
            CG: DiffSlCompile<M::V>,
            M: Matrix<T: DiffSlScalar>,
        {
            for nthreads in [1, 2] {
                let c = Check::<M, CG>::new(DiffSlCompileOptions {
                    nthreads,
                    ..Default::default()
                });
                let t = t::<M>();
                c.run("init", 1, 2, &[], |e, _, _, y| e.init().call_inplace(t, y));
                c.run("mass matrix", 1, 2, &[2], |e, _, v, y| {
                    let m = e.mass().unwrap().matrix(t);
                    m.gemv(M::T::one(), &v[0], M::T::zero(), y)
                });
                macro_rules! op {
                    ($op:expr, $n:expr) => {
                        c.run("call", 1, $n, &[], |e, x, _, y| {
                            $op(e).call_inplace(x, t, y)
                        });
                        for k in [1, 2] {
                            c.run("jac_mul", k, $n, &[2], |e, x, v, y| {
                                $op(e).jac_mul_inplace(x, t, &v[0], y)
                            });
                        }
                    };
                }
                c.run("jacobian", 1, 2, &[2], |e, x, v, y| {
                    let j = OdeEquations::rhs(e).jacobian(x, t);
                    j.gemv(M::T::one(), &v[0], M::T::zero(), y)
                });
                op!(OdeEquations::rhs, 2);
                op!(|e| OdeEquations::out(e).unwrap(), 1);
                op!(|e| OdeEquations::root(e).unwrap(), 3);
                op!(|e| OdeEquations::reset(e).unwrap(), 2);
                for k in [1, 2] {
                    c.run("mass", k, 2, &[2], |e, _, v, y| {
                        let beta = M::T::from_f64(0.3).unwrap();
                        e.mass().unwrap().gemv_inplace(&v[0], t, beta, y)
                    });
                }
            }
        }
        generate_tests!(batched_forward_ops_match_single_lanes);

        #[cfg(feature = "diffsl-llvm")]
        fn batched_derivative_ops_match_single_lanes<CG, M>()
        where
            CG: DiffSlCompile<M::V>,
            M: Matrix<T: DiffSlScalar>,
        {
            for nthreads in [1, 2] {
                let c = Check::<M, CG>::new(DiffSlCompileOptions {
                    nthreads,
                    second_order: true,
                });
                let t = t::<M>();
                for k in [1, 2] {
                    c.run("init sens", k, 2, &[2], |e, _, v, y| {
                        e.init().sens_mul_inplace(t, &v[0], y)
                    });
                    c.run("init sens adjoint", k, 2, &[2], |e, _, v, y| {
                        e.init().sens_transpose_mul_inplace(t, &v[0], y)
                    });
                    c.run("init hess", k, 2, &[2, 2], |e, _, v, y| {
                        e.init().hess_mul_inplace(t, &v[0], &v[1], y)
                    });
                    c.run("init hess adjoint", k, 2, &[2, 2], |e, _, v, y| {
                        e.init().sens_hess_transpose_mul_inplace(t, &v[0], &v[1], y)
                    });
                    c.run("mass transpose", k, 2, &[2], |e, _, v, y| {
                        let beta = M::T::from_f64(0.3).unwrap();
                        e.mass().unwrap().gemv_transpose_inplace(&v[0], t, beta, y)
                    });
                    macro_rules! op {
                        ($op:expr, $n:expr) => {
                            c.run("sens", k, $n, &[2], |e, x, v, y| {
                                $op(e).sens_mul_inplace(x, t, &v[0], y)
                            });
                            c.run("adjoint", k, 2, &[$n], |e, x, v, y| {
                                $op(e).jac_transpose_mul_inplace(x, t, &v[0], y)
                            });
                            c.run("sens adjoint", k, 2, &[$n], |e, x, v, y| {
                                $op(e).sens_transpose_mul_inplace(x, t, &v[0], y)
                            });
                            c.run("hess", k, $n, &[2, 2, 2, 2], |e, x, v, y| {
                                $op(e).hess_mul_inplace(x, t, &v[0], &v[1], &v[2], &v[3], y)
                            });
                            c.run("hess adjoint", k, 2, &[$n, 2, 2], |e, x, v, y| {
                                $op(e).hess_transpose_mul_inplace(x, t, &v[0], &v[1], &v[2], y)
                            });
                            c.run("sens hess adjoint", k, 2, &[$n, 2, 2], |e, x, v, y| {
                                $op(e).sens_hess_transpose_mul_inplace(x, t, &v[0], &v[1], &v[2], y)
                            });
                        };
                    }
                    op!(OdeEquations::rhs, 2);
                    op!(|e| OdeEquations::out(e).unwrap(), 1);
                    op!(|e| OdeEquations::root(e).unwrap(), 3);
                    op!(|e| OdeEquations::reset(e).unwrap(), 2);
                }
            }
        }
        generate_tests_llvm_only!(batched_derivative_ops_match_single_lanes);

        generate_tests!(@impl batched_forward_ops_match_single_lanes, llvm_faer_f64, crate::LlvmModule, crate::FaerMat<f64>, "diffsl-llvm");
        generate_tests!(@impl batched_derivative_ops_match_single_lanes, llvm_faer_f64, crate::LlvmModule, crate::FaerMat<f64>, "diffsl-llvm");
        #[cfg(feature = "cuda")]
        generate_tests!(@impl batched_forward_ops_match_single_lanes, llvm_cuda_f64, crate::LlvmModule, crate::CudaMat<f64>, "diffsl-llvm");
        #[cfg(feature = "cuda")]
        generate_tests!(@impl batched_derivative_ops_match_single_lanes, llvm_cuda_f64, crate::LlvmModule, crate::CudaMat<f64>, "diffsl-llvm");
        #[cfg(feature = "cuda")]
        generate_tests!(@impl batched_forward_ops_match_single_lanes, llvm_cuda_f32, crate::LlvmModule, crate::CudaMat<f32>, "diffsl-llvm");
        #[cfg(feature = "cuda")]
        generate_tests!(@impl batched_derivative_ops_match_single_lanes, llvm_cuda_f32, crate::LlvmModule, crate::CudaMat<f32>, "diffsl-llvm");
    }
}
