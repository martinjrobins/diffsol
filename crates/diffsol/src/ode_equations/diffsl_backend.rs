//! The functions of a compiled DiffSL model on vectors, and the choice of where they run.

use diffsl::{
    discretise::DiscreteModel,
    execution::{
        compiler::{CompilerMode, CompilerOptions},
        lanes::{LaneSlice, LaneSliceMut},
        module::{
            CodegenModule, CodegenModuleCompile, CodegenModuleEmit, CodegenModuleJit,
            CodegenModuleLink,
        },
        scalar::Scalar as DiffSlScalar,
    },
    Compiler,
};
use serde::{de::DeserializeOwned, Serialize};

use super::diffsl::DiffSlCompileOptions;
use crate::{
    error::DiffsolError, Context, FaerScalar, FaerVec, NalgebraScalar, NalgebraVec, Vector,
};

pub(crate) fn compiler_error(e: impl std::fmt::Display) -> DiffsolError {
    DiffsolError::DiffslCompilerError(e.to_string())
}

pub(crate) fn compiler_mode(nthreads: usize) -> CompilerMode {
    match nthreads {
        0 => CompilerMode::MultiThreaded(None),
        1 => CompilerMode::SingleThreaded,
        _ => CompilerMode::MultiThreaded(Some(nthreads)),
    }
}

/// A code generation module that can run DiffSL models on vectors of type `V`.
///
/// The vector type selects where the model runs. With the host vectors, each [CodegenModule] runs
/// the model on the CPU. With `CudaVec`, `LlvmModule` compiles the model for the GPU,
/// [`ObjectModule`](diffsl::ObjectModule) loads a model compiled for the GPU, and the other modules are not supported.
pub trait DiffSlBackend<V: Vector>: Sized + Send + Sync + 'static {
    /// The compiled model.
    type Functions: DiffSlFunctions<V>;
}

/// A [DiffSlBackend] that can compile DiffSL code.
pub trait DiffSlCompile<V: Vector>: DiffSlBackend<V> {
    fn compile(
        model: &DiscreteModel,
        options: DiffSlCompileOptions,
        ctx: &V::C,
        code: &str,
    ) -> Result<Self::Functions, DiffsolError>;
}

/// The compiled code of a model on vectors of type `V` with the backend `CG`.
pub type DiffSlObject<V, CG> = <<CG as DiffSlBackend<V>>::Functions as DiffSlFunctions<V>>::Object;

/// A [DiffSlBackend] that can write the compiled code of a model.
pub trait DiffSlEmit<V: Vector>: DiffSlBackend<V> {
    fn to_object(functions: &Self::Functions) -> Result<DiffSlObject<V, Self>, DiffsolError>;
}

/// A [DiffSlBackend] that can load the compiled code of a model, from [DiffSlEmit::to_object].
pub trait DiffSlLoad<V: Vector>: DiffSlBackend<V> {
    fn load(object: DiffSlObject<V, Self>, ctx: &V::C) -> Result<Self::Functions, DiffsolError>;
}

/// A [DiffSlBackend] that runs the model on the CPU.
pub trait DiffSlHostBackend<V: Vector<T: DiffSlScalar>>:
    CodegenModule + DiffSlBackend<V, Functions = Compiler<Self, V::T>>
{
}

impl<V, CG> DiffSlHostBackend<V> for CG
where
    V: Vector<T: DiffSlScalar>,
    CG: CodegenModule + DiffSlBackend<V, Functions = Compiler<CG, V::T>>,
{
}

macro_rules! impl_host_backend {
    ($vec:ident, $scalar:path) => {
        impl<T: $scalar + DiffSlScalar, CG: CodegenModule> DiffSlBackend<$vec<T>> for CG {
            type Functions = Compiler<CG, T>;
        }

        impl<T, CG> DiffSlCompile<$vec<T>> for CG
        where
            T: $scalar + DiffSlScalar,
            CG: CodegenModuleJit + CodegenModuleCompile,
        {
            fn compile(
                model: &DiscreteModel,
                options: DiffSlCompileOptions,
                _ctx: &<$vec<T> as crate::VectorCommon>::C,
                code: &str,
            ) -> Result<Self::Functions, DiffsolError> {
                Compiler::from_discrete_model(model, compiler_options(options), Some(code))
                    .map_err(compiler_error)
            }
        }

        impl<T: $scalar + DiffSlScalar, CG: CodegenModuleEmit> DiffSlEmit<$vec<T>> for CG {
            fn to_object(functions: &Self::Functions) -> Result<Vec<u8>, DiffsolError> {
                functions.module().to_object().map_err(compiler_error)
            }
        }

        impl<T, CG> DiffSlLoad<$vec<T>> for CG
        where
            T: $scalar + DiffSlScalar,
            CG: CodegenModuleLink + CodegenModuleJit,
        {
            fn load(
                object: Vec<u8>,
                _ctx: &<$vec<T> as crate::VectorCommon>::C,
            ) -> Result<Self::Functions, DiffsolError> {
                Compiler::from_object_file(object, CompilerMode::SingleThreaded)
                    .map_err(compiler_error)
            }
        }
    };
}

fn compiler_options(options: DiffSlCompileOptions) -> CompilerOptions {
    CompilerOptions {
        mode: compiler_mode(options.nthreads),
        second_order: options.second_order,
        ..Default::default()
    }
}

impl_host_backend!(NalgebraVec, NalgebraScalar);
impl_host_backend!(FaerVec, FaerScalar);
#[cfg(feature = "cuda-oxide")]
use crate::{OxideVec, ScalarCuda};
#[cfg(feature = "cuda-oxide")]
impl_host_backend!(OxideVec, ScalarCuda);

/// Call `f` on the host with all the lanes of the args. This is one call if the args are in host
/// memory, so that diffsl can run the lanes in parallel. Otherwise it is one call per lane of
/// `written[0]`, which must have the most lanes, on host copies.
fn host_call<V: Vector, const M: usize, const N: usize>(
    written: [&mut V; M],
    read: [&V; N],
    mut f: impl FnMut([LaneSliceMut<'_, V::T>; M], [LaneSlice<'_, V::T>; N]),
) {
    if written.iter().all(|v| v.host_lanes().is_some())
        && read.iter().all(|v| v.host_lanes().is_some())
    {
        f(
            written.map(|v| {
                let (len, nlanes) = (v.len(), v.context().nbatch());
                let (ptr, stride) = v.host_lanes_mut().unwrap();
                // SAFETY: `host_lanes_mut` gives initialised lanes, and `v` is mutably borrowed
                // until `f` returns
                unsafe { LaneSliceMut::from_raw_parts(ptr, len, stride, nlanes) }
            }),
            read.map(|v| {
                let (ptr, stride) = v.host_lanes().unwrap();
                // SAFETY: `host_lanes` gives initialised lanes, and `v` is borrowed until `f`
                // returns
                unsafe { LaneSlice::from_raw_parts(ptr, v.len(), stride, v.context().nbatch()) }
            }),
        );
    } else {
        V::for_each_batch_mut_host(written, read, |written, read, _| {
            f(written.map(Into::into), read.map(Into::into))
        });
    }
}

macro_rules! scalar_type {
    (real, $t:ty) => {
        $t
    };
    (int, $t:ty) => {
        u32
    };
}

/// Declares [DiffSlFunctions] and its implementations from the functions of the diffsl compilers.
/// Each entry is `name(scalars; written vectors; read vectors) => (args in the order of diffsl)`.
/// The first written vector must have the most lanes.
macro_rules! diffsl_functions {
    ($($name:ident($($s:ident: $sty:ident),*; $($w:ident),*; $($r:ident),*) => ($($arg:ident),*);)*) => {
        /// The functions of a compiled DiffSL model. See `diffsl::Compiler` for each function.
        ///
        /// Each vector can have several batch lanes, and the lanes broadcast by the
        /// [lane rule for directions](crate#lanes-of-directions). The written vectors come before
        /// the read vectors, and the first one must have the most lanes. All the written
        /// vectors except `data` must have the same number of lanes.
        #[allow(clippy::too_many_arguments)]
        pub trait DiffSlFunctions<V: Vector> {
            /// The compiled code: an object file for the CPU, or a `diffsl::PtxModule` for a CUDA
            /// device.
            type Object: Serialize + DeserializeOwned;
            /// `(n_states, n_inputs, n_outputs, n_data, n_stop, has_mass, has_reset)`
            fn dims(&self) -> (usize, usize, usize, usize, usize, bool, bool);
            /// Whether the model has the second-order derivative functions.
            fn has_second_order(&self) -> bool;
            $(fn $name(&self, $($s: scalar_type!($sty, V::T),)* $($w: &mut V,)* $($r: &V),*);)*
        }

        impl<V: Vector<T: DiffSlScalar>, CG: CodegenModule> DiffSlFunctions<V>
            for Compiler<CG, V::T>
        {
            type Object = Vec<u8>;
            fn dims(&self) -> (usize, usize, usize, usize, usize, bool, bool) {
                self.get_dims()
            }
            fn has_second_order(&self) -> bool {
                self.supports_second_order_autodiff()
            }
            $(fn $name(&self, $($s: scalar_type!($sty, V::T),)* $($w: &mut V,)* $($r: &V),*) {
                host_call([$($w),*], [$($r),*], |[$($w),*], [$($r),*]| {
                    Compiler::<CG, V::T>::$name(self, $($arg),*)
                });
            })*
        }

        #[cfg(feature = "cuda")]
        impl<T: crate::ScalarCuda + DiffSlScalar> DiffSlFunctions<crate::CudaVec<T>>
            for cuda::CudaModel<T>
        {
            type Object = diffsl::PtxModule;
            fn dims(&self) -> (usize, usize, usize, usize, usize, bool, bool) {
                self.compiler.get_dims()
            }
            fn has_second_order(&self) -> bool {
                self.compiler.supports_second_order_autodiff()
            }
            $(cuda_function!(T, $name($($s: $sty),*; $($w),*; $($r),*) => ($($arg),*));)*
        }
    };
}

#[cfg(feature = "cuda")]
macro_rules! cuda_function {
    ($t:ident, $name:ident($($s:ident: $sty:ident),*; $($w:ident),*; $($r:ident),*) => ($($arg:ident),*)) => {
        fn $name(
            &self,
            $($s: scalar_type!($sty, $t),)*
            $($w: &mut crate::CudaVec<$t>,)*
            $($r: &crate::CudaVec<$t>),*
        ) {
            use crate::VectorCommon;
            let stream = [$(&*$w),*][0].inner().stream().clone();
            $(let $w = diffsl::DeviceSlice::from_cuda($w.inner(), &stream);)*
            $(let $r = diffsl::DeviceSlice::from_cuda($r.inner(), &stream);)*
            diffsl::CudaCompiler::<$t>::$name(&self.compiler, $($arg,)* stream.cu_stream());
        }
    };
}

diffsl_functions! {
    set_inputs(model_index: int; data; inputs) => (inputs, data, model_index);
    get_inputs(; inputs; data) => (inputs, data);

    set_u0(; yy, data;) => (yy, data);
    set_u0_sgrad(; dyy, data, ddata; yy) => (yy, dyy, data, ddata);
    set_u0_rgrad(; dyy, data, ddata; yy) => (yy, dyy, data, ddata);
    set_u0_grad_grad(; dyy_t, yy_t, dyy, data, data_t, ddata, ddata_t; yy)
        => (yy, yy_t, dyy, dyy_t, data, data_t, ddata, ddata_t);
    set_u0_rgrad_grad(; dyy_t, yy_t, dyy, data, data_t, ddata, ddata_t; yy)
        => (yy, yy_t, dyy, dyy_t, data, data_t, ddata, ddata_t);

    mass(t: real; mv, data; v) => (t, v, data, mv);
    mass_rgrad(t: real; dv, data, ddata, dmv;) => (t, dv, data, ddata, dmv);

    rhs(t: real; res, data; yy) => (t, yy, data, res);
    rhs_grad(t: real; dres, data, ddata; yy, dyy, res) => (t, yy, dyy, data, ddata, res, dres);
    rhs_rgrad(t: real; dyy, data, ddata, dres; yy, res) => (t, yy, dyy, data, ddata, res, dres);
    rhs_sgrad(t: real; dres, data, ddata; yy, res) => (t, yy, data, ddata, res, dres);
    rhs_srgrad(t: real; dres, data, ddata; yy, res) => (t, yy, data, ddata, res, dres);
    rhs_grad_grad(t: real; dres_t, data, data_t, ddata, ddata_t, res_t, dres; yy, yy_t, dyy, dyy_t, res)
        => (t, yy, yy_t, dyy, dyy_t, data, data_t, ddata, ddata_t, res, res_t, dres, dres_t);
    rhs_rgrad_grad(t: real; dyy_t, dyy, data, data_t, ddata, ddata_t, res_t, dres, dres_t; yy, yy_t, res)
        => (t, yy, yy_t, dyy, dyy_t, data, data_t, ddata, ddata_t, res, res_t, dres, dres_t);
    rhs_srgrad_grad(t: real; dres_t, data, data_t, ddata, ddata_t, res_t, dres; yy, yy_t, res)
        => (t, yy, yy_t, data, data_t, ddata, ddata_t, res, res_t, dres, dres_t);

    calc_out(t: real; res, data; yy) => (t, yy, data, res);
    calc_out_grad(t: real; dres, data, ddata; yy, dyy, res) => (t, yy, dyy, data, ddata, res, dres);
    calc_out_rgrad(t: real; dyy, data, ddata, dres; yy, res) => (t, yy, dyy, data, ddata, res, dres);
    calc_out_sgrad(t: real; dres, data, ddata; yy, res) => (t, yy, data, ddata, res, dres);
    calc_out_srgrad(t: real; dres, data, ddata; yy, res) => (t, yy, data, ddata, res, dres);
    calc_out_grad_grad(t: real; dres_t, data, data_t, ddata, ddata_t, res_t, dres; yy, yy_t, dyy, dyy_t, res)
        => (t, yy, yy_t, dyy, dyy_t, data, data_t, ddata, ddata_t, res, res_t, dres, dres_t);
    calc_out_rgrad_grad(t: real; dyy_t, dyy, data, data_t, ddata, ddata_t, res_t, dres, dres_t; yy, yy_t, res)
        => (t, yy, yy_t, dyy, dyy_t, data, data_t, ddata, ddata_t, res, res_t, dres, dres_t);
    calc_out_srgrad_grad(t: real; dres_t, data, data_t, ddata, ddata_t, res_t, dres; yy, yy_t, res)
        => (t, yy, yy_t, data, data_t, ddata, ddata_t, res, res_t, dres, dres_t);

    calc_stop(t: real; res, data; yy) => (t, yy, data, res);
    calc_stop_grad(t: real; dres, data, ddata; yy, dyy, res) => (t, yy, dyy, data, ddata, res, dres);
    calc_stop_rgrad(t: real; dyy, data, ddata, dres; yy, res) => (t, yy, dyy, data, ddata, res, dres);
    calc_stop_sgrad(t: real; dres, data, ddata; yy, res) => (t, yy, data, ddata, res, dres);
    calc_stop_srgrad(t: real; dres, data, ddata; yy, res) => (t, yy, data, ddata, res, dres);
    calc_stop_grad_grad(t: real; dres_t, data, data_t, ddata, ddata_t, res_t, dres; yy, yy_t, dyy, dyy_t, res)
        => (t, yy, yy_t, dyy, dyy_t, data, data_t, ddata, ddata_t, res, res_t, dres, dres_t);
    calc_stop_rgrad_grad(t: real; dyy_t, dyy, data, data_t, ddata, ddata_t, res_t, dres, dres_t; yy, yy_t, res)
        => (t, yy, yy_t, dyy, dyy_t, data, data_t, ddata, ddata_t, res, res_t, dres, dres_t);
    calc_stop_srgrad_grad(t: real; dres_t, data, data_t, ddata, ddata_t, res_t, dres; yy, yy_t, res)
        => (t, yy, yy_t, data, data_t, ddata, ddata_t, res, res_t, dres, dres_t);

    reset(t: real; res, data; yy) => (t, yy, data, res);
    reset_grad(t: real; dres, data, ddata; yy, dyy, res) => (t, yy, dyy, data, ddata, res, dres);
    reset_rgrad(t: real; dyy, data, ddata, dres; yy, res) => (t, yy, dyy, data, ddata, res, dres);
    reset_sgrad(t: real; dres, data, ddata; yy, res) => (t, yy, data, ddata, res, dres);
    reset_srgrad(t: real; dres, data, ddata; yy, res) => (t, yy, data, ddata, res, dres);
    reset_grad_grad(t: real; dres_t, data, data_t, ddata, ddata_t, res_t, dres; yy, yy_t, dyy, dyy_t, res)
        => (t, yy, yy_t, dyy, dyy_t, data, data_t, ddata, ddata_t, res, res_t, dres, dres_t);
    reset_rgrad_grad(t: real; dyy_t, dyy, data, data_t, ddata, ddata_t, res_t, dres, dres_t; yy, yy_t, res)
        => (t, yy, yy_t, dyy, dyy_t, data, data_t, ddata, ddata_t, res, res_t, dres, dres_t);
    reset_srgrad_grad(t: real; dres_t, data, data_t, ddata, ddata_t, res_t, dres; yy, yy_t, res)
        => (t, yy, yy_t, data, data_t, ddata, ddata_t, res, res_t, dres, dres_t);
}

#[cfg(feature = "cuda")]
mod cuda {
    use diffsl::{CudaCompiler, ObjectModule, PtxModule};

    use super::*;
    use crate::{CudaContext, CudaVec, ScalarCuda};

    /// A model on a CUDA device, with the PTX that it was loaded from.
    pub struct CudaModel<T: DiffSlScalar> {
        pub(super) compiler: CudaCompiler<T>,
        pub(super) ptx: PtxModule,
    }

    impl<T: DiffSlScalar> CudaModel<T> {
        fn new(ptx: PtxModule, ctx: &CudaContext) -> Result<Self, DiffsolError> {
            let compiler =
                CudaCompiler::from_ptx(ptx.clone(), ctx.ordinal()).map_err(compiler_error)?;
            Ok(Self { compiler, ptx })
        }
    }

    impl<T: ScalarCuda + DiffSlScalar> DiffSlBackend<CudaVec<T>> for ObjectModule {
        type Functions = CudaModel<T>;
    }

    impl<T: ScalarCuda + DiffSlScalar> DiffSlLoad<CudaVec<T>> for ObjectModule {
        fn load(object: PtxModule, ctx: &CudaContext) -> Result<Self::Functions, DiffsolError> {
            CudaModel::new(object, ctx)
        }
    }

    impl<T: ScalarCuda + DiffSlScalar> DiffSlEmit<CudaVec<T>> for ObjectModule {
        fn to_object(functions: &Self::Functions) -> Result<PtxModule, DiffsolError> {
            Ok(functions.ptx.clone())
        }
    }

    #[cfg(feature = "diffsl-llvm")]
    mod llvm {
        use diffsl::LlvmModule;

        use super::*;

        impl<T: ScalarCuda + DiffSlScalar> DiffSlBackend<CudaVec<T>> for LlvmModule {
            type Functions = CudaModel<T>;
        }

        impl<T: ScalarCuda + DiffSlScalar> DiffSlCompile<CudaVec<T>> for LlvmModule {
            fn compile(
                model: &DiscreteModel,
                options: DiffSlCompileOptions,
                ctx: &CudaContext,
                code: &str,
            ) -> Result<Self::Functions, DiffsolError> {
                let ptx = LlvmModule::to_ptx(
                    model,
                    compiler_options(options),
                    T::as_real_type(),
                    Some(code),
                )
                .map_err(compiler_error)?;
                CudaModel::new(ptx, ctx)
            }
        }

        impl<T: ScalarCuda + DiffSlScalar> DiffSlEmit<CudaVec<T>> for LlvmModule {
            fn to_object(functions: &Self::Functions) -> Result<PtxModule, DiffsolError> {
                Ok(functions.ptx.clone())
            }
        }
    }
}
