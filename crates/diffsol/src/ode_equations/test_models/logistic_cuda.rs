//! The logistic model of `logistic.cu`, with its operators computed by the CUDA kernels there.
use std::collections::HashMap;

use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};

use crate::{
    ode_solver::problem::OdeSolverSolution, ConstantOp, ConstantOpSens, ConstantOpSensAdjoint,
    Context, CudaContext, CudaMat, CudaVec, NonLinearOp, NonLinearOpAdjoint, NonLinearOpJacobian,
    NonLinearOpSens, NonLinearOpSensAdjoint, OdeEquations, OdeEquationsRef, OdeSolverProblem, Op,
    ParameterisedOp, ScalarCuda, UnitCallable, Vector, VectorCommon,
};

const KERNELS: [&str; 7] = [
    "logistic_rhs",
    "logistic_rhs_jac",
    "logistic_rhs_sens",
    "logistic_rhs_adjoint",
    "logistic_rhs_sens_adjoint",
    "logistic_init",
    "logistic_init_sens",
];

const Y0: f64 = 0.1;

/// `dy/dt = r y (1 - y)`, `y(0) = 0.1`, with one parameter `r` in each batch lane.
pub struct LogisticCuda<T: ScalarCuda> {
    p: CudaVec<T>,
    ctx: CudaContext,
    kernels: HashMap<&'static str, CudaFunction>,
}

impl<T: ScalarCuda> LogisticCuda<T> {
    pub fn new(p: CudaVec<T>) -> Self {
        let ptx = cudarc::nvrtc::compile_ptx(include_str!("logistic.cu")).unwrap();
        let module = p.inner().context().load_module(ptx).unwrap();
        let suffix = if size_of::<T>() == 4 { "f32" } else { "f64" };
        let kernels = KERNELS
            .iter()
            .map(|&name| {
                let f = module.load_function(&format!("{name}_{suffix}")).unwrap();
                (name, f)
            })
            .collect();
        Self {
            ctx: p.context().clone(),
            p,
            kernels,
        }
    }

    /// Launch `name` over the lanes of `y`, with the operands `inputs` and then `y`.
    ///
    /// `y` has `nk * nb` lanes, with `nb` the number of batch lanes. Each input has `nk * nb`, `nb`
    /// or 1 lanes: an input with `nb` lanes repeats over `nk` adjacent lanes of `y`.
    fn launch<const N: usize>(&self, name: &str, inputs: [&CudaVec<T>; N], y: &mut CudaVec<T>) {
        let nlanes = y.context().nbatch();
        let nbatch = self.ctx.nbatch();
        let (nk, nb) = if nlanes.is_multiple_of(nbatch) {
            (nlanes / nbatch, nbatch)
        } else {
            (nlanes, 1)
        };
        // the lane strides `(sk, sb)` of an operand, in elements
        let strides = |v: &CudaVec<T>| {
            let (n, lanes) = (v.len() as u32, v.context().nbatch());
            if lanes == nlanes {
                (n, nk as u32 * n)
            } else if lanes == nb {
                (0, n)
            } else {
                assert_eq!(lanes, 1, "{name}: an operand has {lanes} lanes");
                (0, 0)
            }
        };
        let (nk, nb) = (nk as u32, nb as u32);
        let input_strides = inputs.map(strides);
        let y_strides = strides(y);
        let stream = y.inner().stream().clone();
        let mut builder = stream.launch_builder(&self.kernels[name]);
        builder.arg(&nk).arg(&nb);
        for (v, (sk, sb)) in inputs.iter().zip(&input_strides) {
            builder.arg(v.inner()).arg(sk).arg(sb);
        }
        builder
            .arg(y.inner_mut())
            .arg(&y_strides.0)
            .arg(&y_strides.1);
        // SAFETY: the arguments match the kernel signature, and each operand holds the lanes that
        // its strides reach for `k < nk` and `b < nb`
        unsafe { builder.launch(LaunchConfig::for_num_elems(nk * nb)) }.unwrap();
    }
}

pub struct LogisticCudaRhs<'a, T: ScalarCuda> {
    eqn: &'a LogisticCuda<T>,
}

pub struct LogisticCudaInit<'a, T: ScalarCuda> {
    eqn: &'a LogisticCuda<T>,
}

macro_rules! impl_op {
    ($name:ident $(, $lt:lifetime, $eqn:ident)?) => {
        impl<$($lt,)? T: ScalarCuda> Op for $name<$($lt,)? T> {
            type M = CudaMat<T>;
            type V = CudaVec<T>;
            type T = T;
            type C = CudaContext;

            fn nstates(&self) -> usize {
                1
            }
            fn nout(&self) -> usize {
                1
            }
            fn nparams(&self) -> usize {
                1
            }
            fn context(&self) -> &Self::C {
                &self$(.$eqn)?.ctx
            }
        }
    };
}

impl_op!(LogisticCuda);
impl_op!(LogisticCudaRhs, 'a, eqn);
impl_op!(LogisticCudaInit, 'a, eqn);

impl<T: ScalarCuda> NonLinearOp for LogisticCudaRhs<'_, T> {
    fn call_inplace(&self, x: &CudaVec<T>, _t: T, y: &mut CudaVec<T>) {
        self.eqn.launch("logistic_rhs", [x, &self.eqn.p], y);
    }
}

impl<T: ScalarCuda> NonLinearOpJacobian for LogisticCudaRhs<'_, T> {
    fn jac_mul_inplace(&self, x: &CudaVec<T>, _t: T, v: &CudaVec<T>, y: &mut CudaVec<T>) {
        self.eqn.launch("logistic_rhs_jac", [x, &self.eqn.p, v], y);
    }
}

impl<T: ScalarCuda> NonLinearOpAdjoint for LogisticCudaRhs<'_, T> {
    fn jac_transpose_mul_inplace(&self, x: &CudaVec<T>, _t: T, v: &CudaVec<T>, y: &mut CudaVec<T>) {
        self.eqn
            .launch("logistic_rhs_adjoint", [x, &self.eqn.p, v], y);
    }
}

impl<T: ScalarCuda> NonLinearOpSens for LogisticCudaRhs<'_, T> {
    fn sens_mul_inplace(&self, x: &CudaVec<T>, _t: T, v: &CudaVec<T>, y: &mut CudaVec<T>) {
        self.eqn.launch("logistic_rhs_sens", [x, &self.eqn.p, v], y);
    }
}

impl<T: ScalarCuda> NonLinearOpSensAdjoint for LogisticCudaRhs<'_, T> {
    fn sens_transpose_mul_inplace(
        &self,
        x: &CudaVec<T>,
        _t: T,
        v: &CudaVec<T>,
        y: &mut CudaVec<T>,
    ) {
        self.eqn
            .launch("logistic_rhs_sens_adjoint", [x, &self.eqn.p, v], y);
    }
}

impl<T: ScalarCuda> ConstantOp for LogisticCudaInit<'_, T> {
    fn call_inplace(&self, _t: T, y: &mut CudaVec<T>) {
        self.eqn.launch("logistic_init", [&self.eqn.p], y);
    }
}

impl<T: ScalarCuda> ConstantOpSens for LogisticCudaInit<'_, T> {
    fn sens_mul_inplace(&self, _t: T, v: &CudaVec<T>, y: &mut CudaVec<T>) {
        self.eqn.launch("logistic_init_sens", [&self.eqn.p, v], y);
    }
}

impl<T: ScalarCuda> ConstantOpSensAdjoint for LogisticCudaInit<'_, T> {
    fn sens_transpose_mul_inplace(&self, _t: T, v: &CudaVec<T>, y: &mut CudaVec<T>) {
        self.eqn.launch("logistic_init_sens", [&self.eqn.p, v], y);
    }
}

impl<'a, T: ScalarCuda> OdeEquationsRef<'a> for LogisticCuda<T> {
    type Rhs = LogisticCudaRhs<'a, T>;
    type Init = LogisticCudaInit<'a, T>;
    type Mass = ParameterisedOp<'a, UnitCallable<CudaMat<T>>>;
    type Root = ParameterisedOp<'a, UnitCallable<CudaMat<T>>>;
    type Out = ParameterisedOp<'a, UnitCallable<CudaMat<T>>>;
    type Reset = ParameterisedOp<'a, UnitCallable<CudaMat<T>>>;
}

impl<T: ScalarCuda> OdeEquations for LogisticCuda<T> {
    fn rhs(&self) -> LogisticCudaRhs<'_, T> {
        LogisticCudaRhs { eqn: self }
    }
    fn init(&self) -> LogisticCudaInit<'_, T> {
        LogisticCudaInit { eqn: self }
    }
    fn mass(&self) -> Option<<Self as OdeEquationsRef<'_>>::Mass> {
        None
    }
    fn out(&self) -> Option<<Self as OdeEquationsRef<'_>>::Out> {
        None
    }
    fn root(&self) -> Option<<Self as OdeEquationsRef<'_>>::Root> {
        None
    }
    fn set_params(&mut self, p: &CudaVec<T>) {
        self.p.copy_from(p);
    }
    fn get_params(&self, p: &mut CudaVec<T>) {
        p.copy_from(&self.p);
    }
}

/// The logistic model with one batch lane for each growth rate in `rates`, and its solution and
/// sensitivity `dy/dr = t y (1 - y)` at `t = 0, 1, ..., 9`.
#[allow(clippy::type_complexity)]
pub fn logistic_cuda_problem<T: ScalarCuda>(
    rates: &[f64],
) -> (
    OdeSolverProblem<LogisticCuda<T>>,
    OdeSolverSolution<CudaVec<T>>,
) {
    let ctx = CudaContext::default()
        .clone_with_nbatch(rates.len())
        .unwrap();
    let lanes = |f: &dyn Fn(f64) -> f64| {
        let values = rates.iter().map(|&r| T::from_f64(f(r)).unwrap()).collect();
        CudaVec::from_vec(values, ctx.clone())
    };
    let tol = T::from_f64(1e-6).unwrap();
    let eqn = LogisticCuda::new(lanes(&|r| r));
    let problem = OdeSolverProblem::new(
        eqn,
        tol,
        lanes(&|_| 1e-6),
        Some(tol),
        Some(lanes(&|_| 1e-6)),
        None,
        None,
        None,
        None,
        T::zero(),
        T::one(),
        false,
        Default::default(),
        Default::default(),
    )
    .unwrap();
    let mut soln = OdeSolverSolution {
        atol: problem.atol.clone(),
        rtol: problem.rtol,
        ..Default::default()
    };
    for i in 0..10 {
        let t = i as f64;
        let y = |r: f64| {
            let e = (r * t).exp();
            Y0 * e / (1.0 - Y0 + Y0 * e)
        };
        let dydr = lanes(&|r| t * y(r) * (1.0 - y(r)));
        soln.push_sens(lanes(&y), T::from_f64(t).unwrap(), &[dydr]);
    }
    (problem, soln)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ode_solver::tests::{
            setup_test_adjoint_sum_squares, test_adjoint_sum_squares, test_ode_solver,
        },
        CudaLU, OdeSolverMethod,
    };

    const RATES: [f64; 2] = [1.0, 0.5];

    #[test]
    fn bdf_cuda_kernels_logistic() {
        for rates in [&RATES[..1], &RATES[..]] {
            let (problem, soln) = logistic_cuda_problem::<f64>(rates);
            let mut s = problem.bdf::<CudaLU<f64>>().unwrap();
            test_ode_solver(&mut s, soln, None, false, false);
        }
    }

    #[test]
    fn bdf_cuda_kernels_logistic_f32() {
        let (problem, soln) = logistic_cuda_problem::<f32>(&RATES);
        let mut s = problem.bdf::<CudaLU<f32>>().unwrap();
        test_ode_solver(&mut s, soln, Some(1e-3), false, false);
    }

    #[test]
    fn sdirk_cuda_kernels_logistic() {
        let (problem, soln) = logistic_cuda_problem::<f64>(&RATES);
        let mut s = problem.tr_bdf2::<CudaLU<f64>>().unwrap();
        test_ode_solver(&mut s, soln, None, false, false);
        let (problem, soln) = logistic_cuda_problem::<f64>(&RATES);
        let mut s = problem.esdirk34::<CudaLU<f64>>().unwrap();
        test_ode_solver(&mut s, soln, None, false, false);
    }

    #[test]
    fn tsit45_cuda_kernels_logistic() {
        let (problem, soln) = logistic_cuda_problem::<f64>(&RATES);
        let mut s = problem.tsit45().unwrap();
        test_ode_solver(&mut s, soln, None, false, false);
    }

    #[test]
    fn bdf_cuda_kernels_logistic_sens() {
        let (problem, soln) = logistic_cuda_problem::<f64>(&RATES);
        let mut s = problem.bdf_sens::<CudaLU<f64>>().unwrap();
        test_ode_solver(&mut s, soln, None, false, true);
    }

    #[test]
    fn bdf_cuda_kernels_logistic_adjoint() {
        let (mut problem, soln) = logistic_cuda_problem::<f64>(&RATES);
        let times = soln.solution_points.iter().map(|p| p.t).collect::<Vec<_>>();
        let (dgdp, data) = setup_test_adjoint_sum_squares::<CudaLU<f64>, _>(&mut problem, &times);
        let (problem, _) = logistic_cuda_problem::<f64>(&RATES);
        let mut s = problem.bdf::<CudaLU<f64>>().unwrap();
        let (checkpointer, soln, _) = s.solve_dense_with_checkpointing(&times, None).unwrap();
        let adjoint = problem
            .bdf_solver_adjoint::<CudaLU<f64>, _>(checkpointer, Some(s), Some(dgdp.ncols()))
            .unwrap();
        test_adjoint_sum_squares(adjoint, dgdp, soln, data, &times);
    }
}
