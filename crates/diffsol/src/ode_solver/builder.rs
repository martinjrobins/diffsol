use crate::{
    error::DiffsolError,
    matrix::dense_nalgebra_serial::NalgebraMat,
    ode_equations::sens2_equations::check_sens_pairs,
    ode_solver_error,
    op::{linear_closure_with_adjoint::LinearClosureWithAdjoint, BuilderOp},
    scale, Closure, ClosureNoJac, ClosureWithAdjoint, ClosureWithSens, ConstantClosure,
    ConstantClosureWithAdjoint, ConstantClosureWithSens, ConstantOp, Context,
    InitialConditionSolverOptions, LinearClosure, LinearOp, Matrix, NonLinearOp, OdeEquations,
    OdeSolverOptions, OdeSolverProblem, Op, ParameterisedOp, Scalar, UnitCallable, Vector,
    VectorViewMut,
};

#[cfg(feature = "autodiff")]
use crate::{ClosureAutodiff, ConstantClosureAutodiff, LinearClosureAutodiff};

#[cfg(feature = "diffsl")]
use diffsl::execution::scalar::Scalar as DiffSlScalar;

use crate::OdeSolverEquations;
use num_traits::{FromPrimitive, One, ToPrimitive, Zero};

/// Builder for ODE problems. Use methods to set parameters and then call one of the build methods when done.
pub struct OdeBuilder<
    M: Matrix = NalgebraMat<f64>,
    Rhs = UnitCallable<M>,
    Init = UnitCallable<M>,
    Mass = UnitCallable<M>,
    Root = UnitCallable<M>,
    Out = UnitCallable<M>,
    Reset = UnitCallable<M>,
> {
    t0: M::T,
    h0: M::T,
    rtol: M::T,
    atol: Vec<M::T>,
    sens_atol: Option<Vec<M::T>>,
    param_scales: Option<Vec<M::T>>,
    sens_rtol: Option<M::T>,
    /// the seed values and the number of directions
    sens_seed: Option<(Vec<M::T>, usize)>,
    sens_pairs: Option<Vec<(usize, usize)>>,
    out_rtol: Option<M::T>,
    out_atol: Option<Vec<M::T>>,
    param_rtol: Option<M::T>,
    param_atol: Option<Vec<M::T>>,
    adjoint_rtol: Option<M::T>,
    adjoint_atol: Option<Vec<M::T>>,
    p: Vec<M::T>,
    use_coloring: bool,
    integrate_out: bool,
    rhs: Option<Rhs>,
    init: Option<Init>,
    mass: Option<Mass>,
    root: Option<Root>,
    out: Option<Out>,
    reset: Option<Reset>,
    ic_options: InitialConditionSolverOptions<f64>,
    ode_options: OdeSolverOptions<f64>,
    #[cfg(feature = "diffsl")]
    diffsl_options: crate::DiffSlCompileOptions,
    ctx: M::C,
}

impl Default for OdeBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Builder for ODE problems. Use methods to set parameters and then call one of the build methods when done.
///
/// # Example
///  
/// ```rust
/// use diffsol::{OdeBuilder, NalgebraLU, Bdf, OdeSolverState, OdeSolverMethod, NalgebraMat};
/// type M = NalgebraMat<f64>;
/// type LS = NalgebraLU<f64>;
///
/// let problem = OdeBuilder::<M>::new()
///   .rtol(1e-6)
///   .p([0.1])
///   .rhs_implicit(
///     // dy/dt = -ay
///     |x, p, t, y| {
///       y[0] = -p[0] * x[0];
///     },
///     // Jv = -av
///     |x, p, t, v, y| {
///       y[0] = -p[0] * v[0];
///     },
///   )
///   .init(
///     // y(0) = 1
///    |p, t, y| y[0] = 1.0,
///    1,
///   )
///   .build()
///   .unwrap();
///
/// let mut solver = problem.bdf::<LS>().unwrap();
/// let t = 0.4;
/// while solver.state().t <= t {
///     solver.step().unwrap();
/// }
/// let y = solver.interpolate(t);
/// ```
///
impl<M, Rhs, Init, Mass, Root, Out, Reset> OdeBuilder<M, Rhs, Init, Mass, Root, Out, Reset>
where
    M: Matrix,
{
    /// Create a new builder with default parameters:
    /// - t0 = 0.0
    /// - h0 = 1.0
    /// - rtol = 1e-6
    /// - atol = [1e-6]
    /// - p = []
    /// - use_coloring = false
    /// - constant_mass = false
    pub fn new() -> Self {
        let default_atol = vec![M::T::from_f64(1e-6).unwrap()];
        let default_rtol = M::T::from_f64(1e-6).unwrap();
        Self {
            rhs: None,
            init: None,
            mass: None,
            root: None,
            out: None,
            reset: None,
            t0: M::T::zero(),
            h0: M::T::one(),
            rtol: default_rtol,
            atol: default_atol.clone(),
            p: vec![],
            use_coloring: false,
            integrate_out: false,
            out_rtol: None,
            out_atol: None,
            param_rtol: None,
            param_atol: None,
            adjoint_rtol: None,
            adjoint_atol: None,
            sens_atol: None,
            param_scales: None,
            sens_rtol: None,
            sens_seed: None,
            sens_pairs: None,
            ctx: M::C::default(),
            ic_options: Default::default(),
            ode_options: Default::default(),
            #[cfg(feature = "diffsl")]
            diffsl_options: Default::default(),
        }
    }

    /// Set the right-hand side of the ODE.
    ///
    /// # Arguments
    ///
    /// - `rhs`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the right-hand side of the ODE.
    pub fn rhs<F>(self, rhs: F) -> OdeBuilder<M, ClosureNoJac<M, F>, Init, Mass, Root, Out, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, ClosureNoJac<M, F>, Init, Mass, Root, Out, Reset> {
            rhs: Some(ClosureNoJac::new(
                rhs,
                nstates,
                nstates,
                nstates,
                self.ctx.clone(),
            )),
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: self.out,

            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the right-hand side of the ODE.
    ///
    /// # Arguments
    ///
    /// - `rhs`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the right-hand side of the ODE.
    /// - `rhs_jac`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the Jacobian of the right-hand side with the vector v.
    pub fn rhs_implicit<F, G>(
        self,
        rhs: F,
        rhs_jac: G,
    ) -> OdeBuilder<M, Closure<M, F, G>, Init, Mass, Root, Out, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
        G: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Closure<M, F, G>, Init, Mass, Root, Out, Reset> {
            rhs: Some(Closure::new(
                rhs,
                rhs_jac,
                nstates,
                nstates,
                nstates,
                self.ctx.clone(),
            )),
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: self.out,

            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the right-hand side of the ODE for forward sensitivity analysis.
    ///
    /// # Arguments
    /// - `rhs`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the right-hand side of the ODE.
    /// - `rhs_jac`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the Jacobian of the right-hand side with the vector v.
    /// - `rhs_sens`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the partial derivative of the rhs wrt the parameters, with the vector v.
    #[allow(clippy::type_complexity)]
    pub fn rhs_sens_implicit<F, G, H>(
        self,
        rhs: F,
        rhs_jac: G,
        rhs_sens: H,
    ) -> OdeBuilder<M, ClosureWithSens<M, F, G, H>, Init, Mass, Root, Out, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
        G: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
        H: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, ClosureWithSens<M, F, G, H>, Init, Mass, Root, Out, Reset> {
            rhs: Some(ClosureWithSens::new(
                rhs,
                rhs_jac,
                rhs_sens,
                nstates,
                nstates,
                nstates,
                self.ctx.clone(),
            )),
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: self.out,

            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the right-hand side of the ODE for adjoint sensitivity analysis.
    ///
    /// This method provides all the functions needed for computing adjoint sensitivities,
    /// including the transpose Jacobian operations.
    ///
    /// # Arguments
    /// - `rhs`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the right-hand side of the ODE.
    /// - `rhs_jac`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the Jacobian of the right-hand side with the vector v.
    /// - `rhs_adjoint`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the transpose of the Jacobian with the vector v.
    /// - `rhs_sens_adjoint`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the transpose of the partial derivative of the rhs wrt the parameters, with the vector v.
    #[allow(clippy::type_complexity)]
    pub fn rhs_adjoint_implicit<F, G, H, I>(
        self,
        rhs: F,
        rhs_jac: G,
        rhs_adjoint: H,
        rhs_sens_adjoint: I,
    ) -> OdeBuilder<M, ClosureWithAdjoint<M, F, G, H, I>, Init, Mass, Root, Out, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
        G: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
        H: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
        I: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, ClosureWithAdjoint<M, F, G, H, I>, Init, Mass, Root, Out, Reset> {
            rhs: Some(ClosureWithAdjoint::new(
                rhs,
                rhs_jac,
                rhs_adjoint,
                rhs_sens_adjoint,
                nstates,
                nstates,
                nstates,
                self.ctx.clone(),
            )),
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: self.out,

            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the right-hand side of the ODE for adjoint sensitivity analysis,
    /// using automatic differentiation via `std::autodiff`.
    ///
    /// With the `autodiff` feature enabled, the given closure is automatically
    /// differentiated to generate Jacobian-vector products, vector-Jacobian
    /// products, and parameter sensitivities.
    ///
    /// # Example
    /// ```no_run
    /// use diffsol::{NalgebraMat, OdeBuilder};
    ///
    /// type M = NalgebraMat<f64>;
    ///
    /// let _problem = OdeBuilder::<M>::new()
    ///     .rhs_autodiff(|x: &[f64], p: &[f64], t, y: &mut [f64]| {
    ///         y[0] = p[0] * x[0] * (1.0 - x[0] / p[1]);
    ///     })
    ///     .p([1.0, 10.0])
    ///     .init_autodiff(|_p: &[f64], _t, y: &mut [f64]| y[0] = 0.1, 1)
    ///     .build()
    ///     .unwrap();
    /// ```
    #[cfg(feature = "autodiff")]
    pub fn rhs_autodiff<F>(
        self,
        func: F,
    ) -> OdeBuilder<M, ClosureAutodiff<M, F>, Init, Mass, Root, Out, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, ClosureAutodiff<M, F>, Init, Mass, Root, Out, Reset> {
            rhs: Some(ClosureAutodiff::new(
                func,
                nstates,
                nstates,
                nstates,
                self.ctx.clone(),
            )),
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: self.out,
            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the initial condition of the ODE for adjoint sensitivity analysis,
    /// using automatic differentiation via `std::autodiff`.
    ///
    /// With the `autodiff` feature enabled, the given closure is automatically
    /// differentiated to generate parameter sensitivity operations.
    #[cfg(feature = "autodiff")]
    pub fn init_autodiff<F>(
        self,
        func: F,
        nstates: usize,
    ) -> OdeBuilder<M, Rhs, ConstantClosureAutodiff<M, F>, Mass, Root, Out, Reset>
    where
        F: Fn(&[M::T], M::T, &mut [M::T]),
    {
        OdeBuilder::<M, Rhs, ConstantClosureAutodiff<M, F>, Mass, Root, Out, Reset> {
            rhs: self.rhs,
            init: Some(ConstantClosureAutodiff::new(
                func,
                nstates,
                0,
                self.ctx.clone(),
            )),
            mass: self.mass,
            root: self.root,
            out: self.out,
            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the initial condition of the ODE.
    ///
    /// # Arguments
    /// - `init`: Function of type `Fn(p: &[T], t: T, y: &mut [T])` that computes the initial state.
    pub fn init<F>(
        self,
        init: F,
        nstates: usize,
    ) -> OdeBuilder<M, Rhs, ConstantClosure<M, F>, Mass, Root, Out, Reset>
    where
        F: Fn(&[M::T], M::T, &mut [M::T]),
    {
        OdeBuilder::<M, Rhs, ConstantClosure<M, F>, Mass, Root, Out, Reset> {
            rhs: self.rhs,
            init: Some(ConstantClosure::new(init, nstates, 0, self.ctx.clone())),
            mass: self.mass,
            root: self.root,
            out: self.out,

            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the initial condition of the ODE for forward sensitivity analysis.
    ///
    /// # Arguments
    /// - `init`: Function of type `Fn(p: &[T], t: T, y: &mut [T])` that computes the initial state.
    /// - `init_sens`: Function of type `Fn(p: &[T], t: T, y: &mut [T])` that computes the multiplication of the partial derivative of the initial state wrt the parameters, with the vector v.
    pub fn init_sens<F, G>(
        self,
        init: F,
        init_sens: G,
        nstates: usize,
    ) -> OdeBuilder<M, Rhs, ConstantClosureWithSens<M, F, G>, Mass, Root, Out, Reset>
    where
        F: Fn(&[M::T], M::T, &mut [M::T]),
        G: Fn(&[M::T], M::T, &[M::T], &mut [M::T]),
    {
        OdeBuilder::<M, Rhs, ConstantClosureWithSens<M, F, G>, Mass, Root, Out, Reset> {
            rhs: self.rhs,
            init: Some(ConstantClosureWithSens::new(
                init,
                init_sens,
                nstates,
                0,
                self.ctx.clone(),
            )),
            mass: self.mass,
            root: self.root,
            out: self.out,

            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the initial condition of the ODE for adjoint sensitivity analysis.
    ///
    /// # Arguments
    /// - `init`: Function of type `Fn(p: &[T], t: T, y: &mut [T])` that computes the initial state.
    /// - `init_sens_adjoint`: Function of type `Fn(p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the partial derivative of the initial state wrt the parameters, with the vector v.
    ///
    pub fn init_adjoint<F, G>(
        self,
        init: F,
        init_sens_adjoint: G,
        nstates: usize,
    ) -> OdeBuilder<M, Rhs, ConstantClosureWithAdjoint<M, F, G>, Mass, Root, Out, Reset>
    where
        F: Fn(&[M::T], M::T, &mut [M::T]),
        G: Fn(&[M::T], M::T, &[M::T], &mut [M::T]),
    {
        OdeBuilder::<M, Rhs, ConstantClosureWithAdjoint<M, F, G>, Mass, Root, Out, Reset> {
            rhs: self.rhs,
            init: Some(ConstantClosureWithAdjoint::new(
                init,
                init_sens_adjoint,
                nstates,
                0,
                self.ctx.clone(),
            )),
            mass: self.mass,
            root: self.root,
            out: self.out,

            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the mass matrix of the ODE.
    ///
    /// # Arguments
    /// - `mass`: Function of type `Fn(v: &[T], p: &[T], t: T, beta: T, y: &mut [T])` that computes a gemv multiplication of the mass matrix with the vector v (i.e. y = M * v + beta * y).
    pub fn mass<F>(self, mass: F) -> OdeBuilder<M, Rhs, Init, LinearClosure<M, F>, Root, Out, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, M::T, &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, LinearClosure<M, F>, Root, Out, Reset> {
            rhs: self.rhs,
            init: self.init,
            mass: Some(LinearClosure::new(
                mass,
                nstates,
                nstates,
                nstates,
                self.ctx.clone(),
            )),
            root: self.root,
            out: self.out,

            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the mass matrix of the ODE for adjoint and forward sensitivity analysis,
    /// using automatic differentiation via `std::autodiff`.
    ///
    /// The closure has the same signature as [`mass`](Self::mass). The gradients
    /// required by the adjoint solve are generated automatically.
    #[cfg(feature = "autodiff")]
    pub fn mass_autodiff<F>(
        self,
        func: F,
    ) -> OdeBuilder<M, Rhs, Init, LinearClosureAutodiff<M, F>, Root, Out, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, M::T, &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, LinearClosureAutodiff<M, F>, Root, Out, Reset> {
            rhs: self.rhs,
            init: self.init,
            mass: Some(LinearClosureAutodiff::new(
                func,
                nstates,
                nstates,
                nstates,
                self.ctx.clone(),
            )),
            root: self.root,
            out: self.out,
            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the mass matrix of the ODE for adjoint sensitivity analysis.
    ///
    /// # Arguments
    ///
    /// - `mass`: Function of type `Fn(v: &[T], p: &[T], t: T, beta: T, y: &mut [T])` that computes a gemv multiplication of the mass matrix with
    ///   the vector v (i.e. y = M * v + beta * y).
    /// - `mass_adjoint`: Function of type `Fn(v: &[T], p: &[T], t: T, beta: T, y: &mut [T])` that computes a gemv multiplication of the transpose of the mass matrix with
    ///   the vector v (i.e. y = M^T * v + beta * y).
    pub fn mass_adjoint<F, G>(
        self,
        mass: F,
        mass_adjoint: G,
    ) -> OdeBuilder<M, Rhs, Init, LinearClosureWithAdjoint<M, F, G>, Root, Out, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, M::T, &mut [M::T]),
        G: Fn(&[M::T], &[M::T], M::T, M::T, &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, LinearClosureWithAdjoint<M, F, G>, Root, Out, Reset> {
            rhs: self.rhs,
            init: self.init,
            mass: Some(LinearClosureWithAdjoint::new(
                mass,
                mass_adjoint,
                nstates,
                nstates,
                nstates,
                self.ctx.clone(),
            )),
            root: self.root,
            out: self.out,

            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set a root equation for the ODE.
    ///
    /// # Arguments
    /// - `root`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the root function.
    /// - `nroots`: Number of roots (i.e. number of elements in the `y` arg in `root`), an event is triggered when any of the roots changes sign.
    pub fn root<F>(
        self,
        root: F,
        nroots: usize,
    ) -> OdeBuilder<M, Rhs, Init, Mass, ClosureNoJac<M, F>, Out, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, Mass, ClosureNoJac<M, F>, Out, Reset> {
            rhs: self.rhs,
            init: self.init,
            mass: self.mass,
            root: Some(ClosureNoJac::new(
                root,
                nstates,
                nroots,
                nroots,
                self.ctx.clone(),
            )),
            out: self.out,

            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set a root equation for the ODE for adjoint and forward sensitivity analysis,
    /// using automatic differentiation via `std::autodiff`.
    ///
    /// The closure is automatically differentiated to generate the Jacobian
    /// and adjoint operations required for root-event sensitivities.
    #[cfg(feature = "autodiff")]
    pub fn root_autodiff<F>(
        self,
        func: F,
        nroots: usize,
    ) -> OdeBuilder<M, Rhs, Init, Mass, ClosureAutodiff<M, F>, Out, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, Mass, ClosureAutodiff<M, F>, Out, Reset> {
            rhs: self.rhs,
            init: self.init,
            mass: self.mass,
            root: Some(ClosureAutodiff::new(
                func,
                nstates,
                nroots,
                nroots,
                self.ctx.clone(),
            )),
            out: self.out,
            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set a root equation for the ODE for forward sensitivity analysis.
    ///
    /// # Arguments
    /// - `root`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the root function.
    /// - `root_jac`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the Jacobian of the root function with the vector v.
    /// - `root_sens`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the partial derivative of the root function wrt the parameters with the vector v.
    /// - `nroots`: Number of root outputs.
    #[allow(clippy::type_complexity)]
    pub fn root_sens_implicit<F, G, H>(
        self,
        root: F,
        root_jac: G,
        root_sens: H,
        nroots: usize,
    ) -> OdeBuilder<M, Rhs, Init, Mass, ClosureWithSens<M, F, G, H>, Out, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
        G: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
        H: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, Mass, ClosureWithSens<M, F, G, H>, Out, Reset> {
            rhs: self.rhs,
            init: self.init,
            mass: self.mass,
            root: Some(ClosureWithSens::new(
                root,
                root_jac,
                root_sens,
                nstates,
                nroots,
                nroots,
                self.ctx.clone(),
            )),
            out: self.out,

            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set a root equation for the ODE for adjoint sensitivity analysis.
    ///
    /// # Arguments
    /// - `root`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the root function.
    /// - `root_jac`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the Jacobian of the root function with the vector v.
    /// - `root_adjoint`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the transpose of the Jacobian of the root function with the vector v.
    /// - `root_sens_adjoint`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the transpose of the partial derivative of the root function wrt the parameters with the vector v.
    /// - `nroots`: Number of root outputs.
    #[allow(clippy::type_complexity)]
    pub fn root_adjoint_implicit<F, G, H, I>(
        self,
        root: F,
        root_jac: G,
        root_adjoint: H,
        root_sens_adjoint: I,
        nroots: usize,
    ) -> OdeBuilder<M, Rhs, Init, Mass, ClosureWithAdjoint<M, F, G, H, I>, Out, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
        G: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
        H: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
        I: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, Mass, ClosureWithAdjoint<M, F, G, H, I>, Out, Reset> {
            rhs: self.rhs,
            init: self.init,
            mass: self.mass,
            root: Some(ClosureWithAdjoint::new(
                root,
                root_jac,
                root_adjoint,
                root_sens_adjoint,
                nstates,
                nroots,
                nroots,
                self.ctx.clone(),
            )),
            out: self.out,

            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the reset function of the ODE.
    ///
    /// The reset function is called after a root event at index 0 to update the state.
    /// It computes the new state from the current state. No Jacobian is required.
    /// The number of outputs equals the number of states and is set automatically.
    ///
    /// # Arguments
    /// - `reset`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the new state.
    pub fn reset<F>(self, reset: F) -> OdeBuilder<M, Rhs, Init, Mass, Root, Out, ClosureNoJac<M, F>>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, Mass, Root, Out, ClosureNoJac<M, F>> {
            rhs: self.rhs,
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: self.out,
            reset: Some(ClosureNoJac::new(
                reset,
                nstates,
                nstates,
                nstates,
                self.ctx.clone(),
            )),
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the reset function of the ODE for adjoint and forward sensitivity analysis,
    /// using automatic differentiation via `std::autodiff`.
    ///
    /// The closure is automatically differentiated to generate Jacobian and
    /// adjoint operations for the reset map.
    #[cfg(feature = "autodiff")]
    pub fn reset_autodiff<F>(
        self,
        func: F,
    ) -> OdeBuilder<M, Rhs, Init, Mass, Root, Out, ClosureAutodiff<M, F>>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, Mass, Root, Out, ClosureAutodiff<M, F>> {
            rhs: self.rhs,
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: self.out,
            reset: Some(ClosureAutodiff::new(
                func,
                nstates,
                nstates,
                nstates,
                self.ctx.clone(),
            )),
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the reset function of the ODE, providing an explicit Jacobian.
    ///
    /// Like [`reset`](Self::reset) but also accepts a Jacobian function, enabling
    /// use with implicit solvers that may need the Jacobian of the reset map.
    /// The number of outputs equals the number of states and is set automatically.
    ///
    /// # Arguments
    /// - `reset`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the new state.
    /// - `reset_jac`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the Jacobian of the reset function with the vector v.
    pub fn reset_implicit<F, G>(
        self,
        reset: F,
        reset_jac: G,
    ) -> OdeBuilder<M, Rhs, Init, Mass, Root, Out, Closure<M, F, G>>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
        G: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, Mass, Root, Out, Closure<M, F, G>> {
            rhs: self.rhs,
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: self.out,
            reset: Some(Closure::new(
                reset,
                reset_jac,
                nstates,
                nstates,
                nstates,
                self.ctx.clone(),
            )),
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the reset function of the ODE for forward sensitivity analysis.
    ///
    /// # Arguments
    /// - `reset`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the new state.
    /// - `reset_jac`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the Jacobian of the reset function with the vector v.
    /// - `reset_sens`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the partial derivative of the reset function wrt the parameters with the vector v.
    #[allow(clippy::type_complexity)]
    pub fn reset_sens_implicit<F, G, H>(
        self,
        reset: F,
        reset_jac: G,
        reset_sens: H,
    ) -> OdeBuilder<M, Rhs, Init, Mass, Root, Out, ClosureWithSens<M, F, G, H>>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
        G: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
        H: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, Mass, Root, Out, ClosureWithSens<M, F, G, H>> {
            rhs: self.rhs,
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: self.out,
            reset: Some(ClosureWithSens::new(
                reset,
                reset_jac,
                reset_sens,
                nstates,
                nstates,
                nstates,
                self.ctx.clone(),
            )),
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the reset function of the ODE for adjoint sensitivity analysis.
    ///
    /// # Arguments
    /// - `reset`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the new state.
    /// - `reset_jac`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the Jacobian of the reset function with the vector v.
    /// - `reset_adjoint`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the transpose of the Jacobian of the reset function with the vector v.
    /// - `reset_sens_adjoint`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the transpose of the partial derivative of the reset function wrt the parameters with the vector v.
    #[allow(clippy::type_complexity)]
    pub fn reset_adjoint_implicit<F, G, H, I>(
        self,
        reset: F,
        reset_jac: G,
        reset_adjoint: H,
        reset_sens_adjoint: I,
    ) -> OdeBuilder<M, Rhs, Init, Mass, Root, Out, ClosureWithAdjoint<M, F, G, H, I>>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
        G: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
        H: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
        I: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, Mass, Root, Out, ClosureWithAdjoint<M, F, G, H, I>> {
            rhs: self.rhs,
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: self.out,
            reset: Some(ClosureWithAdjoint::new(
                reset,
                reset_jac,
                reset_adjoint,
                reset_sens_adjoint,
                nstates,
                nstates,
                nstates,
                self.ctx.clone(),
            )),
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the output function of the ODE for adjoint sensitivity analysis,
    /// using automatic differentiation via `std::autodiff`.
    ///
    /// The closure is automatically differentiated to generate Jacobian,
    /// adjoint, and parameter-sensitivity operations for the output.
    #[cfg(feature = "autodiff")]
    pub fn out_autodiff<F>(
        self,
        func: F,
        nout: usize,
    ) -> OdeBuilder<M, Rhs, Init, Mass, Root, ClosureAutodiff<M, F>, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, Mass, Root, ClosureAutodiff<M, F>, Reset> {
            rhs: self.rhs,
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: Some(ClosureAutodiff::new(
                func,
                nstates,
                nout,
                nstates,
                self.ctx.clone(),
            )),
            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the output function of the ODE.
    ///
    /// Output functions compute additional quantities of interest that depend on the state.
    /// These can be integrated alongside the ODE or used for root finding.
    ///
    /// # Arguments
    /// - `out`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the output.
    /// - `out_jac`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the Jacobian of the output with the vector v.
    /// - `nout`: Number of output equations (i.e. size of the output vector `y`).
    pub fn out_implicit<F, G>(
        self,
        out: F,
        out_jac: G,
        nout: usize,
    ) -> OdeBuilder<M, Rhs, Init, Mass, Root, Closure<M, F, G>, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
        G: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, Mass, Root, Closure<M, F, G>, Reset> {
            rhs: self.rhs,
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: Some(Closure::new(
                out,
                out_jac,
                nstates,
                nout,
                nstates,
                self.ctx.clone(),
            )),
            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the output function of the ODE for forward sensitivity analysis, suitable for implicit solvers.
    ///
    /// This extends the output function with sensitivity information needed for
    /// computing sensitivities of the outputs with respect to parameters.
    ///
    /// # Arguments
    /// - `out`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the output.
    /// - `out_jac`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the Jacobian of the output with the vector v.
    /// - `out_sens`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the partial derivative of the output wrt the parameters, with the vector v.
    /// - `nout`: Number of output equations (i.e. size of the output vector `y`).
    #[allow(clippy::type_complexity)]
    pub fn out_sens_implicit<F, G, H>(
        self,
        out: F,
        out_jac: G,
        out_sens: H,
        nout: usize,
    ) -> OdeBuilder<M, Rhs, Init, Mass, Root, ClosureWithSens<M, F, G, H>, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
        G: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
        H: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, Mass, Root, ClosureWithSens<M, F, G, H>, Reset> {
            rhs: self.rhs,
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: Some(ClosureWithSens::new(
                out,
                out_jac,
                out_sens,
                nstates,
                nstates,
                nout,
                self.ctx.clone(),
            )),
            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the output function of the ODE for adjoint sensitivity analysis, suitable for implicit solvers.
    ///
    /// This provides all the functions needed for computing adjoint sensitivities of outputs,
    /// including the transpose Jacobian operations.
    ///
    /// # Arguments
    /// - `out`: Function of type `Fn(x: &[T], p: &[T], t: T, y: &mut [T])` that computes the output.
    /// - `out_jac`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the Jacobian of the output with the vector v.
    /// - `out_adjoint`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the transpose of the Jacobian with the vector v.
    /// - `out_sens_adjoint`: Function of type `Fn(x: &[T], p: &[T], t: T, v: &[T], y: &mut [T])` that computes the multiplication of the transpose of the partial derivative of the output wrt the parameters, with the vector v.
    /// - `nout`: Number of output equations.
    #[allow(clippy::type_complexity)]
    pub fn out_adjoint_implicit<F, G, H, I>(
        self,
        out: F,
        out_jac: G,
        out_adjoint: H,
        out_sens_adjoint: I,
        nout: usize,
    ) -> OdeBuilder<M, Rhs, Init, Mass, Root, ClosureWithAdjoint<M, F, G, H, I>, Reset>
    where
        F: Fn(&[M::T], &[M::T], M::T, &mut [M::T]),
        G: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
        H: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
        I: Fn(&[M::T], &[M::T], M::T, &[M::T], &mut [M::T]),
    {
        let nstates = 0;
        OdeBuilder::<M, Rhs, Init, Mass, Root, ClosureWithAdjoint<M, F, G, H, I>, Reset> {
            rhs: self.rhs,
            init: self.init,
            mass: self.mass,
            root: self.root,
            out: Some(ClosureWithAdjoint::new(
                out,
                out_jac,
                out_adjoint,
                out_sens_adjoint,
                nstates,
                nout,
                nstates,
                self.ctx.clone(),
            )),
            reset: self.reset,
            t0: self.t0,
            h0: self.h0,
            rtol: self.rtol,
            atol: self.atol,
            sens_atol: self.sens_atol,
            param_scales: self.param_scales,
            sens_rtol: self.sens_rtol,
            sens_seed: self.sens_seed,
            sens_pairs: self.sens_pairs,
            out_rtol: self.out_rtol,
            out_atol: self.out_atol,
            param_rtol: self.param_rtol,
            param_atol: self.param_atol,
            adjoint_rtol: self.adjoint_rtol,
            adjoint_atol: self.adjoint_atol,
            p: self.p,
            use_coloring: self.use_coloring,
            integrate_out: self.integrate_out,
            ctx: self.ctx,
            ic_options: self.ic_options,
            ode_options: self.ode_options,
            #[cfg(feature = "diffsl")]
            diffsl_options: self.diffsl_options,
        }
    }

    /// Set the initial time.
    /// Set the execution context (e.g. for batching or GPU placement).
    ///
    /// Use `CudaContext::with_nbatch(n)` to enable batched solving of `n` independent ODE instances.
    pub fn context(mut self, ctx: M::C) -> Self {
        self.ctx = ctx;
        self
    }

    pub fn t0(mut self, t0: f64) -> Self {
        self.t0 = M::T::from_f64(t0).unwrap();
        self
    }

    /// Set the relative tolerance for forward sensitivity equations.
    pub fn sens_rtol(mut self, sens_rtol: f64) -> Self {
        self.sens_rtol = Some(M::T::from_f64(sens_rtol).unwrap());
        self
    }

    /// Set the absolute tolerance for forward sensitivity equations.
    ///
    /// Can be a single value (used for all states) or a vector (one per state).
    pub fn sens_atol<V>(mut self, sens_atol: V) -> Self
    where
        V: IntoIterator<Item = f64>,
    {
        self.sens_atol = Some(
            sens_atol
                .into_iter()
                .map(|x| M::T::from_f64(x).unwrap())
                .collect(),
        );
        self
    }

    /// Set the directions in parameter space in which to calculate the forward sensitivities.
    ///
    /// By default there is one sensitivity for each parameter. With a seed there is one for each
    /// direction instead: sensitivity `k` is the product of the parameter Jacobian of the solution
    /// and direction `k` of the seed. Thus the cost depends on `ndirections`, not on the number of
    /// parameters.
    ///
    /// `seed` holds `nparams * ndirections` values for each batch: the `nparams` values of
    /// direction 0, then those of direction 1, and so on. For a batched problem, give all the
    /// directions of batch 0, then those of batch 1, and so on.
    pub fn sens_seed<V>(mut self, seed: V, ndirections: usize) -> Self
    where
        V: IntoIterator<Item = f64>,
    {
        self.sens_seed = Some((
            seed.into_iter()
                .map(|x| M::T::from_f64(x).unwrap())
                .collect(),
            ndirections,
        ));
        self
    }

    /// Set the pairs `(k, l)` of sensitivity directions for which to calculate the second-order
    /// forward sensitivities `d²y/dp² [v_k, v_l]` (see [`crate::Sens2Equations`]).
    ///
    /// The indices are into the directions of the [`sens_seed`](Self::sens_seed), or into the
    /// parameters if there is no seed. If you do not set the pairs, every pair with `k <= l` is
    /// used.
    pub fn sens_pairs(mut self, pairs: Vec<(usize, usize)>) -> Self {
        self.sens_pairs = Some(pairs);
        self
    }

    /// Set the scales used to normalize forward sensitivity absolute tolerances.
    ///
    /// One finite, non-zero scale must be provided for each model parameter. Each
    /// parameter's sensitivity tolerance is the base [`sens_atol`](Self::sens_atol)
    /// divided by the absolute value of its scale.
    ///
    /// With a [`sens_seed`](Self::sens_seed), provide one scale for each direction instead.
    pub fn param_scales<V>(mut self, param_scales: V) -> Self
    where
        V: IntoIterator<Item = f64>,
    {
        self.param_scales = Some(
            param_scales
                .into_iter()
                .map(|x| M::T::from_f64(x).unwrap())
                .collect(),
        );
        self
    }

    /// Disable error control for forward sensitivity equations.
    ///
    /// Does not affect adjoint backward passes, which always use the standard
    /// [`rtol`](Self::rtol) and [`atol`](Self::atol).
    pub fn turn_off_sensitivities_error_control(mut self) -> Self {
        self.sens_atol = None;
        self.sens_rtol = None;
        self
    }

    /// Disable error control for output equations.
    ///
    /// When disabled, output equations will still be integrated (if `integrate_out` is true)
    /// but will not contribute to the error estimates that control the timestep.
    pub fn turn_off_output_error_control(mut self) -> Self {
        self.out_atol = None;
        self.out_rtol = None;
        self
    }

    /// Disable error control for adjoint parameter gradient equations.
    ///
    /// When disabled, the parameter gradients will still be computed but will not
    /// contribute to the error estimates that control the timestep during adjoint solves.
    pub fn turn_off_param_error_control(mut self) -> Self {
        self.param_atol = None;
        self.param_rtol = None;
        self
    }

    /// Set the relative tolerance for output integral error control in the forward solve.
    ///
    /// Output integrals are always computed regardless of whether this is set.
    /// Does not affect the adjoint backward pass.
    pub fn out_rtol(mut self, out_rtol: f64) -> Self {
        self.out_rtol = Some(M::T::from_f64(out_rtol).unwrap());
        self
    }

    /// Set the absolute tolerance for output integral error control in the forward solve.
    ///
    /// Can be a single value (used for all outputs) or a vector (one per output).
    /// Output integrals are always computed regardless of whether this is set.
    /// Does not affect the adjoint backward pass.
    pub fn out_atol<V, T>(mut self, out_atol: V) -> Self
    where
        V: IntoIterator<Item = T>,
        M::T: From<T>,
    {
        self.out_atol = Some(out_atol.into_iter().map(|x| M::T::from(x)).collect());
        self
    }

    /// Set the relative tolerance for parameter gradient equations during adjoint
    /// backward passes.
    ///
    /// If not set, parameter gradient errors will not influence timestep selection
    /// during the backward pass (no fallback to standard tolerances).
    pub fn param_rtol(mut self, param_rtol: f64) -> Self {
        self.param_rtol = Some(M::T::from_f64(param_rtol).unwrap());
        self
    }

    /// Set the absolute tolerance for parameter gradient equations during adjoint
    /// backward passes.
    ///
    /// Can be a single value (used for all parameters) or a vector (one per parameter).
    /// If not set, parameter gradient errors will not influence timestep selection
    /// during the backward pass (no fallback to standard tolerances).
    pub fn param_atol<V>(mut self, param_atol: V) -> Self
    where
        V: IntoIterator<Item = f64>,
    {
        self.param_atol = Some(
            param_atol
                .into_iter()
                .map(|x| M::T::from_f64(x).unwrap())
                .collect(),
        );
        self
    }

    /// Set the relative tolerance for the adjoint equations during adjoint backward passes.
    ///
    /// If not set, the state [`rtol`](Self::rtol) is used. See
    /// [`adjoint_atol`](Self::adjoint_atol) for the adjoint's absolute tolerance.
    pub fn adjoint_rtol(mut self, adjoint_rtol: f64) -> Self {
        self.adjoint_rtol = Some(M::T::from_f64(adjoint_rtol).unwrap());
        self
    }

    /// Set the absolute tolerance for the adjoint equations during adjoint backward passes.
    ///
    /// Can be a single value (used for all states) or a vector (one per state). The adjoint state
    /// has the units of the loss divided by those of the state, so the state tolerances are not
    /// in general appropriate for it. If not set, a backward pass given cost gradients `dgdu` uses
    /// the state [`atol`](Self::atol) multiplied by the largest magnitude of each loss's `dgdu`,
    /// which makes its error control independent of the scale of the loss, and one without
    /// (integrating the outputs) uses the state `atol`.
    pub fn adjoint_atol<V>(mut self, adjoint_atol: V) -> Self
    where
        V: IntoIterator<Item = f64>,
    {
        self.adjoint_atol = Some(
            adjoint_atol
                .into_iter()
                .map(|x| M::T::from_f64(x).unwrap())
                .collect(),
        );
        self
    }

    /// Set whether to integrate the output.
    /// If true, the output will be integrated using the same method as the ODE.
    pub fn integrate_out(mut self, integrate_out: bool) -> Self {
        self.integrate_out = integrate_out;
        self
    }

    /// Set the initial step size.
    pub fn h0(mut self, h0: f64) -> Self {
        self.h0 = M::T::from_f64(h0).unwrap();
        self
    }

    /// Set the relative tolerance for the ODE solver. The state variables will be controlled to this relative tolerance.
    ///
    /// The value must be finite and not negative. It can be zero only if no absolute tolerance is zero.
    /// [`build`](Self::build) checks this.
    pub fn rtol(mut self, rtol: f64) -> Self {
        self.rtol = M::T::from_f64(rtol).unwrap();
        self
    }

    /// Set the absolute tolerance for the ODE solver. The state variables will be controlled to this absolute tolerance. Can be a single value (used for all states) or a vector (one per state).
    ///
    /// Each value must be finite and not negative. A value can be zero only if the relative
    /// tolerance is not zero. [`build`](Self::build) checks this.
    pub fn atol<V>(mut self, atol: V) -> Self
    where
        V: IntoIterator<Item = f64>,
    {
        self.atol = atol
            .into_iter()
            .map(|x| M::T::from_f64(x).unwrap())
            .collect();
        self
    }

    /// Set the parameters for the ODE system.
    pub fn p<V>(mut self, p: V) -> Self
    where
        V: IntoIterator<Item = f64>,
    {
        self.p = p.into_iter().map(|x| M::T::from_f64(x).unwrap()).collect();
        self
    }

    /// Set whether to use coloring when computing the Jacobian.
    /// This is always true if matrix type is sparse, but can be set to true for dense matrices as well.
    /// This can speed up the computation of the Jacobian for large sparse systems.
    /// However, it relys on the sparsity of the Jacobian being constant.
    pub fn use_coloring(mut self, use_coloring: bool) -> Self {
        self.use_coloring = use_coloring;
        self
    }

    fn build_atol(
        atol: Vec<M::T>,
        nstates: usize,
        ty: &str,
        ctx: M::C,
    ) -> Result<M::V, DiffsolError> {
        if atol.len() == 1 {
            Ok(M::V::from_element(nstates, atol[0], ctx))
        } else if atol.len() != nstates {
            Err(ode_solver_error!(
                BuilderError,
                format!(
                    "Invalid number of {} absolute tolerances. Expected 1 or {}, got {}.",
                    ty,
                    nstates,
                    atol.len()
                )
            ))
        } else {
            Ok(M::V::from_vec(atol, ctx))
        }
    }

    /// Check one pair of tolerances. Each value must be finite and not negative, and a zero
    /// relative tolerance cannot go with a zero absolute tolerance, because that component would
    /// then have a zero error weight.
    fn validate_tolerances(
        rtol: Option<M::T>,
        atol: Option<&[M::T]>,
        ty: &str,
    ) -> Result<(), DiffsolError> {
        let invalid = |what: &str, value: f64| {
            Err(ode_solver_error!(
                BuilderError,
                format!(
                    "Invalid {} {} tolerance {}: tolerances must be finite and not negative.",
                    ty, what, value
                )
            ))
        };
        let rtol = rtol.map(|rtol| rtol.to_f64().unwrap());
        if let Some(rtol) = rtol {
            if !rtol.is_finite() || rtol < 0.0 {
                return invalid("relative", rtol);
            }
        }
        if let Some(atol) = atol {
            for a in atol {
                let a = a.to_f64().unwrap();
                if !a.is_finite() || a < 0.0 {
                    return invalid("absolute", a);
                }
            }
            if rtol == Some(0.0) && atol.iter().any(|a| a.to_f64().unwrap() == 0.0) {
                return Err(ode_solver_error!(
                    BuilderError,
                    format!(
                        "Invalid {} tolerances: the relative tolerance and an absolute tolerance are both zero.",
                        ty
                    )
                ));
            }
        }
        Ok(())
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn build_atols(
        rtol: M::T,
        atol: Vec<M::T>,
        sens_rtol: Option<M::T>,
        sens_atol: Option<Vec<M::T>>,
        param_scales: Option<Vec<M::T>>,
        out_rtol: Option<M::T>,
        out_atol: Option<Vec<M::T>>,
        param_rtol: Option<M::T>,
        param_atol: Option<Vec<M::T>>,
        adjoint_rtol: Option<M::T>,
        adjoint_atol: Option<Vec<M::T>>,
        nstates: usize,
        nout: Option<usize>,
        nparam: usize,
        ndirections: usize,
        ctx: M::C,
    ) -> Result<(M::V, Option<M::V>, Option<M::V>, Option<M::V>, Option<M::V>), DiffsolError> {
        Self::validate_tolerances(Some(rtol), Some(&atol), "state")?;
        Self::validate_tolerances(sens_rtol, sens_atol.as_deref(), "sensitivity")?;
        Self::validate_tolerances(out_rtol, out_atol.as_deref(), "output")?;
        Self::validate_tolerances(param_rtol, param_atol.as_deref(), "parameter")?;
        // the adjoint uses the state relative tolerance when it has none of its own
        Self::validate_tolerances(
            Some(adjoint_rtol.unwrap_or(rtol)),
            adjoint_atol.as_deref(),
            "adjoint",
        )?;
        let atol = Self::build_atol(atol, nstates, "states", ctx.clone())?;
        let adjoint_atol = match adjoint_atol {
            Some(adjoint_atol) => Some(Self::build_atol(
                adjoint_atol,
                nstates,
                "adjoint",
                ctx.clone(),
            )?),
            None => None,
        };
        let out_atol = match out_atol {
            Some(out_atol) => Some(Self::build_atol(
                out_atol,
                nout.unwrap_or(nstates),
                "output",
                ctx.clone(),
            )?),
            None => None,
        };
        let param_atol = match param_atol {
            Some(param_atol) => Some(Self::build_atol(
                param_atol,
                nparam,
                "parameters",
                ctx.clone(),
            )?),
            None => None,
        };
        // The sensitivity tolerances are laid out the way the augmented state is: one batch lane
        // per (problem batch, channel), lane `b * ndirections + k` holding this channel's
        // tolerance, so the whole augmented state is error-controlled in one norm. Each channel
        // gets the given tolerance divided by its scale (see [`OdeBuilder::param_scales`]), which
        // is why the lanes cannot simply broadcast a narrower vector.
        let sens_atol = match sens_atol {
            Some(sens_atol) if ndirections > 0 => {
                let base = Self::build_atol(sens_atol, nstates, "sensitivity", ctx.clone())?;
                let param_scales = param_scales.unwrap_or_else(|| vec![M::T::one(); ndirections]);
                if param_scales.len() != ndirections {
                    return Err(ode_solver_error!(
                        BuilderError,
                        format!(
                            "Invalid number of parameter scales. Expected {}, got {}.",
                            ndirections,
                            param_scales.len()
                        )
                    ));
                }
                for param_scale in &param_scales {
                    let scale_f64 = param_scale.to_f64().unwrap();
                    if !scale_f64.is_finite() || scale_f64 == 0.0 {
                        return Err(ode_solver_error!(
                            BuilderError,
                            "Parameter scales must be finite and non-zero."
                        ));
                    }
                }
                let nbatch = ctx.nbatch();
                let aug_ctx = ctx.clone_with_nbatch(nbatch * ndirections)?;
                let mut scaled_atols = M::V::zeros(nstates, aug_ctx);
                for lane in 0..nbatch * ndirections {
                    let param_scale = param_scales[lane % ndirections];
                    let mut lane_atol = scaled_atols.get_batch_mut(lane);
                    lane_atol.copy_from_view(&base.get_batch(lane / ndirections));
                    lane_atol *= scale(M::T::one() / num_traits::abs(param_scale));
                }
                Some(scaled_atols)
            }
            _ => None,
        };
        Ok((atol, sens_atol, out_atol, param_atol, adjoint_atol))
    }

    /// The seed of the forward sensitivities, with one lane per (batch, direction), and the number
    /// of sensitivity channels for each batch (`nparam` with no seed).
    fn build_sens_seed(
        sens_seed: Option<(Vec<M::T>, usize)>,
        nparam: usize,
        ctx: &M::C,
    ) -> Result<(Option<M::V>, usize), DiffsolError> {
        let Some((seed, ndirections)) = sens_seed else {
            return Ok((None, nparam));
        };
        if ndirections == 0 {
            return Err(ode_solver_error!(
                BuilderError,
                "Invalid sensitivity seed: the number of directions must be at least 1."
            ));
        }
        let nbatch = ctx.nbatch();
        let expected = nparam * ndirections * nbatch;
        if seed.len() != expected {
            return Err(ode_solver_error!(
                BuilderError,
                format!(
                    "Invalid sensitivity seed. Expected {expected} values ({nparam} parameters x {ndirections} directions x {nbatch} batches), got {}.",
                    seed.len()
                )
            ));
        }
        let seed_ctx = ctx.clone_with_nbatch(nbatch * ndirections)?;
        Ok((Some(M::V::from_vec(seed, seed_ctx)), ndirections))
    }

    fn build_p(p: Vec<M::T>, ctx: M::C) -> M::V {
        M::V::from_vec(p, ctx)
    }

    fn build_ic_options<T: Scalar>(
        ic_options: InitialConditionSolverOptions<f64>,
    ) -> InitialConditionSolverOptions<T> {
        InitialConditionSolverOptions {
            use_linesearch: ic_options.use_linesearch,
            max_linesearch_iterations: ic_options.max_linesearch_iterations,
            armijo_constant: T::from_f64(ic_options.armijo_constant).unwrap(),
            max_newton_iterations: ic_options.max_newton_iterations,
            step_reduction_factor: T::from_f64(ic_options.step_reduction_factor).unwrap(),
            max_linear_solver_setups: ic_options.max_linear_solver_setups,
        }
    }

    fn build_ode_options<T: Scalar>(ode_options: OdeSolverOptions<f64>) -> OdeSolverOptions<T> {
        OdeSolverOptions {
            max_number_timesteps: ode_options.max_number_timesteps,
            max_error_test_failures: ode_options.max_error_test_failures,
            max_nonlinear_solver_iterations: ode_options.max_nonlinear_solver_iterations,
            min_timestep: T::from_f64(ode_options.min_timestep).unwrap(),
            max_timestep: T::from_f64(ode_options.max_timestep).unwrap(),
            max_timestep_growth: ode_options
                .max_timestep_growth
                .map(|value| T::from_f64(value).unwrap()),
            min_timestep_growth: ode_options
                .min_timestep_growth
                .map(|value| T::from_f64(value).unwrap()),
            max_timestep_shrink: ode_options
                .max_timestep_shrink
                .map(|value| T::from_f64(value).unwrap()),
            min_timestep_shrink: ode_options
                .min_timestep_shrink
                .map(|value| T::from_f64(value).unwrap()),
            update_jacobian_after_steps: ode_options.update_jacobian_after_steps,
            update_rhs_jacobian_after_steps: ode_options.update_rhs_jacobian_after_steps,
            threshold_to_update_jacobian: T::from_f64(ode_options.threshold_to_update_jacobian)
                .unwrap(),
            threshold_to_update_rhs_jacobian: T::from_f64(
                ode_options.threshold_to_update_rhs_jacobian,
            )
            .unwrap(),
            max_nonlinear_solver_failures: ode_options.max_nonlinear_solver_failures,
            nonlinear_solver_tolerance: T::from_f64(ode_options.nonlinear_solver_tolerance)
                .unwrap(),
            derivative_solve_tolerance: T::from_f64(ode_options.derivative_solve_tolerance)
                .unwrap(),
            derivative_solve_max_iter: ode_options.derivative_solve_max_iter,
            pi_control_proportional: T::from_f64(ode_options.pi_control_proportional).unwrap(),
            pi_control_integral: T::from_f64(ode_options.pi_control_integral).unwrap(),
            fixed_step: ode_options.fixed_step,
            fixed_step_max_order: ode_options.fixed_step_max_order,
        }
    }

    /// Build the ODE problem from the configured builder.
    ///
    /// This method validates all the settings, constructs the equation system,
    /// and returns an `OdeSolverProblem` that can be used to create solvers.
    ///
    /// # Returns
    /// An `OdeSolverProblem` ready to be used with various solver methods.
    ///
    /// # Errors
    /// Returns an error if:
    /// - Required components (rhs, init) are missing
    /// - Dimensions are inconsistent
    /// - Tolerances are invalid
    #[allow(clippy::type_complexity)]
    pub fn build(
        self,
    ) -> Result<
        OdeSolverProblem<OdeSolverEquations<M, Rhs, Init, Mass, Root, Out, Reset>>,
        DiffsolError,
    >
    where
        M: Matrix,
        Rhs: BuilderOp<V = M::V, T = M::T, M = M, C = M::C>,
        Init: BuilderOp<V = M::V, T = M::T, M = M, C = M::C>,
        Mass: BuilderOp<V = M::V, T = M::T, M = M, C = M::C>,
        Root: BuilderOp<V = M::V, T = M::T, M = M, C = M::C>,
        Out: BuilderOp<V = M::V, T = M::T, M = M, C = M::C>,
        Reset: BuilderOp<V = M::V, T = M::T, M = M, C = M::C>,
        for<'a> ParameterisedOp<'a, Rhs>: NonLinearOp<M = M, V = M::V, T = M::T, C = M::C>,
        for<'a> ParameterisedOp<'a, Init>: ConstantOp<M = M, V = M::V, T = M::T, C = M::C>,
        for<'a> ParameterisedOp<'a, Mass>: LinearOp<M = M, V = M::V, T = M::T, C = M::C>,
        for<'a> ParameterisedOp<'a, Root>: NonLinearOp<M = M, V = M::V, T = M::T, C = M::C>,
        for<'a> ParameterisedOp<'a, Out>: NonLinearOp<M = M, V = M::V, T = M::T, C = M::C>,
        for<'a> ParameterisedOp<'a, Reset>: NonLinearOp<M = M, V = M::V, T = M::T, C = M::C>,
    {
        let p = Self::build_p(self.p, self.ctx.clone());
        let nparams = p.len();
        let mut rhs = self
            .rhs
            .ok_or(ode_solver_error!(BuilderError, "Missing right-hand side"))?;
        let mut init = self
            .init
            .ok_or(ode_solver_error!(BuilderError, "Missing initial state"))?;
        let mut mass = self.mass;
        let mut root = self.root;
        let mut out = self.out;
        let mut reset = self.reset;

        let init_op = ParameterisedOp::new(&init, &p);
        let y0 = init_op.call(self.t0);
        let nstates = y0.len();

        rhs.set_nstates(nstates);
        rhs.set_nout(nstates);
        rhs.set_nparams(nparams);

        init.set_nout(nstates);
        init.set_nstates(nstates);
        init.set_nparams(nparams);

        if let Some(ref mut mass) = mass {
            mass.set_nstates(nstates);
            mass.set_nparams(nparams);
            mass.set_nout(nstates);
        }

        if let Some(ref mut root) = root {
            root.set_nstates(nstates);
            root.set_nparams(nparams);
        }

        if let Some(ref mut out) = out {
            out.set_nstates(nstates);
            out.set_nparams(nparams);
        }

        if let Some(ref mut reset) = reset {
            reset.set_nstates(nstates);
            reset.set_nout(nstates);
            reset.set_nparams(nparams);
        }

        if self.use_coloring || M::is_sparse() {
            rhs.calculate_sparsity(&y0, self.t0, &p);
            if let Some(ref mut mass) = mass {
                mass.calculate_sparsity(&y0, self.t0, &p);
            }
            // sparsities required for sensitivity and adjoint equations
            init.calculate_augmented_sparsity(&y0, self.t0, &p);
            if let Some(ref mut out) = out {
                out.calculate_augmented_sparsity(&y0, self.t0, &p);
            }
            if let Some(ref mut root) = root {
                root.calculate_augmented_sparsity(&y0, self.t0, &p);
            }
            if let Some(ref mut reset) = reset {
                reset.calculate_augmented_sparsity(&y0, self.t0, &p);
            }
        }
        let nout = out.as_ref().map(|out| out.nout());
        let eqn = OdeSolverEquations::new(rhs, init, mass, root, out, reset, p);
        let ic_options = Self::build_ic_options::<M::T>(self.ic_options);
        let ode_options = Self::build_ode_options::<M::T>(self.ode_options);

        let (sens_seed, ndirections) = Self::build_sens_seed(self.sens_seed, nparams, &self.ctx)?;
        let (atol, sens_atol, out_atol, param_atol, adjoint_atol) = Self::build_atols(
            self.rtol,
            self.atol,
            self.sens_rtol,
            self.sens_atol,
            self.param_scales,
            self.out_rtol,
            self.out_atol,
            self.param_rtol,
            self.param_atol,
            self.adjoint_rtol,
            self.adjoint_atol,
            nstates,
            nout,
            nparams,
            ndirections,
            self.ctx,
        )?;
        let mut problem = OdeSolverProblem::new(
            eqn,
            self.rtol,
            atol,
            self.sens_rtol,
            sens_atol,
            self.out_rtol,
            out_atol,
            self.param_rtol,
            param_atol,
            self.t0,
            self.h0,
            self.integrate_out,
            ic_options,
            ode_options,
        )?;
        if let Some(pairs) = &self.sens_pairs {
            check_sens_pairs(pairs, ndirections)
                .map_err(|msg| ode_solver_error!(BuilderError, msg))?;
        }
        problem.sens_seed = sens_seed;
        problem.sens_pairs = self.sens_pairs;
        problem.adjoint_rtol = self.adjoint_rtol;
        problem.adjoint_atol = adjoint_atol;
        Ok(problem)
    }

    /// Set the options that [`Self::build_from_diffsl`] uses to compile the DiffSL code. The other
    /// build methods ignore them.
    ///
    /// Set [`second_order`](crate::DiffSlCompileOptions::second_order) to also compile the second
    /// derivatives, which the second-order sensitivities and adjoints need. Only the LLVM backend
    /// supports this. The default is one thread and no second derivatives.
    #[cfg(feature = "diffsl")]
    pub fn diffsl_options(mut self, options: crate::DiffSlCompileOptions) -> Self {
        self.diffsl_options = options;
        self
    }

    /// Build an ODE problem from a DiffSL model string.
    ///
    /// DiffSL is a domain-specific language for specifying differential equations.
    /// This method compiles the DiffSL code and creates an ODE problem from it.
    /// [`Self::diffsl_options`] sets the compile options.
    ///
    /// # Arguments
    /// - `code`: The DiffSL model code as a string.
    ///
    /// # Type Parameters
    /// - `CG`: The code generation backend (e.g., LLVM or Cranelift).
    ///
    /// # Returns
    /// An `OdeSolverProblem` with equations compiled from DiffSL.
    ///
    /// # Errors
    /// Returns an error if:
    /// - The DiffSL code has syntax or semantic errors
    /// - The number of parameters previously given doesn't match the compiled model
    #[cfg(feature = "diffsl")]
    pub fn build_from_diffsl<CG: crate::CodegenModuleJit + crate::CodegenModuleCompile>(
        mut self,
        code: &str,
    ) -> Result<OdeSolverProblem<crate::DiffSl<M, CG>>, DiffsolError>
    where
        M: Matrix<T: DiffSlScalar>,
    {
        #[cfg(feature = "diffsl-cranelift")]
        let include_sensitivities = M::is_sparse()
            && std::any::TypeId::of::<CG>() != std::any::TypeId::of::<diffsl::CraneliftJitModule>();
        #[cfg(not(feature = "diffsl-cranelift"))]
        let include_sensitivities = M::is_sparse();
        let context = crate::DiffSlContext::new(code, self.diffsl_options, self.ctx.clone())?;
        let eqn = crate::DiffSl::from_context(context, include_sensitivities);
        // if the user hasn't set the parameters, resize them to match the number of parameters in the equations
        let nparams = eqn.rhs().nparams();
        if self.p.len() != nparams && self.p.is_empty() {
            self.p.resize(nparams, M::T::zero());
        }
        self.build_from_eqn(eqn)
    }

    /// Build an ODE problem from a set of equations
    pub fn build_from_eqn<Eqn>(self, mut eqn: Eqn) -> Result<OdeSolverProblem<Eqn>, DiffsolError>
    where
        Eqn: OdeEquations<M = M, V = M::V, T = M::T>,
    {
        let nparams = eqn.rhs().nparams();
        let nstates = eqn.rhs().nstates();
        let nout = eqn.out().map(|out| out.nout());
        let (sens_seed, ndirections) = Self::build_sens_seed(self.sens_seed, nparams, &self.ctx)?;
        let (atol, sens_atol, out_atol, param_atol, adjoint_atol) = Self::build_atols(
            self.rtol,
            self.atol,
            self.sens_rtol,
            self.sens_atol,
            self.param_scales,
            self.out_rtol,
            self.out_atol,
            self.param_rtol,
            self.param_atol,
            self.adjoint_rtol,
            self.adjoint_atol,
            nstates,
            nout,
            nparams,
            ndirections,
            self.ctx.clone(),
        )?;
        // `nparams` is per batch, as every count in the op layer is, while `self.p` holds every
        // lane's block end to end -- so a batched problem supplies `nparams * nbatch` values
        let nbatch = self.ctx.nbatch();
        if self.p.len() != nparams * nbatch {
            return Err(ode_solver_error!(
                BuilderError,
                format!(
                    "Number of parameters on builder does not match number of parameters in equations. Expected {} ({} per batch x {} batches), got {}.",
                    nparams * nbatch,
                    nparams,
                    nbatch,
                    self.p.len()
                )
            ));
        }

        let ic_options = Self::build_ic_options::<M::T>(self.ic_options);
        let ode_options = Self::build_ode_options::<M::T>(self.ode_options);
        let p = Self::build_p(self.p, self.ctx);
        eqn.set_params(&p);
        let mut problem = OdeSolverProblem::new(
            eqn,
            self.rtol,
            atol,
            self.sens_rtol,
            sens_atol,
            self.out_rtol,
            out_atol,
            self.param_rtol,
            param_atol,
            self.t0,
            self.h0,
            self.integrate_out,
            ic_options,
            ode_options,
        )?;
        problem.sens_seed = sens_seed;
        problem.adjoint_rtol = self.adjoint_rtol;
        problem.adjoint_atol = adjoint_atol;
        Ok(problem)
    }
}

#[cfg(test)]
mod tests {
    use super::OdeBuilder;
    use crate::{Context, VectorView};

    #[cfg(feature = "autodiff")]
    #[test]
    fn autodiff_builder_supports_all_optional_operations() {
        use crate::{NalgebraMat, OdeBuilder};

        type M = NalgebraMat<f64>;
        type T = f64;

        OdeBuilder::<M>::new()
            .p([2.0])
            .rhs_autodiff(|x: &[T], p: &[T], _t, y: &mut [T]| y[0] = p[0] * x[0])
            .init_autodiff(|_p: &[T], _t, y: &mut [T]| y[0] = 1.0, 1)
            .mass_autodiff(|x: &[T], _p: &[T], _t, beta: T, y: &mut [T]| y[0] = x[0] + beta * y[0])
            .root_autodiff(|x: &[T], _p: &[T], _t, y: &mut [T]| y[0] = x[0] - 0.5, 1)
            .reset_autodiff(|x: &[T], _p: &[T], _t, y: &mut [T]| y[0] = 2.0 * x[0])
            .out_autodiff(|x: &[T], _p: &[T], _t, y: &mut [T]| y[0] = x[0] * x[0], 1)
            .build()
            .unwrap();
    }

    use crate::{NalgebraMat, Vector};
    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    use crate::{OdeEquations, Op};
    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    use diffsl::execution::{
        module::{CodegenModuleCompile, CodegenModuleJit},
        scalar::Scalar as DiffSlScalar,
    };
    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    use num_traits::Zero;

    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    fn logistic_diffsl_code() -> &'static str {
        r#"
            in_i { r = 1 }
            u_i { y = 0.1 }
            dudt_i { dydt = 0 }
            F_i { (r * y) * (1 - y) }
            out_i { y }
        "#
    }

    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    fn build_from_diffsl_resizes_empty_params<CG, M>()
    where
        CG: CodegenModuleJit + CodegenModuleCompile,
        M: crate::Matrix<T: DiffSlScalar>,
    {
        let problem = OdeBuilder::<M>::new()
            .build_from_diffsl::<CG>(logistic_diffsl_code())
            .unwrap();
        let mut params = problem.context().vector_zeros(problem.eqn.nparams());
        problem.eqn.get_params(&mut params);
        assert_eq!(params.len(), 1);
        assert_eq!(params.get_index(0), M::T::zero());
    }

    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    fn build_from_diffsl_rejects_parameter_mismatch<CG>()
    where
        CG: CodegenModuleJit + CodegenModuleCompile,
    {
        let err = match OdeBuilder::<crate::NalgebraMat<f64>>::new()
            .p([1.0, 2.0])
            .build_from_diffsl::<CG>(logistic_diffsl_code())
        {
            Ok(_) => panic!("expected parameter mismatch"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("Number of parameters on builder"));
    }

    #[cfg(any(feature = "diffsl-cranelift", feature = "diffsl-llvm"))]
    fn build_from_diffsl_sparse_problem_compiles<CG>()
    where
        CG: CodegenModuleJit + CodegenModuleCompile,
    {
        use crate::NonLinearOpJacobian;

        let problem = OdeBuilder::<crate::FaerSparseMat<f64>>::new()
            .build_from_diffsl::<CG>(logistic_diffsl_code())
            .unwrap();
        assert!(problem.eqn.rhs().jacobian_sparsity().is_some());
    }

    #[cfg(feature = "diffsl-cranelift")]
    #[test]
    fn build_from_diffsl_resizes_empty_params_for_cranelift() {
        build_from_diffsl_resizes_empty_params::<crate::CraneliftJitModule, crate::NalgebraMat<f64>>(
        );
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn build_from_diffsl_resizes_empty_params_for_llvm() {
        build_from_diffsl_resizes_empty_params::<crate::LlvmModule, crate::NalgebraMat<f64>>();
    }

    #[cfg(feature = "diffsl-cranelift")]
    #[test]
    fn build_from_diffsl_rejects_parameter_mismatch_for_cranelift() {
        build_from_diffsl_rejects_parameter_mismatch::<crate::CraneliftJitModule>();
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn build_from_diffsl_rejects_parameter_mismatch_for_llvm() {
        build_from_diffsl_rejects_parameter_mismatch::<crate::LlvmModule>();
    }

    #[cfg(feature = "diffsl-cranelift")]
    #[test]
    fn build_from_diffsl_sparse_problem_compiles_for_cranelift() {
        build_from_diffsl_sparse_problem_compiles::<crate::CraneliftJitModule>();
    }

    #[test]
    fn build_adjoint_tolerances() {
        type M = NalgebraMat<f64>;
        let builder = || {
            OdeBuilder::<M>::new()
                .p([1.0])
                .rhs(|x, p, _t, y| y[0] = -p[0] * x[0])
                .init(|_p, _t, y| y[0] = 1.0, 1)
        };
        let problem = builder().build().unwrap();
        assert!(problem.adjoint_rtol.is_none() && problem.adjoint_atol.is_none());

        let problem = builder()
            .adjoint_rtol(1e-3)
            .adjoint_atol([1e-5])
            .build()
            .unwrap();
        assert_eq!(problem.adjoint_rtol, Some(1e-3));
        assert_eq!(problem.adjoint_atol.unwrap().get_index(0), 1e-5);

        assert!(builder().adjoint_atol([1e-5, 1e-5]).build().is_err());
    }

    #[test]
    fn build_rejects_invalid_tolerances() {
        type M = NalgebraMat<f64>;
        let builder = || {
            OdeBuilder::<M>::new()
                .p([1.0])
                .rhs(|x, p, _t, y| {
                    y[0] = -p[0] * x[0];
                    y[1] = -p[0] * x[1];
                })
                .init(
                    |_p, _t, y| {
                        y[0] = 1.0;
                        y[1] = 1.0;
                    },
                    2,
                )
        };
        let nan = f64::NAN;
        let inf = f64::INFINITY;
        let bad = [
            ("rtol NaN", builder().rtol(nan).build()),
            ("rtol inf", builder().rtol(inf).build()),
            ("rtol negative", builder().rtol(-1.0).build()),
            ("atol NaN", builder().atol([nan]).build()),
            ("atol inf", builder().atol([inf]).build()),
            ("atol negative", builder().atol([-1e-6]).build()),
            (
                "atol element negative",
                builder().atol([1e-6, -1e-6]).build(),
            ),
            (
                "rtol and atol zero",
                builder().rtol(0.0).atol([0.0]).build(),
            ),
            (
                "rtol and one atol zero",
                builder().rtol(0.0).atol([1e-6, 0.0]).build(),
            ),
            ("sens_rtol NaN", builder().sens_rtol(nan).build()),
            ("sens_atol negative", builder().sens_atol([-1.0]).build()),
            (
                "sens tolerances zero",
                builder().sens_rtol(0.0).sens_atol([0.0]).build(),
            ),
            ("out_rtol inf", builder().out_rtol(inf).build()),
            ("out_atol NaN", builder().out_atol([nan]).build()),
            ("param_rtol negative", builder().param_rtol(-1.0).build()),
            ("param_atol inf", builder().param_atol([inf]).build()),
            ("adjoint_rtol NaN", builder().adjoint_rtol(nan).build()),
            (
                "adjoint_atol negative",
                builder().adjoint_atol([-1.0]).build(),
            ),
            (
                "adjoint atol zero with state rtol zero",
                builder().rtol(0.0).atol([1e-6]).adjoint_atol([0.0]).build(),
            ),
        ];
        for (name, result) in bad {
            assert!(result.is_err(), "{name} must be rejected");
        }

        // a zero tolerance is allowed if the other tolerance of the pair is not zero
        builder().rtol(0.0).atol([1e-6]).build().unwrap();
        builder().rtol(1e-6).atol([0.0]).build().unwrap();
        builder().rtol(1e-6).atol([1e-6, 0.0]).build().unwrap();
        builder()
            .adjoint_rtol(1e-6)
            .adjoint_atol([0.0])
            .build()
            .unwrap();
    }

    #[test]
    fn build_sensitivity_atols_uses_parameter_scales() {
        type M = NalgebraMat<f64>;
        let ctx = Default::default();
        let (_, sens_atol, _, _, _) = OdeBuilder::<M>::build_atols(
            1e-6,
            vec![1e-6],
            None,
            Some(vec![8.0]),
            Some(vec![2.0, -4.0]),
            None,
            None,
            None,
            None,
            None,
            None,
            1,
            None,
            2,
            2,
            ctx,
        )
        .unwrap();
        let sens_atol = sens_atol.unwrap();
        // one lane per parameter (nbatch == 1), each scaled by its own parameter scale
        assert_eq!(sens_atol.context().nbatch(), 2);
        assert_eq!(sens_atol.get_batch(0).get_index(0), 4.0);
        assert_eq!(sens_atol.get_batch(1).get_index(0), 2.0);
    }

    #[test]
    fn build_sensitivity_atols_defaults_parameter_scales_to_one() {
        type M = NalgebraMat<f64>;
        let (_, sens_atol, _, _, _) = OdeBuilder::<M>::build_atols(
            1e-6,
            vec![1e-6],
            None,
            Some(vec![8.0]),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            1,
            None,
            2,
            2,
            Default::default(),
        )
        .unwrap();
        let sens_atol = sens_atol.unwrap();
        assert_eq!(sens_atol.context().nbatch(), 2);
        assert_eq!(sens_atol.get_batch(0).get_index(0), 8.0);
        assert_eq!(sens_atol.get_batch(1).get_index(0), 8.0);
    }

    #[test]
    fn sens_seed_sets_directions_and_tolerances() {
        let builder = || {
            OdeBuilder::<NalgebraMat<f64>>::new()
                .p([1.0, 2.0])
                .sens_rtol(1e-6)
                .sens_atol([8.0])
                .rhs_sens_implicit(
                    |x, p, _t, y| y[0] = -p[0] * x[0],
                    |_x, p, _t, v, y| y[0] = -p[0] * v[0],
                    |x, _p, _t, v, y| y[0] = -v[0] * x[0],
                )
                .init_sens(|p, _t, y| y[0] = p[1], |_p, _t, v, y| y[0] = v[1], 1)
        };
        assert_eq!(builder().build().unwrap().nsens_directions(), 2);

        let problem = builder()
            .sens_seed([1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3)
            .param_scales([1.0, 2.0, -4.0])
            .build()
            .unwrap();
        assert_eq!(problem.nsens_directions(), 3);
        let seed = problem.sens_seed.as_ref().unwrap();
        assert_eq!((seed.len(), seed.context().nbatch()), (2, 3));
        let sens_atol = problem.sens_atol.as_ref().unwrap();
        assert_eq!(sens_atol.clone_as_vec(), vec![8.0, 4.0, 2.0]);

        // no directions, a wrong length, and one scale per parameter instead of per direction
        assert!(builder().sens_seed([], 0).build().is_err());
        assert!(builder().sens_seed([1.0; 3], 1).build().is_err());
        assert!(builder()
            .sens_seed([1.0; 2], 1)
            .param_scales([1.0, 1.0])
            .build()
            .is_err());
    }

    #[test]
    fn build_sensitivity_atols_rejects_invalid_parameter_scales() {
        type M = NalgebraMat<f64>;
        for scales in [vec![0.0], vec![f64::INFINITY], vec![1.0, 2.0]] {
            let result = OdeBuilder::<M>::build_atols(
                1e-6,
                vec![1e-6],
                None,
                Some(vec![8.0]),
                Some(scales),
                None,
                None,
                None,
                None,
                None,
                None,
                1,
                None,
                1,
                1,
                Default::default(),
            );
            assert!(result.is_err());
        }
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn build_from_diffsl_sparse_problem_compiles_for_llvm() {
        build_from_diffsl_sparse_problem_compiles::<crate::LlvmModule>();
    }

    #[cfg(feature = "diffsl-llvm")]
    #[test]
    fn build_from_diffsl_uses_the_compile_options() {
        type M = crate::NalgebraMat<f64>;
        let code = logistic_diffsl_code();
        let problem = OdeBuilder::<M>::new()
            .build_from_diffsl::<crate::LlvmModule>(code)
            .unwrap();
        assert!(!problem.eqn.supports_second_order());

        for second_order in [false, true] {
            let options = crate::DiffSlCompileOptions {
                second_order,
                ..Default::default()
            };
            let builder = || OdeBuilder::<M>::new().diffsl_options(options);
            let problem = builder()
                .build_from_diffsl::<crate::LlvmModule>(code)
                .unwrap();
            assert_eq!(problem.eqn.supports_second_order(), second_order);
            // a method that changes the type of the builder keeps the options
            let problem = builder()
                .rhs(|_x, _p, _t, _y| {})
                .build_from_diffsl::<crate::LlvmModule>(code)
                .unwrap();
            assert_eq!(problem.eqn.supports_second_order(), second_order);
        }
    }
}
