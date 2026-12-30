use crate::{
    op::{constant_op::ConstantOpSensAdjoint, linear_op::LinearOpTranspose, ParameterisedOp},
    ConstantOp, ConstantOpHessian, ConstantOpSens, ConstantOpSensHessianAdjoint, LinearOp, Matrix,
    NonLinearOp, NonLinearOpAdjoint, NonLinearOpHessian, NonLinearOpHessianAdjoint,
    NonLinearOpJacobian, NonLinearOpSens, NonLinearOpSensAdjoint, NonLinearOpSensHessianAdjoint,
    Op, Scalar, StochOp, UnitCallable, Vector, VectorIndex,
};
use num_traits::{One, Zero};
use serde::Serialize;

pub mod adjoint2_equations;
pub mod adjoint_equations;
#[cfg(feature = "diffsl")]
pub mod diffsl;
#[cfg(feature = "diffsl")]
pub mod diffsl_backend;
pub mod sens2_equations;
pub mod sens_equations;
pub mod test_models;

#[derive(Clone, Debug, Serialize)]
pub struct OdeEquationsStatistics {
    pub number_of_rhs_evals: usize,
    pub number_of_jac_mul_evals: usize,
    pub number_of_mass_evals: usize,
    pub number_of_mass_matrix_evals: usize,
    pub number_of_jacobian_matrix_evals: usize,
}

impl Default for OdeEquationsStatistics {
    fn default() -> Self {
        Self::new()
    }
}

impl OdeEquationsStatistics {
    pub fn new() -> Self {
        Self {
            number_of_rhs_evals: 0,
            number_of_jac_mul_evals: 0,
            number_of_mass_evals: 0,
            number_of_mass_matrix_evals: 0,
            number_of_jacobian_matrix_evals: 0,
        }
    }
}

/// Equations for the augmented state that a solver integrates alongside the main equations:
/// the forward sensitivities (one channel per parameter, or per direction of the seed, see
/// [`crate::SensEquations`]) or the
/// adjoint (one channel per output, see [`crate::AdjointEquations`]).
///
/// # Batched channels
///
/// All `max_index()` channels are held in a single vector (or matrix) whose batch count is
/// `problem_nbatch * max_index()`, laid out with the channel as the *inner*, contiguous index:
///
/// ```text
/// lane(batch b, channel i) = b * max_index() + i
/// ```
///
/// This is the layout required by grouped batch broadcasting, so an operand of the main equations
/// (`nbatch == problem_nbatch`) broadcasts into the augmented state, and one operation evaluates
/// every channel at once. [`Self::aug_context`] is the context to allocate augmented state with;
/// the ops themselves keep the narrow problem context so that Jacobians and their factorisations
/// stay at `problem_nbatch` (they are shared by every channel).
pub trait AugmentedOdeEquations<Eqn: OdeEquations>:
    OdeEquations<T = Eqn::T, V = Eqn::V, M = Eqn::M, C = Eqn::C> + Clone
{
    /// Update the equations for a new state of the main equations.
    fn update_rhs_out_state(&mut self, y: &Eqn::V, dy: &Eqn::V, t: Eqn::T);
    /// The number of augmented channels: one per parameter or seed direction (sensitivities), or
    /// one per output (adjoint).
    fn max_index(&self) -> usize;
    /// The context to allocate the augmented state with, holding
    /// `Op::context().nbatch() * max_index()` batches.
    fn aug_context(&self) -> &Eqn::C;
    fn include_in_error_control(&self) -> bool;
    fn include_out_in_error_control(&self) -> bool;
    fn rtol(&self) -> Option<Eqn::T>;
    /// Absolute tolerances for the augmented state, batched like the state itself (or narrower,
    /// in which case it broadcasts over the channels).
    fn atol(&self) -> Option<&Eqn::V>;
    fn out_rtol(&self) -> Option<Eqn::T>;
    fn out_atol(&self) -> Option<&Eqn::V>;
    fn integrate_main_eqn(&self) -> bool;

    /// Calculate the total time derivative of the augmented rhs along the trajectory of the main
    /// equations, `w = (d/dy rhs) dy + d/dt rhs`, with the augmented state `s` held constant.
    /// The augmented rhs at `(s, t)` is also stored in `r`.
    ///
    /// [NonLinearOp::time_partial_inplace] on [OdeEquations::rhs] is not sufficient
    /// for all implementations: the sensitivity rhs holds `y` constant (it is set by
    /// [Self::update_rhs_out_state]), but the adjoint rhs interpolates `y` at each `t`. The
    /// default implementation moves `y` along `dy` and `t` together, which is correct for both.
    /// It uses a second-order one-sided finite difference,
    /// `w = (-3 r(t) + 4 r(t + e) - r(t + 2e)) / 2e`, in the direction of the sign of `h`, so that
    /// an implementation that interpolates the forward solution is not evaluated outside the time
    /// interval of the forward solve. The step is `e = (1 + |t|) * EPSILON^(1/3)`, which balances
    /// the truncation and round-off errors of this formula.
    ///
    /// On return, the equations are updated for `(y, dy, t)` again.
    #[allow(clippy::too_many_arguments)]
    fn rhs_total_time_derivative(
        &mut self,
        y: &Eqn::V,
        dy: &Eqn::V,
        s: &Eqn::V,
        t: Eqn::T,
        h: Eqn::T,
        w: &mut Eqn::V,
        r: &mut Eqn::V,
    ) {
        let mut y_eps = y.clone();
        one_sided_time_derivative(t, h, w, r, |c, out| {
            y_eps.copy_from(y);
            y_eps.axpy(c, dy, Eqn::T::one());
            self.update_rhs_out_state(&y_eps, dy, t + c);
            self.rhs().call_inplace(s, t + c, out);
        });
    }
}

/// The step `e = (1 + |t|) * EPSILON^(1/3)` of [one_sided_time_derivative] at `t`. The finite
/// difference evaluates at `t + e` and `t + 2 e` (or `t - e` and `t - 2 e`).
pub(crate) fn one_sided_time_step<T: Scalar>(t: T) -> T {
    (T::one() + t.abs()) * T::EPSILON.cbrt()
}

/// The second-order one-sided finite difference of [AugmentedOdeEquations::rhs_total_time_derivative]:
/// `w = (-3 r(t) + 4 r(t + e) - r(t + 2e)) / 2e`, with the step `e = (1 + |t|) * EPSILON^(1/3)` in
/// the direction of the sign of `h`. `eval(c, out)` writes `r(t + c)` into `out`. The last call
/// is at `c = 0`, and `r(t)` is in `r` on return.
pub(crate) fn one_sided_time_derivative<V: Vector>(
    t: V::T,
    h: V::T,
    w: &mut V,
    r: &mut V,
    eval: impl FnMut(V::T, &mut V),
) {
    let eps = one_sided_time_step(t);
    let eps = if h < V::T::zero() { -eps } else { eps };
    one_sided_time_derivative_with_step(eps, w, r, eval);
}

/// As [one_sided_time_derivative], with the signed step `eps` in place of `e` in the direction
/// of `h`.
pub(crate) fn one_sided_time_derivative_with_step<V: Vector>(
    eps: V::T,
    w: &mut V,
    r: &mut V,
    mut eval: impl FnMut(V::T, &mut V),
) {
    let one = V::T::one();
    let two = one + one;
    eval(two * eps, r);
    let r_2e = r.clone();
    eval(eps, w);
    eval(V::T::zero(), r);
    // w = (4 r(t + e) - r(t + 2e) - 3 r(t)) / 2e
    *w *= crate::scale(two + two);
    *w -= &r_2e;
    w.axpy(-(two + one), r, one);
    *w *= crate::scale(one / (two * eps));
}

/// Copy augmented channel `i` out of `src`, which holds one channel per batch lane (see
/// [`AugmentedOdeEquations`]), into `dst`, which holds the problem's batch count.
///
/// Use this only where per-channel data has to be taken apart again, e.g. writing the
/// per-parameter dense sensitivity output; the solvers themselves work on all channels at once.
pub(crate) fn augmented_channel<V: Vector>(src: &V, nchannels: usize, i: usize, dst: &mut V) {
    use crate::Context;
    let ctx = dst.context().clone();
    let lanes = (0..ctx.nbatch()).map(|b| b * nchannels + i).collect();
    dst.gather_batches(src, &V::Index::from_vec(lanes, ctx));
}

/// Augmented equations whose rhs also depends on the state of the first augmented equations of
/// a solver, for example the second-order sensitivities, which depend on the first-order
/// sensitivities.
///
/// A solver that has these as its second augmented equations solves them after the first
/// augmented equations, at each step or stage: the equations are then linear in their own state,
/// with the state of the first augmented equations held constant. Before each evaluation of the
/// rhs, the solver calls [AugmentedOdeEquations::update_rhs_out_state] with the state of the
/// main equations, and [Self::update_aug_state] with the state of the first augmented equations.
///
/// The solvers do not support error control ([AugmentedOdeEquations::include_in_error_control])
/// for these equations. An output ([OdeEquations::out]) is integrated into `sg2` of the state.
/// These equations must integrate the main equations
/// ([AugmentedOdeEquations::integrate_main_eqn]) if and only if the first augmented equations
/// do: the forward second-order sensitivities do, and the second-order adjoint (see
/// [crate::Adjoint2Equations]) does not.
pub trait AugmentedOdeEquations2<Eqn: OdeEquations>: AugmentedOdeEquations<Eqn> {
    /// Update the equations for a new state `s` of the first augmented equations. `ds` is the
    /// time derivative of `s`, if it is known. It is necessary only for
    /// [AugmentedOdeEquations::rhs_total_time_derivative].
    fn update_aug_state(&mut self, s: &Eqn::V, ds: Option<&Eqn::V>);
}

pub trait AugmentedOdeEquationsImplicit<Eqn: OdeEquationsImplicit>:
    AugmentedOdeEquations<Eqn> + OdeEquationsImplicit<T = Eqn::T, V = Eqn::V, M = Eqn::M, C = Eqn::C>
{
}

impl<Aug, Eqn> AugmentedOdeEquationsImplicit<Eqn> for Aug
where
    Aug: AugmentedOdeEquations<Eqn>
        + OdeEquationsImplicit<T = Eqn::T, V = Eqn::V, M = Eqn::M, C = Eqn::C>,
    Eqn: OdeEquationsImplicit,
{
}

pub struct NoAug<Eqn: OdeEquations> {
    _phantom: std::marker::PhantomData<Eqn>,
}

impl<Eqn: OdeEquations> Clone for NoAug<Eqn> {
    fn clone(&self) -> Self {
        Self {
            _phantom: std::marker::PhantomData,
        }
    }
}

impl<Eqn> Op for NoAug<Eqn>
where
    Eqn: OdeEquations,
{
    type T = Eqn::T;
    type V = Eqn::V;
    type M = Eqn::M;
    type C = Eqn::C;

    fn nout(&self) -> usize {
        panic!("This should never be called")
    }
    fn nparams(&self) -> usize {
        panic!("This should never be called")
    }
    fn nstates(&self) -> usize {
        panic!("This should never be called")
    }
    fn statistics(&self) -> crate::op::OpStatistics {
        panic!("This should never be called")
    }
    fn context(&self) -> &Self::C {
        panic!("This should never be called")
    }
}

impl<'a, Eqn: OdeEquations> OdeEquationsRef<'a> for NoAug<Eqn> {
    type Mass = <Eqn as OdeEquationsRef<'a>>::Mass;
    type Rhs = <Eqn as OdeEquationsRef<'a>>::Rhs;
    type Root = <Eqn as OdeEquationsRef<'a>>::Root;
    type Init = <Eqn as OdeEquationsRef<'a>>::Init;
    type Out = <Eqn as OdeEquationsRef<'a>>::Out;
    type Reset = <Eqn as OdeEquationsRef<'a>>::Reset;
}

impl<Eqn: OdeEquations> OdeEquations for NoAug<Eqn> {
    fn rhs(&self) -> <Self as OdeEquationsRef<'_>>::Rhs {
        panic!("This should never be called")
    }

    fn mass(&self) -> Option<<Self as OdeEquationsRef<'_>>::Mass> {
        panic!("This should never be called")
    }

    fn root(&self) -> Option<<Self as OdeEquationsRef<'_>>::Root> {
        panic!("This should never be called")
    }

    fn out(&self) -> Option<<Self as OdeEquationsRef<'_>>::Out> {
        panic!("This should never be called")
    }

    fn reset(&self) -> Option<<Self as OdeEquationsRef<'_>>::Reset> {
        panic!("This should never be called")
    }

    fn init(&self) -> <Self as OdeEquationsRef<'_>>::Init {
        panic!("This should never be called")
    }

    fn set_params(&mut self, _p: &Self::V) {
        panic!("This should never be called")
    }

    fn set_model_index(&mut self, _m: usize) {
        panic!("This should never be called")
    }

    fn get_params(&self, _p: &mut Self::V) {
        panic!("This should never be called")
    }
}

impl<Eqn: OdeEquations> AugmentedOdeEquations<Eqn> for NoAug<Eqn> {
    fn update_rhs_out_state(&mut self, _y: &Eqn::V, _dy: &Eqn::V, _t: Eqn::T) {
        panic!("This should never be called")
    }
    fn aug_context(&self) -> &<Eqn as Op>::C {
        panic!("This should never be called")
    }
    fn atol(&self) -> Option<&<Eqn as Op>::V> {
        panic!("This should never be called")
    }
    fn include_out_in_error_control(&self) -> bool {
        panic!("This should never be called")
    }
    fn out_atol(&self) -> Option<&<Eqn as Op>::V> {
        panic!("This should never be called")
    }
    fn out_rtol(&self) -> Option<<Eqn as Op>::T> {
        panic!("This should never be called")
    }
    fn rtol(&self) -> Option<<Eqn as Op>::T> {
        panic!("This should never be called")
    }
    fn max_index(&self) -> usize {
        panic!("This should never be called")
    }
    fn include_in_error_control(&self) -> bool {
        panic!("This should never be called")
    }
    fn integrate_main_eqn(&self) -> bool {
        panic!("This should never be called")
    }
}

impl<Eqn: OdeEquations> AugmentedOdeEquations2<Eqn> for NoAug<Eqn> {
    fn update_aug_state(&mut self, _s: &Eqn::V, _ds: Option<&Eqn::V>) {
        panic!("This should never be called")
    }
}

/// this is the reference trait that defines the ODE equations of the form, this is used to define the ODE equations for a given lifetime.
/// See [OdeEquations] for the main trait that defines the ODE equations.
///
/// $$
///  M \frac{dy}{dt} = F(t, y)
///  y(t_0) = y_0(t_0)
/// $$
///
/// The ODE equations are defined by:
/// - the right-hand side function `F(t, y)`, which is given as a [NonLinearOp] using the `Rhs` associated type and [OdeEquations::rhs] function,
/// - the initial condition `y_0(t_0)`, which is given as a [ConstantOp] using the `Init` associated type and [OdeEquations::init] function.
///
/// Optionally, the ODE equations can also include:
/// - the mass matrix `M` which is given as a [LinearOp] using the `Mass` associated type and the [OdeEquations::mass] function,
/// - the root function `G(t, y)` which is given as a [NonLinearOp] using the `Root` associated type and the [OdeEquations::root] function
/// - the output function `H(t, y)` which is given as a [NonLinearOp] using the `Out` associated type and the [OdeEquations::out] function
pub trait OdeEquationsRef<'a, ImplicitBounds: Sealed = Bounds<&'a Self>>: Op {
    type Mass: LinearOp<M = Self::M, V = Self::V, T = Self::T, C = Self::C>;
    type Rhs: NonLinearOp<M = Self::M, V = Self::V, T = Self::T, C = Self::C>;
    type Root: NonLinearOp<M = Self::M, V = Self::V, T = Self::T, C = Self::C>;
    type Init: ConstantOp<M = Self::M, V = Self::V, T = Self::T, C = Self::C>;
    type Out: NonLinearOp<M = Self::M, V = Self::V, T = Self::T, C = Self::C>;
    type Reset: NonLinearOp<M = Self::M, V = Self::V, T = Self::T, C = Self::C>;
}

impl<'a, T: OdeEquationsRef<'a>> OdeEquationsRef<'a> for &T {
    type Mass = <T as OdeEquationsRef<'a>>::Mass;
    type Rhs = <T as OdeEquationsRef<'a>>::Rhs;
    type Root = <T as OdeEquationsRef<'a>>::Root;
    type Init = <T as OdeEquationsRef<'a>>::Init;
    type Out = <T as OdeEquationsRef<'a>>::Out;
    type Reset = <T as OdeEquationsRef<'a>>::Reset;
}

// seal the trait so that users must use the provided default type for ImplicitBounds
mod sealed {
    pub trait Sealed: Sized {}
    pub struct Bounds<T>(T);
    impl<T> Sealed for Bounds<T> {}
}
use sealed::{Bounds, Sealed};

/// this is the trait that defines the ODE equations of the form
///
/// $$
///  M \frac{dy}{dt} = F(t, y)
///  y(t_0) = y_0(t_0)
/// $$
///
/// The ODE equations are defined by:
/// - the right-hand side function `F(t, y)`, which is given as a [NonLinearOp] using the `Rhs` associated type and [OdeEquations::rhs] function,
/// - the initial condition `y_0(t_0)`, which is given as a [ConstantOp] using the `Init` associated type and [OdeEquations::init] function.
///
/// Optionally, the ODE equations can also include:
/// - the mass matrix `M` which is given as a [LinearOp] using the `Mass` associated type and the [OdeEquations::mass] function,
/// - the root function `G(t, y)` which is given as a [NonLinearOp] using the `Root` associated type and the [OdeEquations::root] function
/// - the output function `H(t, y)` which is given as a [NonLinearOp] using the `Out` associated type and the [OdeEquations::out] function
pub trait OdeEquations: for<'a> OdeEquationsRef<'a> {
    /// returns the right-hand side function `F(t, y)` as a [NonLinearOp]
    fn rhs(&self) -> <Self as OdeEquationsRef<'_>>::Rhs;

    /// returns the mass matrix `M` as a [LinearOp]
    fn mass(&self) -> Option<<Self as OdeEquationsRef<'_>>::Mass>;

    /// returns the root function `G(t, y)` as a [NonLinearOp]
    fn root(&self) -> Option<<Self as OdeEquationsRef<'_>>::Root> {
        None
    }

    /// returns the output function `H(t, y)` as a [NonLinearOp]
    fn out(&self) -> Option<<Self as OdeEquationsRef<'_>>::Out> {
        None
    }

    /// returns the optional reset function `R(y)` as a [NonLinearOp].
    /// When provided, this is called after a root event at index 0 to reset the state.
    fn reset(&self) -> Option<<Self as OdeEquationsRef<'_>>::Reset> {
        None
    }

    /// returns the initial condition, i.e. `y(t)`, where `t` is the initial time
    fn init(&self) -> <Self as OdeEquationsRef<'_>>::Init;

    /// sets the current parameters of the equations
    fn set_params(&mut self, p: &Self::V);

    /// sets the current model index of the equations
    ///
    /// Implementations that do not support multiple models may ignore `m`.
    fn set_model_index(&mut self, _m: usize) {}

    /// gets the current parameters of the equations
    fn get_params(&self, p: &mut Self::V);
}

impl<T: OdeEquations> OdeEquations for &'_ T {
    fn rhs(&self) -> <Self as OdeEquationsRef<'_>>::Rhs {
        (*self).rhs()
    }

    fn mass(&self) -> Option<<Self as OdeEquationsRef<'_>>::Mass> {
        (*self).mass()
    }

    fn root(&self) -> Option<<Self as OdeEquationsRef<'_>>::Root> {
        (*self).root()
    }

    fn out(&self) -> Option<<Self as OdeEquationsRef<'_>>::Out> {
        (*self).out()
    }

    fn reset(&self) -> Option<<Self as OdeEquationsRef<'_>>::Reset> {
        (*self).reset()
    }

    fn init(&self) -> <Self as OdeEquationsRef<'_>>::Init {
        (*self).init()
    }

    fn set_params(&mut self, _p: &Self::V) {
        unimplemented!()
    }

    fn set_model_index(&mut self, _m: usize) {
        unimplemented!()
    }

    fn get_params(&self, p: &mut Self::V) {
        (*self).get_params(p)
    }
}

pub trait OdeEquationsImplicit:
    OdeEquations<Rhs: NonLinearOpJacobian<M = Self::M, V = Self::V, T = Self::T, C = Self::C>>
{
}

impl<T> OdeEquationsImplicit for T where
    T: OdeEquations<Rhs: NonLinearOpJacobian<M = T::M, V = T::V, T = T::T, C = T::C>>
{
}

pub trait OdeEquationsStoch:
    OdeEquations<
    Rhs: NonLinearOp<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
             + StochOp<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
>
{
}

impl<T> OdeEquationsStoch for T where
    T: OdeEquations<
        Rhs: NonLinearOp<M = T::M, V = T::V, T = T::T, C = T::C>
                 + StochOp<M = T::M, V = T::V, T = T::T, C = T::C>,
    >
{
}

pub trait OdeEquationsImplicitSens:
    OdeEquationsImplicit<
    Rhs: NonLinearOpSens<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Out: NonLinearOpSens<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
             + NonLinearOpJacobian<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Init: ConstantOpSens<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Reset: NonLinearOpJacobian<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
               + NonLinearOpSens<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Root: NonLinearOpJacobian<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
              + NonLinearOpSens<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
>
{
}

impl<T> OdeEquationsImplicitSens for T where
    T: OdeEquationsImplicit<
        Rhs: NonLinearOpSens<M = T::M, V = T::V, T = T::T, C = T::C>,
        Out: NonLinearOpSens<M = T::M, V = T::V, T = T::T, C = T::C>
                 + NonLinearOpJacobian<M = T::M, V = T::V, T = T::T, C = T::C>,
        Init: ConstantOpSens<M = T::M, V = T::V, T = T::T, C = T::C>,
        Reset: NonLinearOpJacobian<M = T::M, V = T::V, T = T::T, C = T::C>
                   + NonLinearOpSens<M = T::M, V = T::V, T = T::T, C = T::C>,
        Root: NonLinearOpJacobian<M = T::M, V = T::V, T = T::T, C = T::C>
                  + NonLinearOpSens<M = T::M, V = T::V, T = T::T, C = T::C>,
    >
{
}

pub trait OdeEquationsImplicitAdjoint:
    OdeEquationsImplicit<
    Rhs: NonLinearOpAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
             + NonLinearOpSensAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Init: ConstantOpSensAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Out: NonLinearOpAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
             + NonLinearOpSensAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Root: NonLinearOpJacobian<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
              + NonLinearOpAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
              + NonLinearOpSensAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Reset: NonLinearOpJacobian<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
               + NonLinearOpAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
               + NonLinearOpSensAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Mass: LinearOpTranspose<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
>
{
}

impl<T> OdeEquationsImplicitAdjoint for T where
    T: OdeEquationsImplicit<
        Rhs: NonLinearOpAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>
                 + NonLinearOpSensAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
        Init: ConstantOpSensAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
        Out: NonLinearOpAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>
                 + NonLinearOpSensAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
        Root: NonLinearOpJacobian<M = T::M, V = T::V, T = T::T, C = T::C>
                  + NonLinearOpAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>
                  + NonLinearOpSensAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
        Reset: NonLinearOpJacobian<M = T::M, V = T::V, T = T::T, C = T::C>
                   + NonLinearOpAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>
                   + NonLinearOpSensAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
        Mass: LinearOpTranspose<M = T::M, V = T::V, T = T::T, C = T::C>,
    >
{
}

/// Equations that give second derivatives in forward-over-forward mode, for second-order
/// forward sensitivities.
///
/// The right-hand side and the output function give [NonLinearOpHessian], and the initial
/// condition gives [ConstantOpHessian]. The root and the reset functions also give
/// [NonLinearOpHessian], with the time-mixed terms [NonLinearOpHessian::hess_time_mul_inplace]
/// and [NonLinearOpHessian::time_partial2_inplace], for the jump of the second-order
/// sensitivities at a reset. The mass matrix must not depend on the parameters.
pub trait OdeEquationsImplicitHessian:
    OdeEquationsImplicitSens<
    Rhs: NonLinearOpHessian<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Out: NonLinearOpHessian<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Init: ConstantOpHessian<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Reset: NonLinearOpHessian<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Root: NonLinearOpHessian<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
>
{
}

impl<T> OdeEquationsImplicitHessian for T where
    T: OdeEquationsImplicitSens<
        Rhs: NonLinearOpHessian<M = T::M, V = T::V, T = T::T, C = T::C>,
        Out: NonLinearOpHessian<M = T::M, V = T::V, T = T::T, C = T::C>,
        Init: ConstantOpHessian<M = T::M, V = T::V, T = T::T, C = T::C>,
        Reset: NonLinearOpHessian<M = T::M, V = T::V, T = T::T, C = T::C>,
        Root: NonLinearOpHessian<M = T::M, V = T::V, T = T::T, C = T::C>,
    >
{
}

/// Equations that give second derivatives in forward-over-reverse mode, for second-order
/// adjoints and Hessian-vector products.
///
/// The right-hand side and the output function give [NonLinearOpHessianAdjoint] and
/// [NonLinearOpSensHessianAdjoint], and the initial condition gives
/// [ConstantOpSensHessianAdjoint]. The forward sensitivities are also necessary, because the
/// second-order adjoint uses the sensitivities of the forward solution. The mass matrix must not
/// depend on the parameters. The root and reset functions get no second-order bounds.
pub trait OdeEquationsImplicitSecondOrderAdjoint: OdeEquationsImplicitHessian
    + OdeEquationsImplicitAdjoint<
        Rhs: NonLinearOpHessianAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
                 + NonLinearOpSensHessianAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
        Out: NonLinearOpHessianAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
                 + NonLinearOpSensHessianAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
        Init: ConstantOpSensHessianAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
        Root: NonLinearOpHessianAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
                  + NonLinearOpSensHessianAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
        Reset: NonLinearOpHessianAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
                   + NonLinearOpSensHessianAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    >
{
}

impl<T> OdeEquationsImplicitSecondOrderAdjoint for T where
    T: OdeEquationsImplicitHessian
        + OdeEquationsImplicitAdjoint<
            Rhs: NonLinearOpHessianAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>
                     + NonLinearOpSensHessianAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
            Out: NonLinearOpHessianAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>
                     + NonLinearOpSensHessianAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
            Init: ConstantOpSensHessianAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
            Root: NonLinearOpHessianAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>
                      + NonLinearOpSensHessianAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
            Reset: NonLinearOpHessianAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>
                       + NonLinearOpSensHessianAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
        >
{
}

pub trait OdeEquationsAdjoint:
    OdeEquations<
    Rhs: NonLinearOpAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
             + NonLinearOpSensAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Init: ConstantOpSensAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Out: NonLinearOpAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
             + NonLinearOpSensAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Root: NonLinearOpJacobian<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
              + NonLinearOpAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>
              + NonLinearOpSensAdjoint<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
    Mass: LinearOpTranspose<M = Self::M, V = Self::V, T = Self::T, C = Self::C>,
>
{
}

impl<T> OdeEquationsAdjoint for T where
    T: OdeEquations<
        Rhs: NonLinearOpAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>
                 + NonLinearOpSensAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
        Init: ConstantOpSensAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
        Out: NonLinearOpAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>
                 + NonLinearOpSensAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
        Root: NonLinearOpJacobian<M = T::M, V = T::V, T = T::T, C = T::C>
                  + NonLinearOpAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>
                  + NonLinearOpSensAdjoint<M = T::M, V = T::V, T = T::T, C = T::C>,
        Mass: LinearOpTranspose<M = T::M, V = T::V, T = T::T, C = T::C>,
    >
{
}

/// This struct implements the ODE equation trait [OdeEquations] for a given right-hand side op, mass op, optional root op, and initial condition function.
///
/// While the [crate::OdeBuilder] struct is the easiest way to define an ODE problem,
/// occasionally a user might want to use their own structs that define the equations instead of closures or the DiffSL languave,
/// and this can be done using [OdeSolverEquations].
///
/// The main traits that you need to implement are the [crate::Op] and [NonLinearOp] trait,
/// which define a nonlinear operator or function `F` that maps an input vector `x` to an output vector `y`, (i.e. `y = F(x)`).
/// Once you have implemented this trait, you can then pass an instance of your struct to the `rhs` argument of the [Self::new] method.
/// Once you have created an instance of [OdeSolverEquations], you can then use [crate::OdeBuilder::build_from_eqn] to create a problem.
pub struct OdeSolverEquations<M, Rhs, Init, Mass, Root, Out, Reset = UnitCallable<M>>
where
    M: Matrix,
{
    rhs: Rhs,
    mass: Option<Mass>,
    root: Option<Root>,
    init: Init,
    out: Option<Out>,
    reset: Option<Reset>,
    p: M::V,
}

impl<M, Rhs, Init, Mass, Root, Out, Reset> OdeSolverEquations<M, Rhs, Init, Mass, Root, Out, Reset>
where
    M: Matrix,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rhs: Rhs,
        init: Init,
        mass: Option<Mass>,
        root: Option<Root>,
        out: Option<Out>,
        reset: Option<Reset>,
        p: M::V,
    ) -> Self {
        Self {
            rhs,
            mass,
            root,
            init,
            out,
            reset,
            p,
        }
    }
    fn params_mut(&mut self) -> &mut M::V {
        &mut self.p
    }
    fn params(&self) -> &M::V {
        &self.p
    }
}

impl<M, Rhs, Init, Mass, Root, Out, Reset> Op
    for OdeSolverEquations<M, Rhs, Init, Mass, Root, Out, Reset>
where
    M: Matrix,
    Init: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Rhs: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Mass: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Root: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Out: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Reset: Op<M = M, V = M::V, T = M::T, C = M::C>,
{
    type T = M::T;
    type V = M::V;
    type M = M;
    type C = M::C;
    fn nstates(&self) -> usize {
        self.rhs.nstates()
    }
    fn nout(&self) -> usize {
        self.out
            .as_ref()
            .map(|out| out.nout())
            .unwrap_or(self.rhs.nout())
    }
    fn nparams(&self) -> usize {
        self.rhs.nparams()
    }
    fn statistics(&self) -> crate::op::OpStatistics {
        self.rhs.statistics()
    }
    fn context(&self) -> &Self::C {
        self.rhs.context()
    }
}

impl<'a, M, Rhs, Init, Mass, Root, Out, Reset> OdeEquationsRef<'a>
    for OdeSolverEquations<M, Rhs, Init, Mass, Root, Out, Reset>
where
    M: Matrix,
    Rhs: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Init: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Mass: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Root: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Out: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Reset: Op<M = M, V = M::V, T = M::T, C = M::C>,
    ParameterisedOp<'a, Rhs>: NonLinearOp<M = M, V = M::V, T = M::T, C = M::C>,
    ParameterisedOp<'a, Init>: ConstantOp<M = M, V = M::V, T = M::T, C = M::C>,
    ParameterisedOp<'a, Mass>: LinearOp<M = M, V = M::V, T = M::T, C = M::C>,
    ParameterisedOp<'a, Root>: NonLinearOp<M = M, V = M::V, T = M::T, C = M::C>,
    ParameterisedOp<'a, Out>: NonLinearOp<M = M, V = M::V, T = M::T, C = M::C>,
    ParameterisedOp<'a, Reset>: NonLinearOp<M = M, V = M::V, T = M::T, C = M::C>,
{
    type Rhs = ParameterisedOp<'a, Rhs>;
    type Mass = ParameterisedOp<'a, Mass>;
    type Root = ParameterisedOp<'a, Root>;
    type Init = ParameterisedOp<'a, Init>;
    type Out = ParameterisedOp<'a, Out>;
    type Reset = ParameterisedOp<'a, Reset>;
}

impl<M, Rhs, Init, Mass, Root, Out, Reset> OdeEquations
    for OdeSolverEquations<M, Rhs, Init, Mass, Root, Out, Reset>
where
    M: Matrix,
    Rhs: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Init: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Mass: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Root: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Out: Op<M = M, V = M::V, T = M::T, C = M::C>,
    Reset: Op<M = M, V = M::V, T = M::T, C = M::C>,
    for<'a> ParameterisedOp<'a, Rhs>: NonLinearOp<M = M, V = M::V, T = M::T, C = M::C>,
    for<'a> ParameterisedOp<'a, Init>: ConstantOp<M = M, V = M::V, T = M::T, C = M::C>,
    for<'a> ParameterisedOp<'a, Mass>: LinearOp<M = M, V = M::V, T = M::T, C = M::C>,
    for<'a> ParameterisedOp<'a, Root>: NonLinearOp<M = M, V = M::V, T = M::T, C = M::C>,
    for<'a> ParameterisedOp<'a, Out>: NonLinearOp<M = M, V = M::V, T = M::T, C = M::C>,
    for<'a> ParameterisedOp<'a, Reset>: NonLinearOp<M = M, V = M::V, T = M::T, C = M::C>,
{
    fn rhs(&self) -> ParameterisedOp<'_, Rhs> {
        ParameterisedOp::new(&self.rhs, self.params())
    }
    fn mass(&self) -> Option<ParameterisedOp<'_, Mass>> {
        self.mass
            .as_ref()
            .map(|mass| ParameterisedOp::new(mass, self.params()))
    }
    fn root(&self) -> Option<ParameterisedOp<'_, Root>> {
        self.root
            .as_ref()
            .map(|root| ParameterisedOp::new(root, self.params()))
    }
    fn reset(&self) -> Option<ParameterisedOp<'_, Reset>> {
        self.reset
            .as_ref()
            .map(|reset| ParameterisedOp::new(reset, self.params()))
    }
    fn init(&self) -> ParameterisedOp<'_, Init> {
        ParameterisedOp::new(&self.init, self.params())
    }
    fn out(&self) -> Option<ParameterisedOp<'_, Out>> {
        self.out
            .as_ref()
            .map(|out| ParameterisedOp::new(out, self.params()))
    }
    fn set_params(&mut self, p: &Self::V) {
        self.params_mut().copy_from(p);
    }
    fn get_params(&self, p: &mut Self::V) {
        p.copy_from(self.params());
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use crate::context::nalgebra::NalgebraContext;
    use crate::matrix::dense_nalgebra_serial::NalgebraMat;
    use crate::ode_equations::test_models::exponential_decay::exponential_decay_problem;
    use crate::ode_equations::test_models::exponential_decay::{
        exponential_decay_problem_with_root, exponential_decay_with_reset_problem,
    };
    use crate::ode_equations::test_models::exponential_decay_with_algebraic::exponential_decay_with_algebraic_problem;
    use crate::vector::Vector;
    use crate::OdeEquations;
    use crate::{
        ConstantOp, Context, DenseMatrix, LinearOp, NonLinearOp, NonLinearOpJacobian, Op,
        UnitCallable,
    };

    use super::{AugmentedOdeEquations, NoAug, OdeEquationsStatistics};

    type Mcpu = NalgebraMat<f64>;

    #[derive(Clone)]
    struct FakeEqn {
        ctx: NalgebraContext,
    }

    #[derive(Clone)]
    struct FakeInit {
        ctx: NalgebraContext,
    }

    impl Op for FakeEqn {
        type T = f64;
        type V = crate::NalgebraVec<f64>;
        type M = Mcpu;
        type C = NalgebraContext;

        fn context(&self) -> &Self::C {
            &self.ctx
        }
        fn nstates(&self) -> usize {
            1
        }
        fn nout(&self) -> usize {
            1
        }
        fn nparams(&self) -> usize {
            0
        }
    }

    impl<'a> super::OdeEquationsRef<'a> for FakeEqn {
        type Mass = UnitCallable<Mcpu>;
        type Rhs = UnitCallable<Mcpu>;
        type Root = UnitCallable<Mcpu>;
        type Init = FakeInit;
        type Out = UnitCallable<Mcpu>;
        type Reset = UnitCallable<Mcpu>;
    }

    impl Op for FakeInit {
        type T = f64;
        type V = crate::NalgebraVec<f64>;
        type M = Mcpu;
        type C = NalgebraContext;

        fn context(&self) -> &Self::C {
            &self.ctx
        }
        fn nstates(&self) -> usize {
            1
        }
        fn nout(&self) -> usize {
            1
        }
        fn nparams(&self) -> usize {
            0
        }
    }

    impl ConstantOp for FakeInit {
        fn call_inplace(&self, _t: Self::T, y: &mut Self::V) {
            y.fill(0.0);
        }
    }

    impl OdeEquations for FakeEqn {
        fn rhs(&self) -> <Self as super::OdeEquationsRef<'_>>::Rhs {
            UnitCallable::new(1, self.ctx)
        }

        fn mass(&self) -> Option<<Self as super::OdeEquationsRef<'_>>::Mass> {
            None
        }

        fn init(&self) -> <Self as super::OdeEquationsRef<'_>>::Init {
            FakeInit { ctx: self.ctx }
        }

        fn set_params(&mut self, _p: &Self::V) {}

        fn get_params(&self, _p: &mut Self::V) {}
    }

    #[test]
    fn ode_equation_test() {
        let (problem, _soln) = exponential_decay_problem::<Mcpu>(1);
        let y = problem.context().vector_from_vec(vec![1.0, 1.0]);
        let rhs_y = problem.eqn.rhs().call(&y, 0.0);
        let expect_rhs_y = problem.context().vector_from_vec(vec![-0.1, -0.1]);
        rhs_y.assert_eq_st(&expect_rhs_y, 1e-10);
        let jac_rhs_y = problem.eqn.rhs().jac_mul(&y, 0.0, &y);
        let expect_jac_rhs_y = problem.context().vector_from_vec(vec![-0.1, -0.1]);
        jac_rhs_y.assert_eq_st(&expect_jac_rhs_y, 1e-10);
        assert!(problem.eqn.mass().is_none());
        let jac = problem.eqn.rhs().jacobian(&y, 0.0);
        assert_eq!(jac.get_index(0, 0), -0.1);
        assert_eq!(jac.get_index(1, 1), -0.1);
        assert_eq!(jac.get_index(0, 1), 0.0);
        assert_eq!(jac.get_index(1, 0), 0.0);
    }

    #[test]
    fn ode_with_mass_test() {
        let (problem, _soln) = exponential_decay_with_algebraic_problem::<Mcpu>(1);
        let y = problem.context().vector_from_vec(vec![1.0, 1.0, 1.0]);
        let rhs_y = problem.eqn.rhs().call(&y, 0.0);
        let expect_rhs_y = problem.context().vector_from_vec(vec![-0.1, -0.1, 0.0]);
        rhs_y.assert_eq_st(&expect_rhs_y, 1e-10);
        let jac_rhs_y = problem.eqn.rhs().jac_mul(&y, 0.0, &y);
        let expect_jac_rhs_y = problem.context().vector_from_vec(vec![-0.1, -0.1, 0.0]);
        jac_rhs_y.assert_eq_st(&expect_jac_rhs_y, 1e-10);
        let mass = problem.eqn.mass().unwrap().matrix(0.0);
        assert_eq!(mass.get_index(0, 0), 1.);
        assert_eq!(mass.get_index(1, 1), 1.);
        assert_eq!(mass.get_index(2, 2), 0.);
        assert_eq!(mass.get_index(0, 1), 0.);
        assert_eq!(mass.get_index(1, 0), 0.);
        assert_eq!(mass.get_index(0, 2), 0.);
        assert_eq!(mass.get_index(2, 0), 0.);
        assert_eq!(mass.get_index(1, 2), 0.);
        assert_eq!(mass.get_index(2, 1), 0.);
        let jac = problem.eqn.rhs().jacobian(&y, 0.0);
        assert_eq!(jac.get_index(0, 0), -0.1);
        assert_eq!(jac.get_index(1, 1), -0.1);
        assert_eq!(jac.get_index(2, 2), 1.0);
        assert_eq!(jac.get_index(0, 1), 0.0);
        assert_eq!(jac.get_index(1, 0), 0.0);
        assert_eq!(jac.get_index(0, 2), 0.0);
        assert_eq!(jac.get_index(2, 0), 0.0);
        assert_eq!(jac.get_index(1, 2), 0.0);
        assert_eq!(jac.get_index(2, 1), -1.0);
    }

    #[test]
    fn ode_equations_statistics_new_matches_default() {
        let stats = OdeEquationsStatistics::new();
        let default_stats = OdeEquationsStatistics::default();
        assert_eq!(stats.number_of_rhs_evals, default_stats.number_of_rhs_evals);
        assert_eq!(
            stats.number_of_jac_mul_evals,
            default_stats.number_of_jac_mul_evals
        );
        assert_eq!(
            stats.number_of_mass_evals,
            default_stats.number_of_mass_evals
        );
        assert_eq!(
            stats.number_of_mass_matrix_evals,
            default_stats.number_of_mass_matrix_evals
        );
        assert_eq!(
            stats.number_of_jacobian_matrix_evals,
            default_stats.number_of_jacobian_matrix_evals
        );
    }

    #[test]
    fn ode_solver_equations_optional_members_and_param_roundtrip_work() {
        let (mut problem, _soln) = exponential_decay_problem::<Mcpu>(1);
        assert_eq!(problem.eqn.nout(), problem.eqn.rhs().nout());
        assert!(problem.eqn.mass().is_none());
        assert!(problem.eqn.root().is_none());
        assert!(problem.eqn.out().is_none());
        assert!(problem.eqn.reset().is_none());

        let p = problem.context().vector_from_vec(vec![0.2, 3.0]);
        problem.eqn.set_params(&p);
        let mut out = problem.context().vector_zeros(2);
        problem.eqn.get_params(&mut out);
        out.assert_eq_st(&p, 1e-12);
    }

    #[test]
    fn ode_solver_equations_expose_optional_root_and_reset_members() {
        let problem_with_root = exponential_decay_problem_with_root::<Mcpu>(false);
        assert!(problem_with_root.eqn.root().is_some());
        assert!(problem_with_root.eqn.reset().is_none());

        let problem_with_reset = exponential_decay_with_reset_problem::<Mcpu>();
        assert!(problem_with_reset.eqn.root().is_some());
        assert!(problem_with_reset.eqn.reset().is_some());
    }

    #[test]
    fn ode_equations_reference_impl_forwards_reads() {
        let (problem, _soln) = exponential_decay_problem::<Mcpu>(1);
        let eqn_ref = &problem.eqn;
        let y = problem.context().vector_from_vec(vec![1.0, 1.0]);
        eqn_ref
            .rhs()
            .call(&y, 0.0)
            .assert_eq_st(&problem.context().vector_from_vec(vec![-0.1, -0.1]), 1e-12);
        assert!(eqn_ref.mass().is_none());
        assert!(eqn_ref.root().is_none());
        assert!(eqn_ref.out().is_none());
        assert!(eqn_ref.reset().is_none());
        eqn_ref
            .init()
            .call(0.0)
            .assert_eq_st(&problem.context().vector_from_vec(vec![1.0, 1.0]), 1e-12);

        let mut p = problem.context().vector_zeros(2);
        eqn_ref.get_params(&mut p);
        p.assert_eq_st(&problem.context().vector_from_vec(vec![0.1, 1.0]), 1e-12);
    }

    #[test]
    fn no_aug_panics_for_all_runtime_methods() {
        let no_aug = NoAug::<FakeEqn> {
            _phantom: std::marker::PhantomData,
        };
        let mut v = crate::NalgebraVec::zeros(0, NalgebraContext::default());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.nout())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.nparams())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.nstates())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.statistics())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.context())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.rhs())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.mass())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.root())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.out())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.reset())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.init())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| {
            let mut no_aug = no_aug.clone();
            no_aug.set_params(&v)
        }))
        .is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| {
            let mut no_aug = no_aug.clone();
            no_aug.set_model_index(0)
        }))
        .is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.get_params(&mut v))).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| {
            let mut no_aug = no_aug.clone();
            no_aug.update_rhs_out_state(&v, &v, 0.0)
        }))
        .is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.aug_context())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.atol())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.include_out_in_error_control())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.out_atol())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.out_rtol())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.rtol())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.max_index())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.include_in_error_control())).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| no_aug.integrate_main_eqn())).is_err());
    }
}
