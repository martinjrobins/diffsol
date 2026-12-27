//! Second-order adjoint equations (forward-over-adjoint).
//!
//! See [`Adjoint2Equations`].

use num_traits::One;
use std::{
    cell::{Cell, Ref, RefCell},
    ops::SubAssign,
    rc::Rc,
};

use crate::{
    error::DiffsolError,
    ode_equations::{
        one_sided_time_derivative_with_step,
        sens2_equations::{combination_lanes, sens_directions},
    },
    op::nonlinear_op::NonLinearOpJacobian,
    AdjointContext, AdjointInit, AugmentedOdeEquations, AugmentedOdeEquations2,
    ConstantOpSensAdjoint, ConstantOpSensHessianAdjoint, Context, LinearOpTranspose, Matrix,
    NonLinearOp, NonLinearOpAdjoint, NonLinearOpHessianAdjoint, NonLinearOpSensAdjoint,
    NonLinearOpSensHessianAdjoint, OdeEquations, OdeEquationsImplicitSecondOrderAdjoint,
    OdeEquationsRef, OdeSolverMethod, OdeSolverProblem, Op, Vector, VectorViewMut,
};

use super::adjoint_equations::AdjointMass;

/// The lanes of the second-order adjoint equations, and the parameter direction of each lane.
///
/// The first-order adjoint `λ` has `I` channels (the outputs of the loss): channel `i` of batch
/// `b` is in lane `b * I + i`. The forward sensitivities have `K` directions: direction `k` of
/// batch `b` is in lane `b * K + k`. The second-order adjoint `μ` has one channel per
/// (output `i`, direction `k`): channel `(i, k)` of batch `b` is in lane `b * I * K + i * K + k`.
pub(crate) struct Adjoint2Lanes<V: Vector> {
    nchannels: usize,
    ndirections: usize,
    /// for each lane of `μ`, the lane of its `λ_i`
    lanes_lambda: V::Index,
    /// for each lane of `μ`, the lane of its `s_k` (and its direction `v_k`)
    lanes_dir: V::Index,
    /// the sensitivity directions, one lane per (batch, direction `k`)
    seed: V,
    /// the direction `v_k` of each lane of `μ`
    v: V,
    /// the unit vector `e_i` (of the outputs) of each lane of `μ`, if the problem integrates its
    /// output and has an output function (else empty)
    e: V,
    /// the context of a vector with one lane per (batch, output, direction)
    ctx: V::C,
}

impl<V: Vector> Adjoint2Lanes<V> {
    /// The lanes for `nchannels` adjoint channels and the sensitivity directions of `problem`.
    /// The unit vectors `e` are only there if `with_out`.
    pub(crate) fn new<Eqn>(
        problem: &OdeSolverProblem<Eqn>,
        nchannels: usize,
        with_out: bool,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<V = V, T = V::T, C = V::C>,
    {
        let ctx = problem.context();
        let nbatch = ctx.nbatch();
        let ndirections = problem.nsens_directions();
        let nparams = problem.eqn.rhs().nparams();
        let mu_ctx = ctx.clone_with_nbatch(nbatch * nchannels * ndirections)?;
        // the combinations (i, k) in the order of the lanes of μ (k fastest)
        let combos: Vec<(usize, usize)> = (0..nchannels)
            .flat_map(|i| (0..ndirections).map(move |k| (i, k)))
            .collect();
        let lanes_lambda = combination_lanes::<V, _>(ctx, &combos, nchannels, |&(i, _)| i);
        let lanes_dir = combination_lanes::<V, _>(ctx, &combos, ndirections, |&(_, k)| k);
        let seed = sens_directions(problem)?;
        let mut v = V::zeros(nparams, mu_ctx.clone());
        v.gather_batches(&seed, &lanes_dir);
        let e = match (with_out, problem.eqn.out()) {
            (true, Some(out)) => {
                let mut e = V::zeros(out.nout(), mu_ctx.clone());
                for b in 0..nbatch {
                    // a channel with no output has no integral term (see `channel_output`)
                    let with_output = |&(_, &(i, _)): &(usize, &(usize, usize))| i < out.nout();
                    for (c, &(i, _)) in combos.iter().enumerate().filter(with_output) {
                        e.get_batch_mut(b * combos.len() + c)
                            .fill_index(i, V::T::one());
                    }
                }
                e
            }
            _ => V::zeros(0, mu_ctx.clone()),
        };
        Ok(Self {
            nchannels,
            ndirections,
            lanes_lambda,
            lanes_dir,
            seed,
            v,
            e,
            ctx: mu_ctx,
        })
    }

    /// The number of adjoint channels `I` (the outputs of the loss).
    pub(crate) fn nchannels(&self) -> usize {
        self.nchannels
    }

    /// The number of sensitivity directions `K`.
    pub(crate) fn ndirections(&self) -> usize {
        self.ndirections
    }

    /// The context of a vector with one lane per (batch, output, direction).
    pub(crate) fn context(&self) -> &V::C {
        &self.ctx
    }

    /// The sensitivity directions, one lane per (batch, direction `k`).
    pub(crate) fn sens_directions(&self) -> &V {
        &self.seed
    }

    /// The direction `v_k` of each lane.
    pub(crate) fn directions(&self) -> &V {
        &self.v
    }

    /// A vector of zeros with one lane per (batch, output, direction).
    pub(crate) fn zeros(&self, n: usize) -> V {
        V::zeros(n, self.ctx.clone())
    }

    /// Copy `λ_i` of each lane out of `lambda` (one lane per (batch, output)) into `dst`.
    pub(crate) fn gather_lambda(&self, lambda: &V, dst: &mut V) {
        dst.gather_batches(lambda, &self.lanes_lambda);
    }

    /// Copy the entry `k` of each lane out of `sens` (one lane per (batch, direction)), for
    /// example the forward sensitivities `s_k`, into `dst` (as `Sens2Lanes::gather_sens`, with
    /// one direction per lane).
    pub(crate) fn gather_sens(&self, sens: &V, dst: &mut V) {
        dst.gather_batches(sens, &self.lanes_dir);
    }

    /// [Self::gather_lambda] into a new vector.
    pub(crate) fn lambda_lanes(&self, lambda: &V) -> V {
        let mut dst = self.zeros(lambda.len());
        self.gather_lambda(lambda, &mut dst);
        dst
    }

    /// [Self::gather_sens] into a new vector.
    pub(crate) fn sens_lanes(&self, sens: &V) -> V {
        let mut dst = self.zeros(sens.len());
        self.gather_sens(sens, &mut dst);
        dst
    }
}

/// `λ` and the forward sensitivities `s` in the lanes of `μ` (see [Adjoint2Context]).
struct Adjoint2Data<V: Vector> {
    /// `λ_i` of each lane
    lambda: V,
    /// the time derivative of `λ_i` of each lane, if it is known
    dlambda: Option<V>,
    /// `s_k` of each lane, at the time `s_t`
    s: V,
    s_t: Option<V::T>,
    /// changes each time `lambda` (or the equations) change, so that the cached forcing terms
    /// are calculated again
    version: u64,
}

type ForwardContext<'a, Eqn, Method> =
    Rc<RefCell<AdjointContext<'a, Eqn, <Method as OdeSolverMethod<'a, Eqn>>::State, Method>>>;

/// The state that the rhs, the output and the equations of [Adjoint2Equations] share: the
/// context of the forward solution (shared with the first-order adjoint equations), the lanes of
/// `μ`, and `λ` and `s` gathered into these lanes.
///
/// Only [Self::set_lambda], [Self::shift_lambda] and [Self::invalidate] change `λ` or the
/// equations, and each of them changes [Self::version], so a forcing term cached with
/// [Forcing::get_or_update] for `(t, version)` is never out of date.
struct Adjoint2Context<'a, Eqn, Method>
where
    Eqn: OdeEquations,
    Method: OdeSolverMethod<'a, Eqn>,
{
    eqn: &'a Eqn,
    forward: ForwardContext<'a, Eqn, Method>,
    lanes: Rc<Adjoint2Lanes<Eqn::V>>,
    /// the problem integrates its output (see [crate::AdjointEquations])
    with_out: bool,
    data: RefCell<Adjoint2Data<Eqn::V>>,
}

impl<'a, Eqn, Method> Adjoint2Context<'a, Eqn, Method>
where
    Eqn: OdeEquations,
    Method: OdeSolverMethod<'a, Eqn>,
{
    fn new(
        eqn: &'a Eqn,
        forward: ForwardContext<'a, Eqn, Method>,
        lanes: Rc<Adjoint2Lanes<Eqn::V>>,
        with_out: bool,
    ) -> Self {
        let nstates = eqn.rhs().nstates();
        let data = RefCell::new(Adjoint2Data {
            lambda: lanes.zeros(nstates),
            dlambda: None,
            s: lanes.zeros(nstates),
            s_t: None,
            version: 0,
        });
        Self {
            eqn,
            forward,
            lanes,
            with_out,
            data,
        }
    }

    /// A new context with its own clone of the forward context, and the same `λ`.
    fn clone_fresh(&self) -> Self {
        let forward = Rc::new(RefCell::new(self.forward.borrow().clone_fresh()));
        let ret = Self::new(self.eqn, forward, self.lanes.clone(), self.with_out);
        {
            let data = self.data.borrow();
            let mut new = ret.data.borrow_mut();
            new.lambda.copy_from(&data.lambda);
            new.dlambda = data.dlambda.clone();
            new.version = data.version;
        }
        ret
    }

    fn version(&self) -> u64 {
        self.data.borrow().version
    }

    /// Mark the cached forcing terms and the cached forward sensitivities as out of date, for
    /// example after a change of the parameters, or of the segment of the forward solution.
    fn invalidate(&self) {
        let mut data = self.data.borrow_mut();
        data.version += 1;
        data.s_t = None;
    }

    /// Gather `λ` (one lane per (batch, output)) and its time derivative into the lanes of `μ`.
    fn set_lambda(&self, lambda: &Eqn::V, dlambda: Option<&Eqn::V>) {
        let mut data = self.data.borrow_mut();
        let lanes = &self.lanes;
        lanes.gather_lambda(lambda, &mut data.lambda);
        data.dlambda = dlambda.map(|dlambda| {
            let mut dl = data
                .dlambda
                .take()
                .unwrap_or_else(|| lanes.zeros(dlambda.len()));
            lanes.gather_lambda(dlambda, &mut dl);
            dl
        });
        data.version += 1;
    }

    /// A copy of `λ` in the lanes of `μ`.
    fn lambda(&self) -> Eqn::V {
        self.data.borrow().lambda.clone()
    }

    /// Set `λ = lambda0 + c dλ` (in the lanes of `μ`), or `λ = lambda0` if `dλ` is not known.
    fn shift_lambda(&self, lambda0: &Eqn::V, c: Eqn::T) {
        let mut data = self.data.borrow_mut();
        let data = &mut *data;
        data.lambda.copy_from(lambda0);
        if let Some(dlambda) = data.dlambda.as_ref() {
            data.lambda.axpy(c, dlambda, Eqn::T::one());
        }
        data.version += 1;
    }

    /// Set the forward context to `t` and call `f` with the forward state `x`.
    fn with_forward_state<R>(&self, t: Eqn::T, f: impl FnOnce(&Eqn::V) -> R) -> R {
        let mut forward = self.forward.borrow_mut();
        forward.set_state(t);
        f(forward.state())
    }

    /// Set the forward context to `t`, gather `s_k` into the lanes of `μ` (once for each `t`),
    /// and call `f` with the forward state `x` and the gathered `λ` and `s`.
    fn with_state<R>(&self, t: Eqn::T, f: impl FnOnce(&Eqn::V, &Eqn::V, &Eqn::V) -> R) -> R {
        let mut forward = self.forward.borrow_mut();
        forward.set_state(t);
        let mut data = self.data.borrow_mut();
        if data.s_t != Some(t) {
            self.lanes.gather_sens(forward.sens_at_state(), &mut data.s);
            data.s_t = Some(t);
        }
        f(forward.state(), &data.lambda, &data.s)
    }
}

/// A term that does not depend on `μ`, cached for one key (a time and a
/// [Adjoint2Context::version]).
struct Forcing<V: Vector> {
    value: RefCell<V>,
    key: Cell<Option<(V::T, u64)>>,
}

impl<V: Vector> Forcing<V> {
    fn new(value: V) -> Self {
        Self {
            value: RefCell::new(value),
            key: Cell::new(None),
        }
    }

    /// The value for `key`: calculated with `compute` if the cached value is for another key.
    fn get_or_update(&self, key: (V::T, u64), compute: impl FnOnce(&mut V)) -> Ref<'_, V> {
        if self.key.get() != Some(key) {
            compute(&mut self.value.borrow_mut());
            self.key.set(Some(key));
        }
        self.value.borrow()
    }
}

/// Right-hand side of the second-order adjoint equations, for every lane at once:
///
/// ```text
/// -f_y^T μ - (f_yy[s_k] + f_yp[v_k])^T λ_i - ((g_i)_yy[s_k] + (g_i)_yp[v_k])^T
/// ```
///
/// The last term is only for a problem that integrates its output. The forward state `y` and
/// sensitivities `s_k` are from the checkpoints. The rhs is linear in `μ`, and its Jacobian is
/// the Jacobian of the first-order adjoint equations on each lane. The other terms do not depend
/// on `μ`, so they are calculated only once for each time and `λ`.
pub struct Adjoint2Rhs<'a, Eqn, Method>
where
    Eqn: OdeEquations,
    Method: OdeSolverMethod<'a, Eqn>,
{
    context: Rc<Adjoint2Context<'a, Eqn, Method>>,
    forcing: Forcing<Eqn::V>,
    tmp: RefCell<Eqn::V>,
}

impl<'a, Eqn, Method> Op for Adjoint2Rhs<'a, Eqn, Method>
where
    Eqn: OdeEquations,
    Method: OdeSolverMethod<'a, Eqn>,
{
    type T = Eqn::T;
    type V = Eqn::V;
    type M = Eqn::M;
    type C = Eqn::C;

    fn nstates(&self) -> usize {
        self.context.eqn.rhs().nstates()
    }
    fn nout(&self) -> usize {
        self.context.eqn.rhs().nstates()
    }
    fn nparams(&self) -> usize {
        self.context.eqn.rhs().nparams()
    }
    fn context(&self) -> &Self::C {
        self.context.eqn.context()
    }
}

impl<'a, Eqn, Method> NonLinearOp for Adjoint2Rhs<'a, Eqn, Method>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Method: OdeSolverMethod<'a, Eqn>,
{
    fn call_inplace(&self, mu: &Self::V, t: Self::T, y: &mut Self::V) {
        let ctx = &*self.context;
        let (eqn, lanes) = (ctx.eqn, &*ctx.lanes);
        let rhs = eqn.rhs();
        let key = (t, ctx.version());
        ctx.with_state(t, |x, lambda, s| {
            let forcing = self.forcing.get_or_update(key, |forcing| {
                // -(f_yy[s] + f_yp[v])^T λ
                rhs.hess_transpose_mul_inplace(x, t, lambda, s, &lanes.v, forcing);
                // -((g_i)_yy[s] + (g_i)_yp[v])^T, with no output function g = y and this is zero
                if let (true, Some(out)) = (ctx.with_out, eqn.out()) {
                    let mut tmp = self.tmp.borrow_mut();
                    out.hess_transpose_mul_inplace(x, t, &lanes.e, s, &lanes.v, &mut tmp);
                    *forcing += &*tmp;
                }
            });
            // -f_y^T μ
            rhs.jac_transpose_mul_inplace(x, t, mu, y);
            *y += &*forcing;
        });
    }
}

impl<'a, Eqn, Method> NonLinearOpJacobian for Adjoint2Rhs<'a, Eqn, Method>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Method: OdeSolverMethod<'a, Eqn>,
{
    // J = -f^T_y(y, t), as for the first-order adjoint equations
    fn jac_mul_inplace(&self, _x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let rhs = self.context.eqn.rhs();
        self.context
            .with_forward_state(t, |x| rhs.jac_transpose_mul_inplace(x, t, v, y));
    }
    fn jacobian_inplace(&self, _x: &Self::V, t: Self::T, y: &mut Self::M) {
        let rhs = self.context.eqn.rhs();
        self.context
            .with_forward_state(t, |x| rhs.adjoint_inplace(x, t, y));
    }
    fn jacobian_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.context.eqn.rhs().adjoint_sparsity()
    }
}

/// Output (quadrature) of the second-order adjoint equations, for every lane at once:
///
/// ```text
/// -f_p^T μ - (f_py[s_k] + f_pp[v_k])^T λ_i - ((g_i)_py[s_k] + (g_i)_pp[v_k])^T
/// ```
///
/// The last term is only for a problem that integrates its output. Its integral is the
/// Hessian-vector product `H_i v_k` (see [Adjoint2Equations]).
pub struct Adjoint2Out<'a, Eqn, Method>
where
    Eqn: OdeEquations,
    Method: OdeSolverMethod<'a, Eqn>,
{
    context: Rc<Adjoint2Context<'a, Eqn, Method>>,
    forcing: Forcing<Eqn::V>,
    tmp: RefCell<Eqn::V>,
}

impl<'a, Eqn, Method> Op for Adjoint2Out<'a, Eqn, Method>
where
    Eqn: OdeEquations,
    Method: OdeSolverMethod<'a, Eqn>,
{
    type T = Eqn::T;
    type V = Eqn::V;
    type M = Eqn::M;
    type C = Eqn::C;

    fn nstates(&self) -> usize {
        self.context.eqn.rhs().nstates()
    }
    fn nout(&self) -> usize {
        self.context.eqn.rhs().nparams()
    }
    fn nparams(&self) -> usize {
        self.context.eqn.rhs().nparams()
    }
    fn context(&self) -> &Self::C {
        self.context.eqn.context()
    }
}

impl<'a, Eqn, Method> NonLinearOp for Adjoint2Out<'a, Eqn, Method>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Method: OdeSolverMethod<'a, Eqn>,
{
    fn call_inplace(&self, mu: &Self::V, t: Self::T, y: &mut Self::V) {
        let ctx = &*self.context;
        let (eqn, lanes) = (ctx.eqn, &*ctx.lanes);
        let rhs = eqn.rhs();
        let key = (t, ctx.version());
        ctx.with_state(t, |x, lambda, s| {
            let forcing = self.forcing.get_or_update(key, |forcing| {
                // -(f_py[s] + f_pp[v])^T λ
                rhs.sens_hess_transpose_mul_inplace(x, t, lambda, s, &lanes.v, forcing);
                // -((g_i)_py[s] + (g_i)_pp[v])^T
                if let (true, Some(out)) = (ctx.with_out, eqn.out()) {
                    let mut tmp = self.tmp.borrow_mut();
                    out.sens_hess_transpose_mul_inplace(x, t, &lanes.e, s, &lanes.v, &mut tmp);
                    *forcing += &*tmp;
                }
            });
            // -f_p^T μ
            rhs.sens_transpose_mul_inplace(x, t, mu, y);
            *y += &*forcing;
        });
    }
}

/// Second-order adjoint equations (forward-over-adjoint), for Hessian-vector products of a loss.
///
/// For the sensitivity directions `v_1 .. v_K` (the directions of
/// [`OdeSolverProblem::sens_seed`], or the unit vectors of the parameters with no seed), and for
/// each output `i` of the loss, these equations calculate `μ_ik` backwards in time:
///
/// ```text
/// M^T μ_ik' = -f_y^T μ_ik - (f_yy[s_k] + f_yp[v_k])^T λ_i - ((g_i)_yy[s_k] + (g_i)_yp[v_k])^T
/// μ_ik(T) = 0
/// dq_ik'   = -f_p^T μ_ik - (f_py[s_k] + f_pp[v_k])^T λ_i - ((g_i)_py[s_k] + (g_i)_pp[v_k])^T
/// ```
///
/// where `λ_i` is the first-order adjoint of [crate::AdjointEquations], `s_k = dy/dp v_k` are the
/// forward sensitivities (from the checkpoints of
/// [crate::SensitivitiesOdeSolverMethod::solve_with_sens_checkpointing]), and the `g` terms are
/// only for a problem that integrates its output. The output `dq_ik` gives `H_i v_k` (see
/// [crate::Adjoint2OdeSolverMethod]).
///
/// A solver solves these equations as its second augmented equations (see
/// [`AugmentedOdeEquations2`]), with [`crate::AdjointEquations`] as its first. Both use one
/// [AdjointContext]. The state holds one channel per (output, direction): channel `(i, k)` of
/// batch `b` is in lane `b * I * K + i * K + k`.
///
/// `μ` and `dq` are not in the error control of the solver. The mass matrix must not depend on
/// the parameters or on time.
pub struct Adjoint2Equations<'a, Eqn, Method>
where
    Eqn: OdeEquations,
    Method: OdeSolverMethod<'a, Eqn>,
{
    context: Rc<Adjoint2Context<'a, Eqn, Method>>,
    rhs: Adjoint2Rhs<'a, Eqn, Method>,
    out: Adjoint2Out<'a, Eqn, Method>,
    mass: Option<AdjointMass<'a, Eqn>>,
    init: AdjointInit<'a, Eqn, Method>,
}

impl<'a, Eqn, Method> Adjoint2Equations<'a, Eqn, Method>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Method: OdeSolverMethod<'a, Eqn>,
{
    /// The second-order adjoint equations of `problem`, with the context of its first-order
    /// adjoint equations. `with_out` is as for [crate::AdjointEquations] (the problem integrates
    /// its output).
    pub(crate) fn new(
        problem: &'a OdeSolverProblem<Eqn>,
        forward: ForwardContext<'a, Eqn, Method>,
        with_out: bool,
    ) -> Result<Self, DiffsolError> {
        let nchannels = forward.borrow().max_index();
        let lanes = Rc::new(Adjoint2Lanes::new(problem, nchannels, with_out)?);
        let context = Adjoint2Context::new(&problem.eqn, forward, lanes, with_out);
        Ok(Self::with_context(Rc::new(context)))
    }

    fn with_context(context: Rc<Adjoint2Context<'a, Eqn, Method>>) -> Self {
        let eqn = context.eqn;
        let zeros = |n| RefCell::new(context.lanes.zeros(n));
        let (nstates, nparams) = (eqn.rhs().nstates(), eqn.rhs().nparams());
        let rhs = Adjoint2Rhs {
            context: context.clone(),
            forcing: Forcing::new(context.lanes.zeros(nstates)),
            tmp: zeros(nstates),
        };
        let out = Adjoint2Out {
            context: context.clone(),
            forcing: Forcing::new(context.lanes.zeros(nparams)),
            tmp: zeros(nparams),
        };
        Self {
            init: AdjointInit::new(eqn, context.forward.clone(), context.with_out),
            mass: eqn.mass().map(|_| AdjointMass::new(eqn)),
            context,
            rhs,
            out,
        }
    }

    /// Mark the cached values of the forward solution as out of date. Call this after the
    /// first-order adjoint equations pop a segment of the forward solution: at a reset, the
    /// earlier segment ends at the same time, but with a different state and sensitivities.
    pub(crate) fn forward_segment_changed(&self) {
        self.context.invalidate();
    }

    /// The lanes of the equations and their directions.
    pub(crate) fn lanes(&self) -> &Adjoint2Lanes<Eqn::V> {
        &self.context.lanes
    }

    /// The forward equations.
    pub fn eqn(&self) -> &'a Eqn {
        self.context.eqn
    }

    /// Add the initial-condition term of `H v` to `sg2`:
    ///
    /// ```text
    /// dq_ik += y0_p^T M^T μ_ik + y0_pp[v_k]^T M^T λ_i
    /// ```
    ///
    /// `lambda` has one lane per (batch, output), `mu` and `sg2` one lane per (batch, output,
    /// direction).
    pub fn correct_sg2_for_init(&self, t: Eqn::T, lambda: &Eqn::V, mu: &Eqn::V, sg2: &mut Eqn::V) {
        let (eqn, lanes) = (self.context.eqn, &*self.context.lanes);
        let nstates = eqn.rhs().nstates();
        let nparams = eqn.rhs().nparams();
        let init = eqn.init();
        let mut tmp_p = lanes.zeros(nparams);
        let mut mt = lanes.zeros(nstates);
        let mut lambda_g = lanes.zeros(nstates);
        lanes.gather_lambda(lambda, &mut lambda_g);
        // the sign rule: the adjoint methods return the negative transpose
        let mass_t = |x: &Eqn::V, y: &mut Eqn::V| match eqn.mass() {
            Some(mass) => mass.call_transpose_inplace(x, t, y),
            None => y.copy_from(x),
        };
        mass_t(mu, &mut mt);
        init.sens_transpose_mul_inplace(t, &mt, &mut tmp_p);
        sg2.sub_assign(&tmp_p);
        mass_t(&lambda_g, &mut mt);
        init.sens_hess_transpose_mul_inplace(t, &mt, &lanes.v, &mut tmp_p);
        sg2.sub_assign(&tmp_p);
    }
}

impl<'a, Eqn, Method> Clone for Adjoint2Equations<'a, Eqn, Method>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Method: OdeSolverMethod<'a, Eqn>,
{
    /// A clone with its own forward context (as [crate::AdjointEquations::clone]) and the same
    /// `λ`.
    fn clone(&self) -> Self {
        Self::with_context(Rc::new(self.context.clone_fresh()))
    }
}

impl<'a, Eqn, Method> std::fmt::Debug for Adjoint2Equations<'a, Eqn, Method>
where
    Eqn: OdeEquations,
    Method: OdeSolverMethod<'a, Eqn>,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Adjoint2Equations").finish()
    }
}

impl<'a, Eqn, Method> Op for Adjoint2Equations<'a, Eqn, Method>
where
    Eqn: OdeEquations,
    Method: OdeSolverMethod<'a, Eqn>,
{
    type T = Eqn::T;
    type V = Eqn::V;
    type M = Eqn::M;
    type C = Eqn::C;

    fn nstates(&self) -> usize {
        self.context.eqn.rhs().nstates()
    }
    fn nout(&self) -> usize {
        self.context.eqn.rhs().nparams()
    }
    fn nparams(&self) -> usize {
        self.context.eqn.rhs().nparams()
    }
    fn context(&self) -> &Self::C {
        self.context.eqn.context()
    }
}

impl<'a, 'b, Eqn, Method> OdeEquationsRef<'a> for Adjoint2Equations<'b, Eqn, Method>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Method: OdeSolverMethod<'b, Eqn>,
{
    type Rhs = &'a Adjoint2Rhs<'b, Eqn, Method>;
    type Mass = &'a AdjointMass<'b, Eqn>;
    type Root = <Eqn as OdeEquationsRef<'a>>::Root;
    type Init = &'a AdjointInit<'b, Eqn, Method>;
    type Out = &'a Adjoint2Out<'b, Eqn, Method>;
    type Reset = <Eqn as OdeEquationsRef<'a>>::Reset;
}

impl<'a, Eqn, Method> OdeEquations for Adjoint2Equations<'a, Eqn, Method>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Method: OdeSolverMethod<'a, Eqn>,
{
    fn rhs(&self) -> &Adjoint2Rhs<'a, Eqn, Method> {
        &self.rhs
    }
    fn mass(&self) -> Option<&AdjointMass<'a, Eqn>> {
        self.mass.as_ref()
    }
    fn root(&self) -> Option<<Eqn as OdeEquationsRef<'_>>::Root> {
        None
    }
    fn init(&self) -> &AdjointInit<'a, Eqn, Method> {
        &self.init
    }
    fn out(&self) -> Option<&Adjoint2Out<'a, Eqn, Method>> {
        Some(&self.out)
    }
    fn set_params(&mut self, p: &Self::V) {
        // the equations are a shared reference, as in the first-order adjoint equations
        let mut eqn = self.context.eqn;
        eqn.set_params(p);
        self.context.invalidate();
    }
    fn set_model_index(&mut self, m: usize) {
        let mut eqn = self.context.eqn;
        eqn.set_model_index(m);
        self.context.invalidate();
    }
    fn get_params(&self, p: &mut Self::V) {
        self.context.eqn.get_params(p);
    }
}

impl<'a, Eqn, Method> AugmentedOdeEquations<Eqn> for Adjoint2Equations<'a, Eqn, Method>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Method: OdeSolverMethod<'a, Eqn>,
{
    fn include_in_error_control(&self) -> bool {
        false
    }
    fn include_out_in_error_control(&self) -> bool {
        false
    }
    fn rtol(&self) -> Option<Eqn::T> {
        None
    }
    fn atol(&self) -> Option<&Eqn::V> {
        None
    }
    fn out_atol(&self) -> Option<&Eqn::V> {
        None
    }
    fn out_rtol(&self) -> Option<Eqn::T> {
        None
    }
    fn max_index(&self) -> usize {
        self.context.lanes.nchannels() * self.context.lanes.ndirections()
    }
    fn aug_context(&self) -> &Eqn::C {
        self.context.lanes.context()
    }
    fn update_rhs_out_state(&mut self, _y: &Eqn::V, _dy: &Eqn::V, _t: Eqn::T) {}
    fn integrate_main_eqn(&self) -> bool {
        false
    }

    /// The forward state and sensitivities are from the checkpoints at `t + c`, and `λ` moves
    /// along its time derivative (set with [AugmentedOdeEquations2::update_aug_state]), because
    /// the rhs depends on it. As for [crate::AdjointEquations], the difference stays in the
    /// active segment of the checkpoints.
    fn rhs_total_time_derivative(
        &mut self,
        _y: &Eqn::V,
        _dy: &Eqn::V,
        x: &Eqn::V,
        t: Eqn::T,
        h: Eqn::T,
        w: &mut Eqn::V,
        r: &mut Eqn::V,
    ) {
        // the forward solution is only known in the active segment of the checkpoints
        let e = self.context.forward.borrow().time_derivative_step(t, h);
        let lambda = self.context.lambda();
        one_sided_time_derivative_with_step(e, w, r, |c, out| {
            self.context.shift_lambda(&lambda, c);
            self.rhs.call_inplace(x, t + c, out);
        });
        // the last call is at c = 0, so λ is as it was
    }
}

impl<'a, Eqn, Method> AugmentedOdeEquations2<Eqn> for Adjoint2Equations<'a, Eqn, Method>
where
    Eqn: OdeEquationsImplicitSecondOrderAdjoint,
    Method: OdeSolverMethod<'a, Eqn>,
{
    fn update_aug_state(&mut self, s: &Eqn::V, ds: Option<&Eqn::V>) {
        self.context.set_lambda(s, ds);
    }
}
