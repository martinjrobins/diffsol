//! The values at a root event of the forward solve. The corrections at a reset (`*_reset.rs`) and
//! at a stop (`*_stop.rs`) both use them.

use crate::{
    error::DiffsolError,
    ode_equations::adjoint2_equations::Adjoint2Lanes,
    ode_equations::sens2_equations::{
        hess_with_time_mul, hess_with_time_transpose_mul, sens_hess_with_time_transpose_mul,
        Sens2Lanes,
    },
    ode_equations::sens_equations::ParamTerm,
    ode_solver::adjoint::AdjointMassProjection,
    ode_solver_error, scale, AugmentedOdeEquationsImplicit, Context, LinearSolver, Matrix,
    NonLinearOpHessian, NonLinearOpHessianAdjoint, NonLinearOpJacobian, NonLinearOpSens,
    NonLinearOpSensHessianAdjoint, OdeEquations, OdeEquationsImplicit, OdeEquationsImplicitHessian,
    OdeEquationsImplicitSecondOrderAdjoint, OdeSolverProblem, Op, Scalar, SensEquations, StateRef,
    StateRefMut, Vector, VectorView,
};
use num_traits::{FromPrimitive, One, Signed};

/// The time derivative `F_y f + F_t` of the operator `F(y, t)` along the flow, at the state `y`
/// with time derivative `f`.
pub(crate) fn flow_derivative<V, O>(op: &O, t: V::T, y: &V, f: &V) -> V
where
    V: Vector,
    O: NonLinearOpJacobian<V = V, T = V::T, C = V::C>,
{
    let mut ret = op.time_partial(y, t);
    let mut tmp = V::zeros(op.nout(), y.context().clone());
    op.jac_mul_inplace(y, t, f, &mut tmp);
    ret += &tmp;
    ret
}

/// The derivative of root `root_idx` along the flow, `d = r_y f + r_t`, at the state `y` with
/// time derivative `f`, one value per batch. The event corrections at a reset or a terminal root
/// divide by it. `what` names the correction for the errors.
///
/// # Errors
/// Returns an error if `root_idx` is not an output of `root_op`, or if `d` is zero in a batch.
pub(crate) fn root_flow_denominator<V, R>(
    root_op: &R,
    root_idx: usize,
    t: V::T,
    y: &V,
    f: &V,
    what: &str,
) -> Result<V, DiffsolError>
where
    V: Vector,
    R: NonLinearOpJacobian<V = V, T = V::T, C = V::C>,
{
    let nroots = root_op.nout();
    if root_idx >= nroots {
        return Err(ode_solver_error!(
            Other,
            format!("root index {root_idx} out of bounds for root function with {nroots} outputs")
        ));
    }
    let root_flow = flow_derivative(root_op, t, y, f);
    let mut d = V::zeros(1, y.context().clone());
    d.for_each_batch([&root_flow], |d, [rflow], _| d[0] = rflow[root_idx]);
    let denom_tol = V::T::from_f64(100.0).unwrap() * V::T::EPSILON;
    for b in 0..d.context().nbatch() {
        if d.get_batch(b).get_index(0).abs() <= denom_tol {
            return Err(ode_solver_error!(
                Other,
                format!("{what} undefined: active root derivative along flow is zero")
            ));
        }
    }
    Ok(d)
}

/// The derivative of the time of root `root_idx` with respect to the parameters, one value per
/// sensitivity lane: `τ_p = -[r_y s + r_p e]_k / d`, with `s` the sensitivities (one lane per
/// batch and direction), `e` the directions (`seed`, or the unit vectors if there is no seed) and
/// `d` from [root_flow_denominator].
pub(crate) fn root_time_sens<M, R>(
    root_op: &R,
    root_idx: usize,
    t: M::T,
    y: &M::V,
    s: &M::V,
    seed: Option<&M::V>,
    d: &M::V,
) -> M::V
where
    M: Matrix,
    R: NonLinearOpJacobian<M = M, V = M::V, T = M::T, C = M::C>
        + NonLinearOpSens<M = M, V = M::V, T = M::T, C = M::C>,
{
    let aug_ctx = s.context().clone();
    let mut root_s = M::V::zeros(root_op.nout(), aug_ctx.clone());
    root_op.jac_mul_inplace(y, t, s, &mut root_s);
    let mut root_p = ParamTerm::<M>::new(root_op, seed);
    root_p.update(root_op, y, t);
    root_p.add_to(&mut root_s);
    let mut tau_p = M::V::zeros(1, aug_ctx);
    tau_p.for_each_batch([&root_s, d], |tau, [rs, d], _| {
        tau[0] = -rs[root_idx] / d[0];
    });
    tau_p
}

/// The value of the integrated output for adjoint channel `i`: entry `i` of the output `u`, or 0
/// if the output has no entry `i`. There can be more channels than outputs (the losses of the
/// data), and the adjoint equations then have no integral term for the other channels.
pub(crate) fn channel_output<T: Scalar>(u: &[T], i: usize) -> T {
    u.get(i).copied().unwrap_or_else(T::zero)
}

/// The dot product of two lanes.
pub(crate) fn dot<T: Scalar>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).fold(T::zero(), |acc, (a, b)| acc + *a * *b)
}

/// The [AdjointMassProjection] at the adjoint state `s` and time `t`, factorised with the
/// adjoint mass matrix `mass` (from `adjoint_eqn`) and the Jacobian of the adjoint rhs.
/// `nparams` is the number of parameters of the forward equations.
pub(crate) fn adjoint_projection<LS, Eqn, AugEqn>(
    mass: Option<&Eqn::M>,
    adjoint_eqn: &AugEqn,
    s: &Eqn::V,
    t: Eqn::T,
    nparams: usize,
) -> Result<AdjointMassProjection<Eqn::M, LS>, DiffsolError>
where
    Eqn: OdeEquationsImplicit,
    AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
    LS: LinearSolver<Eqn::M>,
{
    AdjointMassProjection::new_updated(mass, || Ok(adjoint_eqn.rhs().jacobian(s, t)), nparams)
}

/// The consistent time derivatives at the forward state `fwd` (with its sensitivities `s`):
/// `(ṡ, ÿ)`, where `ṡ` is the rhs of the sensitivity equations (with the mass solve, and the
/// consistent algebraic part for a DAE, see [StateRefMut::set_consistent_augmented]) and `ÿ`
/// is the second time derivative of the state (see [StateRefMut::second_time_derivative]).
/// `sens_eqn` are the sensitivity equations of `problem`. `y`, `dy` and `s` of `fwd` must be
/// consistent; they do not change.
pub(crate) fn consistent_sens_rates<LS, Eqn>(
    problem: &OdeSolverProblem<Eqn>,
    sens_eqn: &mut SensEquations<'_, Eqn>,
    fwd: &StateRef<'_, Eqn::V>,
) -> Result<(Eqn::V, Eqn::V), DiffsolError>
where
    Eqn: OdeEquationsImplicitHessian,
    LS: LinearSolver<Eqn::M>,
{
    let s_ctx = fwd.s.context().clone();
    let empty = || Eqn::V::zeros(0, s_ctx.clone());
    let nsg = sens_eqn.out().map(|o| o.nout()).unwrap_or(0);
    let (mut y, mut dy, mut s) = (fwd.y.clone(), fwd.dy.clone(), fwd.s.clone());
    let mut ds = Eqn::V::zeros(s.len(), s_ctx.clone());
    let mut sg = Eqn::V::zeros(nsg, s_ctx.clone());
    let mut dsg = Eqn::V::zeros(nsg, s_ctx.clone());
    let (mut g, mut dg, mut s2, mut ds2, mut sg2, mut dsg2) =
        (empty(), empty(), empty(), empty(), empty(), empty());
    let (mut t, mut h) = (fwd.t, fwd.h);
    let mut state = StateRefMut {
        y: &mut y,
        dy: &mut dy,
        g: &mut g,
        dg: &mut dg,
        s: &mut s,
        ds: &mut ds,
        sg: &mut sg,
        dsg: &mut dsg,
        s2: &mut s2,
        ds2: &mut ds2,
        sg2: &mut sg2,
        dsg2: &mut dsg2,
        t: &mut t,
        h: &mut h,
    };
    state.set_consistent_augmented::<LS, _, _>(problem, sens_eqn)?;
    let mut ydd = Eqn::V::zeros(fwd.y.len(), fwd.y.context().clone());
    state.second_time_derivative::<LS, _>(problem, &mut ydd)?;
    Ok((ds, ydd))
}

/// The second derivative of the time `τ(p)` of a root, on the pair lanes of [Sens2Lanes]. The
/// second-order corrections at a reset and at a stop both use it.
pub(crate) struct Sens2Event<V: Vector> {
    /// the state parts `s_k + f τ_k` and `s_l + f τ_l` of the directions with time `ξ_k`, `ξ_l`
    pub(crate) y1: V,
    pub(crate) y2: V,
    /// `τ_k`, `τ_l` and `τ_k τ_l`
    pub(crate) tau1: V,
    pub(crate) tau2: V,
    pub(crate) tau12: V,
    /// `X_kl = w_kl + ṡ_k τ_l + ṡ_l τ_k + ÿ τ_k τ_l`
    pub(crate) x: V,
    /// `τ_kl = -(r_y X_kl + D̃²r[ξ_k, ξ_l]) / d`
    pub(crate) tau_kl: V,
}

impl<V: Vector> Sens2Event<V> {
    /// The event of root `root_idx` at time `t` and the state `y`, with `f = ẏ` and `ÿ`, the
    /// sensitivities `s`, `ṡ` (one lane per (batch, direction)) and `w` (one lane per (batch,
    /// pair)), and `τ_k` and `d` of the first-order correction.
    pub(crate) fn new<R>(
        root_op: &R,
        lanes: &Sens2Lanes<V>,
        root_idx: usize,
        t: V::T,
        (y, f, ydd): (&V, &V, &V),
        (s, ds, w): (&V, &V, &V),
        (tau, d): (&V, &V),
    ) -> Self
    where
        R: NonLinearOpHessian<V = V, T = V::T, C = V::C>,
    {
        let one = V::T::one();
        let nstates = y.len();
        let mut y_dir = s.clone();
        y_dir.batched_axpy(tau, f, one);
        let gather = |src: &V, len: usize| {
            let (mut a, mut b) = (lanes.zeros(len), lanes.zeros(len));
            lanes.gather_sens(src, &mut a, &mut b);
            (a, b)
        };
        let (y1, y2) = gather(&y_dir, nstates);
        let (ds1, ds2) = gather(ds, nstates);
        let (tau1, tau2) = gather(tau, 1);
        let mut tau12 = lanes.zeros(1);
        tau12.for_each_batch([&tau1, &tau2], |o, [a, b], _| o[0] = a[0] * b[0]);

        let mut x = w.clone();
        x.batched_axpy(&tau2, &ds1, one);
        x.batched_axpy(&tau1, &ds2, one);
        x.batched_axpy(&tau12, ydd, one);

        let (v1, v2) = lanes.directions();
        let nroots = root_op.nout();
        let mut root_x = lanes.zeros(nroots);
        let mut d2 = lanes.zeros(nroots);
        root_op.jac_mul_inplace(y, t, &x, &mut root_x);
        hess_with_time_mul(root_op, y, t, (&y1, v1, &tau1), (&y2, v2, &tau2), &mut d2);
        root_x += &d2;
        let mut tau_kl = lanes.zeros(1);
        tau_kl.for_each_batch([&root_x, d], |o, [rx, d], _| {
            o[0] = -rx[root_idx] / d[0];
        });
        Self {
            y1,
            y2,
            tau1,
            tau2,
            tau12,
            x,
            tau_kl,
        }
    }
}

/// The derivative along the direction with time `dir = (u, v, a)` of the adjoint products
/// `(-F_y^T b, -F_p^T b)` of an operator `F`, where `b` changes by `db`:
/// `-(F_y^T db + Ĥ_F[dir]^T b)` and its parameter part. The directions, `b` and `db` have the same
/// lanes.
pub(crate) fn transpose_derivative<V, O>(
    op: &O,
    (t, y): (V::T, &V),
    dir: (&V, &V, &V),
    (b, db): (&V, &V),
) -> (V, V)
where
    V: Vector,
    O: NonLinearOpHessianAdjoint<V = V, T = V::T, C = V::C>
        + NonLinearOpSensHessianAdjoint<V = V, T = V::T, C = V::C>,
{
    let ctx = b.context();
    let mut w = V::zeros(y.len(), ctx.clone());
    let mut tmp = V::zeros(y.len(), ctx.clone());
    op.jac_transpose_mul_inplace(y, t, db, &mut w);
    hess_with_time_transpose_mul(op, y, t, b, dir, &mut tmp);
    w += &tmp;
    let mut dq = V::zeros(op.nparams(), ctx.clone());
    let mut tmp = V::zeros(op.nparams(), ctx.clone());
    op.sens_transpose_mul_inplace(y, t, db, &mut dq);
    sens_hess_with_time_transpose_mul(op, y, t, b, dir, &mut tmp);
    dq += &tmp;
    (w, dq)
}

/// `f` (one lane per batch) in the lanes of `ctx`.
pub(crate) fn broadcast<V: Vector>(f: &V, ctx: &V::C) -> V {
    let mut ret = V::zeros(f.len(), ctx.clone());
    ret.for_each_batch([f], |dst, [f], _| dst.copy_from_slice(f));
    ret
}

/// The derivatives along `v_k` of the time `τ(p)` of a root and of the forward solution at it
/// (before a reset, or at a stop). All the vectors except `d` are in the lanes of `μ`.
pub(crate) struct RootEvent2<V: Vector> {
    /// `d = r_y f + r_t`, one value per batch
    pub(crate) d: V,
    /// `τ_k = -(r_y s_k + r_p v_k) / d`
    pub(crate) tau: V,
    /// the state part `s_k + f τ_k` of the direction with time `ξ_k = (s_k + f τ_k, v_k, τ_k)`
    pub(crate) xi: V,
    /// `D_k f = ṡ_k + ÿ τ_k`
    pub(crate) df: V,
    /// the parts `f` and 1 of the direction `φ = (f, 0, 1)`
    pub(crate) phi_f: V,
    pub(crate) phi_t: V,
}

impl<V: Vector> RootEvent2<V> {
    /// The event of root `root_idx` at the forward state `fwd` (with its sensitivities). `what`
    /// names the correction for the errors.
    pub(crate) fn new<LS, Eqn>(
        problem: &OdeSolverProblem<Eqn>,
        sens_eqn: &mut SensEquations<'_, Eqn>,
        lanes: &Adjoint2Lanes<V>,
        root_idx: usize,
        fwd: &StateRef<'_, V>,
        what: &str,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquationsImplicitSecondOrderAdjoint<V = V, T = V::T, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        let root = problem.eqn.root().ok_or_else(|| {
            ode_solver_error!(Other, "No root operator configured for this problem")
        })?;
        let (t, y, f, s) = (fwd.t, fwd.y, fwd.dy, fwd.s);
        let one = V::T::one();
        let d = root_flow_denominator(&root, root_idx, t, y, f, what)?;
        // the consistent ṡ (f_y s + f_p v with no mass matrix) and ÿ (f_y f + f_t)
        let (sdot, ydd) = consistent_sens_rates::<LS, _>(problem, sens_eqn, fwd)?;
        let seed = Some(lanes.sens_directions());
        let tau_dir = root_time_sens::<Eqn::M, _>(&root, root_idx, t, y, s, seed, &d);

        let tau = lanes.sens_lanes(&tau_dir);
        let mut xi = lanes.sens_lanes(s);
        xi.batched_axpy(&tau, f, one);
        let mut df = lanes.sens_lanes(&sdot);
        df.batched_axpy(&tau, &ydd, one);
        let phi_f = broadcast(f, lanes.context());
        let phi_t = V::from_element(1, one, lanes.context().clone());
        Ok(Self {
            d,
            tau,
            xi,
            df,
            phi_f,
            phi_t,
        })
    }

    /// The derivative along `ξ_k` of the time derivative `F_y f + F_t` of an operator `F`:
    /// `D̃²F[ξ_k, φ] + F_y D_k f`. `v` holds the directions `v_k`.
    pub(crate) fn flow_derivative<O>(&self, op: &O, (t, y, v): (V::T, &V, &V)) -> V
    where
        O: NonLinearOpHessian<V = V, T = V::T, C = V::C>,
    {
        let ctx = v.context();
        let mut ret = V::zeros(op.nout(), ctx.clone());
        let mut tmp = V::zeros(op.nout(), ctx.clone());
        let zero_p = V::zeros(v.len(), ctx.clone());
        let phi_dir = (&self.phi_f, &zero_p, &self.phi_t);
        hess_with_time_mul(op, y, t, (&self.xi, v, &self.tau), phi_dir, &mut ret);
        op.jac_mul_inplace(y, t, &self.df, &mut tmp);
        ret += &tmp;
        ret
    }

    /// Add the terms of the root and of the time shift back to the fixed time `τ` to the jumps
    /// `w` of `Mᵀμ` and `dq` of `sg2`:
    ///
    /// ```text
    /// w  += -Ĥ_r[ξ_k]^T e α - r_y^T e D_k α - Mᵀλ̇ τ_k
    /// dq += -Ĥᵖ_r[ξ_k]^T e α - r_p^T e D_k α - q̇ τ_k
    /// ```
    ///
    /// `alpha` and `dalpha` are root basis vectors, and `ldot = Mᵀλ̇` and `qdot` are from
    /// [first_order_adjoint_rhs], all in the lanes of `μ`.
    pub(crate) fn add_root_terms<R>(
        &self,
        root: &R,
        (t, y, v): (V::T, &V, &V),
        (alpha, dalpha): (&V, &V),
        (ldot, qdot): (&V, &V),
        (w, dq): (&mut V, &mut V),
    ) where
        R: NonLinearOpHessianAdjoint<V = V, T = V::T, C = V::C>
            + NonLinearOpSensHessianAdjoint<V = V, T = V::T, C = V::C>,
    {
        let one = V::T::one();
        let xi_dir = (&self.xi, v, &self.tau);
        let (root_w, root_dq) = transpose_derivative(root, (t, y), xi_dir, (alpha, dalpha));
        *w += &root_w;
        *dq += &root_dq;
        let mut neg_tau = self.tau.clone();
        neg_tau.mul_assign(scale(-one));
        w.batched_axpy(&neg_tau, ldot, one);
        dq.batched_axpy(&neg_tau, qdot, one);
    }
}
