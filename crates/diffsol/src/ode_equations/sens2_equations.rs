//! Second-order forward sensitivity equations.
//!
//! See [`Sens2Equations`].

use num_traits::One;
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

use crate::{
    error::DiffsolError,
    ode_equations::{one_sided_time_derivative, sens_equations::check_sens_seed_and_atol},
    ode_solver_error,
    op::nonlinear_op::NonLinearOpJacobian,
    AugmentedOdeEquations, AugmentedOdeEquations2, ConstantOpHessian, Context, Matrix, NonLinearOp,
    NonLinearOpHessian, NonLinearOpHessianAdjoint, NonLinearOpSensHessianAdjoint, OdeEquations,
    OdeEquationsImplicitHessian, OdeEquationsRef, OdeSolverProblem, Op, Vector, VectorIndex,
    VectorViewMut,
};

/// Check that `pairs` holds at least one pair, and that each index is less than `ndirections`.
/// On failure, returns the error message.
pub(crate) fn check_sens_pairs(pairs: &[(usize, usize)], ndirections: usize) -> Result<(), String> {
    if pairs.is_empty()
        || pairs
            .iter()
            .any(|&(k, l)| k >= ndirections || l >= ndirections)
    {
        return Err(format!(
            "Invalid sensitivity pairs: expected at least one pair, with indices less than {ndirections}."
        ));
    }
    Ok(())
}

/// The sensitivity directions of `problem`, one lane per (batch, direction): lane `b * K + k`
/// is direction `v_k` of batch `b`. These are the directions of [`OdeSolverProblem::sens_seed`],
/// or with no seed the unit vectors of the parameters.
pub(crate) fn sens_directions<Eqn>(problem: &OdeSolverProblem<Eqn>) -> Result<Eqn::V, DiffsolError>
where
    Eqn: OdeEquations,
{
    if let Some(seed) = problem.sens_seed.as_ref() {
        return Ok(seed.clone());
    }
    let ctx = problem.context();
    let nbatch = ctx.nbatch();
    let ndirections = problem.nsens_directions();
    let mut seed = Eqn::V::zeros(
        problem.eqn.rhs().nparams(),
        ctx.clone_with_nbatch(nbatch * ndirections)?,
    );
    for b in 0..nbatch {
        for k in 0..ndirections {
            seed.get_batch_mut(b * ndirections + k)
                .fill_index(k, Eqn::T::one());
        }
    }
    Ok(seed)
}

/// A lane map of a second-order system, whose lanes are the combinations `combos` of two
/// first-order indices in each batch: lane `b * combos.len() + c` holds combination `c` of batch
/// `b`. For each of these lanes, the map gives the lane `b * src_lanes + pick(combos[c])` of a
/// source vector with `src_lanes` lanes per batch. Use it with [Vector::gather_batches].
pub(crate) fn combination_lanes<V: Vector, C>(
    ctx: &V::C,
    combos: &[C],
    src_lanes: usize,
    pick: impl Fn(&C) -> usize,
) -> V::Index {
    let lanes = (0..ctx.nbatch())
        .flat_map(|b| {
            combos
                .iter()
                .map(|c| b * src_lanes + pick(c))
                .collect::<Vec<_>>()
        })
        .collect();
    V::Index::from_vec(lanes, ctx.clone())
}

/// The pairs of the second-order sensitivities, and the parameter directions of each pair.
///
/// The first-order sensitivities have `K` channels `s_1 .. s_K`: channel `k` of problem batch `b`
/// is in lane `b * K + k`. The second-order sensitivities have `P` channels `w_1 .. w_P`, one per
/// pair `(k, l)`: channel `p` of problem batch `b` is in lane `b * P + p` (see
/// [`AugmentedOdeEquations`]).
pub(crate) struct Sens2Lanes<V: Vector> {
    /// the number of first-order channels `K`
    ndirections: usize,
    pairs: Vec<(usize, usize)>,
    /// for lane `b * P + p` of a pair vector, the lane `b * K + k` of its first direction `k`
    lanes_k: V::Index,
    /// for lane `b * P + p` of a pair vector, the lane `b * K + l` of its second direction `l`
    lanes_l: V::Index,
    /// the direction `v_k` of each pair, in lane `b * P + p`
    v1: V,
    /// the direction `v_l` of each pair, in lane `b * P + p`
    v2: V,
    /// the context of a vector with one lane per (batch, pair)
    pair_ctx: V::C,
}

impl<V: Vector> Sens2Lanes<V> {
    /// The pairs of `problem`, with the directions of its seed or, with no seed, unit vectors.
    ///
    /// # Errors
    /// Returns an error if there are no pairs, or if a pair index is not a direction.
    fn new<Eqn>(problem: &OdeSolverProblem<Eqn>) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<V = V, T = V::T, C = V::C>,
    {
        let ctx = problem.context();
        let nbatch = ctx.nbatch();
        let nparams = problem.eqn.rhs().nparams();
        let ndirections = problem.nsens_directions();
        let pairs = problem.sens2_pairs();
        check_sens_pairs(&pairs, ndirections).map_err(|msg| ode_solver_error!(Other, msg))?;
        let npairs = pairs.len();
        let pair_ctx = ctx.clone_with_nbatch(nbatch * npairs)?;
        let lanes_k = combination_lanes::<V, _>(ctx, &pairs, ndirections, |&(k, _)| k);
        let lanes_l = combination_lanes::<V, _>(ctx, &pairs, ndirections, |&(_, l)| l);

        let seed = sens_directions(problem)?;
        let mut v1 = V::zeros(nparams, pair_ctx.clone());
        let mut v2 = V::zeros(nparams, pair_ctx.clone());
        v1.gather_batches(&seed, &lanes_k);
        v2.gather_batches(&seed, &lanes_l);
        Ok(Self {
            ndirections,
            pairs,
            lanes_k,
            lanes_l,
            v1,
            v2,
            pair_ctx,
        })
    }

    /// The number of first-order channels `K`.
    pub(crate) fn ndirections(&self) -> usize {
        self.ndirections
    }

    /// The number of pairs `P`.
    pub(crate) fn npairs(&self) -> usize {
        self.pairs.len()
    }

    /// The context of a vector with one lane per (batch, pair).
    pub(crate) fn context(&self) -> &V::C {
        &self.pair_ctx
    }

    /// The directions `v_k` and `v_l` of each pair, one lane per (batch, pair).
    pub(crate) fn directions(&self) -> (&V, &V) {
        (&self.v1, &self.v2)
    }

    /// A vector of zeros with one lane per (batch, pair).
    pub(crate) fn zeros(&self, n: usize) -> V {
        V::zeros(n, self.pair_ctx.clone())
    }

    /// Copy the first-order sensitivities `s_k` and `s_l` of each pair out of `sens` (one lane
    /// per (batch, first-order channel)) into `s1` and `s2` (one lane per (batch, pair)). This
    /// works for any vector with one lane per (batch, first-order channel).
    pub(crate) fn gather_sens(&self, sens: &V, s1: &mut V, s2: &mut V) {
        s1.gather_batches(sens, &self.lanes_k);
        s2.gather_batches(sens, &self.lanes_l);
    }
}

/// The temporary vectors of the second derivative of an operator along the pairs.
pub(crate) struct PairTemps<V> {
    s1: V,
    s2: V,
    hess: V,
}

impl<V: Vector> PairTemps<V> {
    pub(crate) fn new(lanes: &Sens2Lanes<V>, nstates: usize, nout: usize) -> Self {
        Self {
            s1: lanes.zeros(nstates),
            s2: lanes.zeros(nstates),
            hess: lanes.zeros(nout),
        }
    }
}

/// Add the second derivative `D²op[(s_k, v_k), (s_l, v_l)]` of each pair to `dst` (one lane per
/// (batch, pair)), with the first-order sensitivities from `sens` (one lane per (batch,
/// first-order channel)).
pub(crate) fn add_pair_hessian<O>(
    op: &O,
    lanes: &Sens2Lanes<O::V>,
    x: &O::V,
    t: O::T,
    sens: &O::V,
    dst: &mut O::V,
    tmp: &mut PairTemps<O::V>,
) where
    O: NonLinearOpHessian,
{
    lanes.gather_sens(sens, &mut tmp.s1, &mut tmp.s2);
    op.hess_mul_inplace(x, t, &tmp.s1, &lanes.v1, &tmp.s2, &lanes.v2, &mut tmp.hess);
    *dst += &tmp.hess;
}

/// The second derivative with time of `F(x, p, t)` along the two directions `(u1, v1, a1)` and
/// `(u2, v2, a2)` in `(x, p, t)` space, in `y`:
///
/// ```text
/// D̃²F = D²F[(u1, v1), (u2, v2)] + a1 (F_xt u2 + F_pt v2) + a2 (F_xt u1 + F_pt v1) + a1 a2 F_tt
/// ```
///
/// `u1`, `v1`, `u2`, `v2` and `y` have the lanes of the directions, `x` has the lanes of the
/// state (see the [lane rule for directions](crate#lanes-of-directions)). `a1` and `a2` have
/// one value (length 1) for each lane of the directions.
pub(crate) fn hess_with_time_mul<O>(
    op: &O,
    x: &O::V,
    t: O::T,
    (u1, v1, a1): (&O::V, &O::V, &O::V),
    (u2, v2, a2): (&O::V, &O::V, &O::V),
    y: &mut O::V,
) where
    O: NonLinearOpHessian,
{
    let one = O::T::one();
    let dir_ctx = y.context().clone();
    let mut hess_time = O::V::zeros(op.nout(), dir_ctx.clone());
    op.hess_mul_inplace(x, t, u1, v1, u2, v2, y);
    op.hess_time_mul_inplace(x, t, u2, v2, &mut hess_time);
    y.batched_axpy(a1, &hess_time, one);
    op.hess_time_mul_inplace(x, t, u1, v1, &mut hess_time);
    y.batched_axpy(a2, &hess_time, one);
    let mut time2 = O::V::zeros(op.nout(), x.context().clone());
    op.time_partial2_inplace(x, t, &mut time2);
    let mut a12 = O::V::zeros(1, dir_ctx);
    a12.for_each_batch([a1, a2], |a12, [a1, a2], _| a12[0] = a1[0] * a2[0]);
    y.batched_axpy(&a12, &time2, one);
}

/// The state part of the derivative of the adjoint product `-F_x^T λ` along the direction with
/// time `(u, v, a)` in `(x, p, t)` space, in `y`:
///
/// ```text
/// y = -(F_xx[u] + F_xp[v] + a F_xt)^T λ
/// ```
///
/// `lambda`, `u`, `v` and `y` have the lanes of the directions, `x` has the lanes of the state
/// (see the [lane rule for directions](crate#lanes-of-directions)). `a` has one value (length 1)
/// for each lane of the directions, or is `None` for a direction with no time part.
pub(crate) fn hess_with_time_transpose_mul<O>(
    op: &O,
    x: &O::V,
    t: O::T,
    lambda: &O::V,
    (u, v, a): (&O::V, &O::V, Option<&O::V>),
    y: &mut O::V,
) where
    O: NonLinearOpHessianAdjoint,
{
    op.hess_transpose_mul_inplace(x, t, lambda, u, v, y);
    if let Some(a) = a {
        let mut time = O::V::zeros(y.len(), y.context().clone());
        op.hess_time_transpose_mul_inplace(x, t, lambda, &mut time);
        y.batched_axpy(a, &time, O::T::one());
    }
}

/// The parameter part of [hess_with_time_transpose_mul]:
///
/// ```text
/// y = -(F_px[u] + F_pp[v] + a F_pt)^T λ
/// ```
pub(crate) fn sens_hess_with_time_transpose_mul<O>(
    op: &O,
    x: &O::V,
    t: O::T,
    lambda: &O::V,
    (u, v, a): (&O::V, &O::V, Option<&O::V>),
    y: &mut O::V,
) where
    O: NonLinearOpSensHessianAdjoint,
{
    op.sens_hess_transpose_mul_inplace(x, t, lambda, u, v, y);
    if let Some(a) = a {
        let mut time = O::V::zeros(y.len(), y.context().clone());
        op.sens_hess_time_transpose_mul_inplace(x, t, lambda, &mut time);
        y.batched_axpy(a, &time, O::T::one());
    }
}

/// Initial condition of the second-order sensitivity equations, `w_kl(0) = y0_pp[v_k, v_l]`.
pub struct Sens2Init<'a, Eqn>
where
    Eqn: OdeEquations,
{
    eqn: &'a Eqn,
    lanes: Rc<Sens2Lanes<Eqn::V>>,
}

impl<Eqn> Op for Sens2Init<'_, Eqn>
where
    Eqn: OdeEquations,
{
    type T = Eqn::T;
    type V = Eqn::V;
    type M = Eqn::M;
    type C = Eqn::C;

    fn nstates(&self) -> usize {
        self.eqn.rhs().nstates()
    }
    fn nout(&self) -> usize {
        self.eqn.rhs().nstates()
    }
    fn nparams(&self) -> usize {
        self.eqn.rhs().nparams()
    }
    fn context(&self) -> &Self::C {
        self.eqn.context()
    }
}

impl<Eqn> crate::ConstantOp for Sens2Init<'_, Eqn>
where
    Eqn: OdeEquationsImplicitHessian,
{
    fn call_inplace(&self, t: Self::T, y: &mut Self::V) {
        self.eqn
            .init()
            .hess_mul_inplace(t, &self.lanes.v1, &self.lanes.v2, y);
    }
}

/// Right-hand side of the second-order sensitivity equations, for every pair at once:
///
/// ```text
/// J w_kl + D²f[(s_k, v_k), (s_l, v_l)]
/// ```
///
/// `J` and the second derivatives are at the state of the main equations set with
/// [AugmentedOdeEquations::update_rhs_out_state], and the first-order sensitivities `s_k` are
/// the ones set with [AugmentedOdeEquations2::update_aug_state]. The rhs is linear in `w`, and
/// its Jacobian is `J` on each lane. The second derivatives do not depend on `w`, so they are
/// calculated only once for each state and time.
pub struct Sens2Rhs<'a, Eqn>
where
    Eqn: OdeEquations,
{
    eqn: &'a Eqn,
    lanes: Rc<Sens2Lanes<Eqn::V>>,
    /// the state of the main equations
    y: Eqn::V,
    /// the first-order sensitivities `s_k` and `s_l` of each pair, one lane per (batch, pair)
    s1: Eqn::V,
    s2: Eqn::V,
    /// the second derivatives `D²f[(s_k, v_k), (s_l, v_l)]` at `y`, `s1`, `s2` and the time in
    /// `forcing_t` (`None` if they must be calculated again)
    forcing: RefCell<Eqn::V>,
    forcing_t: Cell<Option<Eqn::T>>,
}

impl<'a, Eqn> Sens2Rhs<'a, Eqn>
where
    Eqn: OdeEquationsImplicitHessian,
{
    fn new(eqn: &'a Eqn, lanes: Rc<Sens2Lanes<Eqn::V>>) -> Self {
        let n = eqn.rhs().nstates();
        Self {
            eqn,
            y: <Eqn::V as Vector>::zeros(n, eqn.context().clone()),
            s1: lanes.zeros(n),
            s2: lanes.zeros(n),
            forcing: RefCell::new(lanes.zeros(n)),
            forcing_t: Cell::new(None),
            lanes,
        }
    }

    fn clone_state(&self) -> Self {
        let mut ret = Self::new(self.eqn, self.lanes.clone());
        ret.y.copy_from(&self.y);
        ret.s1.copy_from(&self.s1);
        ret.s2.copy_from(&self.s2);
        ret
    }

    /// Set the state of the main equations.
    fn set_y(&mut self, y: &Eqn::V) {
        self.y.copy_from(y);
        self.forcing_t.set(None);
    }

    /// Set the first-order sensitivities (one lane per (batch, first-order channel)).
    fn set_sens(&mut self, sens: &Eqn::V) {
        self.lanes.gather_sens(sens, &mut self.s1, &mut self.s2);
        self.forcing_t.set(None);
    }
}

impl<Eqn> Op for Sens2Rhs<'_, Eqn>
where
    Eqn: OdeEquations,
{
    type T = Eqn::T;
    type V = Eqn::V;
    type M = Eqn::M;
    type C = Eqn::C;

    fn nstates(&self) -> usize {
        self.eqn.rhs().nstates()
    }
    fn nout(&self) -> usize {
        self.eqn.rhs().nstates()
    }
    fn nparams(&self) -> usize {
        self.eqn.rhs().nparams()
    }
    fn context(&self) -> &Self::C {
        self.eqn.context()
    }
}

impl<Eqn> NonLinearOp for Sens2Rhs<'_, Eqn>
where
    Eqn: OdeEquationsImplicitHessian,
{
    fn call_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
        let rhs = self.eqn.rhs();
        let mut forcing = self.forcing.borrow_mut();
        if self.forcing_t.get() != Some(t) {
            let lanes = &self.lanes;
            rhs.hess_mul_inplace(
                &self.y,
                t,
                &self.s1,
                &lanes.v1,
                &self.s2,
                &lanes.v2,
                &mut forcing,
            );
            self.forcing_t.set(Some(t));
        }
        rhs.jac_mul_inplace(&self.y, t, x, y);
        *y += &*forcing;
    }
}

impl<Eqn> NonLinearOpJacobian for Sens2Rhs<'_, Eqn>
where
    Eqn: OdeEquationsImplicitHessian,
{
    fn jac_mul_inplace(&self, _x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        self.eqn.rhs().jac_mul_inplace(&self.y, t, v, y);
    }
    fn jacobian_inplace(&self, _x: &Self::V, t: Self::T, y: &mut Self::M) {
        self.eqn.rhs().jacobian_inplace(&self.y, t, y);
    }
    fn jacobian_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.eqn.rhs().jacobian_sparsity()
    }
}

/// Second-order forward sensitivity equations (we assume that the mass matrix does not depend on
/// the parameters).
///
/// For the sensitivity directions `v_1 .. v_K` (the directions of
/// [`OdeSolverProblem::sens_seed`], or the unit vectors of the parameters with no seed), and for
/// each pair `(k, l)` of [`OdeSolverProblem::sens2_pairs`], these equations calculate the
/// second-order sensitivities `w_kl = d²y/dp² [v_k, v_l]`:
///
/// ```text
/// M w_kl' = J w_kl + D²f[(s_k, v_k), (s_l, v_l)]     w_kl(0) = y0_pp[v_k, v_l]
/// ```
///
/// where `s_k = dy/dp v_k` are the first-order sensitivities of [`crate::SensEquations`], and
/// `D²f[(a, u), (b, v)] = f_yy[a, b] + f_yp[a, v] + f_yp[b, u] + f_pp[u, v]` (see
/// [`NonLinearOpHessian::hess_mul_inplace`]).
///
/// A solver solves these equations as its second augmented equations (see
/// [`AugmentedOdeEquations2`]), with [`crate::SensEquations`] as its first. The state holds one
/// channel per pair: pair `p` of problem batch `b` is in lane `b * P + p`.
///
/// The second-order sensitivities are not in the error control of the solver.
pub struct Sens2Equations<'a, Eqn>
where
    Eqn: OdeEquations,
{
    eqn: &'a Eqn,
    lanes: Rc<Sens2Lanes<Eqn::V>>,
    rhs: Sens2Rhs<'a, Eqn>,
    init: Sens2Init<'a, Eqn>,
    /// the time derivatives of the first-order sensitivities of each pair (as the `s1` and `s2`
    /// of the rhs), if they are known
    dsens: Option<(Eqn::V, Eqn::V)>,
}

impl<Eqn> Clone for Sens2Equations<'_, Eqn>
where
    Eqn: OdeEquationsImplicitHessian,
{
    fn clone(&self) -> Self {
        Self {
            eqn: self.eqn,
            lanes: self.lanes.clone(),
            rhs: self.rhs.clone_state(),
            init: Sens2Init {
                eqn: self.eqn,
                lanes: self.lanes.clone(),
            },
            dsens: self.dsens.clone(),
        }
    }
}

impl<Eqn> std::fmt::Debug for Sens2Equations<'_, Eqn>
where
    Eqn: OdeEquations,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Sens2Equations")
    }
}

impl<'a, Eqn> Sens2Equations<'a, Eqn>
where
    Eqn: OdeEquationsImplicitHessian,
{
    /// Create the second-order sensitivity equations of `problem`.
    ///
    /// # Errors
    /// Returns an error if the seed or [`OdeSolverProblem::sens_atol`] are not valid (see
    /// [`crate::SensEquations`]), if a pair is not valid, or if the problem integrates its
    /// output.
    pub(crate) fn new(problem: &'a OdeSolverProblem<Eqn>) -> Result<Self, DiffsolError> {
        check_sens_seed_and_atol(problem)?;
        if problem.integrate_out {
            return Err(ode_solver_error!(
                Other,
                "Cannot integrate out when solving for second-order sensitivities"
            ));
        }
        let eqn = &problem.eqn;
        let lanes = Rc::new(Sens2Lanes::new(problem)?);
        Ok(Self {
            eqn,
            rhs: Sens2Rhs::new(eqn, lanes.clone()),
            init: Sens2Init {
                eqn,
                lanes: lanes.clone(),
            },
            lanes,
            dsens: None,
        })
    }

    /// The pairs and their directions.
    pub(crate) fn lanes(&self) -> &Sens2Lanes<Eqn::V> {
        &self.lanes
    }
}

impl<Eqn> Op for Sens2Equations<'_, Eqn>
where
    Eqn: OdeEquations,
{
    type T = Eqn::T;
    type V = Eqn::V;
    type M = Eqn::M;
    type C = Eqn::C;

    fn nstates(&self) -> usize {
        self.eqn.rhs().nstates()
    }
    fn nout(&self) -> usize {
        self.eqn.rhs().nout()
    }
    fn nparams(&self) -> usize {
        self.eqn.rhs().nparams()
    }
    fn context(&self) -> &Self::C {
        self.eqn.context()
    }
}

impl<'a, 'b, Eqn> OdeEquationsRef<'a> for Sens2Equations<'b, Eqn>
where
    Eqn: OdeEquationsImplicitHessian,
{
    type Rhs = &'a Sens2Rhs<'b, Eqn>;
    type Mass = <Eqn as OdeEquationsRef<'a>>::Mass;
    type Root = <Eqn as OdeEquationsRef<'a>>::Root;
    type Init = &'a Sens2Init<'b, Eqn>;
    type Out = <Eqn as OdeEquationsRef<'a>>::Out;
    type Reset = <Eqn as OdeEquationsRef<'a>>::Reset;
}

impl<'a, Eqn> OdeEquations for Sens2Equations<'a, Eqn>
where
    Eqn: OdeEquationsImplicitHessian,
{
    fn rhs(&self) -> &Sens2Rhs<'a, Eqn> {
        &self.rhs
    }
    fn mass(&self) -> Option<<Eqn as OdeEquationsRef<'_>>::Mass> {
        self.eqn.mass()
    }
    fn root(&self) -> Option<<Eqn as OdeEquationsRef<'_>>::Root> {
        None
    }
    fn init(&self) -> &Sens2Init<'a, Eqn> {
        &self.init
    }
    fn out(&self) -> Option<<Eqn as OdeEquationsRef<'_>>::Out> {
        None
    }
    fn set_params(&mut self, p: &Self::V) {
        self.eqn.set_params(p);
        self.rhs.forcing_t.set(None);
    }
    fn set_model_index(&mut self, m: usize) {
        self.eqn.set_model_index(m);
        self.rhs.forcing_t.set(None);
    }
    fn get_params(&self, p: &mut Self::V) {
        self.eqn.get_params(p);
    }
}

impl<Eqn: OdeEquationsImplicitHessian> AugmentedOdeEquations<Eqn> for Sens2Equations<'_, Eqn> {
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
        self.lanes.npairs()
    }
    fn aug_context(&self) -> &Eqn::C {
        self.lanes.context()
    }
    fn update_rhs_out_state(&mut self, y: &Eqn::V, _dy: &Eqn::V, _t: Eqn::T) {
        self.rhs.set_y(y);
    }
    fn integrate_main_eqn(&self) -> bool {
        true
    }

    /// As the default, but the first-order sensitivities also move along their time derivative
    /// (set with [AugmentedOdeEquations2::update_aug_state]), because the rhs depends on them.
    fn rhs_total_time_derivative(
        &mut self,
        y: &Eqn::V,
        dy: &Eqn::V,
        x: &Eqn::V,
        t: Eqn::T,
        h: Eqn::T,
        w: &mut Eqn::V,
        r: &mut Eqn::V,
    ) {
        let (s1, s2) = (self.rhs.s1.clone(), self.rhs.s2.clone());
        let one = Eqn::T::one();
        // the rhs at y + c dy, s + c ds and t + c
        one_sided_time_derivative(t, h, w, r, |c, out| {
            let rhs = &mut self.rhs;
            rhs.y.copy_from(y);
            rhs.y.axpy(c, dy, one);
            rhs.s1.copy_from(&s1);
            rhs.s2.copy_from(&s2);
            if let Some((ds1, ds2)) = self.dsens.as_ref() {
                rhs.s1.axpy(c, ds1, one);
                rhs.s2.axpy(c, ds2, one);
            }
            rhs.forcing_t.set(None);
            rhs.call_inplace(x, t + c, out);
        });
    }
}

impl<Eqn: OdeEquationsImplicitHessian> AugmentedOdeEquations2<Eqn> for Sens2Equations<'_, Eqn> {
    fn update_aug_state(&mut self, s: &Eqn::V, ds: Option<&Eqn::V>) {
        self.rhs.set_sens(s);
        self.dsens = ds.map(|ds| {
            let (mut ds1, mut ds2) = self
                .dsens
                .take()
                .unwrap_or_else(|| (self.rhs.s1.clone(), self.rhs.s2.clone()));
            self.lanes.gather_sens(ds, &mut ds1, &mut ds2);
            (ds1, ds2)
        });
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        ode_equations::test_models::hessian_models::{model_problem_batched, HessModel, Logistic},
        AugmentedOdeEquations, AugmentedOdeEquations2, ConstantOp, Context, NalgebraMat,
        NonLinearOp, OdeEquations, Sens2Equations, Vector,
    };

    type M = NalgebraMat<f64>;
    type V = <M as crate::MatrixCommon>::V;

    const P: [f64; 3] = [1.2, 2.0, 0.3];
    /// two directions for each of two batches: `[batch][direction][param]`
    const SEED: [[[f64; 3]; 2]; 2] = [
        [[1.0, 0.0, 0.5], [0.0, 2.0, -1.0]],
        [[0.3, 0.1, 0.0], [-1.0, 0.0, 3.0]],
    ];

    fn problem() -> crate::OdeSolverProblem<
        crate::ode_equations::test_models::hessian_models::ModelEqn<Logistic, M>,
    > {
        let mut problem = model_problem_batched::<Logistic, M>(&P, 1e-6, 1e-6, 2);
        let ctx = problem.context().clone_with_nbatch(4).unwrap();
        problem.sens_seed = Some(V::from_vec(
            SEED.as_flattened().as_flattened().to_vec(),
            ctx,
        ));
        problem.sens_pairs = Some(vec![(0, 0), (0, 1), (1, 0)]);
        problem
    }

    /// The init and the rhs on each lane, from the model's formulas.
    #[test]
    fn init_and_rhs() {
        let mut problem = problem();
        problem.sens_rtol = Some(1e-6);
        let ctx = problem.context().clone_with_nbatch(1).unwrap();
        problem.sens_atol = Some(V::from_element(1, 1e-3, ctx));
        let pairs = problem.sens2_pairs();
        let np = pairs.len();
        let mut eqn = Sens2Equations::new(&problem).unwrap();
        assert_eq!(eqn.max_index(), np);
        assert_eq!(eqn.aug_context().nbatch(), 2 * np);
        // the second-order sensitivities are never in error control
        assert!(!eqn.include_in_error_control());

        // y0_pp = 0 for the logistic model
        let aug_ctx = *eqn.aug_context();
        let mut w0 = V::from_element(1, 1.0, aug_ctx);
        eqn.init().call_inplace(0.0, &mut w0);
        assert_eq!(w0.clone_as_vec(), vec![0.0; 2 * np]);

        let y = [0.7, 0.4];
        let ctx = *problem.context();
        let sens: Vec<f64> = (0..4).map(|i| 1.0 - 0.2 * i as f64).collect();
        eqn.update_rhs_out_state(&V::from_vec(y.to_vec(), ctx), &V::zeros(1, ctx), 0.0);
        let sens_ctx = ctx.clone_with_nbatch(4).unwrap();
        eqn.update_aug_state(&V::from_vec(sens.clone(), sens_ctx), None);
        let w: Vec<f64> = (0..2 * np).map(|i| 0.1 + 0.3 * i as f64).collect();
        let mut expected = vec![0.0; 2 * np];
        for b in 0..2 {
            for (p, &(k, l)) in pairs.iter().enumerate() {
                let lane = b * np + p;
                let (mut j, mut f) = ([0.0], [0.0]);
                Logistic::rhs_jac(&[y[b]], &P, &[w[lane]], &mut j);
                let (sk, sl) = ([sens[b * 2 + k]], [sens[b * 2 + l]]);
                Logistic::rhs_hess(&[y[b]], &P, &sk, &SEED[b][k], &sl, &SEED[b][l], &mut f);
                expected[lane] = j[0] + f[0];
            }
        }
        let mut out = V::zeros(1, aug_ctx);
        eqn.rhs()
            .call_inplace(&V::from_vec(w, aug_ctx), 0.0, &mut out);
        out.assert_eq_st(&V::from_vec(expected, aug_ctx), 1e-12);
    }

    #[test]
    fn no_seed_uses_unit_directions() {
        let mut problem = model_problem_batched::<Logistic, M>(&P, 1e-6, 1e-6, 1);
        problem.sens_pairs = Some(vec![(2, 0)]);
        let eqn = Sens2Equations::new(&problem).unwrap();
        let lanes = eqn.lanes();
        assert_eq!(lanes.v1.clone_as_vec(), vec![0.0, 0.0, 1.0]);
        assert_eq!(lanes.v2.clone_as_vec(), vec![1.0, 0.0, 0.0]);
    }

    /// The total time derivative moves y, the first-order sensitivities and t together.
    #[test]
    fn total_time_derivative() {
        let problem = problem();
        let np = problem.sens2_pairs().len();
        let mut eqn = Sens2Equations::new(&problem).unwrap();
        let ctx = *problem.context();
        let sens_ctx = ctx.clone_with_nbatch(4).unwrap();
        let aug_ctx = *eqn.aug_context();
        let (y, dy) = ([0.7, 0.4], [0.2, -0.3]);
        let sens: Vec<f64> = (0..4).map(|i| 1.0 - 0.2 * i as f64).collect();
        let dsens: Vec<f64> = (0..4).map(|i| 0.5 + 0.1 * i as f64).collect();
        let w = V::from_vec((0..2 * np).map(|i| 0.1 + 0.3 * i as f64).collect(), aug_ctx);
        let rhs_at = |eqn: &mut Sens2Equations<'_, _>, c: f64| {
            let yc: Vec<f64> = (0..2).map(|i| y[i] + c * dy[i]).collect();
            let sc: Vec<f64> = (0..4).map(|i| sens[i] + c * dsens[i]).collect();
            eqn.update_rhs_out_state(&V::from_vec(yc, ctx), &V::zeros(1, ctx), c);
            eqn.update_aug_state(&V::from_vec(sc, sens_ctx), None);
            let mut out = V::zeros(1, aug_ctx);
            eqn.rhs().call_inplace(&w, c, &mut out);
            out
        };
        let h = 1e-6;
        let mut expected = rhs_at(&mut eqn, h);
        expected -= &rhs_at(&mut eqn, -h);
        expected *= crate::scale(0.5 / h);

        let y0 = V::from_vec(y.to_vec(), ctx);
        let dy0 = V::from_vec(dy.to_vec(), ctx);
        eqn.update_rhs_out_state(&y0, &dy0, 0.0);
        eqn.update_aug_state(
            &V::from_vec(sens.clone(), sens_ctx),
            Some(&V::from_vec(dsens.clone(), sens_ctx)),
        );
        let mut total = V::zeros(1, aug_ctx);
        let mut r = V::zeros(1, aug_ctx);
        eqn.rhs_total_time_derivative(&y0, &dy0, &w, 0.0, 1.0, &mut total, &mut r);
        total.assert_eq_st(&expected, 1e-6);
    }

    /// The second derivative with time against a central difference of
    /// `F_x u1 + F_p v1 + a1 F_t` along `(u2, v2, a2)`, for the root and the reset of a model.
    #[test]
    fn hess_with_time_mul_matches_finite_differences() {
        use super::hess_with_time_mul;
        use crate::ode_equations::test_models::hessian_models::{
            LogisticReset, ModelReset, ModelRoot,
        };

        fn check<O>(make: impl Fn(&[f64]) -> O)
        where
            O: crate::NonLinearOpHessian<T = f64, V = V, C = crate::NalgebraContext>,
        {
            let ctx = *make(&P).context();
            let v = |a: &[f64]| V::from_vec(a.to_vec(), ctx);
            let (x, t) = ([0.7], 1.3);
            let (u1, v1, a1) = ([0.4], [0.3, -0.5, 0.8], [0.6]);
            let (u2, v2, a2) = ([-0.9], [0.2, 0.7, -0.4], [1.1]);
            // F_x u1 + F_p v1 + a1 F_t at (x + e u2, p + e v2, t + e a2)
            let first = |e: f64| {
                let p: Vec<f64> = P.iter().zip(&v2).map(|(p, d)| p + e * d).collect();
                let op = make(&p);
                let x = v(&[x[0] + e * u2[0]]);
                let te = t + e * a2[0];
                let mut y = op.jac_mul(&x, te, &v(&u1));
                y += &op.sens_mul(&x, te, &v(&v1));
                y.axpy(a1[0], &op.time_partial(&x, te), 1.0);
                y
            };
            let h = 1e-5;
            let mut fd = first(h);
            fd -= &first(-h);
            fd *= crate::scale(0.5 / h);

            let op = make(&P);
            let mut y = V::zeros(op.nout(), ctx);
            hess_with_time_mul(
                &op,
                &v(&x),
                t,
                (&v(&u1), &v(&v1), &v(&a1)),
                (&v(&u2), &v(&v2), &v(&a2)),
                &mut y,
            );
            y.assert_eq_st(&fd, 1e-6);
        }
        let ctx = crate::NalgebraContext::default();
        check(|p| ModelRoot::<LogisticReset, M>::new(p, ctx));
        check(|p| ModelReset::<LogisticReset, M>::new(p, ctx));
    }

    /// The transposed second derivatives with time against a central difference of
    /// `-F_x^T λ` and `-F_p^T λ` along `(u, v, a)`, for the root and the reset of a model, with
    /// the exact and the finite-difference time-mixed derivatives.
    #[test]
    fn hess_with_time_transpose_mul_matches_finite_differences() {
        use super::{hess_with_time_transpose_mul, sens_hess_with_time_transpose_mul};
        use crate::ode_equations::test_models::hessian_models::{
            LogisticReset, LogisticResetFd, ModelReset, ModelRoot,
        };

        fn check<O>(make: impl Fn(&[f64]) -> O)
        where
            O: crate::NonLinearOpHessianAdjoint<T = f64, V = V, C = crate::NalgebraContext>
                + crate::NonLinearOpSensHessianAdjoint<T = f64, V = V, C = crate::NalgebraContext>,
        {
            let op = make(&P);
            let ctx = *op.context();
            let v = |a: &[f64]| V::from_vec(a.to_vec(), ctx);
            let lambda: Vec<f64> = (0..op.nout()).map(|i| 0.8 - 0.3 * i as f64).collect();
            let (x, t) = ([0.7], 1.3);
            let (u, dp, a) = ([-0.9], [0.2, 0.7, -0.4], [1.1]);
            // (-F_x^T λ, -F_p^T λ) at (x + e u, p + e v, t + e a)
            let first = |e: f64| {
                let p: Vec<f64> = P.iter().zip(&dp).map(|(p, d)| p + e * d).collect();
                let op = make(&p);
                let x = v(&[x[0] + e * u[0]]);
                let te = t + e * a[0];
                let mut yx = V::zeros(op.nstates(), ctx);
                let mut yp = V::zeros(op.nparams(), ctx);
                op.jac_transpose_mul_inplace(&x, te, &v(&lambda), &mut yx);
                op.sens_transpose_mul_inplace(&x, te, &v(&lambda), &mut yp);
                (yx, yp)
            };
            let h = 1e-5;
            let ((mut fdx, mut fdp), (mx, mp)) = (first(h), first(-h));
            fdx -= &mx;
            fdp -= &mp;
            fdx *= crate::scale(0.5 / h);
            fdp *= crate::scale(0.5 / h);

            let dir = (&v(&u), &v(&dp), Some(&v(&a)));
            let mut yx = V::zeros(op.nstates(), ctx);
            let mut yp = V::zeros(op.nparams(), ctx);
            hess_with_time_transpose_mul(&op, &v(&x), t, &v(&lambda), dir, &mut yx);
            sens_hess_with_time_transpose_mul(&op, &v(&x), t, &v(&lambda), dir, &mut yp);
            yx.assert_eq_st(&fdx, 1e-6);
            yp.assert_eq_st(&fdp, 1e-6);
        }
        let ctx = crate::NalgebraContext::default();
        check(|p| ModelRoot::<LogisticReset, M>::new(p, ctx));
        check(|p| ModelReset::<LogisticReset, M>::new(p, ctx));
        check(|p| ModelRoot::<LogisticResetFd, M>::new(p, ctx));
        check(|p| ModelReset::<LogisticResetFd, M>::new(p, ctx));
    }
}
