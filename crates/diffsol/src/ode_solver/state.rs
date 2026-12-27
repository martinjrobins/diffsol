use log::debug;
use num_traits::FromPrimitive;
use num_traits::{One, Pow, Signed, Zero};

use crate::error::NonLinearSolverError;
use crate::ode_equations::sens_equations::ParamTerm;
use crate::ode_solver::adjoint::{scatter_channels, AdjointMassProjection};
use crate::Scalar;
use crate::{
    error::DiffsolError,
    nonlinear_solver::{convergence::Convergence, NonLinearSolver},
    ode_solver_error, scale, AugmentedOdeEquations, AugmentedOdeEquations2,
    AugmentedOdeEquationsImplicit, ConstantOp, Context, InitOp, LinearOp, LinearSolver, Matrix,
    NewtonNonlinearSolver, NonLinearOp, NonLinearOpAdjoint, NonLinearOpHessian,
    NonLinearOpJacobian, NonLinearOpSens, NonLinearOpSensAdjoint, OdeEquations,
    OdeEquationsAdjoint, OdeEquationsImplicit, OdeEquationsImplicitAdjoint,
    OdeEquationsImplicitSens, OdeSolverProblem, Op, SensEquations, Vector, VectorIndex, VectorView,
};
use crate::{linear_solver::solve_with_matrix, non_linear_solver_error, NoLineSearch};
use crate::{
    ode_equations::sens2_equations::{hess_with_time_mul, Sens2Lanes},
    OdeEquationsImplicitHessian, Sens2Equations,
};

/// Zeros of `v`'s length with `ndirections` lanes for each of its lanes, lane
/// `b * ndirections + k` holding direction `k` of batch `b`: one vector of a state from
/// [OdeSolverState::zeros_like_with_directions].
pub(crate) fn zeros_with_directions<V: Vector>(
    v: &V,
    ndirections: usize,
) -> Result<V, DiffsolError> {
    let ctx = v
        .context()
        .clone_with_nbatch(v.context().nbatch() * ndirections)?;
    Ok(V::zeros(v.len(), ctx))
}

/// As [zeros_with_directions], for a matrix of a state, such as a BDF history.
pub(crate) fn zeros_mat_with_directions<M: Matrix>(
    m: &M,
    ndirections: usize,
) -> Result<M, DiffsolError> {
    let ctx = m
        .context()
        .clone_with_nbatch(m.context().nbatch() * ndirections)?;
    Ok(M::zeros(m.nrows(), m.ncols(), ctx))
}

/// A state holding those variables that are common to all ODE solver states,
/// can be used to create a new state for a specific solver.
pub struct StateCommon<V: Vector> {
    pub y: V,
    pub dy: V,
    pub g: V,
    pub dg: V,
    pub s: V,
    pub ds: V,
    pub sg: V,
    pub dsg: V,
    pub s2: V,
    pub ds2: V,
    pub sg2: V,
    pub dsg2: V,
    pub t: V::T,
    pub h: V::T,
}

/// A reference to the state of the ODE solver, containing:
/// - the current solution `y`
/// - the derivative of the solution wrt time `dy`
/// - the current integral of the output function `g`
/// - the current derivative of the integral of the output function wrt time `dg`
/// - the current time `t`
/// - the current step size `h`
/// - the sensitivity vectors `s`, one per augmented channel in its batch lanes (see
///   [`crate::AugmentedOdeEquations`])
/// - the derivative of the sensitivity vectors wrt time `ds`
/// - the sensitivity vectors of the output function `sg`
/// - the derivative of the sensitivity vectors of the output function wrt time `dsg`
/// - the state of the second augmented equations `s2`, one per channel in its batch lanes (see
///   [`crate::AugmentedOdeEquations2`]), and its derivative wrt time `ds2`
/// - the output (quadrature) of the second augmented equations `sg2`, and its derivative wrt
///   time `dsg2` (empty if the second augmented equations have no output)
pub struct StateRef<'a, V: Vector> {
    pub y: &'a V,
    pub dy: &'a V,
    pub g: &'a V,
    pub dg: &'a V,
    pub s: &'a V,
    pub ds: &'a V,
    pub sg: &'a V,
    pub dsg: &'a V,
    pub s2: &'a V,
    pub ds2: &'a V,
    pub sg2: &'a V,
    pub dsg2: &'a V,
    pub t: V::T,
    pub h: V::T,
}

/// A mutable reference to the state of the ODE solver, containing:
/// - the current solution `y`
/// - the derivative of the solution wrt time `dy`
/// - the current integral of the output function `g`
/// - the current derivative of the integral of the output function wrt time `dg`
/// - the current time `t`
/// - the current step size `h`
/// - the sensitivity vectors `s`, one per augmented channel in its batch lanes (see
///   [`crate::AugmentedOdeEquations`])
/// - the derivative of the sensitivity vectors wrt time `ds`
/// - the sensitivity vectors of the output function `sg`
/// - the derivative of the sensitivity vectors of the output function wrt time `dsg`
/// - the state of the second augmented equations `s2`, one per channel in its batch lanes (see
///   [`crate::AugmentedOdeEquations2`]), and its derivative wrt time `ds2`
/// - the output (quadrature) of the second augmented equations `sg2`, and its derivative wrt
///   time `dsg2` (empty if the second augmented equations have no output)
pub struct StateRefMut<'a, V: Vector> {
    pub y: &'a mut V,
    pub dy: &'a mut V,
    pub g: &'a mut V,
    pub dg: &'a mut V,
    pub s: &'a mut V,
    pub ds: &'a mut V,
    pub sg: &'a mut V,
    pub dsg: &'a mut V,
    pub s2: &'a mut V,
    pub ds2: &'a mut V,
    pub sg2: &'a mut V,
    pub dsg2: &'a mut V,
    pub t: &'a mut V::T,
    pub h: &'a mut V::T,
}

/// The error message of a first-order reset on a solver of the second-order sensitivities.
pub(crate) const RESET_NEEDS_SENS2: &str =
    "apply_reset_with_sens does not change the second-order sensitivities; use apply_reset_with_sens2 instead";

/// The values of the first-order jump of the sensitivities at a reset (see
/// [StateRefMut::reset_with_sens]), which the second-order jump uses again.
pub(crate) struct ResetEvent<V: Vector> {
    /// the state `y⁻` before the reset
    pub(crate) y_minus: V,
    /// `f⁻ = dy⁻`
    pub(crate) f_minus: V,
    /// the sensitivities `s⁻` before the reset (one lane per (batch, direction))
    pub(crate) s_minus: V,
    /// the time shift `τ_k` of the root, one value per (batch, direction)
    pub(crate) tau: V,
    /// `d = r_y f⁻ + r_t` of the active root, one value per batch
    pub(crate) d: V,
    /// `c = G_y f⁻ + G_t - f⁺`
    pub(crate) c: V,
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

/// The change of the flow at a reset `y⁺ = G(y⁻, t)`: `c = G_y f⁻ + G_t - f⁺`, with `f⁻` and
/// `f⁺` the time derivatives of the state before and after the reset. The forward and the
/// adjoint corrections at a reset both use it.
pub(crate) fn reset_correction<V, G>(
    reset_op: &G,
    t: V::T,
    y_minus: &V,
    f_minus: &V,
    f_plus: &V,
) -> V
where
    V: Vector,
    G: NonLinearOpJacobian<V = V, T = V::T, C = V::C>,
{
    let mut c = flow_derivative(reset_op, t, y_minus, f_minus);
    c -= f_plus;
    c
}

/// The value of the integrated output for adjoint channel `i`: entry `i` of the output `u`, or 0
/// if the output has no entry `i`. There can be more channels than outputs (the losses of the
/// data), and the adjoint equations then have no integral term for the other channels.
pub(crate) fn channel_output<T: Scalar>(u: &[T], i: usize) -> T {
    u.get(i).copied().unwrap_or_else(T::zero)
}

/// The root basis vector of the adjoint correction at a reset (see
/// [StateRefMut::apply_reset_with_adjoint]), one lane per adjoint channel (lane `b * I + i` for
/// output `i` of batch `b`): entry `root_idx` is
/// `α = (λ⁺ · c + l⁻ - l⁺) / d`, and the other entries are 0. The running-cost jump `l⁻ - l⁺` is
/// only there if `integrate_out` (with no output function the output is the state).
pub(crate) fn adjoint_reset_root_basis<Eqn>(
    eqn: &Eqn,
    root_idx: usize,
    t: Eqn::T,
    (y_minus, y_plus): (&Eqn::V, &Eqn::V),
    (c, d): (&Eqn::V, &Eqn::V),
    lambda: &Eqn::V,
    integrate_out: bool,
) -> Eqn::V
where
    Eqn: OdeEquations,
{
    let aug_ctx = lambda.context().clone();
    let nchannels = aug_ctx.nbatch() / eqn.context().nbatch();
    let nroots = eqn.root().map_or(0, |root| root.nout());
    let mut root_basis = Eqn::V::zeros(nroots, aug_ctx);
    if integrate_out {
        let (l_minus, l_plus) = match eqn.out() {
            Some(out_op) => (out_op.call(y_minus, t), out_op.call(y_plus, t)),
            None => (y_minus.clone(), y_plus.clone()),
        };
        root_basis.for_each_batch(
            [lambda, c, d, &l_minus, &l_plus],
            |basis, [lambda, c, d, l_minus, l_plus], lane| {
                // `lane % nchannels` is the output channel of the lane
                let i = lane % nchannels;
                let dl = channel_output(l_minus, i) - channel_output(l_plus, i);
                basis[root_idx] = (dot(lambda, c) + dl) / d[0];
            },
        );
    } else {
        root_basis.for_each_batch([lambda, c, d], |basis, [lambda, c, d], _| {
            basis[root_idx] = dot(lambda, c) / d[0];
        });
    }
    root_basis
}

/// Make sure that the mass matrix has no non-zero entries in the rows or columns of the
/// algebraic states, other than the (zero) diagonal entries. diffsol uses only the
/// differential block of the mass matrix, so these entries would otherwise be ignored.
///
/// This reads all the entries of the mass matrix (in all batches), so it is only called from
/// [OdeSolverState::set_consistent].
fn check_mass_algebraic_structure<M: Matrix>(
    mass: &M,
    algebraic_indices: &<M::V as Vector>::Index,
) -> Result<(), DiffsolError> {
    let mut is_algebraic = vec![false; mass.nrows()];
    for i in algebraic_indices.clone_as_vec() {
        is_algebraic[i] = true;
    }
    let (positions, values) = mass.triplet_iter();
    let positions: Vec<_> = positions.collect();
    if positions.is_empty() {
        return Ok(());
    }
    for (k, value) in values.enumerate() {
        let (row, col) = positions[k % positions.len()];
        if row != col && (is_algebraic[row] || is_algebraic[col]) && !value.is_zero() {
            return Err(DiffsolError::from(
                crate::error::OdeSolverError::MassMatrixAlgebraicOffDiagonal { row, col },
            ));
        }
    }
    Ok(())
}

/// Solve for the consistent time derivative `dx` of the state `x` of `eqn` (the main or the
/// augmented equations): with a Newton solve, make the algebraic part of `x` satisfy the
/// algebraic constraints, and get the derivative of the differential part in `dx`. On entry,
/// `dx` is the start value for the derivative of the differential part.
///
/// The Newton solver uses a new linear solver of type `LS`, and a line search if
/// [crate::InitialConditionSolverOptions::use_linesearch] is set in the problem's `ic_options`.
fn solve_algebraic_states<LS, E, Eqn>(
    ode_problem: &OdeSolverProblem<Eqn>,
    eqn: &E,
    algebraic_indices: &<E::V as Vector>::Index,
    t: E::T,
    x: &mut E::V,
    dx: &mut E::V,
) -> Result<(), DiffsolError>
where
    E: OdeEquationsImplicit,
    Eqn: OdeEquations<T = E::T, V = E::V, C = E::C>,
    LS: LinearSolver<E::M>,
{
    let ic_options = &ode_problem.ic_options;
    if ic_options.use_linesearch {
        let mut root_solver = NewtonNonlinearSolver::new(LS::default(), ic_options.line_search());
        newton_solve_algebraic_states(
            ode_problem,
            eqn,
            &mut root_solver,
            algebraic_indices,
            t,
            x,
            dx,
        )
    } else {
        let mut root_solver = NewtonNonlinearSolver::new(LS::default(), NoLineSearch);
        newton_solve_algebraic_states(
            ode_problem,
            eqn,
            &mut root_solver,
            algebraic_indices,
            t,
            x,
            dx,
        )
    }
}

/// The Newton solve of [solve_algebraic_states], with `root_solver`.
fn newton_solve_algebraic_states<E, Eqn, S>(
    ode_problem: &OdeSolverProblem<Eqn>,
    eqn: &E,
    root_solver: &mut S,
    algebraic_indices: &<E::V as Vector>::Index,
    t: E::T,
    x: &mut E::V,
    dx: &mut E::V,
) -> Result<(), DiffsolError>
where
    E: OdeEquationsImplicit,
    Eqn: OdeEquations<T = E::T, V = E::V, C = E::C>,
    S: NonLinearSolver<E::M>,
{
    debug!(
        "Solving for {} algebraic variables (zero diagonal in mass matrix) out of {} total states at t = {}",
        algebraic_indices.len(),
        x.len(),
        t
    );
    let f = InitOp::new(eqn, t, x, algebraic_indices.clone());
    root_solver.set_problem(&f);
    let mut w = dx.clone();
    w.copy_from_indices(x, algebraic_indices);
    let mut werr = w.clone();
    let mut convergence = Convergence::with_tolerance(
        ode_problem.rtol,
        &ode_problem.atol,
        ode_problem.ode_options.nonlinear_solver_tolerance,
    );
    convergence.set_max_iter(ode_problem.ic_options.max_newton_iterations);
    // after a failed Newton solve, calculate the Jacobian again at the last iterate
    let mut result = Ok(());
    for _ in 0..ode_problem.ic_options.max_linear_solver_setups {
        root_solver.reset_jacobian(&f, &w, t)?;
        result = root_solver.solve_in_place(&f, &mut w, t, &werr, &mut convergence);
        match &result {
            Ok(()) => break,
            Err(DiffsolError::NonLinearSolverError(
                NonLinearSolverError::NewtonMaxIterations
                | NonLinearSolverError::NewtonDiverged
                | NonLinearSolverError::LinesearchFailedMaxIterations
                | NonLinearSolverError::LinesearchFailedMinStep,
            )) => (),
            e => e.clone()?,
        }
        werr.copy_from(&w);
    }
    if result.is_err() {
        return Err(non_linear_solver_error!(InitialConditionDidNotConverge));
    }
    f.scatter_soln(&w, x, dx);
    Ok(())
}

/// Solve `A dx = b` in place in `dx` for a consistent time derivative of the state, where
/// ```text
/// A = [ M_UL  M_UR ]   (the differential rows of the mass matrix)
///     [ J_LL  J_LR ]   (the algebraic rows of the rhs Jacobian)
/// ```
/// and `L` holds the `algebraic_indices` and `U` holds the other indices. The differential
/// rows of `A dx = b` are `M dx = f`, and the algebraic rows are the time derivative of the
/// algebraic constraints, `g_x dx = -g_t`.
///
/// On entry, the differential rows of `dx` hold the rhs. `neg_alg_term` holds the negative time
/// derivative of the algebraic rows of the rhs at constant `x` in its algebraic rows.
fn solve_consistent_derivative<LS: LinearSolver<M>, M: Matrix>(
    mass: &M,
    jac: &M,
    algebraic_indices: &<M::V as Vector>::Index,
    neg_alg_term: &M::V,
    dx: &mut M::V,
) -> Result<(), DiffsolError> {
    dx.copy_from_indices(neg_alg_term, algebraic_indices);
    let a = consistent_derivative_matrix(mass, jac, algebraic_indices);
    Ok(solve_with_matrix::<LS, _>(&a, dx, false)?)
}

/// The matrix `A` of [solve_consistent_derivative]: the differential rows of the mass matrix
/// and the algebraic rows of the rhs Jacobian `jac`.
pub(crate) fn consistent_derivative_matrix<M: Matrix>(
    mass: &M,
    jac: &M,
    algebraic_indices: &<M::V as Vector>::Index,
) -> M {
    let [(m_ul, _), (m_ur, _), _, _] = mass.split(algebraic_indices);
    let [_, _, (j_ll, _), (j_lr, _)] = jac.split(algebraic_indices);
    M::combine(&m_ul, &m_ur, &j_ll, &j_lr, algebraic_indices)
}

/// The dot product of two lanes.
pub(crate) fn dot<T: Scalar>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).fold(T::zero(), |acc, (a, b)| acc + *a * *b)
}

/// Set `ydd = f_y dy + f_t - Ṁ dy`, the time derivative of the flow `f(y, t) - M(t) dy` along
/// `(dy, 1)` at constant `dy` (with no mass matrix, `Ṁ dy` is not there).
pub(crate) fn flow_time_derivative<Eqn>(
    eqn: &Eqn,
    y: &Eqn::V,
    t: Eqn::T,
    dy: &Eqn::V,
    ydd: &mut Eqn::V,
) where
    Eqn: OdeEquationsImplicitHessian,
{
    let rhs = eqn.rhs();
    let mut tmp = Eqn::V::zeros(ydd.len(), ydd.context().clone());
    rhs.jac_mul_inplace(y, t, dy, ydd);
    rhs.time_partial_inplace(y, t, &mut tmp);
    *ydd += &tmp;
    if let Some(mass_op) = eqn.mass() {
        mass_op.time_partial_inplace(dy, t, &mut tmp);
        *ydd -= &tmp;
    }
}

/// The [AdjointMassProjection] at the adjoint state `s` and time `t`, factorised with the
/// adjoint mass matrix `mass` (from `adjoint_eqn`) and the Jacobian of the adjoint rhs.
/// `nparams` is the number of parameters of the forward equations.
fn adjoint_projection<LS, Eqn, AugEqn>(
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

/// The first-order adjoint jump at a reset, for the second-order jump (see
/// [StateRefMut::apply_reset_with_adjoint_mass_nu]).
pub(crate) struct AdjointResetJump<M: Matrix, LS: LinearSolver<M>> {
    /// the projection, factorised at the reset
    pub(crate) projection: AdjointMassProjection<M, LS>,
    /// the impulse `ν` on the algebraic part of `λ⁻`, or `None` with no algebraic states
    pub(crate) nu: Option<M::V>,
}

/// The first-order stop-time correction of the adjoint, for the second-order adjoint (see
/// [StateRefMut::state_mut_adjoint_terminal_root_mass_nu]).
pub(crate) struct AdjointStopJump<M: Matrix, LS: LinearSolver<M>> {
    /// the projection, factorised at the stop
    pub(crate) projection: AdjointMassProjection<M, LS>,
    /// the impulse `ν` of the correction on the algebraic part of `λ`, or `None` with no
    /// algebraic states
    pub(crate) nu: Option<M::V>,
    /// the root basis vector: entry `root_idx` is `α = C / d`, and the other entries are 0
    pub(crate) alpha: M::V,
}

/// The stop-time correction of the adjoint before the projection (see
/// [StateRefMut::state_mut_adjoint_terminal_root]).
struct TerminalRootCorrection<V> {
    /// the change of `Mᵀλ`
    lambda: V,
    /// the change of the parameter gradient
    q: V,
    /// the root basis vector, with `α = C / d` at the entry of the root
    alpha: V,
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

impl<V: Vector> StateRefMut<'_, V> {
    /// Make the state `y` and its time derivative `dy` consistent with the equations of the
    /// problem at the current time `t`:
    ///
    /// - With no mass matrix, `dy = f(y, t)`.
    /// - With a mass matrix `M` that has no zero diagonal entries, `dy` is the solution of
    ///   `M dy = f(y, t)`.
    /// - With algebraic states `v` (the zero diagonal entries of `M`), a Newton solve makes `v`
    ///   satisfy the algebraic constraints `g(t, u, v) = 0`. The differential states `u` do not
    ///   change. Then `dy` is the solution of `A dy = (f_u; -g_t)`, where `A` has the
    ///   differential rows of `M` and the algebraic rows of the rhs Jacobian. This gives the
    ///   derivative `du` of the differential states and the consistent derivative `dv` of the
    ///   algebraic states (the time derivative of the algebraic constraints).
    ///
    /// If the problem integrates the output, `dg` is set to the output at the new `y`.
    ///
    /// Linear solves use a new linear solver of type `LS`. The Newton solve uses the settings in
    /// the problem's `ic_options` (see [crate::InitialConditionSolverOptions]).
    pub fn set_consistent<LS, Eqn>(
        &mut self,
        ode_problem: &OdeSolverProblem<Eqn>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicit<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        let t = *self.t;
        let eqn = &ode_problem.eqn;
        if let Some(mass) = eqn.mass().map(|m| m.matrix(t)) {
            let (algebraic_indices, _) = mass.partition_indices_by_zero_diagonal();
            if algebraic_indices.is_empty() {
                eqn.rhs().call_inplace(self.y, t, self.dy);
                solve_with_matrix::<LS, _>(&mass, self.dy, false)?;
            } else {
                check_mass_algebraic_structure(&mass, &algebraic_indices)?;
                solve_algebraic_states::<LS, _, _>(
                    ode_problem,
                    eqn,
                    &algebraic_indices,
                    t,
                    self.y,
                    self.dy,
                )?;
                let jac = eqn.rhs().jacobian(self.y, t);
                let mut neg_g_t = V::zeros(self.y.len(), self.y.context().clone());
                eqn.rhs().time_partial_inplace(self.y, t, &mut neg_g_t);
                neg_g_t *= scale(-V::T::one());
                eqn.rhs().call_inplace(self.y, t, self.dy);
                solve_consistent_derivative::<LS, _>(
                    &mass,
                    &jac,
                    &algebraic_indices,
                    &neg_g_t,
                    self.dy,
                )?;
            }
        } else {
            eqn.rhs().call_inplace(self.y, t, self.dy);
        }
        self.set_consistent_out(ode_problem);
        Ok(())
    }

    /// Set `dy = f(y, t)` and, if the problem integrates the output, `dg`. This is
    /// [Self::set_consistent] for a problem with no mass matrix, without a linear solver type.
    pub(crate) fn set_consistent_without_mass<Eqn>(&mut self, ode_problem: &OdeSolverProblem<Eqn>)
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
    {
        ode_problem.eqn.rhs().call_inplace(self.y, *self.t, self.dy);
        self.set_consistent_out(ode_problem);
    }

    /// Set `dg` to the output at the current `y`, if the problem integrates the output.
    fn set_consistent_out<Eqn>(&mut self, ode_problem: &OdeSolverProblem<Eqn>)
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
    {
        if !ode_problem.integrate_out {
            return;
        }
        match ode_problem.eqn.out() {
            Some(out) => out.call_inplace(self.y, *self.t, self.dg),
            // with no output function the output is the identity on the state
            None => self.dg.copy_from(self.y),
        }
    }

    /// Make the augmented state `s` (for example the sensitivities) and its time derivative `ds`
    /// consistent with the augmented equations at the current time `t`. This function assumes
    /// that `y` and `dy` are already consistent (for example from [Self::set_consistent]).
    ///
    /// The rules are the same as for [Self::set_consistent], with the augmented rhs `r(s, t)`
    /// (`f_y s + f_p` for forward sensitivities) and the mass matrix of the augmented equations
    /// (`M` for forward sensitivities, `M^T` for the adjoint equations):
    ///
    /// - With no mass matrix, `ds = r(s, t)`.
    /// - With a mass matrix that has no zero diagonal entries, `M ds = r(s, t)`.
    /// - With algebraic states, a Newton solve gives the algebraic part `s_v`. Then `ds` is the
    ///   solution of `A ds = (r_u; -w)`, where `w` is the time derivative of the algebraic rows
    ///   of the augmented rhs along the main trajectory (at constant `s`). This gives `ds_u` and
    ///   the consistent `ds_v`. It needs a consistent `dv`, so call [Self::set_consistent] with
    ///   the same problem first.
    ///
    /// All augmented channels are solved at once. If the augmented equations have an output,
    /// `dsg` is set to the output at the new `s`. The linear and Newton solvers are as for
    /// [Self::set_consistent].
    pub fn set_consistent_augmented<LS, Eqn, AugmentedEqn>(
        &mut self,
        ode_problem: &OdeSolverProblem<Eqn>,
        augmented_eqn: &mut AugmentedEqn,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicit<T = V::T, V = V, C = V::C>,
        AugmentedEqn: AugmentedOdeEquationsImplicit<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        let t = *self.t;
        self.set_augmented_rhs(augmented_eqn);

        let mass = augmented_eqn.mass().map(|m| m.matrix(t));
        if let Some(mass) = mass {
            let (algebraic_indices, _) = mass.partition_indices_by_zero_diagonal();
            if algebraic_indices.is_empty() {
                solve_with_matrix::<LS, _>(&mass, self.ds, false)?;
            } else {
                // every augmented channel at once: the Jacobian is shared by all channels and
                // the solution holds one channel per batch lane
                solve_algebraic_states::<LS, _, _>(
                    ode_problem,
                    &*augmented_eqn,
                    &algebraic_indices,
                    t,
                    self.s,
                    self.ds,
                )?;
                let jac = augmented_eqn.rhs().jacobian(self.s, t);
                let mut neg_w = V::zeros(self.ds.len(), self.ds.context().clone());
                augmented_eqn.rhs_total_time_derivative(
                    self.y, self.dy, self.s, t, *self.h, &mut neg_w, self.ds,
                );
                neg_w *= scale(-V::T::one());
                solve_consistent_derivative::<LS, _>(
                    &mass,
                    &jac,
                    &algebraic_indices,
                    &neg_w,
                    self.ds,
                )?;
            }
        }

        self.set_consistent_augmented_out(augmented_eqn);
        Ok(())
    }

    /// Set `ds = r(s, t)` and, if the augmented equations have an output, `dsg`. This is
    /// [Self::set_consistent_augmented] for augmented equations with no mass matrix, without a
    /// linear solver type.
    pub(crate) fn set_consistent_augmented_without_mass<Eqn, AugmentedEqn>(
        &mut self,
        augmented_eqn: &mut AugmentedEqn,
    ) where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
        AugmentedEqn: AugmentedOdeEquations<Eqn>,
    {
        self.set_augmented_rhs(augmented_eqn);
        self.set_consistent_augmented_out(augmented_eqn);
    }

    /// Update the augmented equations for the current `(y, dy, t)` and set `ds = r(s, t)`, the
    /// augmented rhs at the current `s`.
    fn set_augmented_rhs<Eqn, AugmentedEqn>(&mut self, augmented_eqn: &mut AugmentedEqn)
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
        AugmentedEqn: AugmentedOdeEquations<Eqn>,
    {
        let t = *self.t;
        augmented_eqn.update_rhs_out_state(self.y, self.dy, t);
        augmented_eqn.rhs().call_inplace(self.s, t, self.ds);
    }

    /// Set `dsg` to the output of the augmented equations at the current `s`, if they have an
    /// output.
    fn set_consistent_augmented_out<Eqn, AugmentedEqn>(&mut self, augmented_eqn: &AugmentedEqn)
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
        AugmentedEqn: AugmentedOdeEquations<Eqn>,
    {
        if let Some(out) = augmented_eqn.out() {
            out.call_inplace(self.s, *self.t, self.dsg);
        }
    }

    /// A view of this state with the states and outputs of the first and the second augmented
    /// equations (`s`, `ds`, `sg`, `dsg` and `s2`, `ds2`, `sg2`, `dsg2`) changed over, so that the functions for the first augmented
    /// equations apply to the second.
    fn swap_augmented(&mut self) -> StateRefMut<'_, V> {
        StateRefMut {
            y: &mut *self.y,
            dy: &mut *self.dy,
            g: &mut *self.g,
            dg: &mut *self.dg,
            s: &mut *self.s2,
            ds: &mut *self.ds2,
            sg: &mut *self.sg2,
            dsg: &mut *self.dsg2,
            s2: &mut *self.s,
            ds2: &mut *self.ds,
            sg2: &mut *self.sg,
            dsg2: &mut *self.dsg,
            t: &mut *self.t,
            h: &mut *self.h,
        }
    }

    /// As [Self::set_consistent_augmented], for the second augmented equations `aug2` (see
    /// [crate::AugmentedOdeEquations2]): make `s2` and `ds2` consistent, with the state `s` and
    /// `ds` of the first augmented equations held constant. Call
    /// [Self::set_consistent_augmented] for the first augmented equations first.
    pub fn set_consistent_augmented2<LS, Eqn, Aug2>(
        &mut self,
        ode_problem: &OdeSolverProblem<Eqn>,
        aug2: &mut Aug2,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicit<T = V::T, V = V, C = V::C>,
        Aug2: AugmentedOdeEquationsImplicit<Eqn> + AugmentedOdeEquations2<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        aug2.update_aug_state(self.s, Some(self.ds));
        self.swap_augmented()
            .set_consistent_augmented::<LS, _, _>(ode_problem, aug2)
    }

    /// Set `ds2 = r(s2, t)`: [Self::set_consistent_augmented2] for equations with no mass
    /// matrix, without a linear solver type.
    pub(crate) fn set_consistent_augmented2_without_mass<Eqn, Aug2>(&mut self, aug2: &mut Aug2)
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
        Aug2: AugmentedOdeEquations2<Eqn>,
    {
        aug2.update_aug_state(self.s, Some(self.ds));
        self.swap_augmented()
            .set_consistent_augmented_without_mass(aug2);
    }

    /// Apply the equation set's reset operator to the current state in-place (no mass matrix).
    ///
    /// Applies `op(y, t)` to update `y`, then recomputes `dy = rhs(y, t)` and, if the problem
    /// integrates the output, `dg`.
    /// Only valid for equations without a mass matrix. If a mass matrix is present use
    /// [`Self::apply_reset_with_mass`] instead.
    pub fn apply_reset<Eqn>(&mut self, problem: &OdeSolverProblem<Eqn>) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
    {
        let eqn = &problem.eqn;
        if eqn.mass().is_some() {
            return Err(ode_solver_error!(
                Other,
                "apply_reset cannot be used with a mass matrix; use apply_reset_with_mass instead"
            ));
        }
        let rhs = eqn.rhs();
        let reset = eqn.reset().ok_or_else(|| {
            ode_solver_error!(Other, "No reset operator configured for this problem")
        })?;

        let nstates = rhs.nstates();
        let mut y_out = V::zeros(nstates, rhs.context().clone());
        reset.call_inplace(self.y, *self.t, &mut y_out);
        self.y.copy_from(&y_out);

        self.set_consistent_without_mass(problem);
        Ok(())
    }

    /// Apply the equation set's reset operator to the current state in-place (with mass matrix
    /// support).
    ///
    /// Applies `op(y, t)` to update `y`, then calls [`Self::set_consistent`] to make `y` and
    /// `dy` consistent with the equations (for example `dy = rhs(y, t)` with no mass matrix).
    pub fn apply_reset_with_mass<LS, Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicit<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        let eqn = &problem.eqn;
        let rhs = eqn.rhs();
        let reset = eqn.reset().ok_or_else(|| {
            ode_solver_error!(Other, "No reset operator configured for this problem")
        })?;

        let nstates = rhs.nstates();
        let mut y_out = V::zeros(nstates, rhs.context().clone());
        reset.call_inplace(self.y, *self.t, &mut y_out);
        self.y.copy_from(&y_out);

        self.set_consistent::<LS, _>(problem)
    }

    /// Apply a reset operator to the current state and propagate sensitivities through a
    /// time-dependent root-triggered event correction (no mass matrix).
    ///
    /// After the reset, `dy`, `ds` and the output derivatives `dg` and `dsg` are calculated again
    /// for the new `y` and `s`.
    ///
    /// If a mass matrix is present use [`Self::apply_reset_with_sens_mass`] instead.
    pub fn apply_reset_with_sens<Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        root_idx: usize,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens<T = V::T, V = V, C = V::C>,
    {
        if problem.eqn.mass().is_some() {
            return Err(ode_solver_error!(
                Other,
                "apply_reset_with_sens cannot be used with a mass matrix; use apply_reset_with_sens_mass instead"
            ));
        }
        // checks the seed, so make it before the state changes
        let mut augmented_eqn = SensEquations::new(problem)?;
        self.reset_with_sens(problem, root_idx, |state| state.apply_reset::<Eqn>(problem))?;
        // the reset changes s, so ds = f_y s + f_p and dsg are calculated again
        self.set_consistent_augmented_without_mass(&mut augmented_eqn);
        Ok(())
    }

    /// Apply a reset operator to the current state and propagate sensitivities through a
    /// time-dependent root-triggered event correction, with mass-matrix support.
    ///
    /// Like [`Self::apply_reset_with_sens`] but also handles DAE problems with a mass matrix:
    /// after the reset it calls [`Self::set_consistent`] and
    /// [`Self::set_consistent_augmented`].
    pub fn apply_reset_with_sens_mass<LS, Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        root_idx: usize,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        // checks the seed, so make it before the state changes
        let mut augmented_eqn = SensEquations::new(problem)?;
        self.reset_with_sens(problem, root_idx, |state| {
            state.apply_reset_with_mass::<LS, Eqn>(problem)
        })?;
        // the reset changes s, so ds and dsg are made consistent again
        self.set_consistent_augmented::<LS, _, _>(problem, &mut augmented_eqn)
    }

    /// Set `ydd` to the second time derivative `ÿ` of the state, for a problem with no mass
    /// matrix: `ÿ = f_y ẏ + f_t`, with `ẏ = dy`. See [Self::second_time_derivative].
    pub(crate) fn second_time_derivative_without_mass<Eqn>(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        ydd: &mut V,
    ) where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
    {
        flow_time_derivative(&problem.eqn, self.y, *self.t, self.dy, ydd);
    }

    /// Set `ydd` to the second time derivative `ÿ` of the state. This is the "time
    /// sensitivity" of the state: the time derivative of `M ẏ = f(y, t)` gives
    /// `M ÿ = f_y ẏ + f_t - Ṁ ẏ`. It uses the same rules as
    /// [Self::set_consistent_augmented]:
    ///
    /// - With no mass matrix, `ÿ = f_y ẏ + f_t`, with `ẏ = dy`.
    /// - With a mass matrix that has no zero diagonal entries, `ÿ` is the solution of the
    ///   equation above, with `ẏ = dy`. `Ṁ ẏ` is from [crate::LinearOp::time_partial_inplace]
    ///   of the mass matrix.
    /// - With algebraic states `v`, `ẏ` is the consistent derivative, the solution of
    ///   `A ẏ = (f_u; -g_t)` (see [Self::set_consistent]), and not `dy`: at a root, `dy` is
    ///   the interpolated derivative of the solver, but the differential rows `f_y ẏ` need the
    ///   consistent `v̇`. The second time derivative of the algebraic constraints
    ///   `0 = g(y, t)` gives the algebraic rows `g_y ÿ = -(g_yy[ẏ, ẏ] + 2 g_yt ẏ + g_tt)`.
    ///
    /// `y` must be consistent (for example from [Self::set_consistent]), and also `dy` if
    /// there are no algebraic states.
    pub(crate) fn second_time_derivative<LS, Eqn>(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        ydd: &mut V,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        let eqn = &problem.eqn;
        let Some(mass_op) = eqn.mass() else {
            self.second_time_derivative_without_mass(problem, ydd);
            return Ok(());
        };
        let t = *self.t;
        let mass = mass_op.matrix(t);
        let (algebraic_indices, _) = mass.partition_indices_by_zero_diagonal();
        if algebraic_indices.is_empty() {
            flow_time_derivative(eqn, self.y, t, self.dy, ydd);
            solve_with_matrix::<LS, _>(&mass, ydd, false)?;
            return Ok(());
        }
        let ctx = ydd.context().clone();
        let n = ydd.len();
        let one = V::T::one();
        let rhs = eqn.rhs();
        let jac = rhs.jacobian(self.y, t);
        // both solves below use the same matrix A, so factorise it once
        let mut ls = LS::default();
        ls.set_matrix(&consistent_derivative_matrix(
            &mass,
            &jac,
            &algebraic_indices,
        ))?;

        // the consistent ẏ: A ẏ = (f_u; -g_t)
        let mut dy = rhs.call(self.y, t);
        let mut neg_g_t = rhs.time_partial(self.y, t);
        neg_g_t *= scale(-one);
        dy.copy_from_indices(&neg_g_t, &algebraic_indices);
        ls.solve_in_place(&mut dy)?;

        flow_time_derivative(eqn, self.y, t, &dy, ydd);
        // -(f_yy[ẏ, ẏ] + 2 f_yt ẏ + f_tt): the second derivative with time along (ẏ, 0, 1)
        let mut neg_alg = V::zeros(n, ctx.clone());
        let zero_p = V::zeros(rhs.nparams(), ctx.clone());
        let ones = V::from_element(1, one, ctx);
        hess_with_time_mul(
            &rhs,
            self.y,
            t,
            (&dy, &zero_p, &ones),
            (&dy, &zero_p, &ones),
            &mut neg_alg,
        );
        neg_alg *= scale(-one);
        ydd.copy_from_indices(&neg_alg, &algebraic_indices);
        ls.solve_in_place(ydd)?;
        Ok(())
    }

    /// Apply a reset operator to the current state and propagate the first- and the
    /// second-order forward sensitivities through a time-dependent root-triggered event
    /// correction (no mass matrix).
    ///
    /// The state must hold the second-order sensitivities of [Sens2Equations] in `s2`. After the
    /// reset, `dy`, `ds` and `ds2` are calculated again for the new `y`, `s` and `s2`. See
    /// [Self::apply_reset_with_sens2_mass] for the jump of `s2`.
    ///
    /// If a mass matrix is present use [`Self::apply_reset_with_sens2_mass`] instead.
    pub fn apply_reset_with_sens2<Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        root_idx: usize,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
    {
        if problem.eqn.mass().is_some() {
            return Err(ode_solver_error!(
                Other,
                "apply_reset_with_sens2 cannot be used with a mass matrix; use apply_reset_with_sens2_mass instead"
            ));
        }
        self.reset_with_sens2(
            problem,
            root_idx,
            |state, sens| {
                state.set_consistent_augmented_without_mass(sens);
                Ok(())
            },
            |state, ydd| {
                state.second_time_derivative_without_mass(problem, ydd);
                Ok(())
            },
            |state| state.apply_reset::<Eqn>(problem),
            |state, sens2| {
                state.set_consistent_augmented2_without_mass(sens2);
                Ok(())
            },
        )
    }

    /// Apply a reset operator to the current state and propagate the first- and the
    /// second-order forward sensitivities through a time-dependent root-triggered event
    /// correction, with mass-matrix support (semi-explicit DAEs, as
    /// [Self::apply_reset_with_sens_mass]).
    ///
    /// The first-order jump is the one of [Self::apply_reset_with_sens_mass]. The
    /// second-order jump differentiates the event condition `r(y(τ(p)), p, τ(p)) = 0` and the
    /// reset `y⁺(τ(p)) = G(y⁻(τ(p)), p, τ(p))` one more time. For each pair `(k, l)`, with the
    /// directions with time `ξ_k = (s⁻_k + f⁻ τ_k, v_k, τ_k)` and the second derivative with
    /// time `D̃²` (see [Sens2Equations]):
    ///
    /// ```text
    /// X_kl  = w⁻_kl + ṡ⁻_k τ_l + ṡ⁻_l τ_k + ÿ⁻ τ_k τ_l
    /// τ_kl  = -(r_y X_kl + D̃²r[ξ_k, ξ_l]) / d
    /// w⁺_kl = G_y X_kl + D̃²G[ξ_k, ξ_l] - ṡ⁺_k τ_l - ṡ⁺_l τ_k - ÿ⁺ τ_k τ_l + c τ_kl
    /// ```
    ///
    /// where `d = r_y f⁻ + r_t`, `c = G_y f⁻ + G_t - f⁺` and `τ_k` are the values of the
    /// first-order jump, `ṡ = ds` and `ÿ` is the second time derivative of the state. After the
    /// jump, [Self::set_consistent_augmented2] gives `ds2` (and the algebraic part of `s2`).
    pub fn apply_reset_with_sens2_mass<LS, Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        root_idx: usize,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        self.reset_with_sens2(
            problem,
            root_idx,
            |state, sens| state.set_consistent_augmented::<LS, _, _>(problem, sens),
            |state, ydd| state.second_time_derivative::<LS, _>(problem, ydd),
            |state| state.apply_reset_with_mass::<LS, Eqn>(problem),
            |state, sens2| state.set_consistent_augmented2::<LS, _, _>(problem, sens2),
        )
    }

    /// The shared part of [Self::apply_reset_with_sens2] and
    /// [Self::apply_reset_with_sens2_mass]. The closures make the first-order sensitivities
    /// consistent, calculate `ÿ`, reset `y` and `dy`, and make the second-order sensitivities
    /// consistent.
    fn reset_with_sens2<'p, Eqn>(
        &mut self,
        problem: &'p OdeSolverProblem<Eqn>,
        root_idx: usize,
        consistent_sens: impl Fn(&mut Self, &mut SensEquations<'p, Eqn>) -> Result<(), DiffsolError>,
        second_time_derivative: impl Fn(&Self, &mut V) -> Result<(), DiffsolError>,
        reset_state: impl FnOnce(&mut Self) -> Result<(), DiffsolError>,
        consistent_sens2: impl FnOnce(
            &mut Self,
            &mut Sens2Equations<'p, Eqn>,
        ) -> Result<(), DiffsolError>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
        V: 'p,
    {
        // these check the seed and the pairs, so make them before the state changes
        let mut sens_eqn = SensEquations::new(problem)?;
        let mut sens2_eqn = Sens2Equations::new(problem)?;
        let lanes = sens2_eqn.lanes();
        let nbatch = problem.context().nbatch();
        if self.s2.context().nbatch() != nbatch * lanes.npairs() {
            return Err(ode_solver_error!(StateProblemMismatch));
        }
        let nstates = problem.eqn.rhs().nstates();
        let ctx = problem.context().clone();

        // ṡ⁻ from the equations at (y⁻, s⁻), not the interpolated ds, and ÿ⁻. `X_kl` uses all of
        // ṡ⁻ and ÿ⁻, with their algebraic parts
        consistent_sens(self, &mut sens_eqn)?;
        let ds_minus = self.ds.clone();
        let mut ydd_minus = V::zeros(nstates, ctx.clone());
        second_time_derivative(self, &mut ydd_minus)?;

        let event = self.reset_with_sens(problem, root_idx, reset_state)?;
        // s⁺ and ṡ⁺, and ÿ⁺
        consistent_sens(self, &mut sens_eqn)?;
        let mut ydd_plus = V::zeros(nstates, ctx);
        second_time_derivative(self, &mut ydd_plus)?;

        self.sens2_jump(
            problem,
            sens2_eqn.lanes(),
            root_idx,
            event,
            (&ds_minus, &ydd_minus),
            &ydd_plus,
        );
        consistent_sens2(self, &mut sens2_eqn)
    }

    /// The second-order jump of [Self::apply_reset_with_sens2_mass], for all pairs at once on
    /// the pair lanes: `s2` holds `w⁻` on entry and `w⁺` on exit. `ds` must hold `ṡ⁺`.
    ///
    /// The derivation: `Y_kl = X_kl + f⁻ τ_kl` is the second derivative of `y⁻(τ(p))`, and
    /// `Z_kl = G_y Y_kl + G_t τ_kl + D̃²G[ξ_k, ξ_l]` is the second derivative of `y⁺(τ(p))`. The
    /// time shift back to the fixed time `τ` gives
    /// `w⁺_kl = Z_kl - ṡ⁺_k τ_l - ṡ⁺_l τ_k - ÿ⁺ τ_k τ_l - f⁺ τ_kl`, and the `τ_kl` terms then
    /// give `c τ_kl`. `τ_kl` is from the second derivative of the event condition,
    /// `r_y Y_kl + r_t τ_kl + D̃²r[ξ_k, ξ_l] = 0`.
    fn sens2_jump<Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        lanes: &Sens2Lanes<V>,
        root_idx: usize,
        event: ResetEvent<V>,
        (ds_minus, ydd_minus): (&V, &V),
        ydd_plus: &V,
    ) where
        Eqn: OdeEquationsImplicitHessian<T = V::T, V = V, C = V::C>,
    {
        let eqn = &problem.eqn;
        // reset_with_sens has checked that both are there
        let reset_op = eqn.reset().expect("a reset operator");
        let root_op = eqn.root().expect("a root operator");
        let nstates = eqn.rhs().nstates();
        let one = V::T::one();
        let (t, y) = (*self.t, &event.y_minus);

        let Sens2Event {
            y1,
            y2,
            mut tau1,
            mut tau2,
            mut tau12,
            x,
            tau_kl,
        } = Sens2Event::new(
            &root_op,
            lanes,
            root_idx,
            t,
            (y, &event.f_minus, ydd_minus),
            (&event.s_minus, ds_minus, self.s2),
            (&event.tau, &event.d),
        );
        let (mut ds_plus1, mut ds_plus2) = (lanes.zeros(nstates), lanes.zeros(nstates));
        lanes.gather_sens(self.ds, &mut ds_plus1, &mut ds_plus2);
        let (v1, v2) = lanes.directions();

        // w⁺ = G_y X + D̃²G[ξ_k, ξ_l] - ṡ⁺_k τ_l - ṡ⁺_l τ_k - ÿ⁺ τ_k τ_l + c τ_kl
        let mut d2 = lanes.zeros(nstates);
        hess_with_time_mul(&reset_op, y, t, (&y1, v1, &tau1), (&y2, v2, &tau2), &mut d2);
        let w = &mut *self.s2;
        reset_op.jac_mul_inplace(y, t, &x, w);
        *w += &d2;
        for tau in [&mut tau1, &mut tau2, &mut tau12] {
            *tau *= scale(-one);
        }
        w.batched_axpy(&tau2, &ds_plus1, one);
        w.batched_axpy(&tau1, &ds_plus2, one);
        w.batched_axpy(&tau12, ydd_plus, one);
        w.batched_axpy(&tau_kl, &event.c, one);
    }

    /// The shared part of [`Self::apply_reset_with_sens`] and
    /// [`Self::apply_reset_with_sens_mass`]: `reset_state` resets `y` and `dy`, and this function
    /// applies the event correction to all sensitivity channels. It returns the values of the
    /// correction, for the second-order jump (see [`Self::apply_reset_with_sens2`]).
    fn reset_with_sens<Eqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        root_idx: usize,
        reset_state: impl FnOnce(&mut Self) -> Result<(), DiffsolError>,
    ) -> Result<ResetEvent<V>, DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens<T = V::T, V = V, C = V::C>,
    {
        let eqn = &problem.eqn;
        let rhs = eqn.rhs();
        let reset_op = eqn.reset().ok_or_else(|| {
            ode_solver_error!(Other, "No reset operator configured for this problem")
        })?;
        let root_op = eqn.root().ok_or_else(|| {
            ode_solver_error!(Other, "No root operator configured for this problem")
        })?;

        let nstates = rhs.nstates();
        let ctx = rhs.context().clone();
        if self.s.context().nbatch() != ctx.nbatch() * problem.nsens_directions() {
            return Err(ode_solver_error!(StateProblemMismatch));
        }
        let t = *self.t;
        let y_before = self.y.clone();
        let f_minus = self.dy.clone();
        let s_before = self.s.clone();
        // check the root before the state changes
        let d = root_flow_denominator(
            &root_op,
            root_idx,
            t,
            &y_before,
            &f_minus,
            "reset sensitivity correction",
        )?;

        reset_state(self)?;

        let correction_dir = reset_correction(&reset_op, t, &y_before, &f_minus, &*self.dy);

        // apply reset to all sensitivity channels (shared reset/root Jacobians and `correction_dir`).
        let mut s_plus = V::zeros(nstates, s_before.context().clone());
        let seed = problem.sens_seed.as_ref();
        let mut reset_p = ParamTerm::<Eqn::M>::new(&reset_op, seed);

        reset_op.jac_mul_inplace(&y_before, t, &s_before, &mut s_plus);
        reset_p.update(&reset_op, &y_before, t);
        reset_p.add_to(&mut s_plus);

        let tau_p = root_time_sens(&root_op, root_idx, t, &y_before, &s_before, seed, &d);
        s_plus.batched_axpy(&tau_p, &correction_dir, V::T::one());
        self.s.copy_from(&s_plus);

        Ok(ResetEvent {
            y_minus: y_before,
            f_minus,
            s_minus: s_before,
            tau: tau_p,
            d,
            c: correction_dir,
        })
    }

    /// Propagate adjoint variables through a time-dependent root-triggered reset.
    ///
    /// This helper pulls the reset and root operators from `eqn`, checks that both are
    /// configured, then applies the adjoint event correction.
    ///
    /// This method assumes `self` stores the post-event adjoint state `(lambda^+, q^+)`,
    /// while `fwd_state_minus` and `fwd_state_plus` provide the forward state derivatives
    /// immediately before and after the reset. The terminal-root contribution for a root-defined
    /// segment end must already have been applied with
    /// [`Self::state_mut_adjoint_terminal_root`].
    ///
    /// If the pre-event forward state is `x^-`, the post-event state is `x^+ = g(x^-, t, p)`,
    /// and the active root is `r_k(x^-, t, p) = 0`, define
    /// `f^- = dx^-/dt`,
    /// `f^+ = dx^+/dt`,
    /// `c = g_x f^- + g_t - f^+`,
    /// `d = [r_x f^-]_k + [r_t]_k`,
    /// and, when continuous outputs are being integrated, `l^- = out(x^-, t)` and
    /// `l^+ = out(x^+, t)`.
    ///
    /// For each adjoint channel with post-event adjoint `lambda^+` and post-event parameter
    /// gradient `q^+`, the pre-event values are
    /// `alpha = (lambda^+ · c + l^- - l^+) / d`,
    /// `lambda^- = g_x^T lambda^+ - r_{x,k}^T alpha`,
    /// and
    /// `q^- = q^+ + g_p^T lambda^+ - r_{p,k}^T alpha`.
    ///
    /// Here `g_x = ∂g/∂x`, `g_t = ∂g/∂t`, `g_p = ∂g/∂p`, `r_x = ∂r/∂x`,
    /// `r_t = ∂r/∂t`, and `r_p = ∂r/∂p`, all evaluated at `(x^-, t, p)`.
    /// The `l^- - l^+` term is the running-cost jump contribution at the interior event.
    /// The forward state vectors in `self` are left untouched; `self.s` and `self.sg`
    /// are updated to the pre-event values.
    ///
    /// This function does not change `ds` and `dsg`. After the event, the adjoint equations of
    /// the earlier segment apply, and these can be different from `eqn` (for example after a
    /// change of model). Thus, to make the state consistent, call
    /// [Self::set_consistent_augmented] with those adjoint equations after this function.
    /// [crate::AdjointOdeSolverMethod::apply_reset_with_adjoint] does this for you.
    ///
    /// # Errors
    /// Returns an error if the equations have a mass matrix: use
    /// [Self::apply_reset_with_adjoint_mass] for them.
    pub fn apply_reset_with_adjoint<Eqn>(
        &mut self,
        eqn: &Eqn,
        root_idx: usize,
        fwd_state_minus: StateRef<'_, V>,
        fwd_state_plus: StateRef<'_, V>,
        integrate_out: bool,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint<T = V::T, V = V, C = V::C>,
    {
        if eqn.mass().is_some() {
            return Err(ode_solver_error!(MassMatrixNotSupported));
        }
        let w = Self::reset_adjoint_jump(
            eqn,
            root_idx,
            fwd_state_minus,
            fwd_state_plus,
            integrate_out,
            self.s,
            self.sg,
        )?;
        self.s.copy_from(&w);
        Ok(())
    }

    /// [Self::apply_reset_with_adjoint] for equations with or without a mass matrix, and with
    /// or without algebraic states. `adjoint_eqn` are the adjoint equations of the segment before
    /// the reset: they must give the forward state `y⁻` at the reset time (as the adjoint
    /// equations of the backward pass do after the segment after the reset is removed).
    ///
    /// The adjoint pairs with the forward sensitivities only through `μ = Mᵀλ`, and the
    /// sensitivities of the algebraic states follow from the differential ones (the forward
    /// reset solves the algebraic states again). Thus, with the values of
    /// [Self::apply_reset_with_adjoint]:
    ///
    /// ```text
    /// μ⁺ = Mᵀ λ⁺
    /// α  = (μ⁺ · c + l⁻ - l⁺) / d
    /// w  = G_xᵀ μ⁺ - r_{x,k}ᵀ α
    /// q⁻ = q⁺ + G_pᵀ μ⁺ - r_{p,k}ᵀ α
    /// ```
    ///
    /// and `λ⁻` is the solution of `Mᵀ λ⁻ = w` on the differential states, with the algebraic
    /// part of `w` moved onto the differential states by the algebraic constraint (this also
    /// adds a term to `q⁻`). Then [Self::set_consistent_augmented] gives the algebraic part of
    /// `λ⁻`, `ds` and `dsg`. With no mass matrix, `μ = λ` and this is
    /// [Self::apply_reset_with_adjoint], followed by [Self::set_consistent_augmented].
    pub fn apply_reset_with_adjoint_mass<LS, Eqn, AugEqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AugEqn,
        root_idx: usize,
        fwd_state_minus: StateRef<'_, V>,
        fwd_state_plus: StateRef<'_, V>,
    ) -> Result<(), DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint<T = V::T, V = V, C = V::C>,
        AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        self.apply_reset_with_adjoint_mass_nu::<LS, _, _>(
            problem,
            adjoint_eqn,
            root_idx,
            fwd_state_minus,
            fwd_state_plus,
        )?;
        Ok(())
    }

    /// [Self::apply_reset_with_adjoint_mass], which also returns the projection, factorised at
    /// the reset, and the impulse `ν` on the algebraic part of `λ⁻` (see
    /// [AdjointMassProjection::project_add]; `None` with no algebraic states), for the
    /// second-order jump.
    pub(crate) fn apply_reset_with_adjoint_mass_nu<LS, Eqn, AugEqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AugEqn,
        root_idx: usize,
        fwd_state_minus: StateRef<'_, V>,
        fwd_state_plus: StateRef<'_, V>,
    ) -> Result<AdjointResetJump<Eqn::M, LS>, DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint<T = V::T, V = V, C = V::C>,
        AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        let eqn = &problem.eqn;
        let (t, y_minus) = (fwd_state_minus.t, fwd_state_minus.y);
        let mass = adjoint_eqn.mass().map(|m| m.matrix(t));
        let projection = adjoint_projection::<LS, _, _>(
            mass.as_ref(),
            adjoint_eqn,
            self.s,
            t,
            eqn.rhs().nparams(),
        )?;
        // μ⁺ = Mᵀ λ⁺, with the adjoint mass matrix Mᵀ
        let mu = mass.as_ref().map(|mass| {
            let mut mu = V::zeros(self.s.len(), self.s.context().clone());
            mass.gemv(V::T::one(), self.s, V::T::zero(), &mut mu);
            mu
        });
        let mut w = Self::reset_adjoint_jump(
            eqn,
            root_idx,
            fwd_state_minus,
            fwd_state_plus,
            problem.integrate_out,
            mu.as_ref().unwrap_or(self.s),
            self.sg,
        )?;
        self.s.fill(V::T::zero());
        let mut scratch = projection.scratch(self.s.context().clone());
        projection.project_add(
            &mut scratch,
            &mut w,
            self.s,
            self.sg,
            &eqn.rhs(),
            y_minus,
            t,
        )?;
        self.set_consistent_augmented::<LS, _, _>(problem, adjoint_eqn)?;
        let nu = projection.has_algebraic().then_some(w);
        Ok(AdjointResetJump { projection, nu })
    }

    /// The shared part of [Self::apply_reset_with_adjoint] and
    /// [Self::apply_reset_with_adjoint_mass]: with `mu` the post-event adjoint (`λ⁺`, or `Mᵀλ⁺`
    /// with a mass matrix), add `G_pᵀ μ⁺ - r_{p,k}ᵀ α` to `sg` and return
    /// `w = G_xᵀ μ⁺ - r_{x,k}ᵀ α`.
    fn reset_adjoint_jump<Eqn>(
        eqn: &Eqn,
        root_idx: usize,
        fwd_state_minus: StateRef<'_, V>,
        fwd_state_plus: StateRef<'_, V>,
        integrate_out: bool,
        mu: &V,
        sg: &mut V,
    ) -> Result<V, DiffsolError>
    where
        Eqn: OdeEquationsImplicitAdjoint<T = V::T, V = V, C = V::C>,
    {
        let reset_op = eqn.reset().ok_or_else(|| {
            ode_solver_error!(Other, "No reset operator configured for this problem")
        })?;
        let root_op = eqn.root().ok_or_else(|| {
            ode_solver_error!(Other, "No root operator configured for this problem")
        })?;

        let t_event = fwd_state_minus.t;
        let y_minus = fwd_state_minus.y;
        let y_plus = fwd_state_plus.y;
        let f_minus = fwd_state_minus.dy;
        let f_plus = fwd_state_plus.dy;
        let aug_ctx = mu.context().clone();
        let nstates = y_minus.len();
        let nparams = eqn.rhs().nparams();

        let d = root_flow_denominator(
            &root_op,
            root_idx,
            t_event,
            y_minus,
            f_minus,
            "reset adjoint correction",
        )?;
        let correction_dir = reset_correction(&reset_op, t_event, y_minus, f_minus, f_plus);

        let root_basis = adjoint_reset_root_basis(
            eqn,
            root_idx,
            t_event,
            (y_minus, y_plus),
            (&correction_dir, &d),
            mu,
            integrate_out,
        );
        let mut reset_adj = V::zeros(nstates, aug_ctx.clone());
        let mut root_adj = V::zeros(nstates, aug_ctx.clone());
        let mut reset_sens_adj = V::zeros(nparams, aug_ctx.clone());
        let mut root_sens_adj = V::zeros(nparams, aug_ctx);

        // the adjoint methods give the negative transpose
        reset_op.jac_transpose_mul_inplace(y_minus, t_event, mu, &mut reset_adj);
        reset_op.sens_transpose_mul_inplace(y_minus, t_event, mu, &mut reset_sens_adj);
        root_op.jac_transpose_mul_inplace(y_minus, t_event, &root_basis, &mut root_adj);
        root_op.sens_transpose_mul_inplace(y_minus, t_event, &root_basis, &mut root_sens_adj);

        // w = G_xᵀ μ⁺ - r_xᵀ α
        root_adj.axpy(-V::T::one(), &reset_adj, V::T::one());
        *sg -= &reset_sens_adj;
        *sg += &root_sens_adj;
        Ok(root_adj)
    }

    /// Add the stop-time correction to the adjoint state at the end of a forward solve that
    /// stopped at root `root_idx` of the root function `r(y, t, p)` (with no reset).
    ///
    /// The stop time `τ(p)` changes with the parameters, so the loss terms at `τ` give the extra
    /// gradient `C τ_p`, with `τ_p = -(r_y s(τ) + r_p) / d` and `d = [r_y f]_k + [r_t]_k`
    /// (`f` the time derivative of the forward state, `k = root_idx`). For each adjoint channel,
    /// with `α = C / d` at entry `k` of the root basis vector, this method adds
    /// `lambda += r_{y,k}^T α` and `q += r_{p,k}^T α` (with the sign of
    /// [NonLinearOpAdjoint::jac_transpose_mul_inplace], which gives `-J^T v`).
    ///
    /// The loss term `C` of each channel is the sum of these terms:
    /// - with `dgdu_at_root`, the data term `C = dgdu · u̇`, with `u̇ = u_y f + u_t`
    ///   (`u̇ = f` with no output function). `dgdu_at_root` holds one vector for each adjoint
    ///   channel: the gradient of the loss at `τ` with respect to the output.
    /// - with `integrate_out`, the integral term `C = u_i(τ)` (output `i` for channel `i`).
    ///
    /// With neither of them there is no correction.
    ///
    /// This function does not change `ds` and `dsg`: call [Self::set_consistent_augmented]
    /// after it. [crate::AdjointOdeSolverMethod::solve_adjoint_backwards_pass] does both, if the
    /// last segment of its path ends at a stop ([crate::SegmentEnd::Stop]).
    ///
    /// # Errors
    /// Returns an error if the equations have a mass matrix (use
    /// [Self::state_mut_adjoint_terminal_root_mass] for them), if `root_idx` is out of bounds or
    /// if `d` is zero.
    ///
    /// # Panics
    /// Panics if the number of adjoint channels does not agree with `dgdu_at_root`, or if it is
    /// larger than the number of outputs for the integral term.
    pub fn state_mut_adjoint_terminal_root<'b, Eqn>(
        &mut self,
        eqn: &Eqn,
        root_idx: usize,
        forward: StateRef<'_, V>,
        integrate_out: bool,
        dgdu_at_root: Option<impl Iterator<Item = V::View<'b>>>,
    ) -> Result<(), DiffsolError>
    where
        V: 'b,
        Eqn: OdeEquationsAdjoint<
            T = V::T,
            V = V,
            C = V::C,
            Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
            Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        >,
    {
        if eqn.mass().is_some() {
            return Err(ode_solver_error!(MassMatrixNotSupported));
        }
        if let Some(corr) =
            self.terminal_root_correction(eqn, root_idx, forward, integrate_out, dgdu_at_root)?
        {
            *self.s += &corr.lambda;
            *self.sg += &corr.q;
        }
        Ok(())
    }

    /// [Self::state_mut_adjoint_terminal_root] for equations with or without a mass matrix,
    /// and with or without algebraic states, followed by [Self::set_consistent_augmented] with
    /// `adjoint_eqn` (the adjoint equations of the last segment, at the stop time).
    ///
    /// The correction `r_{y,k}ᵀ α` is a change of `μ = Mᵀλ`, the part of the adjoint that pairs
    /// with the forward sensitivities. Thus `λ` changes by the solution of `Mᵀ Δλ = r_{y,k}ᵀ α`
    /// on the differential states, with the algebraic part of `r_{y,k}ᵀ α` moved onto the
    /// differential states by the algebraic constraint (this also adds a term to `q`). With no
    /// mass matrix, this is [Self::state_mut_adjoint_terminal_root].
    ///
    /// # Errors
    /// As [Self::state_mut_adjoint_terminal_root], but a mass matrix is supported.
    ///
    /// # Panics
    /// As [Self::state_mut_adjoint_terminal_root].
    pub fn state_mut_adjoint_terminal_root_mass<'b, LS, Eqn, AugEqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AugEqn,
        root_idx: usize,
        forward: StateRef<'_, V>,
        dgdu_at_root: Option<impl Iterator<Item = V::View<'b>>>,
    ) -> Result<(), DiffsolError>
    where
        V: 'b,
        Eqn: OdeEquationsImplicitAdjoint<
            T = V::T,
            V = V,
            C = V::C,
            Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
            Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        >,
        AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        self.state_mut_adjoint_terminal_root_mass_nu::<LS, _, _>(
            problem,
            adjoint_eqn,
            root_idx,
            forward,
            dgdu_at_root,
        )?;
        self.set_consistent_augmented::<LS, _, _>(problem, adjoint_eqn)
    }

    /// [Self::state_mut_adjoint_terminal_root_mass] for the second-order adjoint: it returns the
    /// values of the correction, or `None` if there is no correction, and it does not make the
    /// state consistent (the caller also adds the data jump at the stop first).
    #[allow(clippy::type_complexity)]
    pub(crate) fn state_mut_adjoint_terminal_root_mass_nu<'b, LS, Eqn, AugEqn>(
        &mut self,
        problem: &OdeSolverProblem<Eqn>,
        adjoint_eqn: &mut AugEqn,
        root_idx: usize,
        forward: StateRef<'_, V>,
        dgdu_at_root: Option<impl Iterator<Item = V::View<'b>>>,
    ) -> Result<Option<AdjointStopJump<Eqn::M, LS>>, DiffsolError>
    where
        V: 'b,
        Eqn: OdeEquationsImplicitAdjoint<
            T = V::T,
            V = V,
            C = V::C,
            Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
            Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        >,
        AugEqn: AugmentedOdeEquationsImplicit<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        let eqn = &problem.eqn;
        let (t, y) = (forward.t, forward.y);
        let Some(corr) = self.terminal_root_correction(
            eqn,
            root_idx,
            forward,
            problem.integrate_out,
            dgdu_at_root,
        )?
        else {
            return Ok(None);
        };
        let mut lambda_corr = corr.lambda;
        *self.sg += &corr.q;
        let mass = adjoint_eqn.mass().map(|m| m.matrix(t));
        let projection = adjoint_projection::<LS, _, _>(
            mass.as_ref(),
            adjoint_eqn,
            self.s,
            t,
            eqn.rhs().nparams(),
        )?;
        let mut scratch = projection.scratch(self.s.context().clone());
        projection.project_add(
            &mut scratch,
            &mut lambda_corr,
            self.s,
            self.sg,
            &eqn.rhs(),
            y,
            t,
        )?;
        Ok(Some(AdjointStopJump {
            nu: projection.has_algebraic().then_some(lambda_corr),
            projection,
            alpha: corr.alpha,
        }))
    }

    /// The shared part of [Self::state_mut_adjoint_terminal_root] and
    /// [Self::state_mut_adjoint_terminal_root_mass]: the corrections `r_{y,k}ᵀ α`, `r_{p,k}ᵀ α`
    /// (with the sign of [NonLinearOpAdjoint::jac_transpose_mul_inplace]), or `None` if there is
    /// no correction.
    fn terminal_root_correction<'b, Eqn>(
        &self,
        eqn: &Eqn,
        root_idx: usize,
        forward: StateRef<'_, V>,
        integrate_out: bool,
        dgdu_at_root: Option<impl Iterator<Item = V::View<'b>>>,
    ) -> Result<Option<TerminalRootCorrection<V>>, DiffsolError>
    where
        V: 'b,
        Eqn: OdeEquationsAdjoint<
            T = V::T,
            V = V,
            C = V::C,
            Root: NonLinearOpJacobian<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>
                      + NonLinearOpSensAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
            Out: NonLinearOpAdjoint<T = V::T, V = V, M = Eqn::M, C = V::C>,
        >,
    {
        if dgdu_at_root.is_none() && !integrate_out {
            return Ok(None);
        }
        let Some(root_op) = eqn.root() else {
            return Ok(None);
        };

        let nbatch = eqn.context().nbatch();
        let aug_ctx = self.s.context().clone();
        let nlanes = aug_ctx.nbatch();
        assert!(
            nlanes.is_multiple_of(nbatch)
                && self.sg.context().nbatch() == nlanes
                && self.dsg.context().nbatch() == nlanes,
            "adjoint state lanes do not agree with the problem batch count"
        );
        let nchannels = nlanes / nbatch;

        let nroots = root_op.nout();
        let d = root_flow_denominator(
            &root_op,
            root_idx,
            forward.t,
            forward.y,
            forward.dy,
            "terminal root adjoint correction",
        )?;
        let mut root_basis = V::zeros(nroots, aug_ctx.clone());
        if let Some(dgdu_at_root) = dgdu_at_root {
            let dgdu_at_root: Vec<_> = dgdu_at_root.collect();
            assert_eq!(
                dgdu_at_root.len(),
                nchannels,
                "one dgdu vector is necessary for each adjoint channel"
            );
            let f = forward.dy;
            // with no output function the output is the state
            let mut dgdu = V::zeros(eqn.nout(), aug_ctx.clone());
            scatter_channels(dgdu_at_root.into_iter(), nchannels, &mut dgdu);
            match eqn.out() {
                Some(out_op) => {
                    // -u_y^T dgdu
                    let mut neg_uy_dgdu = V::zeros(eqn.rhs().nstates(), aug_ctx.clone());
                    out_op.jac_transpose_mul_inplace(forward.y, forward.t, &dgdu, &mut neg_uy_dgdu);
                    let u_t = out_op.time_partial(forward.y, forward.t);
                    root_basis.for_each_batch(
                        [&dgdu, &neg_uy_dgdu, f, &u_t, &d],
                        |basis, [dgdu, neg_uy_dgdu, f, u_t, d], _| {
                            basis[root_idx] = (dot(dgdu, u_t) - dot(neg_uy_dgdu, f)) / d[0];
                        },
                    );
                }
                None => {
                    root_basis.for_each_batch([&dgdu, f, &d], |basis, [dgdu, f, d], _| {
                        basis[root_idx] = dot(dgdu, f) / d[0];
                    });
                }
            }
        }
        if integrate_out {
            // with no output function the integrated output is the identity on the state
            let out = match eqn.out() {
                Some(out_op) => out_op.call(forward.y, forward.t),
                None => forward.y.clone(),
            };
            // output `i` for channel `i`, as in the adjoint equations
            root_basis.for_each_batch([&out, &d], |basis, [out, d], lane| {
                basis[root_idx] += channel_output(out, lane % nchannels) / d[0];
            });
        }

        let nstates = eqn.rhs().nstates();
        let nparams = eqn.rhs().nparams();
        let mut lambda_corr = V::zeros(nstates, aug_ctx.clone());
        let mut q_corr = V::zeros(nparams, aug_ctx);
        root_op.jac_transpose_mul_inplace(forward.y, forward.t, &root_basis, &mut lambda_corr);
        root_op.sens_transpose_mul_inplace(forward.y, forward.t, &root_basis, &mut q_corr);
        Ok(Some(TerminalRootCorrection {
            lambda: lambda_corr,
            q: q_corr,
            alpha: root_basis,
        }))
    }

    /// compute size of first step based on alg in Hairer, Norsett, Wanner
    /// Solving Ordinary Differential Equations I, Nonstiff Problems
    /// Section II.4.2
    /// Note: this assumes that the state is already consistent with the algebraic constraints
    /// and y and dy are already set appropriately
    pub fn set_step_size<Eqn>(
        &mut self,
        h0: Eqn::T,
        atol: &Eqn::V,
        rtol: Eqn::T,
        eqn: &Eqn,
        solver_order: usize,
    ) where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
    {
        let is_neg_h = h0 < Eqn::T::zero();
        let (h0, h1) = {
            let y0 = &*self.y;
            let t0 = *self.t;
            let f0 = &*self.dy;

            let d0 = y0.squared_norm(y0, atol, rtol).sqrt();
            let d1 = f0.squared_norm(y0, atol, rtol).sqrt();

            let h0 = if d0 < Eqn::T::from_f64(1e-5).unwrap() || d1 < Eqn::T::from_f64(1e-5).unwrap()
            {
                Eqn::T::from_f64(1e-6).unwrap()
            } else {
                Eqn::T::from_f64(0.01).unwrap() * (d0 / d1)
            };

            // make sure we preserve the sign of h0
            let f1 = if is_neg_h {
                let y1 = f0.clone() * scale(-h0) + y0;
                let t1 = t0 - h0;
                eqn.rhs().call(&y1, t1)
            } else {
                let y1 = f0.clone() * scale(h0) + y0;
                let t1 = t0 + h0;
                eqn.rhs().call(&y1, t1)
            };

            let df = f1 - f0;
            let d2 = df.squared_norm(y0, atol, rtol).sqrt() / h0.abs();

            let mut max_d = d2;
            if max_d < d1 {
                max_d = d1;
            }
            let h1 = if max_d < Eqn::T::from_f64(1e-15).unwrap() {
                let h1 = h0 * Eqn::T::from_f64(1e-3).unwrap();
                if h1 < Eqn::T::from_f64(1e-6).unwrap() {
                    Eqn::T::from_f64(1e-6).unwrap()
                } else {
                    h1
                }
            } else {
                (Eqn::T::from_f64(0.01).unwrap() / max_d)
                    .pow(Eqn::T::one() / Eqn::T::from_f64(1.0 + solver_order as f64).unwrap())
            };
            (h0, h1)
        };

        *self.h = Eqn::T::from_f64(100.0).unwrap() * h0;
        if *self.h > h1 {
            *self.h = h1;
        }

        if is_neg_h {
            *self.h = -*self.h;
        }
    }

    pub(crate) fn cap_initial_step_size(
        &mut self,
        options: &crate::OdeSolverOptions<V::T>,
    ) -> Result<(), DiffsolError> {
        if !options.fixed_step {
            *self.h = super::config::limit_timestep(*self.h, V::T::one(), options.max_timestep)?;
        }
        Ok(())
    }
}

/// State for the ODE solver, containing:
/// - the current solution `y`
/// - the derivative of the solution wrt time `dy`
/// - the current integral of the output function `g`
/// - the current derivative of the integral of the output function wrt time `dg`
/// - the current time `t`
/// - the current step size `h`,
/// - the sensitivity vectors `s`, one per augmented channel in its batch lanes (see
///   [`crate::AugmentedOdeEquations`])
/// - the derivative of the sensitivity vectors wrt time `ds`
///
pub trait OdeSolverState<V: Vector>: Clone + Sized + Send {
    /// Get an immutable reference to the state.
    fn as_ref(&self) -> StateRef<'_, V>;
    /// Get a mutable reference to the state.
    fn as_mut(&mut self) -> StateRefMut<'_, V>;
    /// Convert the state into a common state representation.
    fn into_common(self) -> StateCommon<V>;
    /// Create a new state from a common state representation.
    fn new_from_common(state: StateCommon<V>) -> Self;

    /// A state with the same shapes and step data as this one, and every vector zeroed.
    ///
    /// Used to allocate cotangent states for [crate::StepVjp].
    fn zeros_like(&self) -> Self {
        self.zeros_like_with_directions(1)
            .expect("a state's own lane count is a valid context")
    }

    /// Like [Self::zeros_like], but with `ndirections` lanes for every lane of this state: a
    /// cotangent carrying that many directions through [crate::StepVjp] at once. Lane `b * ndirections + k` holds direction `k` of batch `b`.
    fn zeros_like_with_directions(&self, ndirections: usize) -> Result<Self, DiffsolError> {
        let mut z = self.clone();
        let zm = z.as_mut();
        for v in [
            zm.y, zm.dy, zm.g, zm.dg, zm.s, zm.ds, zm.sg, zm.dsg, zm.s2, zm.ds2, zm.sg2, zm.dsg2,
        ] {
            *v = zeros_with_directions(v, ndirections)?;
        }
        Ok(z)
    }

    /// Set the ODE problem for the state, allocating any necessary data structures.
    fn set_problem<Eqn: OdeEquations>(
        &mut self,
        ode_problem: &OdeSolverProblem<Eqn>,
    ) -> Result<(), DiffsolError>;

    /// Set the augmented ODE problem (for sensitivities) for the state.
    fn set_augmented_problem<Eqn: OdeEquations, AugmentedEqn: AugmentedOdeEquations<Eqn>>(
        &mut self,
        ode_problem: &OdeSolverProblem<Eqn>,
        augmented_eqn: &AugmentedEqn,
    ) -> Result<(), DiffsolError>;

    /// Check that the second augmented equations `aug2`, solved after the first augmented
    /// equations `augmented_eqn`, are supported (see [crate::AugmentedOdeEquations2]), and that
    /// their state in the state is consistent with the given ODE problem.
    fn check_sens2_consistent_with_problem<
        Eqn: OdeEquations,
        AugmentedEqn: AugmentedOdeEquations<Eqn>,
        Aug2: AugmentedOdeEquations2<Eqn>,
    >(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        augmented_eqn: &AugmentedEqn,
        aug2: &Aug2,
    ) -> Result<(), DiffsolError> {
        if aug2.integrate_main_eqn() != augmented_eqn.integrate_main_eqn() {
            return Err(ode_solver_error!(
                Other,
                "The second augmented equations must integrate the main equations if and only if the first augmented equations do"
            ));
        }
        if aug2.include_in_error_control() || aug2.include_out_in_error_control() {
            return Err(ode_solver_error!(
                Other,
                "The second augmented equations and their output must not be in error control"
            ));
        }
        let state = self.as_ref();
        let nlanes = problem.context().nbatch() * aug2.max_index();
        let nstates = problem.eqn.rhs().nstates();
        for v in [state.s2, state.ds2] {
            if v.context().nbatch() != nlanes || v.len() != nstates {
                return Err(ode_solver_error!(StateProblemMismatch));
            }
        }
        let nout = aug2.out().map_or(0, |out| out.nout());
        for v in [state.sg2, state.dsg2] {
            if v.len() != nout || (nout > 0 && v.context().nbatch() != nlanes) {
                return Err(ode_solver_error!(StateProblemMismatch));
            }
        }
        Ok(())
    }

    /// Check that the state is consistent with the given ODE problem.
    fn check_consistent_with_problem<Eqn: OdeEquations>(
        &self,
        problem: &OdeSolverProblem<Eqn>,
    ) -> Result<(), DiffsolError> {
        if self.as_ref().y.len() != problem.eqn.rhs().nstates() {
            return Err(ode_solver_error!(StateProblemMismatch));
        }
        if self.as_ref().dy.len() != problem.eqn.rhs().nstates() {
            return Err(ode_solver_error!(StateProblemMismatch));
        }
        Ok(())
    }

    /// Check that the sensitivity vectors in the state are consistent with the given ODE problem.
    fn check_sens_consistent_with_problem<
        Eqn: OdeEquations,
        AugmentedEqn: AugmentedOdeEquations<Eqn>,
    >(
        &self,
        problem: &OdeSolverProblem<Eqn>,
        augmented_eqn: &AugmentedEqn,
    ) -> Result<(), DiffsolError> {
        let state = self.as_ref();
        let nlanes = problem.context().nbatch() * augmented_eqn.max_index();
        let nstates = problem.eqn.rhs().nstates();
        for v in [state.s, state.ds] {
            if v.context().nbatch() != nlanes || v.len() != nstates {
                return Err(ode_solver_error!(StateProblemMismatch));
            }
        }
        Ok(())
    }

    /// Create a new solver state from an ODE problem.
    /// This function will set the initial step size based on the given solver.
    /// If you want to create a state without this default initialisation, use [Self::new_without_initialise] instead.
    /// You can then use [`StateRefMut::set_consistent`] and [StateRefMut::set_step_size] to set the state up if you need to.
    fn new<Eqn>(
        ode_problem: &OdeSolverProblem<Eqn>,
        solver_order: usize,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
    {
        let mut ret = Self::new_without_initialise(ode_problem)?;
        ret.set_initial_step_size(ode_problem, solver_order);
        ret.as_mut()
            .cap_initial_step_size(&ode_problem.ode_options)?;
        Ok(ret)
    }

    /// Create a new solver state from an ODE problem, consistent with the equations of the
    /// problem: see [`StateRefMut::set_consistent`]. This takes the mass matrix into account
    /// (`dy = M^-1 f` if `M` has no zero diagonal entries) and solves for the algebraic states,
    /// using a default nonlinear solver. It also calculates the derivative of the algebraic
    /// states.
    /// It will also set the initial step size based on the given solver.
    /// If you want to create a state without this default initialisation, use [Self::new_without_initialise] instead.
    /// You can then use [`StateRefMut::set_consistent`] and [StateRefMut::set_step_size] to set the state up if you need to.
    fn new_and_consistent<LS, Eqn>(
        ode_problem: &OdeSolverProblem<Eqn>,
        solver_order: usize,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquationsImplicit<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        let mut ret = Self::new_without_initialise(ode_problem)?;
        // with no mass matrix the state from new_without_initialise is already consistent
        if ode_problem.eqn.mass().is_some() {
            ret.as_mut().set_consistent::<LS, _>(ode_problem)?;
        }
        ret.set_initial_step_size(ode_problem, solver_order);
        ret.as_mut()
            .cap_initial_step_size(&ode_problem.ode_options)?;
        Ok(ret)
    }

    /// Create a new solver state from an ODE problem with sensitivity equations.
    /// Like [Self::new_without_initialise_augmented], this assumes that the mass matrix is the
    /// identity: it does not solve for the algebraic states, and `dy = f(y)`,
    /// `ds = f_y s + f_p`. Use [Self::new_with_sensitivities_and_consistent] for a consistent
    /// state.
    /// It will also set the initial step size based on the given solver.
    fn new_with_sensitivities<Eqn>(
        ode_problem: &OdeSolverProblem<Eqn>,
        solver_order: usize,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens<T = V::T, V = V, C = V::C>,
    {
        let mut augmented_eqn = SensEquations::new(ode_problem)?;
        Self::new_with_augmented(ode_problem, &mut augmented_eqn, solver_order)
    }

    /// As [Self::new_with_sensitivities], for any augmented equations: the augmented state is
    /// from [Self::new_without_initialise_augmented], which assumes that the mass matrix is the
    /// identity.
    fn new_with_augmented<Eqn, AugmentedEqn>(
        ode_problem: &OdeSolverProblem<Eqn>,
        augmented_eqn: &mut AugmentedEqn,
        solver_order: usize,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
        AugmentedEqn: AugmentedOdeEquations<Eqn>,
    {
        let ret = Self::new_without_initialise_augmented(ode_problem, augmented_eqn)?;
        ret.with_initial_step_size(ode_problem, solver_order)
    }

    /// Create a new solver state from an ODE problem with sensitivity equations, making both the
    /// main state and the sensitivities consistent with the equations of the problem: see
    /// [`StateRefMut::set_consistent`] and [`StateRefMut::set_consistent_augmented`].
    fn new_with_sensitivities_and_consistent<LS, Eqn>(
        ode_problem: &OdeSolverProblem<Eqn>,
        solver_order: usize,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquationsImplicitSens<T = V::T, V = V, C = V::C>,
        LS: LinearSolver<Eqn::M>,
    {
        let mut augmented_eqn = SensEquations::new(ode_problem)?;
        Self::new_with_augmented_and_consistent::<LS, _, _>(
            ode_problem,
            &mut augmented_eqn,
            solver_order,
        )
    }

    /// As [Self::new_with_sensitivities_and_consistent], for any augmented equations: see
    /// [`StateRefMut::set_consistent`] and [`StateRefMut::set_consistent_augmented`].
    fn new_with_augmented_and_consistent<LS, Eqn, AugmentedEqn>(
        ode_problem: &OdeSolverProblem<Eqn>,
        augmented_eqn: &mut AugmentedEqn,
        solver_order: usize,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquationsImplicit<T = V::T, V = V, C = V::C>,
        AugmentedEqn: AugmentedOdeEquationsImplicit<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        let mut ret = Self::new_without_initialise_augmented(ode_problem, augmented_eqn)?;
        // with no mass matrix the state from new_without_initialise_augmented is already
        // consistent
        if ode_problem.eqn.mass().is_some() {
            ret.as_mut().set_consistent::<LS, _>(ode_problem)?;
            ret.as_mut()
                .set_consistent_augmented::<LS, _, _>(ode_problem, augmented_eqn)?;
        }
        ret.with_initial_step_size(ode_problem, solver_order)
    }

    /// As [Self::new_with_augmented], with second augmented equations `aug2` (see
    /// [crate::AugmentedOdeEquations2]) as well: the state of `aug2` is from
    /// [Self::new_without_initialise_augmented2], which assumes that the mass matrix is the
    /// identity.
    fn new_with_augmented2<Eqn, AugmentedEqn, Aug2>(
        ode_problem: &OdeSolverProblem<Eqn>,
        augmented_eqn: &mut AugmentedEqn,
        aug2: &mut Aug2,
        solver_order: usize,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
        AugmentedEqn: AugmentedOdeEquations<Eqn>,
        Aug2: AugmentedOdeEquations2<Eqn>,
    {
        let ret = Self::new_without_initialise_augmented2(ode_problem, augmented_eqn, aug2)?;
        ret.with_initial_step_size(ode_problem, solver_order)
    }

    /// As [Self::new_with_augmented_and_consistent], with second augmented equations `aug2` (see
    /// [crate::AugmentedOdeEquations2]) as well: see
    /// [`StateRefMut::set_consistent_augmented2`].
    fn new_with_augmented2_and_consistent<LS, Eqn, AugmentedEqn, Aug2>(
        ode_problem: &OdeSolverProblem<Eqn>,
        augmented_eqn: &mut AugmentedEqn,
        aug2: &mut Aug2,
        solver_order: usize,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquationsImplicit<T = V::T, V = V, C = V::C>,
        AugmentedEqn: AugmentedOdeEquationsImplicit<Eqn>,
        Aug2: AugmentedOdeEquationsImplicit<Eqn> + AugmentedOdeEquations2<Eqn>,
        LS: LinearSolver<Eqn::M>,
    {
        let mut ret = Self::new_without_initialise_augmented2(ode_problem, augmented_eqn, aug2)?;
        // with no mass matrix the state from new_without_initialise_augmented2 is already
        // consistent
        if ode_problem.eqn.mass().is_some() {
            let mut state = ret.as_mut();
            state.set_consistent::<LS, _>(ode_problem)?;
            state.set_consistent_augmented::<LS, _, _>(ode_problem, augmented_eqn)?;
            state.set_consistent_augmented2::<LS, _, _>(ode_problem, aug2)?;
        }
        ret.with_initial_step_size(ode_problem, solver_order)
    }

    /// Create a new solver state from an ODE problem, without any initialisation apart from setting the initial time state vector y,
    /// the initial time derivative dy and if applicable the sensitivity vectors s.
    /// The state assumes that the mass matrix is the identity: `dy = f(y)`, and the algebraic
    /// states are not solved for. Use [`StateRefMut::set_consistent`] to make it consistent.
    /// This is useful if you want to set up the state yourself, or if you want to use a different nonlinear solver to make the state consistent,
    /// or if you want to set the step size yourself or based on the exact order of the solver.
    fn new_without_initialise<Eqn>(
        ode_problem: &OdeSolverProblem<Eqn>,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
    {
        let t = ode_problem.t0;
        let h = ode_problem.h0;
        let y = ode_problem.eqn.init().call(t);
        let zeros = |n| V::zeros(n, y.context().clone());
        // with no output function the integrated output is the identity on the state
        let nout = if ode_problem.integrate_out {
            ode_problem.eqn.out().map_or(y.len(), |out| out.nout())
        } else {
            0
        };
        let state = StateCommon {
            dy: zeros(y.len()),
            g: zeros(nout),
            dg: zeros(nout),
            s: zeros(0),
            ds: zeros(0),
            sg: zeros(0),
            dsg: zeros(0),
            s2: zeros(0),
            ds2: zeros(0),
            sg2: zeros(0),
            dsg2: zeros(0),
            y,
            t,
            h,
        };
        let mut state = Self::new_from_common(state);
        state.as_mut().set_consistent_without_mass(ode_problem);
        Ok(state)
    }

    /// Create a new solver state with augmented equations (sensitivities) from an ODE problem, without making the augmented state consistent.
    /// As [Self::new_without_initialise], this assumes that the mass matrix is the identity:
    /// `s` is from the augmented initial operator, `ds` is the augmented rhs at `s` (for example
    /// `f_y s + f_p`), and `dsg` is the augmented output at `s`.
    /// Use [`StateRefMut::set_consistent_augmented`] to make it consistent.
    fn new_without_initialise_augmented<Eqn, AugmentedEqn>(
        ode_problem: &OdeSolverProblem<Eqn>,
        augmented_eqn: &mut AugmentedEqn,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
        AugmentedEqn: AugmentedOdeEquations<Eqn>,
    {
        let state = Self::new_without_initialise(ode_problem)?.into_common();
        Ok(Self::initialise_augmented_state(augmented_eqn, state))
    }

    /// Create a new solver state with augmented equations from an ODE problem, evaluating the
    /// augmented initial/output operators at a caller-supplied time while leaving the base state
    /// allocation behavior unchanged.
    fn new_without_initialise_augmented_at<Eqn, AugmentedEqn>(
        ode_problem: &OdeSolverProblem<Eqn>,
        augmented_eqn: &mut AugmentedEqn,
        t: V::T,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
        AugmentedEqn: AugmentedOdeEquations<Eqn>,
    {
        let mut state = Self::new_without_initialise(ode_problem)?.into_common();
        state.t = t;
        Ok(Self::initialise_augmented_state(augmented_eqn, state))
    }

    /// Allocate the augmented part of `state`, set `s` from the augmented initial operator, and
    /// set `ds` and `dsg` as if the augmented equations have no mass matrix.
    fn initialise_augmented_state<Eqn, AugmentedEqn>(
        augmented_eqn: &mut AugmentedEqn,
        mut state: StateCommon<V>,
    ) -> Self
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
        AugmentedEqn: AugmentedOdeEquations<Eqn>,
    {
        let nstates = augmented_eqn.rhs().nstates();
        let nout = augmented_eqn.out().map_or(0, |out| out.nout());
        let aug_ctx = augmented_eqn.aug_context().clone();
        // all channels at once: the augmented init operator writes every batch lane
        state.s = V::zeros(nstates, aug_ctx.clone());
        augmented_eqn.init().call_inplace(state.t, &mut state.s);
        state.ds = V::zeros(nstates, aug_ctx.clone());
        state.sg = V::zeros(nout, aug_ctx.clone());
        state.dsg = V::zeros(nout, aug_ctx);
        let mut state = Self::new_from_common(state);
        state
            .as_mut()
            .set_consistent_augmented_without_mass(augmented_eqn);
        state
    }

    /// As [Self::new_without_initialise_augmented], with second augmented equations `aug2` (see
    /// [crate::AugmentedOdeEquations2]) as well: `s2` is from the initial operator of `aug2`,
    /// and `ds2` is the rhs of `aug2` at `s2`, with the state `s` of the first augmented
    /// equations.
    fn new_without_initialise_augmented2<Eqn, AugmentedEqn, Aug2>(
        ode_problem: &OdeSolverProblem<Eqn>,
        augmented_eqn: &mut AugmentedEqn,
        aug2: &mut Aug2,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
        AugmentedEqn: AugmentedOdeEquations<Eqn>,
        Aug2: AugmentedOdeEquations2<Eqn>,
    {
        let state =
            Self::new_without_initialise_augmented(ode_problem, augmented_eqn)?.into_common();
        Ok(Self::initialise_augmented2_state(aug2, state))
    }

    /// As [Self::new_without_initialise_augmented2], at the time `t` (see
    /// [Self::new_without_initialise_augmented_at]).
    fn new_without_initialise_augmented2_at<Eqn, AugmentedEqn, Aug2>(
        ode_problem: &OdeSolverProblem<Eqn>,
        augmented_eqn: &mut AugmentedEqn,
        aug2: &mut Aug2,
        t: V::T,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
        AugmentedEqn: AugmentedOdeEquations<Eqn>,
        Aug2: AugmentedOdeEquations2<Eqn>,
    {
        let state =
            Self::new_without_initialise_augmented_at(ode_problem, augmented_eqn, t)?.into_common();
        Ok(Self::initialise_augmented2_state(aug2, state))
    }

    /// Allocate the part of `state` for the second augmented equations `aug2`, set `s2` from the
    /// initial operator of `aug2`, and set `ds2` and `dsg2` as if `aug2` has no mass matrix,
    /// with the state `s` of the first augmented equations.
    fn initialise_augmented2_state<Eqn, Aug2>(aug2: &mut Aug2, mut state: StateCommon<V>) -> Self
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
        Aug2: AugmentedOdeEquations2<Eqn>,
    {
        let nstates = aug2.rhs().nstates();
        let nout = aug2.out().map_or(0, |out| out.nout());
        let aug_ctx = aug2.aug_context().clone();
        state.s2 = V::zeros(nstates, aug_ctx.clone());
        aug2.init().call_inplace(state.t, &mut state.s2);
        state.ds2 = V::zeros(nstates, aug_ctx.clone());
        state.sg2 = V::zeros(nout, aug_ctx.clone());
        state.dsg2 = V::zeros(nout, aug_ctx);
        let mut state = Self::new_from_common(state);
        state.as_mut().set_consistent_augmented2_without_mass(aug2);
        state
    }

    /// [Self::set_initial_step_size], then cap the step size with the options of `ode_problem`.
    fn with_initial_step_size<Eqn>(
        mut self,
        ode_problem: &OdeSolverProblem<Eqn>,
        solver_order: usize,
    ) -> Result<Self, DiffsolError>
    where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
    {
        self.set_initial_step_size(ode_problem, solver_order);
        self.as_mut()
            .cap_initial_step_size(&ode_problem.ode_options)?;
        Ok(self)
    }

    /// Set the step size of a new state made from `ode_problem`. With a fixed step size this is
    /// `h0` exactly (the step size of a state made by [Self::new_without_initialise]), else it
    /// is from the heuristic in [Self::set_step_size], starting at `h0`.
    fn set_initial_step_size<Eqn>(
        &mut self,
        ode_problem: &OdeSolverProblem<Eqn>,
        solver_order: usize,
    ) where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
    {
        if !ode_problem.ode_options.fixed_step {
            self.set_step_size(
                ode_problem.h0,
                &ode_problem.atol,
                ode_problem.rtol,
                &ode_problem.eqn,
                solver_order,
            );
        }
    }

    /// compute size of first step based on alg in Hairer, Norsett, Wanner
    /// Solving Ordinary Differential Equations I, Nonstiff Problems
    /// Section II.4.2
    /// Note: this assumes that the state is already consistent with the algebraic constraints
    /// and y and dy are already set appropriately
    fn set_step_size<Eqn>(
        &mut self,
        h0: Eqn::T,
        atol: &Eqn::V,
        rtol: Eqn::T,
        eqn: &Eqn,
        solver_order: usize,
    ) where
        Eqn: OdeEquations<T = V::T, V = V, C = V::C>,
    {
        self.as_mut()
            .set_step_size(h0, atol, rtol, eqn, solver_order);
    }
}

#[cfg(test)]
mod test {
    use super::StateCommon;
    use crate::{
        error::{DiffsolError, OdeSolverError},
        matrix::dense_nalgebra_serial::NalgebraMat,
        ode_equations::test_models::{
            exponential_decay::exponential_decay_problem,
            exponential_decay::exponential_decay_problem_sens_with_non_unit_mass,
            exponential_decay::exponential_decay_with_constant_reset_problem_sens,
            exponential_decay::exponential_decay_with_reset_problem,
            exponential_decay::exponential_decay_with_reset_problem_sens,
            exponential_decay_with_algebraic::exponential_decay_with_algebraic_problem_sens,
            nonlinear_algebraic::{
                nonlinear_algebraic_problem, nonlinear_algebraic_time_dependent_mass_problem,
                power_algebraic_problem,
            },
        },
        op::closure_with_sens::ClosureWithSens,
        BdfState, Context, LinearSolver, Matrix, NalgebraLU, NonLinearOp, OdeBuilder, OdeEquations,
        OdeSolverState, ParameterisedOp, Vector, VectorView, VectorViewMut,
    };
    use num_traits::FromPrimitive;

    /// Run a generic state test for each matrix backend (nalgebra, faer sparse) and for
    /// both `BdfState` and `RkState`.
    macro_rules! consistency_tests {
        ($name:ident) => {
            mod $name {
                #[test]
                fn nalgebra() {
                    type M = crate::NalgebraMat<f64>;
                    type V = crate::NalgebraVec<f64>;
                    type LS = crate::NalgebraLU<f64>;
                    super::$name::<M, crate::BdfState<V>, LS>();
                    super::$name::<M, crate::RkState<V>, LS>();
                }

                #[test]
                fn faer_sparse() {
                    type M = crate::FaerSparseMat<f64>;
                    type V = crate::FaerVec<f64>;
                    type LS = crate::FaerSparseLU<f64>;
                    super::$name::<M, crate::BdfState<V>, LS>();
                    super::$name::<M, crate::RkState<V>, LS>();
                }
            }
        };
    }

    /// The second time derivative of the state: for an ODE, a central difference of
    /// `f(y + e ẏ)`; for the DAE [LogisticDaeReset], the closed form from
    /// `x' = r (x - z)`, `z = x² / k`.
    #[test]
    fn second_time_derivative() {
        use crate::ode_equations::test_models::hessian_models::{
            model_problem, Logistic, LogisticDaeReset,
        };
        type M = NalgebraMat<f64>;
        type V = crate::NalgebraVec<f64>;
        type LS = NalgebraLU<f64>;
        let p = [2.0, 2.0, 1.0];

        let problem = model_problem::<Logistic, M>(&p, 1e-8, 1e-8);
        let mut state = BdfState::<V>::new_and_consistent::<LS, _>(&problem, 1).unwrap();
        let mut ydd = V::zeros(1, *problem.context());
        state
            .as_mut()
            .second_time_derivative::<LS, _>(&problem, &mut ydd)
            .unwrap();
        let rhs = problem.eqn.rhs();
        let e = 1e-6;
        let at = |c: f64| {
            let mut y = state.y.clone();
            y.axpy(c, &state.dy, 1.0);
            rhs.call(&y, 0.0)
        };
        let mut fd = at(e);
        fd -= &at(-e);
        fd *= crate::scale(0.5 / e);
        ydd.assert_eq_st(&fd, 1e-8);

        {
            let problem = model_problem::<LogisticDaeReset, M>(&p, 1e-8, 1e-8);
            let mut state = BdfState::<V>::new_and_consistent::<LS, _>(&problem, 1).unwrap();
            let mut ydd = V::zeros(2, *problem.context());
            state
                .as_mut()
                .second_time_derivative::<LS, _>(&problem, &mut ydd)
                .unwrap();
            let (r, k) = (p[0], p[1]);
            let (x, dx) = (state.y[0], state.dy[0]);
            let dz = 2.0 * x * dx / k;
            assert!((state.dy[1] - dz).abs() < 1e-10);
            let ddx = r * (dx - dz);
            let ddz = 2.0 * (dx * dx + x * ddx) / k;
            ydd.assert_eq_st(&V::from_vec(vec![ddx, ddz], *problem.context()), 1e-10);
        }
    }

    consistency_tests!(test_consistent_initialisation);
    consistency_tests!(test_consistent_initialisation_from_distant_guess);
    consistency_tests!(test_consistent_initialisation_after_a_failed_line_search);

    fn test_consistent_initialisation<M: Matrix, S: OdeSolverState<M::V>, LS: LinearSolver<M>>() {
        let (mut problem, soln) = exponential_decay_with_algebraic_problem_sens::<M>();

        for line_search in [false, true] {
            problem.ic_options.use_linesearch = line_search;

            let s = S::new_and_consistent::<LS, _>(&problem, 1).unwrap();
            s.as_ref().y.assert_eq_norm(
                &soln.solution_points[0].state,
                &problem.atol,
                problem.rtol,
                M::T::from_f64(10.).unwrap(),
            );

            let s = S::new_with_sensitivities_and_consistent::<LS, _>(&problem, 1).unwrap();
            s.as_ref().y.assert_eq_norm(
                &soln.solution_points[0].state,
                &problem.atol,
                problem.rtol,
                M::T::from_f64(10.).unwrap(),
            );
            let sens_soln = soln.sens_solution_points.as_ref().unwrap();
            let nchannels = sens_soln.len();
            let mut s_i = M::V::zeros(s.as_ref().s.len(), problem.context().clone());
            for (i, ssoln) in sens_soln.iter().enumerate() {
                crate::ode_equations::augmented_channel(s.as_ref().s, nchannels, i, &mut s_i);
                s_i.assert_eq_norm(
                    &ssoln[0].state,
                    &problem.atol,
                    problem.rtol,
                    M::T::from_f64(10.).unwrap(),
                );
            }
        }
    }

    consistency_tests!(set_consistent_without_mass_after_state_change);
    consistency_tests!(consistent_with_non_unit_mass);
    consistency_tests!(consistent_algebraic_derivatives);
    consistency_tests!(consistent_algebraic_derivatives_time_dependent_mass);
    consistency_tests!(new_without_initialise_augmented_sets_ds);

    /// #481: with no mass matrix, set_consistent sets dy = f(y) after a change to y.
    fn set_consistent_without_mass_after_state_change<
        M: Matrix<T = f64>,
        S: OdeSolverState<M::V>,
        LS: LinearSolver<M>,
    >() {
        let (problem, _soln) = exponential_decay_problem::<M>(false);
        let mut s = S::new_without_initialise(&problem).unwrap();
        s.as_mut().y.fill(M::T::from_f64(2.0).unwrap());
        s.as_mut().set_consistent::<LS, _>(&problem).unwrap();
        s.as_ref().dy.assert_eq_st(
            &M::V::from_vec(vec![-0.2, -0.2], s.as_ref().dy.context().clone()),
            1e-6,
        );
    }

    /// #480: with a mass matrix M = diag(2, 1), dy = M^-1 f and ds = M^-1 (f_y s + f_p).
    fn consistent_with_non_unit_mass<
        M: Matrix<T = f64>,
        S: OdeSolverState<M::V>,
        LS: LinearSolver<M>,
    >() {
        let (problem, _soln) = exponential_decay_problem_sens_with_non_unit_mass::<M>();
        // f = -k y = (-0.1, -0.1)
        let s = S::new_and_consistent::<LS, _>(&problem, 1).unwrap();
        s.as_ref().y.assert_eq_st(
            &M::V::from_vec(vec![1.0, 1.0], s.as_ref().y.context().clone()),
            1e-6,
        );
        s.as_ref().dy.assert_eq_st(
            &M::V::from_vec(vec![-0.05, -0.1], s.as_ref().dy.context().clone()),
            1e-6,
        );

        let s = S::new_with_sensitivities_and_consistent::<LS, _>(&problem, 1).unwrap();
        s.as_ref().dy.assert_eq_st(
            &M::V::from_vec(vec![-0.05, -0.1], s.as_ref().dy.context().clone()),
            1e-6,
        );
        // one channel per lane: s = dy0/dp = (dy0/dk, dy0/dy0) = ((0, 0), (1, 1))
        s.as_ref().s.assert_eq_st(
            &M::V::from_vec(vec![0.0, 0.0, 1.0, 1.0], s.as_ref().s.context().clone()),
            1e-6,
        );
        // ds_k = M^-1 (-k s_k - y) = M^-1 (-1, -1), ds_y0 = M^-1 (-k s_y0) = M^-1 (-0.1, -0.1)
        s.as_ref().ds.assert_eq_st(
            &M::V::from_vec(
                vec![-0.5, -1.0, -0.05, -0.1],
                s.as_ref().ds.context().clone(),
            ),
            1e-6,
        );
    }

    /// With algebraic states, dv and ds_v are the consistent values. For
    /// `dy/dt = -k y`, `0 = z - y`: `dz = dy_1 = -k y_1` and `ds_z = ds_1 = -y_1` (s = 0).
    fn consistent_algebraic_derivatives<
        M: Matrix<T = f64>,
        S: OdeSolverState<M::V>,
        LS: LinearSolver<M>,
    >() {
        let (problem, _soln) = exponential_decay_with_algebraic_problem_sens::<M>();
        let s = S::new_and_consistent::<LS, _>(&problem, 1).unwrap();
        s.as_ref().y.assert_eq_st(
            &M::V::from_vec(vec![1.0, 1.0, 1.0], s.as_ref().y.context().clone()),
            1e-6,
        );
        s.as_ref().dy.assert_eq_st(
            &M::V::from_vec(vec![-0.1, -0.1, -0.1], s.as_ref().dy.context().clone()),
            1e-6,
        );

        let s = S::new_with_sensitivities_and_consistent::<LS, _>(&problem, 1).unwrap();
        s.as_ref().dy.assert_eq_st(
            &M::V::from_vec(vec![-0.1, -0.1, -0.1], s.as_ref().dy.context().clone()),
            1e-6,
        );
        s.as_ref().s.assert_eq_st(
            &M::V::from_vec(vec![0.0, 0.0, 0.0], s.as_ref().s.context().clone()),
            1e-6,
        );
        s.as_ref().ds.assert_eq_st(
            &M::V::from_vec(vec![-1.0, -1.0, -1.0], s.as_ref().ds.context().clone()),
            1e-6,
        );
    }

    /// M(t) = diag(t, 0), du/dt = -u + v - 1, 0 = u - v - v^3 at t = 2: u = 2, v = 1, du = -1 and
    /// dv = g_u du / (1 + 3 v^2) = -0.25.
    fn consistent_algebraic_derivatives_time_dependent_mass<
        M: Matrix<T = f64>,
        S: OdeSolverState<M::V>,
        LS: LinearSolver<M>,
    >() {
        let problem = nonlinear_algebraic_time_dependent_mass_problem::<M>();
        let mut s = S::new_without_initialise(&problem).unwrap();
        *s.as_mut().t = M::T::from_f64(2.0).unwrap();
        s.as_mut().set_consistent::<LS, _>(&problem).unwrap();
        s.as_ref().y.assert_eq_st(
            &M::V::from_vec(vec![2.0, 1.0], s.as_ref().y.context().clone()),
            1e-6,
        );
        s.as_ref().dy.assert_eq_st(
            &M::V::from_vec(vec![-1.0, -0.25], s.as_ref().dy.context().clone()),
            1e-6,
        );
    }

    /// new_without_initialise_augmented assumes M = I: ds = f_y s + f_p.
    #[allow(clippy::extra_unused_type_parameters)]
    fn new_without_initialise_augmented_sets_ds<
        M: Matrix<T = f64>,
        S: OdeSolverState<M::V>,
        LS: LinearSolver<M>,
    >() {
        let (problem, _soln) = exponential_decay_problem_sens_with_non_unit_mass::<M>();
        let s = S::new_with_sensitivities(&problem, 1).unwrap();
        s.as_ref().dy.assert_eq_st(
            &M::V::from_vec(vec![-0.1, -0.1], s.as_ref().dy.context().clone()),
            1e-6,
        );
        // one channel per lane: ds_k = (-1, -1), ds_y0 = (-0.1, -0.1)
        s.as_ref().ds.assert_eq_st(
            &M::V::from_vec(
                vec![-1.0, -1.0, -0.1, -0.1],
                s.as_ref().ds.context().clone(),
            ),
            1e-6,
        );
    }

    fn test_consistent_initialisation_from_distant_guess<
        M: Matrix,
        S: OdeSolverState<M::V>,
        LS: LinearSolver<M>,
    >() {
        let mut problem = nonlinear_algebraic_problem::<M>();
        let from = |values: [f64; 2]| {
            M::V::from_vec(
                values.map(|v| M::T::from_f64(v).unwrap()).to_vec(),
                problem.context().clone(),
            )
        };
        // du = -u + v - 1 = -2 and dv = du / (1 + 3 v^2) = -0.5
        let y_expect = from([2.0, 1.0]);
        let dy_expect = from([-2.0, -0.5]);

        for line_search in [false, true] {
            problem.ic_options.use_linesearch = line_search;

            let s = S::new_and_consistent::<LS, _>(&problem, 1).unwrap();
            let tol = M::T::from_f64(10.).unwrap();
            s.as_ref()
                .y
                .assert_eq_norm(&y_expect, &problem.atol, problem.rtol, tol);
            s.as_ref()
                .dy
                .assert_eq_norm(&dy_expect, &problem.atol, problem.rtol, tol);
        }
    }

    fn test_consistent_initialisation_after_a_failed_line_search<
        M: Matrix,
        S: OdeSolverState<M::V>,
        LS: LinearSolver<M>,
    >() {
        let problem = power_algebraic_problem::<M>();
        let from = |values: [f64; 2]| {
            M::V::from_vec(
                values.map(|v| M::T::from_f64(v).unwrap()).to_vec(),
                problem.context().clone(),
            )
        };

        let s = S::new_and_consistent::<LS, _>(&problem, 1).unwrap();
        let tol = M::T::from_f64(10.).unwrap();
        s.as_ref()
            .y
            .assert_eq_norm(&from([1.0, 1.0]), &problem.atol, problem.rtol, tol);
        s.as_ref()
            .dy
            // du = -u = -1 and dv = du / (10 v^9) = -0.1
            .assert_eq_norm(&from([-1.0, -0.1]), &problem.atol, problem.rtol, tol);
    }

    #[test]
    fn step_size_preserves_negative_direction() {
        type M = crate::NalgebraMat<f64>;
        type V = crate::NalgebraVec<f64>;

        let (mut problem, _soln) = exponential_decay_problem::<M>(false);
        problem.h0 = -problem.h0.abs();

        let mut state = BdfState::<V>::new_without_initialise(&problem).unwrap();
        state
            .as_mut()
            .set_step_size(problem.h0, &problem.atol, problem.rtol, &problem.eqn, 1);

        assert!(state.as_ref().h < 0.0);
    }

    #[test]
    fn step_size_clamps_tiny_initial_conditions() {
        type M = crate::NalgebraMat<f64>;
        type V = crate::NalgebraVec<f64>;

        let problem = OdeBuilder::<M>::new()
            .rhs(|_x, _p, _t, y| y[0] = 0.0)
            .init(|_p, _t, y| y[0] = 0.0, 1)
            .build()
            .unwrap();
        let mut state = BdfState::<V>::new_without_initialise(&problem).unwrap();

        state
            .as_mut()
            .set_step_size(problem.h0, &problem.atol, problem.rtol, &problem.eqn, 1);

        assert!((state.as_ref().h - 1e-6).abs() < 1e-12);
    }

    type TestMat = NalgebraMat<f64>;
    type TestVec = crate::NalgebraVec<f64>;
    type TestState = BdfState<TestVec>;

    fn scalar_problem(
        lambda: f64,
    ) -> crate::OdeSolverProblem<
        impl crate::OdeEquationsImplicitSens<
            M = TestMat,
            V = TestVec,
            T = f64,
            C = crate::NalgebraContext,
        >,
    > {
        OdeBuilder::<TestMat>::new()
            .p([1.0, -2.0])
            .rhs_sens_implicit(
                move |x, _p, _t, y| y[0] = lambda * x[0],
                move |_x, _p, _t, v, y| y[0] = lambda * v[0],
                |_x, _p, _t, _v, y| y[0] = 0.0,
            )
            .init_sens(|_p, _t, y| y[0] = 0.0, |_p, _t, _v, y| y[0] = 0.0, 1)
            .build()
            .unwrap()
    }

    #[allow(dead_code)]
    fn scalar_problem_adjoint(
        lambda: f64,
    ) -> crate::OdeSolverProblem<
        impl crate::OdeEquationsImplicitAdjoint<
            M = TestMat,
            V = TestVec,
            T = f64,
            C = crate::NalgebraContext,
        >,
    > {
        OdeBuilder::<TestMat>::new()
            .p([1.0, -2.0])
            .integrate_out(true)
            .rhs_adjoint_implicit(
                move |x, _p, _t, y| y[0] = lambda * x[0],
                move |_x, _p, _t, v, y| y[0] = lambda * v[0],
                move |_x, _p, _t, v, y| y[0] = -lambda * v[0],
                |_x, _p, _t, _v, y| y.fill(0.0),
            )
            .init_adjoint(|_p, _t, y| y[0] = 0.0, |_p, _t, _v, y| y.fill(0.0), 1)
            .out_adjoint_implicit(
                |x, _p, _t, y| {
                    y[0] = x[0];
                    y[1] = 2.0 * x[0];
                },
                |_x, _p, _t, v, y| {
                    y[0] = v[0];
                    y[1] = 2.0 * v[0];
                },
                |_x, _p, _t, v, y| y[0] = -(v[0] + 2.0 * v[1]),
                |_x, _p, _t, v, y| {
                    y[0] = 0.5 * v[0] - 0.25 * v[1];
                    y[1] = -0.75 * v[0] + 0.5 * v[1];
                },
                2,
            )
            .build()
            .unwrap()
    }

    fn scalar_problem_with_mass(
        lambda: f64,
    ) -> crate::OdeSolverProblem<
        impl crate::OdeEquationsImplicit<M = TestMat, V = TestVec, T = f64, C = crate::NalgebraContext>,
    > {
        OdeBuilder::<TestMat>::new()
            .p([1.0, -2.0])
            .rhs_implicit(
                move |x, _p, _t, y| y[0] = lambda * x[0],
                move |_x, _p, _t, v, y| y[0] = lambda * v[0],
            )
            .mass(|v: &[f64], _p: &[f64], _t, beta: f64, y: &mut [f64]| {
                for (y, v) in y.iter_mut().zip(v.iter()) {
                    *y = *v + beta * *y;
                }
            })
            .init(|_p, _t, y| y[0] = 0.0, 1)
            .build()
            .unwrap()
    }

    #[allow(dead_code)]
    fn scalar_problem_with_mass_adjoint(
        lambda: f64,
    ) -> crate::OdeSolverProblem<
        impl crate::OdeEquationsImplicitAdjoint<
            M = TestMat,
            V = TestVec,
            T = f64,
            C = crate::NalgebraContext,
        >,
    > {
        OdeBuilder::<TestMat>::new()
            .p([1.0, -2.0])
            .integrate_out(true)
            .rhs_adjoint_implicit(
                move |x, _p, _t, y| y[0] = lambda * x[0],
                move |_x, _p, _t, v, y| y[0] = lambda * v[0],
                move |_x, _p, _t, v, y| y[0] = -lambda * v[0],
                |_x, _p, _t, _v, y| y.fill(0.0),
            )
            .mass_adjoint(
                |v: &[f64], _p: &[f64], _t, beta: f64, y: &mut [f64]| {
                    for (y, v) in y.iter_mut().zip(v.iter()) {
                        *y = *v + beta * *y;
                    }
                },
                |v: &[f64], _p: &[f64], _t, beta: f64, y: &mut [f64]| {
                    for (y, v) in y.iter_mut().zip(v.iter()) {
                        *y = *v + beta * *y;
                    }
                },
            )
            .init_adjoint(|_p, _t, y| y[0] = 0.0, |_p, _t, _v, y| y.fill(0.0), 1)
            .out_adjoint_implicit(
                |x, _p, _t, y| {
                    y[0] = x[0];
                    y[1] = 2.0 * x[0];
                },
                |_x, _p, _t, v, y| {
                    y[0] = v[0];
                    y[1] = 2.0 * v[0];
                },
                |_x, _p, _t, v, y| y[0] = -(v[0] + 2.0 * v[1]),
                |_x, _p, _t, v, y| {
                    y[0] = 0.5 * v[0] - 0.25 * v[1];
                    y[1] = -0.75 * v[0] + 0.5 * v[1];
                },
                2,
            )
            .build()
            .unwrap()
    }

    /// Apply a per-lane closure over every batch lane of `y`, reading `v`'s corresponding
    /// (broadcast) lane. Test operators are written scalar-wise, but the augmented state holds
    /// one channel per batch lane, so they have to run once per lane.
    #[allow(clippy::too_many_arguments)]
    fn scalar_problem_adjoint_with_reset_root<RF, RJ, RA, RSA, GF, GJ, GA, GSA>(
        lambda: f64,
        reset_fn: RF,
        reset_jac_fn: RJ,
        reset_adj_fn: RA,
        reset_sens_adj_fn: RSA,
        root_fn: GF,
        root_jac_fn: GJ,
        root_adj_fn: GA,
        root_sens_adj_fn: GSA,
        nroots: usize,
    ) -> crate::OdeSolverProblem<
        impl crate::OdeEquationsImplicitAdjoint<
            M = TestMat,
            V = TestVec,
            T = f64,
            C = crate::NalgebraContext,
        >,
    >
    where
        RF: Fn(&[f64], &[f64], f64, &mut [f64]),
        RJ: Fn(&[f64], &[f64], f64, &[f64], &mut [f64]),
        RA: Fn(&[f64], &[f64], f64, &[f64], &mut [f64]),
        RSA: Fn(&[f64], &[f64], f64, &[f64], &mut [f64]),
        GF: Fn(&[f64], &[f64], f64, &mut [f64]),
        GJ: Fn(&[f64], &[f64], f64, &[f64], &mut [f64]),
        GA: Fn(&[f64], &[f64], f64, &[f64], &mut [f64]),
        GSA: Fn(&[f64], &[f64], f64, &[f64], &mut [f64]),
    {
        OdeBuilder::<TestMat>::new()
            .p([1.0, -2.0])
            .integrate_out(true)
            .rhs_adjoint_implicit(
                move |x, _p, _t, y| y[0] = lambda * x[0],
                move |_x, _p, _t, v, y| y[0] = lambda * v[0],
                move |_x, _p, _t, v, y| y[0] = -lambda * v[0],
                |_x, _p, _t, _v, y| y.fill(0.0),
            )
            .init_adjoint(|_p, _t, y| y[0] = 0.0, |_p, _t, _v, y| y.fill(0.0), 1)
            .out_adjoint_implicit(
                |x, _p, _t, y| {
                    y[0] = x[0];
                    y[1] = 2.0 * x[0];
                },
                |_x, _p, _t, v, y| {
                    y[0] = v[0];
                    y[1] = 2.0 * v[0];
                },
                |_x, _p, _t, v, y| y[0] = -(v[0] + 2.0 * v[1]),
                |_x, _p, _t, v, y| {
                    y[0] = 0.5 * v[0] - 0.25 * v[1];
                    y[1] = -0.75 * v[0] + 0.5 * v[1];
                },
                2,
            )
            .root_adjoint_implicit(root_fn, root_jac_fn, root_adj_fn, root_sens_adj_fn, nroots)
            .reset_adjoint_implicit(reset_fn, reset_jac_fn, reset_adj_fn, reset_sens_adj_fn)
            .build()
            .unwrap()
    }

    fn make_state(
        problem: &crate::OdeSolverProblem<
            impl crate::OdeEquationsImplicitSens<
                M = TestMat,
                V = TestVec,
                T = f64,
                C = crate::NalgebraContext,
            >,
        >,
        t: f64,
        y: f64,
        s: [f64; 2],
    ) -> TestState {
        let mut state = TestState::new_with_sensitivities(problem, 1).unwrap();
        let state_mut = state.as_mut();
        *state_mut.t = t;
        state_mut.y[0] = y;
        state_mut.dy[0] = problem.eqn.rhs().call(state_mut.y, t)[0];
        // one parameter per batch lane
        for (p, s_p) in s.iter().enumerate() {
            state_mut.s.get_batch_mut(p).set_index(0, *s_p);
        }
        state
    }

    fn make_adjoint_state(
        problem: &crate::OdeSolverProblem<
            impl OdeEquations<M = TestMat, V = TestVec, T = f64, C = crate::NalgebraContext>,
        >,
        t: f64,
        y: f64,
        dy: f64,
        lambda: [f64; 2],
        q: [[f64; 2]; 2],
    ) -> TestState {
        let ctx = *problem.context();
        // one adjoint channel per batch lane
        let aug_ctx = ctx.clone_with_nbatch(lambda.len()).unwrap();
        let mut s = TestVec::zeros(1, aug_ctx);
        for (i, lambda_i) in lambda.iter().enumerate() {
            s.get_batch_mut(i).set_index(0, *lambda_i);
        }
        let ds = TestVec::zeros(1, aug_ctx);
        let mut sg = TestVec::zeros(2, aug_ctx);
        for (i, q_i) in q.iter().enumerate() {
            let mut sg_i = sg.get_batch_mut(i);
            for (j, q_ij) in q_i.iter().enumerate() {
                sg_i.set_index(j, *q_ij);
            }
        }
        let dsg = TestVec::zeros(2, aug_ctx);
        TestState::new_from_common(StateCommon {
            y: TestVec::from_vec(vec![y], ctx),
            dy: TestVec::from_vec(vec![dy], ctx),
            g: TestVec::zeros(0, ctx),
            dg: TestVec::zeros(0, ctx),
            s,
            ds,
            sg,
            dsg,
            s2: TestVec::zeros(0, ctx),
            ds2: TestVec::zeros(0, ctx),
            sg2: TestVec::zeros(0, ctx),
            dsg2: TestVec::zeros(0, ctx),
            t,
            h: 0.0,
        })
    }

    fn assert_scalar_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "expected {expected}, got {actual}"
        );
    }

    fn assert_scalar_close_tol(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() < tol,
            "expected {expected}, got {actual}"
        );
    }

    fn assert_other_error(err: DiffsolError, needle: &str) {
        match err {
            DiffsolError::OdeSolverError(OdeSolverError::Other(msg)) => {
                assert!(
                    msg.contains(needle),
                    "expected error containing {needle:?}, got {msg:?}"
                );
            }
            other => panic!("expected OdeSolverError::Other, got {other:?}"),
        }
    }

    #[test]
    fn state_ref_mut_apply_reset_uses_equation_reset() {
        let (problem, _soln) = exponential_decay_with_reset_problem::<TestMat>();
        let mut state = TestState::new_without_initialise(&problem).unwrap();
        {
            let mut state_mut = state.as_mut();
            state_mut.y.fill(0.6);
            state_mut.dy.fill(-0.06);
            state_mut
                .apply_reset_with_mass::<NalgebraLU<f64>, _>(&problem)
                .unwrap();
        }

        assert_scalar_close(state.as_ref().y[0], 0.4);
        assert_scalar_close(state.as_ref().y[1], 0.4);
        assert_scalar_close(state.as_ref().dy[0], -0.04);
        assert_scalar_close(state.as_ref().dy[1], -0.04);
    }

    /// apply_reset updates dg for the new y. With no output function, dg = y.
    #[test]
    fn apply_reset_updates_dg() {
        let (mut problem, _soln) = exponential_decay_with_reset_problem::<TestMat>();
        problem.integrate_out = true;
        let mut state = TestState::new_without_initialise(&problem).unwrap();
        state.as_mut().y.fill(0.6);
        state.as_mut().apply_reset(&problem).unwrap();
        for i in 0..2 {
            assert_scalar_close(state.as_ref().y[i], 0.4);
            assert_scalar_close(state.as_ref().dg[i], 0.4);
        }
    }

    #[test]
    fn state_ref_mut_apply_reset_rejects_missing_reset() {
        let problem = scalar_problem(0.25);
        let mut state = TestState::new_without_initialise(&problem).unwrap();

        let err = state
            .as_mut()
            .apply_reset_with_mass::<NalgebraLU<f64>, _>(&problem)
            .unwrap_err();
        assert_other_error(err, "No reset operator configured");
    }

    #[test]
    fn apply_reset_rejects_mass_matrix_problem() {
        let problem = scalar_problem_with_mass(0.25);
        let mut state = TestState::new_without_initialise(&problem).unwrap();

        let err = state.as_mut().apply_reset::<_>(&problem).unwrap_err();
        assert_other_error(err, "apply_reset cannot be used with a mass matrix");
    }

    #[test]
    fn apply_reset_with_sens_rejects_mass_matrix_problem() {
        // Build a minimal sens problem that also has a mass matrix.
        let problem = OdeBuilder::<TestMat>::new()
            .p([1.0])
            .rhs_sens_implicit(
                |x: &[f64], _p, _t, y: &mut [f64]| y[0] = -x[0],
                |_x, _p, _t, v: &[f64], y: &mut [f64]| y[0] = -v[0],
                |_x, _p, _t, v: &[f64], y: &mut [f64]| y[0] = -v[0],
            )
            .mass(|v: &[f64], _p: &[f64], _t, beta: f64, y: &mut [f64]| {
                for (y, v) in y.iter_mut().zip(v.iter()) {
                    *y = *v + beta * *y;
                }
            })
            .init_sens(
                |_p, _t, y: &mut [f64]| y[0] = 1.0,
                |_p, _t, _v, y: &mut [f64]| y[0] = 0.0,
                1,
            )
            .root_sens_implicit(
                |x: &[f64], _p, _t, y: &mut [f64]| y[0] = x[0] - 0.5,
                |_x, _p, _t, v: &[f64], y: &mut [f64]| y[0] = v[0],
                |_x, _p, _t, _v, y: &mut [f64]| y[0] = 0.0,
                1,
            )
            .reset_sens_implicit(
                |x: &[f64], _p, _t, y: &mut [f64]| y[0] = x[0],
                |_x, _p, _t, v: &[f64], y: &mut [f64]| y[0] = v[0],
                |_x, _p, _t, _v, y: &mut [f64]| y[0] = 0.0,
            )
            .build()
            .unwrap();
        let mut state = TestState::new_with_sensitivities(&problem, 1).unwrap();

        let err = state
            .as_mut()
            .apply_reset_with_sens::<_>(&problem, 0)
            .unwrap_err();
        assert_other_error(
            err,
            "apply_reset_with_sens cannot be used with a mass matrix",
        );
    }

    /// Both sensitivity resets change y, dy, s and ds. For `dy/dt = -k y` with p = (k, y0):
    /// ds_k = -k s_k - y and ds_y0 = -k s_y0.
    #[test]
    fn state_ref_mut_apply_reset_with_sens_updates_state_and_sensitivities() {
        let (problem, _soln) = exponential_decay_with_constant_reset_problem_sens::<TestMat>();
        let t_root = 10.0 * f64::ln(5.0 / 3.0);
        for with_mass_variant in [false, true] {
            let mut state = TestState::new_with_sensitivities(&problem, 1).unwrap();
            {
                let state_mut = state.as_mut();
                *state_mut.t = t_root;
                state_mut.y[0] = 0.6;
                state_mut.y[1] = 0.6;
                state_mut.dy[0] = -0.06;
                state_mut.dy[1] = -0.06;
                state_mut.s.get_batch_mut(0).set_index(0, -t_root * 0.6);
                state_mut.s.get_batch_mut(0).set_index(1, -t_root * 0.6);
                state_mut.s.get_batch_mut(1).set_index(0, 0.6);
                state_mut.s.get_batch_mut(1).set_index(1, 0.6);
            }

            if with_mass_variant {
                state
                    .as_mut()
                    .apply_reset_with_sens_mass::<NalgebraLU<f64>, _>(&problem, 0)
                    .unwrap();
            } else {
                state
                    .as_mut()
                    .apply_reset_with_sens::<_>(&problem, 0)
                    .unwrap();
            }

            let s_k = -4.0 * f64::ln(5.0 / 3.0);
            for i in 0..2 {
                assert_scalar_close(state.as_ref().y[i], 0.4);
                assert_scalar_close(state.as_ref().dy[i], -0.04);
                assert_scalar_close(state.as_ref().s.get_batch(0).get_index(i), s_k);
                assert_scalar_close(state.as_ref().s.get_batch(1).get_index(i), 0.4);
                assert_scalar_close(
                    state.as_ref().ds.get_batch(0).get_index(i),
                    -0.1 * s_k - 0.4,
                );
                assert_scalar_close(state.as_ref().ds.get_batch(1).get_index(i), -0.04);
            }
        }
    }

    #[test]
    fn apply_reset_with_sens_rejects_invalid_root_index() {
        let (problem, _soln) = exponential_decay_with_reset_problem_sens::<TestMat>();
        let mut state = TestState::new_with_sensitivities(&problem, 1).unwrap();

        let err = state
            .as_mut()
            .apply_reset_with_sens_mass::<NalgebraLU<f64>, _>(&problem, 2)
            .unwrap_err();
        assert_other_error(err, "root index 2 out of bounds");
    }

    #[test]
    fn apply_reset_with_sens_rejects_zero_event_denominator() {
        // Build a problem with lambda=0 (dy=0) and root g(x)=x[0], so root derivative
        // along flow = dg/dx * f + dg/dt = 1*0 + 0 = 0 => zero denominator.
        let problem = OdeBuilder::<TestMat>::new()
            .p([1.0, -2.0])
            .rhs_sens_implicit(
                |x: &[f64], _p: &[f64], _t, y: &mut [f64]| y[0] = 0.0 * x[0],
                |_x: &[f64], _p: &[f64], _t, _v: &[f64], y: &mut [f64]| y[0] = 0.0,
                |_x: &[f64], _p: &[f64], _t, _v: &[f64], y: &mut [f64]| y[0] = 0.0,
            )
            .init_sens(
                |_p: &[f64], _t, y: &mut [f64]| y[0] = 0.0,
                |_p: &[f64], _t, _v: &[f64], y: &mut [f64]| y[0] = 0.0,
                1,
            )
            .root_sens_implicit(
                |x: &[f64], _p: &[f64], _t, y: &mut [f64]| y[0] = x[0],
                |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = v[0],
                |_x: &[f64], _p: &[f64], _t, _v: &[f64], y: &mut [f64]| y[0] = 0.0,
                1,
            )
            .reset_sens_implicit(
                |x: &[f64], _p: &[f64], _t, y: &mut [f64]| y[0] = x[0],
                |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = v[0],
                |_x: &[f64], _p: &[f64], _t, _v: &[f64], y: &mut [f64]| y[0] = 0.0,
            )
            .build()
            .unwrap();
        let mut state = TestState::new_with_sensitivities(&problem, 1).unwrap();

        let err = state
            .as_mut()
            .apply_reset_with_sens_mass::<NalgebraLU<f64>, _>(&problem, 0)
            .unwrap_err();
        assert_other_error(err, "active root derivative along flow is zero");
    }

    #[test]
    fn parameterised_op_time_partial_uses_finite_difference() {
        let p = TestVec::from_vec(vec![1.0, -2.0], crate::NalgebraContext::default());
        let x = TestVec::from_vec(vec![2.0], crate::NalgebraContext::default());
        let t = 3.0;

        let reset = ClosureWithSens::<TestMat, _, _, _>::new(
            |x: &[f64], p: &[f64], t, y: &mut [f64]| {
                y[0] = 1.2 * x[0] + 0.4 * p[0] - 0.3 * p[1] + 0.8 * t
            },
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = 1.2 * v[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = 0.4 * v[0] - 0.3 * v[1],
            1,
            2,
            1,
            crate::NalgebraContext::default(),
        );
        let reset = ParameterisedOp::new(&reset, &p);

        let root = ClosureWithSens::<TestMat, _, _, _>::new(
            |x: &[f64], p: &[f64], t, y: &mut [f64]| {
                y[0] = 0.5 * x[0] - 0.7 * p[0] + 1.1 * p[1] - 0.2 * t
            },
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = 0.5 * v[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = -0.7 * v[0] + 1.1 * v[1],
            1,
            2,
            1,
            crate::NalgebraContext::default(),
        );
        let root = ParameterisedOp::new(&root, &p);

        let reset_dt = reset.time_partial(&x, t);
        let root_dt = root.time_partial(&x, t);

        assert_scalar_close_tol(reset_dt[0], 0.8, 1e-8);
        assert_scalar_close_tol(root_dt[0], -0.2, 1e-8);
    }

    #[test]
    fn state_mut_op_with_adjoint_and_reset_matches_autonomous_formula() {
        let mut problem = scalar_problem_adjoint_with_reset_root(
            0.25,
            |x: &[f64], p: &[f64], _t, y: &mut [f64]| y[0] = 1.5 * x[0] + 0.2 * p[0] - 0.1 * p[1],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = 1.5 * v[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = -1.5 * v[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| {
                y[0] = -0.2 * v[0];
                y[1] = 0.1 * v[0];
            },
            |_x: &[f64], _p: &[f64], t, y: &mut [f64]| {
                y[0] = 0.3 * t;
                y[1] = 0.0;
            },
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| {
                y[0] = 3.0 * v[0];
                y[1] = -2.0 * v[0];
            },
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| {
                y[0] = -(3.0 * v[0] - 2.0 * v[1])
            },
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| {
                y[0] = -(0.8 * v[0] + 0.5 * v[1]);
                y[1] = -(-1.5 * v[1]);
            },
            2,
        );
        let forward_problem = scalar_problem(0.25);
        let p = TestVec::from_vec(vec![1.2, -0.7], crate::NalgebraContext::default());
        problem.eqn.set_params(&p);
        let mut state = make_adjoint_state(
            &problem,
            0.0,
            7.0,
            -3.0,
            [0.3, -0.4],
            [[0.1, -0.2], [0.5, 0.6]],
        );
        let mut fwd_state_minus = make_state(&forward_problem, 0.0, 2.0, [0.0, 0.0]);
        fwd_state_minus.as_mut().dy[0] = 0.5;
        let mut fwd_state_plus = fwd_state_minus.clone();
        fwd_state_plus.as_mut().dy[0] = 0.8275;

        let y_before = state.as_ref().y[0];
        let dy_before = state.as_ref().dy[0];

        state
            .as_mut()
            .apply_reset_with_adjoint(
                &problem.eqn,
                1,
                fwd_state_minus.as_ref(),
                fwd_state_plus.as_ref(),
                problem.integrate_out,
            )
            .unwrap();

        assert_scalar_close(state.as_ref().y[0], y_before);
        assert_scalar_close(state.as_ref().dy[0], dy_before);
        assert_scalar_close(state.as_ref().s.get_batch(0).get_index(0), 0.4965);
        assert_scalar_close(state.as_ref().s.get_batch(1).get_index(0), -0.662);
        assert_scalar_close(state.as_ref().sg.get_batch(0).get_index(0), 0.148375);
        assert_scalar_close(state.as_ref().sg.get_batch(0).get_index(1), -0.195125);
        assert_scalar_close(state.as_ref().sg.get_batch(1).get_index(0), 0.4355);
        assert_scalar_close(state.as_ref().sg.get_batch(1).get_index(1), 0.5935);
    }

    #[test]
    fn state_mut_op_with_adjoint_and_reset_uses_selected_root_component() {
        let mut problem = scalar_problem_adjoint_with_reset_root(
            0.25,
            |x: &[f64], p: &[f64], _t, y: &mut [f64]| y[0] = 1.5 * x[0] + 0.2 * p[0] - 0.1 * p[1],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = 1.5 * v[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = -1.5 * v[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| {
                y[0] = -0.2 * v[0];
                y[1] = 0.1 * v[0];
            },
            |_x: &[f64], _p: &[f64], t, y: &mut [f64]| {
                y[0] = 0.3 * t;
                y[1] = 0.0;
            },
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| {
                y[0] = 3.0 * v[0];
                y[1] = -2.0 * v[0];
            },
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| {
                y[0] = -(3.0 * v[0] - 2.0 * v[1])
            },
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| {
                y[0] = -(0.8 * v[0] + 0.5 * v[1]);
                y[1] = -(-1.5 * v[1]);
            },
            2,
        );
        let forward_problem = scalar_problem(0.25);
        let p = TestVec::from_vec(vec![1.2, -0.7], crate::NalgebraContext::default());
        problem.eqn.set_params(&p);
        let mut state_root0 = make_adjoint_state(
            &problem,
            0.0,
            7.0,
            -3.0,
            [0.3, -0.4],
            [[0.1, -0.2], [0.5, 0.6]],
        );
        let mut state_root1 = state_root0.clone();
        let mut fwd_state_minus = make_state(&forward_problem, 0.0, 2.0, [0.0, 0.0]);
        fwd_state_minus.as_mut().dy[0] = 0.5;
        let mut fwd_state_plus = fwd_state_minus.clone();
        fwd_state_plus.as_mut().dy[0] = 0.8275;

        state_root0
            .as_mut()
            .apply_reset_with_adjoint(
                &problem.eqn,
                0,
                fwd_state_minus.as_ref(),
                fwd_state_plus.as_ref(),
                problem.integrate_out,
            )
            .unwrap();
        state_root1
            .as_mut()
            .apply_reset_with_adjoint(
                &problem.eqn,
                1,
                fwd_state_minus.as_ref(),
                fwd_state_plus.as_ref(),
                problem.integrate_out,
            )
            .unwrap();

        assert!(
            (state_root0.as_ref().s.get_batch(0).get_index(0)
                - state_root1.as_ref().s.get_batch(0).get_index(0))
            .abs()
                > 1e-6,
            "different root components should produce different adjoint updates"
        );
    }

    #[test]
    fn state_mut_op_with_adjoint_and_reset_matches_time_dependent_formula() {
        let mut problem = scalar_problem_adjoint_with_reset_root(
            0.1,
            |x: &[f64], p: &[f64], t, y: &mut [f64]| {
                y[0] = 1.2 * x[0] + 0.4 * p[0] - 0.3 * p[1] + 0.8 * t
            },
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = 1.2 * v[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = -1.2 * v[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| {
                y[0] = -0.4 * v[0];
                y[1] = 0.3 * v[0];
            },
            |x: &[f64], p: &[f64], t, y: &mut [f64]| {
                y[0] = 0.5 * x[0] - 0.7 * p[0] + 1.1 * p[1] - 0.2 * t
            },
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = 0.5 * v[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = -(0.5 * v[0]),
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| {
                y[0] = 0.7 * v[0];
                y[1] = -1.1 * v[0];
            },
            1,
        );
        let forward_problem = scalar_problem(0.1);
        let p = TestVec::from_vec(vec![1.0, -2.0], crate::NalgebraContext::default());
        problem.eqn.set_params(&p);
        let mut state = make_adjoint_state(
            &problem,
            3.0,
            7.0,
            -3.0,
            [0.2, -0.1],
            [[0.3, -0.4], [0.5, 0.2]],
        );
        let mut fwd_state_minus = make_state(&forward_problem, 3.0, 2.0, [0.0, 0.0]);
        fwd_state_minus.as_mut().dy[0] = 0.2;
        let mut fwd_state_plus = fwd_state_minus.clone();
        fwd_state_plus.as_mut().dy[0] = 0.58;

        let y_before = state.as_ref().y[0];
        let dy_before = state.as_ref().dy[0];

        state
            .as_mut()
            .apply_reset_with_adjoint(
                &problem.eqn,
                0,
                fwd_state_minus.as_ref(),
                fwd_state_plus.as_ref(),
                problem.integrate_out,
            )
            .unwrap();

        assert_scalar_close(state.as_ref().y[0], y_before);
        assert_scalar_close(state.as_ref().dy[0], dy_before);
        assert_scalar_close_tol(state.as_ref().s.get_batch(0).get_index(0), 0.7, 1e-8);
        assert_scalar_close_tol(state.as_ref().s.get_batch(1).get_index(0), -0.35, 1e-8);
        assert_scalar_close_tol(state.as_ref().sg.get_batch(0).get_index(0), -0.264, 1e-8);
        assert_scalar_close_tol(state.as_ref().sg.get_batch(0).get_index(1), 0.552, 1e-8);
        assert_scalar_close_tol(state.as_ref().sg.get_batch(1).get_index(0), 0.782, 1e-8);
        assert_scalar_close_tol(state.as_ref().sg.get_batch(1).get_index(1), -0.276, 1e-8);
    }

    #[test]
    fn state_mut_op_with_adjoint_and_reset_rejects_invalid_root_index() {
        let mut problem = scalar_problem_adjoint_with_reset_root(
            0.25,
            |x: &[f64], _p: &[f64], _t, y: &mut [f64]| y[0] = x[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = v[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = -v[0],
            |_x: &[f64], _p: &[f64], _t, _v: &[f64], y: &mut [f64]| y.fill(0.0),
            |_x: &[f64], _p: &[f64], _t, y: &mut [f64]| {
                y[0] = 0.0;
                y[1] = 0.0;
            },
            |_x: &[f64], _p: &[f64], _t, _v: &[f64], y: &mut [f64]| {
                y[0] = 1.0;
                y[1] = 1.0;
            },
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| {
                y[0] = -(v[0] + v[1]);
            },
            |_x: &[f64], _p: &[f64], _t, _v: &[f64], y: &mut [f64]| y.fill(0.0),
            2,
        );
        let forward_problem = scalar_problem(0.25);
        let p = TestVec::from_vec(vec![1.0, -2.0], crate::NalgebraContext::default());
        problem.eqn.set_params(&p);
        let mut state = make_adjoint_state(
            &problem,
            0.0,
            7.0,
            -3.0,
            [0.0, 0.0],
            [[0.0, 0.0], [0.0, 0.0]],
        );
        let mut fwd_state_minus = make_state(&forward_problem, 0.0, 1.0, [0.0, 0.0]);
        fwd_state_minus.as_mut().dy[0] = 1.0;
        let fwd_state_plus = fwd_state_minus.clone();

        let err = state
            .as_mut()
            .apply_reset_with_adjoint(
                &problem.eqn,
                2,
                fwd_state_minus.as_ref(),
                fwd_state_plus.as_ref(),
                problem.integrate_out,
            )
            .unwrap_err();
        assert_other_error(err, "root index 2 out of bounds");
    }

    #[test]
    fn state_mut_op_with_adjoint_and_reset_rejects_zero_event_denominator() {
        let mut problem = scalar_problem_adjoint_with_reset_root(
            0.0,
            |x: &[f64], _p: &[f64], _t, y: &mut [f64]| y[0] = x[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = v[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = -v[0],
            |_x: &[f64], _p: &[f64], _t, _v: &[f64], y: &mut [f64]| y.fill(0.0),
            |_x: &[f64], _p: &[f64], _t, y: &mut [f64]| y[0] = 0.0,
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = v[0],
            |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = -v[0],
            |_x: &[f64], _p: &[f64], _t, _v: &[f64], y: &mut [f64]| y.fill(0.0),
            1,
        );
        let forward_problem = scalar_problem(0.0);
        let p = TestVec::from_vec(vec![1.0, -2.0], crate::NalgebraContext::default());
        problem.eqn.set_params(&p);
        let mut state = make_adjoint_state(
            &problem,
            0.0,
            7.0,
            -3.0,
            [0.0, 0.0],
            [[0.0, 0.0], [0.0, 0.0]],
        );
        let mut fwd_state_minus = make_state(&forward_problem, 0.0, 0.0, [0.0, 0.0]);
        fwd_state_minus.as_mut().dy[0] = 0.0;
        let fwd_state_plus = fwd_state_minus.clone();

        let err = state
            .as_mut()
            .apply_reset_with_adjoint(
                &problem.eqn,
                0,
                fwd_state_minus.as_ref(),
                fwd_state_plus.as_ref(),
                problem.integrate_out,
            )
            .unwrap_err();
        assert_other_error(err, "active root derivative along flow is zero");
    }

    #[test]
    fn state_mut_op_with_adjoint_and_reset_rejects_mass_matrix_equations() {
        let mut problem = OdeBuilder::<TestMat>::new()
            .p([1.0, -2.0])
            .integrate_out(true)
            .rhs_adjoint_implicit(
                move |x, _p, _t, y| y[0] = 0.25 * x[0],
                move |_x, _p, _t, v, y| y[0] = 0.25 * v[0],
                move |_x, _p, _t, v, y| y[0] = -0.25 * v[0],
                |_x, _p, _t, _v, y| y.fill(0.0),
            )
            .mass_adjoint(
                |v: &[f64], _p: &[f64], _t, beta: f64, y: &mut [f64]| {
                    for (y, v) in y.iter_mut().zip(v.iter()) {
                        *y = *v + beta * *y;
                    }
                },
                |v: &[f64], _p: &[f64], _t, beta: f64, y: &mut [f64]| {
                    for (y, v) in y.iter_mut().zip(v.iter()) {
                        *y = *v + beta * *y;
                    }
                },
            )
            .init_adjoint(|_p, _t, y| y[0] = 0.0, |_p, _t, _v, y| y.fill(0.0), 1)
            .out_adjoint_implicit(
                |x, _p, _t, y| {
                    y[0] = x[0];
                    y[1] = 2.0 * x[0];
                },
                |_x, _p, _t, v, y| {
                    y[0] = v[0];
                    y[1] = 2.0 * v[0];
                },
                |_x, _p, _t, v, y| y[0] = -(v[0] + 2.0 * v[1]),
                |_x, _p, _t, v, y| {
                    y[0] = 0.5 * v[0] - 0.25 * v[1];
                    y[1] = -0.75 * v[0] + 0.5 * v[1];
                },
                2,
            )
            .root_adjoint_implicit(
                |_x: &[f64], _p: &[f64], _t, y: &mut [f64]| y[0] = 0.0,
                |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = v[0],
                |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = -v[0],
                |_x: &[f64], _p: &[f64], _t, _v: &[f64], y: &mut [f64]| y.fill(0.0),
                1,
            )
            .reset_adjoint_implicit(
                |x: &[f64], _p: &[f64], _t, y: &mut [f64]| y[0] = x[0],
                |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = v[0],
                |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| y[0] = -v[0],
                |_x: &[f64], _p: &[f64], _t, _v: &[f64], y: &mut [f64]| y.fill(0.0),
            )
            .build()
            .unwrap();
        let p = TestVec::from_vec(vec![1.0, -2.0], crate::NalgebraContext::default());
        problem.eqn.set_params(&p);
        let common = StateCommon {
            y: TestVec::zeros(1, crate::NalgebraContext::default()),
            dy: TestVec::zeros(1, crate::NalgebraContext::default()),
            g: TestVec::zeros(0, crate::NalgebraContext::default()),
            dg: TestVec::zeros(0, crate::NalgebraContext::default()),
            s: TestVec::zeros(1, crate::NalgebraContext::default()),
            ds: TestVec::zeros(1, crate::NalgebraContext::default()),
            sg: TestVec::zeros(2, crate::NalgebraContext::default()),
            dsg: TestVec::zeros(2, crate::NalgebraContext::default()),
            s2: TestVec::zeros(0, crate::NalgebraContext::default()),
            ds2: TestVec::zeros(0, crate::NalgebraContext::default()),
            sg2: TestVec::zeros(0, crate::NalgebraContext::default()),
            dsg2: TestVec::zeros(0, crate::NalgebraContext::default()),
            t: 0.0,
            h: 0.0,
        };
        let mut state = TestState::new_from_common(common);
        let fwd_state_minus = state.clone();
        let fwd_state_plus = state.clone();

        let err = state
            .as_mut()
            .apply_reset_with_adjoint(
                &problem.eqn,
                0,
                fwd_state_minus.as_ref(),
                fwd_state_plus.as_ref(),
                problem.integrate_out,
            )
            .unwrap_err();
        assert!(matches!(
            err,
            DiffsolError::OdeSolverError(OdeSolverError::MassMatrixNotSupported)
        ));
    }

    /// A 2-state DAE with `u' = -u` and `0 = v - u`, and the mass matrix
    /// `M = [[1, m01], [m10, 0]]`: `v` is algebraic (zero on the diagonal).
    fn dae_problem_with_mass<M: Matrix<T = f64>>(
        m01: f64,
        m10: f64,
    ) -> crate::OdeSolverProblem<impl crate::OdeEquationsImplicit<M = M, V = M::V, T = f64, C = M::C>>
    {
        OdeBuilder::<M>::new()
            .rhs_implicit(
                |x: &[f64], _p: &[f64], _t, y: &mut [f64]| {
                    y[0] = -x[0];
                    y[1] = x[1] - x[0];
                },
                |_x: &[f64], _p: &[f64], _t, v: &[f64], y: &mut [f64]| {
                    y[0] = -v[0];
                    y[1] = v[1] - v[0];
                },
            )
            .mass(move |v: &[f64], _p: &[f64], _t, beta: f64, y: &mut [f64]| {
                y[0] = v[0] + m01 * v[1] + beta * y[0];
                y[1] = m10 * v[0] + beta * y[1];
            })
            .init(
                |_p: &[f64], _t, y: &mut [f64]| {
                    y[0] = 1.0;
                    y[1] = 1.0;
                },
                2,
            )
            .build()
            .unwrap()
    }

    consistency_tests!(set_consistent_rejects_off_diagonal_mass_in_algebraic_rows_and_columns);
    consistency_tests!(set_consistent_accepts_dae_mass_with_zero_algebraic_rows_and_columns);

    /// #490: a non-zero mass entry in the row or column of an algebraic state is an error.
    fn set_consistent_rejects_off_diagonal_mass_in_algebraic_rows_and_columns<
        M: Matrix<T = f64>,
        S: OdeSolverState<M::V>,
        LS: LinearSolver<M>,
    >() {
        // (m01, m10, expected position of the first off-diagonal entry found)
        for (m01, m10, expected) in [(1.0, 0.0, (0, 1)), (0.0, 1.0, (1, 0))] {
            let problem = dae_problem_with_mass::<M>(m01, m10);
            let mut state = S::new_without_initialise(&problem).unwrap();
            let err = state
                .as_mut()
                .set_consistent::<LS, _>(&problem)
                .unwrap_err();
            match err {
                DiffsolError::OdeSolverError(OdeSolverError::MassMatrixAlgebraicOffDiagonal {
                    row,
                    col,
                }) => assert_eq!((row, col), expected),
                e => panic!("unexpected error: {e}"),
            }
        }
    }

    /// #490: a DAE mass matrix with zero algebraic rows and columns is accepted.
    fn set_consistent_accepts_dae_mass_with_zero_algebraic_rows_and_columns<
        M: Matrix<T = f64>,
        S: OdeSolverState<M::V>,
        LS: LinearSolver<M>,
    >() {
        let problem = dae_problem_with_mass::<M>(0.0, 0.0);
        let mut state = S::new_without_initialise(&problem).unwrap();
        state.as_mut().set_consistent::<LS, _>(&problem).unwrap();
        state.as_ref().y.assert_eq_st(
            &M::V::from_vec(vec![1.0, 1.0], state.as_ref().y.context().clone()),
            1e-10,
        );
    }
}
