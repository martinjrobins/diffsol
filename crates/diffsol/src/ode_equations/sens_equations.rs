use num_traits::Zero;
use std::cell::RefCell;

use crate::{
    error::DiffsolError, ode_solver_error, op::nonlinear_op::NonLinearOpJacobian,
    AugmentedOdeEquations, ConstantOp, ConstantOpSens, Context, Matrix, NonLinearOp,
    NonLinearOpSens, OdeEquations, OdeEquationsImplicitSens, OdeEquationsRef, OdeSolverProblem, Op,
    Vector,
};

/// The term that the parameters add to the sensitivities of an operator `g(y, t, p)`.
///
/// With no seed this is every column of `dg/dp`, one per lane. With a seed it is the product of
/// `dg/dp` with each direction of the seed, calculated without the matrix `dg/dp`.
pub(crate) enum ParamTerm<'a, M: Matrix> {
    /// `dg/dp`, at the problem's batch count
    Jacobian(M),
    /// `product = dg/dp * seed`, with one lane per (batch, direction)
    Seeded { seed: &'a M::V, product: M::V },
}

impl<'a, M: Matrix> ParamTerm<'a, M> {
    /// The term for the operator `op`, in the directions of `seed` if there is one.
    pub(crate) fn new<O>(op: &O, seed: Option<&'a M::V>) -> Self
    where
        O: NonLinearOpSens<M = M, V = M::V, T = M::T, C = M::C>,
    {
        match seed {
            Some(seed) => Self::Seeded {
                seed,
                product: M::V::zeros(op.nout(), seed.context().clone()),
            },
            None => Self::Jacobian(M::new_from_sparsity(
                op.nout(),
                op.nparams(),
                op.sens_sparsity(),
                op.context().clone(),
            )),
        }
    }

    /// The term for the output operator of `problem`, or a placeholder if it has none.
    pub(crate) fn for_out<Eqn>(problem: &'a OdeSolverProblem<Eqn>) -> Self
    where
        Eqn: OdeEquationsImplicitSens<M = M, V = M::V, T = M::T, C = M::C>,
    {
        match problem.eqn.out() {
            Some(out) => Self::new(&out, problem.sens_seed.as_ref()),
            None => Self::empty(problem.context()),
        }
    }

    /// A placeholder that holds no data, for when there is no operator.
    fn empty(ctx: &M::C) -> Self {
        Self::Jacobian(M::zeros(0, 0, ctx.clone()))
    }

    /// Evaluate the term for `op` at `(y, t)`.
    pub(crate) fn update<O>(&mut self, op: &O, y: &M::V, t: M::T)
    where
        O: NonLinearOpSens<M = M, V = M::V, T = M::T, C = M::C>,
    {
        match self {
            Self::Jacobian(jac) => op.sens_inplace(y, t, jac),
            Self::Seeded { seed, product } => op.sens_mul_inplace(y, t, seed, product),
        }
    }

    /// Add the term to `y`, which has one lane per (batch, channel).
    pub(crate) fn add_to(&self, y: &mut M::V) {
        match self {
            Self::Jacobian(jac) => jac.add_columns_to_batched_vector(y),
            Self::Seeded { product, .. } => {
                // a narrower product would broadcast one direction over several channels
                assert_eq!(
                    y.context().nbatch(),
                    product.context().nbatch(),
                    "batch count mismatch: the destination holds one lane per (batch, direction)"
                );
                *y += product
            }
        }
    }
}

/// Initial condition of the sensitivity equations, for every channel at once:
///
/// S(0) = dy(0)/dp, or dy(0)/dp * P with a seed P (see [`SensEquations`])
///
/// With no seed, `dy(0)/dp` is evaluated as a matrix at the problem's own batch count and reshaped
/// onto the augmented lanes: its column `p` belongs in lane `b * nparams + p` (see
/// [`AugmentedOdeEquations`]). This runs once per state, not per step, so nothing is stored for it.
pub struct SensInit<'a, Eqn>
where
    Eqn: OdeEquations,
{
    eqn: &'a Eqn,
    seed: Option<&'a Eqn::V>,
    t0: Eqn::T,
}

impl<'a, Eqn> SensInit<'a, Eqn>
where
    Eqn: OdeEquationsImplicitSens,
{
    pub fn new(eqn: &'a Eqn, t0: Eqn::T) -> Self {
        Self::new_seeded(eqn, t0, None)
    }

    /// As [Self::new], in the directions of `seed` (see [`SensEquations`]).
    pub(crate) fn new_seeded(eqn: &'a Eqn, t0: Eqn::T, seed: Option<&'a Eqn::V>) -> Self {
        Self { eqn, seed, t0 }
    }
}

impl<Eqn> Op for SensInit<'_, Eqn>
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

impl<Eqn> ConstantOp for SensInit<'_, Eqn>
where
    Eqn: OdeEquationsImplicitSens,
{
    fn call_inplace(&self, _t: Self::T, y: &mut Self::V) {
        let init = self.eqn.init();
        y.fill(Self::T::zero());
        match self.seed {
            Some(seed) => init.sens_mul_inplace(self.t0, seed, y),
            None => {
                let mut jac = Eqn::M::new_from_sparsity(
                    self.nout(),
                    self.nparams(),
                    init.sens_sparsity(),
                    self.context().clone(),
                );
                init.sens_inplace(self.t0, &mut jac);
                jac.add_columns_to_batched_vector(y);
            }
        }
    }
}

/// Right-hand side of the sensitivity equations is (we assume M_p = 0):
///
/// F(S, t) = J * S + f_p
///
/// f_p is the partial derivative of the right-hand side with respect to the parameters,
/// this is constant over a step and can be precomputed. It is a matrix of size nstates x nparams.
///
/// M_p * dy/dt is the partial derivative of the mass matrix wrt the parameters,
/// multiplied by the derivative of the state wrt time. It is a matrix of size nstates x nparams.
///
/// `S` holds one sensitivity vector per parameter in its batch lanes (see
/// [`AugmentedOdeEquations`]), which is the same layout as the columns of `f_p`: column `p` of
/// batch `b` belongs in lane `b * nparams + p`. So adding `f_p` to the sensitivities is a reshape,
/// not a product: the right-hand side is one batched Jacobian product plus one batched add. `f_p` and the cached
/// state are held at the problem's batch count and broadcast over the parameter lanes; so is the
/// Jacobian, which is shared by every lane.
///
/// With a seed `P` (see [`SensEquations`]) the term `f_p P` takes the place of `f_p`. It is
/// calculated with [NonLinearOpSens::sens_mul_inplace] and has one lane per (batch, direction).
///
/// Pre-compute `f_p` from the state at the given time step with [Self::update_state].
pub struct SensRhs<'a, Eqn>
where
    Eqn: OdeEquations,
{
    eqn: &'a Eqn,
    sens: RefCell<ParamTerm<'a, Eqn::M>>,
    y: RefCell<Eqn::V>,
}

impl<'a, Eqn> SensRhs<'a, Eqn>
where
    Eqn: OdeEquationsImplicitSens,
{
    pub fn new(eqn: &'a Eqn, allocate: bool) -> Self {
        Self::new_seeded(eqn, allocate, None)
    }

    /// As [Self::new], in the directions of `seed` (see [`SensEquations`]).
    pub(crate) fn new_seeded(eqn: &'a Eqn, allocate: bool, seed: Option<&'a Eqn::V>) -> Self {
        if !allocate {
            return Self {
                eqn,
                sens: RefCell::new(ParamTerm::empty(eqn.context())),
                y: RefCell::new(<Eqn::V as Vector>::zeros(0, eqn.context().clone())),
            };
        }
        let rhs = eqn.rhs();
        Self {
            eqn,
            sens: RefCell::new(ParamTerm::new(&rhs, seed)),
            y: RefCell::new(<Eqn::V as Vector>::zeros(
                rhs.nstates(),
                eqn.context().clone(),
            )),
        }
    }

    /// pre-compute f_p (or its product with the seed) from the state
    pub fn update_state(&mut self, y: &Eqn::V, _dy: &Eqn::V, t: Eqn::T) {
        let mut sens = self.sens.borrow_mut();
        sens.update(&self.eqn.rhs(), y, t);
        let mut state_y = self.y.borrow_mut();
        state_y.copy_from(y);
    }
}

impl<Eqn> Op for SensRhs<'_, Eqn>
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

impl<Eqn> NonLinearOp for SensRhs<'_, Eqn>
where
    Eqn: OdeEquationsImplicitSens,
{
    /// F(S, t) = J * S + f_p, evaluated for every lane at once
    fn call_inplace(&self, x: &Self::V, t: Self::T, y: &mut Self::V) {
        let state_y = self.y.borrow();
        let sens = self.sens.borrow();
        self.eqn.rhs().jac_mul_inplace(&state_y, t, x, y);
        sens.add_to(y);
    }
}

impl<Eqn> NonLinearOpJacobian for SensRhs<'_, Eqn>
where
    Eqn: OdeEquationsImplicitSens,
{
    fn jac_mul_inplace(&self, _x: &Self::V, t: Self::T, v: &Self::V, y: &mut Self::V) {
        let state_y = self.y.borrow();
        self.eqn.rhs().jac_mul_inplace(&state_y, t, v, y);
    }
    fn jacobian_inplace(&self, _x: &Self::V, t: Self::T, y: &mut Self::M) {
        let state_y = self.y.borrow();
        self.eqn.rhs().jacobian_inplace(&state_y, t, y);
    }
    fn jacobian_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.eqn.rhs().jacobian_sparsity()
    }
}

/// Check that the seed of `problem` has one element per parameter and a whole, non-zero number
/// of directions per problem batch, and that the lanes of [`OdeSolverProblem::sens_atol`] agree
/// with the number of directions.
pub(crate) fn check_sens_seed_and_atol<Eqn>(
    problem: &OdeSolverProblem<Eqn>,
) -> Result<(), DiffsolError>
where
    Eqn: OdeEquations,
{
    let eqn = &problem.eqn;
    let nbatch = eqn.context().nbatch();
    let seed = problem.sens_seed.as_ref();
    if let Some(seed) = seed {
        let nparams = eqn.rhs().nparams();
        let nlanes = seed.context().nbatch();
        if seed.len() != nparams || nlanes == 0 || !nlanes.is_multiple_of(nbatch) {
            return Err(ode_solver_error!(
                    Other,
                    format!(
                        "Invalid sens_seed. Expected length {nparams} and a non-zero multiple of {nbatch} lanes, got length {} and {nlanes} lanes.",
                        seed.len()
                    )
                ));
        }
    }
    let nlanes = nbatch * problem.nsens_directions();
    if let Some(atol) = problem.sens_atol.as_ref() {
        // other lane counts can broadcast, but would give a direction the wrong tolerance; one
        // lane is the same tolerance for every batch and direction
        let atol_nlanes = atol.context().nbatch();
        if ![1, nbatch, nlanes].contains(&atol_nlanes) {
            return Err(ode_solver_error!(
                Other,
                format!(
                    "Invalid sens_atol. Expected 1, {nbatch} or {nlanes} lanes, got {atol_nlanes}."
                )
            ));
        }
    }
    Ok(())
}

/// Sensitivity & adjoint equations for ODEs (we assume M_p = 0):
///
/// Sensitivity equations are linear:
/// M * dS/dt = J * S + f_p
/// S(0) = dy(0)/dp
/// where
///  M is the mass matrix
///  M_p is the partial derivative of the mass matrix wrt the parameters
///  dy/dt is the derivative of the state wrt time
///  J is the Jacobian of the right-hand side
///  S holds the sensitivity wrt every parameter, one per batch lane, matching the columns of f_p
///  f_p is the partial derivative of the right-hand side with respect to the parameters
///  dy(0)/dp is the partial derivative of the state at the initial time wrt the parameters
///
/// # Directions
///
/// If [`OdeSolverProblem::sens_seed`] holds a seed `P` (nparams x ndirections), these equations
/// calculate the sensitivities in the directions of its columns instead of wrt every parameter:
///
/// M * dS/dt = J * S + f_p * P
/// S(0) = dy(0)/dp * P
///
/// S then has one channel per direction, in lane `b * ndirections + k` for direction `k` of batch
/// `b`. No seed is the same as an identity seed.
pub struct SensEquations<'a, Eqn>
where
    Eqn: OdeEquations,
{
    eqn: &'a Eqn,
    rhs: SensRhs<'a, Eqn>,
    init: SensInit<'a, Eqn>,
    aug_ctx: Eqn::C,
    /// borrowed from the problem, already laid out one lane per (batch, channel)
    atol: Option<&'a Eqn::V>,
    rtol: Option<Eqn::T>,
}

impl<Eqn> Clone for SensEquations<'_, Eqn>
where
    Eqn: OdeEquationsImplicitSens,
{
    fn clone(&self) -> Self {
        Self {
            eqn: self.eqn,
            rhs: SensRhs::new(self.eqn, false),
            init: SensInit::new_seeded(self.eqn, self.init.t0, self.init.seed),
            aug_ctx: self.aug_ctx.clone(),
            rtol: self.rtol,
            atol: self.atol,
        }
    }
}

impl<Eqn> std::fmt::Debug for SensEquations<'_, Eqn>
where
    Eqn: OdeEquations,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SensEquations")
    }
}

impl<'a, Eqn> SensEquations<'a, Eqn>
where
    Eqn: OdeEquationsImplicitSens,
{
    /// Create the sensitivity equations of `problem`, in the directions of its
    /// [`OdeSolverProblem::sens_seed`] if it has one.
    ///
    /// # Errors
    /// Returns an error if the seed does not have one element per parameter and a whole, non-zero
    /// number of directions per problem batch, or if the lanes of
    /// [`OdeSolverProblem::sens_atol`] do not agree with the number of directions.
    pub(crate) fn new(problem: &'a OdeSolverProblem<Eqn>) -> Result<Self, DiffsolError> {
        check_sens_seed_and_atol(problem)?;
        let eqn = &problem.eqn;
        let seed = problem.sens_seed.as_ref();
        let nlanes = eqn.context().nbatch() * problem.nsens_directions();
        let aug_ctx = eqn.context().clone_with_nbatch(nlanes)?;
        let rtol = problem.sens_rtol;
        // already laid out one lane per (batch, channel) by the builder, so it matches the
        // augmented state and the whole thing is error-controlled in one norm
        let atol = problem.sens_atol.as_ref();
        let rhs = SensRhs::new_seeded(eqn, true, seed);
        let init = SensInit::new_seeded(eqn, problem.t0, seed);
        Ok(Self {
            rhs,
            init,
            eqn,
            aug_ctx,
            rtol,
            atol,
        })
    }
}

impl<Eqn> Op for SensEquations<'_, Eqn>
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

impl<'a, 'b, Eqn> OdeEquationsRef<'a> for SensEquations<'b, Eqn>
where
    Eqn: OdeEquationsImplicitSens,
{
    type Rhs = &'a SensRhs<'b, Eqn>;
    type Mass = <Eqn as OdeEquationsRef<'a>>::Mass;
    type Root = <Eqn as OdeEquationsRef<'a>>::Root;
    type Init = &'a SensInit<'b, Eqn>;
    type Out = <Eqn as OdeEquationsRef<'a>>::Out;
    type Reset = <Eqn as OdeEquationsRef<'a>>::Reset;
}

impl<'a, Eqn> OdeEquations for SensEquations<'a, Eqn>
where
    Eqn: OdeEquationsImplicitSens,
{
    fn rhs(&self) -> &SensRhs<'a, Eqn> {
        &self.rhs
    }
    fn mass(&self) -> Option<<Eqn as OdeEquationsRef<'_>>::Mass> {
        self.eqn.mass()
    }
    fn root(&self) -> Option<<Eqn as OdeEquationsRef<'_>>::Root> {
        None
    }
    fn init(&self) -> &SensInit<'a, Eqn> {
        &self.init
    }
    fn out(&self) -> Option<<Eqn as OdeEquationsRef<'_>>::Out> {
        None
    }
    fn set_params(&mut self, p: &Self::V) {
        self.eqn.set_params(p);
    }
    fn set_model_index(&mut self, m: usize) {
        self.eqn.set_model_index(m);
    }
    fn get_params(&self, p: &mut Self::V) {
        self.eqn.get_params(p);
    }
}

impl<Eqn: OdeEquationsImplicitSens> AugmentedOdeEquations<Eqn> for SensEquations<'_, Eqn> {
    fn include_in_error_control(&self) -> bool {
        self.rtol.is_some() && self.atol.is_some()
    }
    fn include_out_in_error_control(&self) -> bool {
        false
    }
    fn rtol(&self) -> Option<Eqn::T> {
        self.rtol
    }
    fn atol(&self) -> Option<&Eqn::V> {
        self.atol
    }
    fn out_atol(&self) -> Option<&Eqn::V> {
        None
    }
    fn out_rtol(&self) -> Option<Eqn::T> {
        None
    }

    fn max_index(&self) -> usize {
        self.aug_ctx.nbatch() / self.eqn.context().nbatch()
    }
    fn aug_context(&self) -> &Eqn::C {
        &self.aug_ctx
    }
    fn update_rhs_out_state(&mut self, y: &Eqn::V, dy: &Eqn::V, t: Eqn::T) {
        self.rhs.update_state(y, dy, t);
    }
    fn integrate_main_eqn(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::ParamTerm;
    use crate::{
        matrix::dense_nalgebra_serial::NalgebraMat,
        ode_equations::test_models::{
            exponential_decay::exponential_decay_problem_sens,
            exponential_decay_with_algebraic::exponential_decay_with_algebraic_problem_sens,
            robertson::robertson_sens,
        },
        AugmentedOdeEquations, ConstantOp, Context, DenseMatrix, MatrixCommon, NalgebraVec,
        NonLinearOp, OdeEquations, RkState, SensEquations, Vector,
    };
    type Mcpu = NalgebraMat<f64>;
    type Vcpu = NalgebraVec<f64>;

    fn jacobian<'b>(term: &'b ParamTerm<'_, Mcpu>) -> &'b Mcpu {
        match term {
            ParamTerm::Jacobian(jac) => jac,
            ParamTerm::Seeded { .. } => panic!("expected no seed"),
        }
    }

    /// A state with empty sensitivity vectors, for tests that only need `y`, `dy` and `t`.
    fn state_at(y: Vcpu, dy: Vcpu, ctx: <Mcpu as MatrixCommon>::C) -> RkState<Vcpu> {
        RkState {
            t: 0.0,
            diff: <Mcpu as crate::Matrix>::zeros(0, 0, ctx),
            sdiff: <Mcpu as crate::Matrix>::zeros(0, 0, ctx),
            last_step: None,
            prev_error_norm: None,
            y,
            dy,
            g: Vcpu::zeros(0, ctx),
            dg: Vcpu::zeros(0, ctx),
            sg: Vcpu::zeros(0, ctx),
            dsg: Vcpu::zeros(0, ctx),
            s2: Vcpu::zeros(0, ctx),
            ds2: Vcpu::zeros(0, ctx),
            sg2: Vcpu::zeros(0, ctx),
            dsg2: Vcpu::zeros(0, ctx),
            s: Vcpu::zeros(0, ctx),
            ds: Vcpu::zeros(0, ctx),
            h: 0.0,
        }
    }

    #[test]
    fn test_rhs_exponential() {
        // dy/dt = -ay (p = [a, y0])
        let (problem, _soln) = exponential_decay_problem_sens::<Mcpu>(1, false);
        let ctx = *problem.context();
        let mut sens_eqn = SensEquations::new(&problem).unwrap();
        let state = state_at(
            Vcpu::from_vec(vec![1.0, 1.0], ctx),
            Vcpu::from_vec(vec![1.0, 1.0], ctx),
            ctx,
        );
        // f_p = |-y  0|
        // M_p = 0
        // so f_p = |-1.0 0|
        //          |-1.0 0|
        sens_eqn.update_rhs_out_state(&state.y, &state.dy, state.t);
        let term = sens_eqn.rhs.sens.borrow();
        let sens = jacobian(&term);
        assert_eq!(sens.nrows(), 2);
        assert_eq!(sens.ncols(), 2);
        assert_eq!(sens.get_index(0, 0), -1.0);
        assert_eq!(sens.get_index(1, 0), -1.0);
        assert_eq!(sens.get_index(0, 1), 0.0);
        assert_eq!(sens.get_index(1, 1), 0.0);
        drop(term);

        // F(S, t) = J * S + f_p * E, one lane per parameter
        // J = |-a 0|
        //     |0 -a|
        // lane 0 = |-a 0| |1| + |-1.0| = |-1.1|
        //          |0 -a| |2|   |-1.0|   |-1.2|
        // lane 1 = |-a 0| |1| + | 0  | = |-0.1|
        //          |0 -a| |2|   | 0  |   |-0.2|
        let aug_ctx = *sens_eqn.aug_context();
        assert_eq!(aug_ctx.nbatch(), 2);
        let s = Vcpu::from_vec(vec![1.0, 2.0, 1.0, 2.0], aug_ctx);
        let mut f = Vcpu::zeros(2, aug_ctx);
        sens_eqn.rhs.call_inplace(&s, state.t, &mut f);
        let f_expect = Vcpu::from_vec(vec![-1.1, -1.2, -0.1, -0.2], aug_ctx);
        f.assert_eq_st(&f_expect, 1e-10);
    }

    #[test]
    fn test_rhs_exponential_algebraic() {
        let (problem, _soln) = exponential_decay_with_algebraic_problem_sens::<Mcpu>();
        let ctx = *problem.context();
        let mut sens_eqn = SensEquations::new(&problem).unwrap();
        let state = state_at(
            Vcpu::from_vec(vec![1.0, 1.0, 1.0], ctx),
            Vcpu::from_vec(vec![1.0, 1.0, 1.0], ctx),
            ctx,
        );

        // f_p = |-y|
        //       |-y|
        //       | 0|
        // M_p = 0
        // so f_p = |-1.0|
        //          |-1.0|
        //          | 0  |
        sens_eqn.update_rhs_out_state(&state.y, &state.dy, state.t);
        let term = sens_eqn.rhs.sens.borrow();
        let sens = jacobian(&term);
        assert_eq!(sens.nrows(), 3);
        assert_eq!(sens.ncols(), 1);
        assert_eq!(sens.get_index(0, 0), -1.0);
        assert_eq!(sens.get_index(1, 0), -1.0);
        assert_eq!(sens.get_index(2, 0), 0.0);
        sens_eqn.rhs.y.borrow().assert_eq_st(&state.y, 1e-10);
        drop(term);

        // F(S, t) = J * S + f_p * E
        // J = |-a 0 0|
        //     |0 -a 0|
        //     |0 0 0 |
        // lane 0 = |-a 0 0| |1| + |-1.0| = |-1.1|
        //          |0 -a 0| |1|   |-1.0|   |-1.1|
        //          |0 0 0 | |1|   | 0  |   | 0 |
        let aug_ctx = *sens_eqn.aug_context();
        assert_eq!(aug_ctx.nbatch(), 1);
        let s = Vcpu::from_vec(vec![1.0, 1.0, 1.0], aug_ctx);
        let f = sens_eqn.rhs.call(&s, state.t);
        let f_expect = Vcpu::from_vec(vec![-1.1, -1.1, 0.0], aug_ctx);
        f.assert_eq_st(&f_expect, 1e-10);
    }

    #[test]
    fn test_rhs_robertson() {
        let (problem, _soln) = robertson_sens::<Mcpu>();
        let ctx = *problem.context();
        let mut sens_eqn = SensEquations::new(&problem).unwrap();
        let state = state_at(
            Vcpu::from_vec(vec![1.0, 2.0, 3.0], ctx),
            Vcpu::from_vec(vec![1.0, 1.0, 1.0], ctx),
            ctx,
        );

        // f_p = |-x0 x1*x2 0|
        //       |x0 -x1*x2 -x1*x1|
        //       | 0   0    0|
        // M_p = 0
        sens_eqn.update_rhs_out_state(&state.y, &state.dy, state.t);
        let term = sens_eqn.rhs.sens.borrow();
        let sens = jacobian(&term);
        assert_eq!(sens.nrows(), 3);
        assert_eq!(sens.ncols(), 3);
        assert_eq!(sens.get_index(0, 0), -state.y[0]);
        assert_eq!(sens.get_index(0, 1), state.y[1] * state.y[2]);
        assert_eq!(sens.get_index(0, 2), 0.0);
        assert_eq!(sens.get_index(1, 0), state.y[0]);
        assert_eq!(sens.get_index(1, 1), -state.y[1] * state.y[2]);
        assert_eq!(sens.get_index(1, 2), -state.y[1] * state.y[1]);
        assert_eq!(sens.get_index(2, 0), 0.0);
        assert_eq!(sens.get_index(2, 1), 0.0);
        assert_eq!(sens.get_index(2, 2), 0.0);
    }
    #[test]
    fn test_rhs_and_init_seeded() {
        let (mut problem, _soln) = exponential_decay_problem_sens::<Mcpu>(1, false);
        let ctx = *problem.context();
        let ctx4 = ctx.clone_with_nbatch(4).unwrap();
        // identity, then a mixed direction and a direction of zeros
        problem.sens_atol = None;
        problem.sens_seed = Some(Vcpu::from_vec(
            vec![1.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0],
            ctx4,
        ));
        let mut sens_eqn = SensEquations::new(&problem).unwrap();
        assert_eq!(sens_eqn.max_index(), 4);
        assert_eq!(sens_eqn.aug_context().nbatch(), 4);

        // dy(0)/dp = |0 1|
        //            |0 1|
        let mut s0 = Vcpu::zeros(2, ctx4);
        sens_eqn.init().call_inplace(0.0, &mut s0);
        let expect = vec![0.0, 0.0, 1.0, 1.0, 3.0, 3.0, 0.0, 0.0];
        s0.assert_eq_st(&Vcpu::from_vec(expect, ctx4), 1e-10);

        // f_p = |-1 0|, J = -0.1 I
        //       |-2 0|
        let y = Vcpu::from_vec(vec![1.0, 2.0], ctx);
        sens_eqn.update_rhs_out_state(&y, &y, 0.0);
        let s = Vcpu::from_vec([1.0, 2.0].repeat(4), ctx4);
        let mut f = Vcpu::zeros(2, ctx4);
        sens_eqn.rhs.call_inplace(&s, 0.0, &mut f);
        let expect = vec![-1.1, -2.2, -0.1, -0.2, -2.1, -4.2, -0.1, -0.2];
        f.assert_eq_st(&Vcpu::from_vec(expect, ctx4), 1e-10);
    }
}
