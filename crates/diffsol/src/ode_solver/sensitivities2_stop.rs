//! The correction of the second-order forward sensitivities at a stop (a root with no reset).

use crate::{
    error::DiffsolError,
    ode_equations::sens2_equations::{hess_with_time_mul, Sens2Lanes},
    ode_solver::method::write_state_out,
    ode_solver::root_event::{consistent_sens_rates, Sens2Event},
    ode_solver::sensitivities::write_channels,
    ode_solver::sensitivities2::Sens2Writer,
    ode_solver::sensitivities_stop::{write_stop_sens_out, StopSens},
    DefaultDenseMatrix, LinearSolver, NonLinearOpJacobian, OdeEquationsImplicitHessian, Op,
    SensEquations, StateRef, Vector,
};
use num_traits::One;

impl<Eqn> Sens2Writer<'_, Eqn>
where
    Eqn: OdeEquationsImplicitHessian,
{
    /// Write column `col` for a solve that stopped at root `root_idx` (with no reset) at the time
    /// `τ` of `state`. The stop time changes with the parameters.
    ///
    /// The first-order sensitivities are from [write_stop_sens_out]. For each pair `(k, l)`, with
    /// `X_kl` and `τ_kl` of [Sens2Event], the directions with time `ξ_k = (s_k + f τ_k, v_k, τ_k)`
    /// and the second derivative with time `D̃²`, the second-order sensitivity of the output is:
    ///
    /// ```text
    /// u_y X_kl + D̃²u[ξ_k, ξ_l] + (u_y f + u_t) τ_kl
    /// ```
    ///
    /// or `X_kl + f τ_kl` with no output function.
    ///
    /// # Errors
    /// Returns an error if the derivative of the root along the flow is zero, or if a linear solve
    /// of the consistent derivatives fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_stop<LS: LinearSolver<Eqn::M>>(
        &mut self,
        lanes: &Sens2Lanes<Eqn::V>,
        state: &StateRef<'_, Eqn::V>,
        root_idx: usize,
        col: usize,
        ret: &mut <Eqn::V as DefaultDenseMatrix>::M,
        ret_sens: &mut [<Eqn::V as DefaultDenseMatrix>::M],
        ret_sens2: &mut [<Eqn::V as DefaultDenseMatrix>::M],
    ) -> Result<(), DiffsolError>
    where
        Eqn::V: DefaultDenseMatrix,
    {
        let problem = self.problem;
        write_state_out(problem, state, ret, col, &mut self.tmp_nout);
        let StopSens { d, tau, udot } = write_stop_sens_out(
            problem,
            state,
            root_idx,
            ret_sens,
            col,
            &mut self.tmp_sens_out,
            &mut self.out_sens,
        )?;

        let (t, y) = (state.t, state.y);
        // write_stop_sens_out has checked that there is a root function
        let root = problem.eqn.root().expect("a root operator");
        let mut sens_eqn = SensEquations::new(problem)?;
        let (sdot, ydd) = consistent_sens_rates::<LS, _>(problem, &mut sens_eqn, state)?;
        let event = Sens2Event::new(
            &root,
            lanes,
            root_idx,
            t,
            (y, state.dy, &ydd),
            (state.s, &sdot, state.s2),
            (&tau, &d),
        );

        // the terms with no τ_kl
        let mut pair_out = match problem.eqn.out() {
            Some(out) => {
                let (v1, v2) = lanes.directions();
                let mut pair_out = lanes.zeros(out.nout());
                hess_with_time_mul(
                    &out,
                    y,
                    t,
                    (&event.y1, v1, &event.tau1),
                    (&event.y2, v2, &event.tau2),
                    &mut pair_out,
                );
                out.jac_mul_inplace(y, t, &event.x, &mut self.tmp_pair_out);
                pair_out += &self.tmp_pair_out;
                pair_out
            }
            None => event.x,
        };
        pair_out.batched_axpy(&event.tau_kl, &udot, Eqn::T::one());
        let mut tmp = Eqn::V::zeros(udot.len(), problem.context().clone());
        write_channels(&pair_out, col, ret_sens2, &mut tmp);
        Ok(())
    }
}
