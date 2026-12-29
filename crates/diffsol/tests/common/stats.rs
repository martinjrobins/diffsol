//! Tables of solver statistics, for snapshots.

use diffsol::{ode_solver::OdeSolverStatistics, op::OpStatistics};

/// A table with one row for each solver. The columns of the solver statistics are: steps, error
/// test failures, nonlinear iterations, nonlinear failures, and linear solver setups, in total
/// and for each cause (checkpoint, first and second convergence failure, error test failure, step
/// success). The columns of the right-hand side are: calls, Jacobian products, Jacobian matrices
/// and adjoint Jacobian products.
pub struct StatsTable(String);

const COLUMNS: [&str; 14] = [
    "steps", "err_fail", "nl_iter", "nl_fail", "setups", "=chkpt", "+conv1", "+conv2", "+err",
    "+step", "rhs", "jvp", "jac", "vjp",
];

impl StatsTable {
    pub fn new() -> Self {
        let mut table = Self(format!("{:<9}", "solver"));
        table.cells(&COLUMNS);
        table
    }

    fn cells<T: std::fmt::Display>(&mut self, cells: &[T]) {
        for (cell, name) in cells.iter().zip(COLUMNS) {
            self.0 += &format!(" {cell:>width$}", width = name.len().max(5));
        }
    }

    pub fn row(&mut self, name: &str, s: &OdeSolverStatistics, rhs: &OpStatistics) {
        self.0 += &format!("\n{name:<9}");
        self.cells(&[
            s.number_of_steps,
            s.number_of_error_test_failures,
            s.number_of_nonlinear_solver_iterations,
            s.number_of_nonlinear_solver_fails,
            s.number_of_linear_solver_setups,
            s.number_of_linear_solver_setups_from_checkpoint,
            s.number_of_linear_solver_setups_from_first_convergence_fail,
            s.number_of_linear_solver_setups_from_second_convergence_fail,
            s.number_of_linear_solver_setups_from_error_test_fail,
            s.number_of_linear_solver_setups_from_step_success,
            rhs.number_of_calls,
            rhs.number_of_jac_muls,
            rhs.number_of_matrix_evals,
            rhs.number_of_jac_adj_muls,
        ]);
    }
}

impl std::fmt::Display for StatsTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// The [StatsTable] of `$run(&method, &problem, &soln) -> OdeSolverStatistics`, with a new model
/// (a problem and its reference solution) for each solver, so that the counts of the right-hand side are for one run.
macro_rules! stats_table {
    ($ls:ty, [$($solver:ident),+], $model:expr, $run:expr) => {{
        let mut table = StatsTable::new();
        $({
            let (problem, soln) = $model;
            let stats = $run(&method!($solver, $ls), &problem, &soln);
            let rhs = diffsol::Op::statistics(&diffsol::OdeEquations::rhs(&problem.eqn));
            table.row(stringify!($solver), &stats, &rhs);
        })+
        table.to_string()
    }};
}
pub(crate) use stats_table;
