use diffsol::{NalgebraContext, NalgebraVec, OdeBuilder};
use diffsol::{NalgebraLU, NalgebraMat};
mod problem_implicit;
use problem_implicit::problem_implicit;
mod problem_explicit;
use problem_explicit::problem_explicit;
mod problem_mass;
use problem_mass::problem_mass;
mod problem_root;
use problem_root::problem_root;
mod problem_fwd_sens;
use problem_fwd_sens::problem_fwd_sens;
mod problem_fwd_sens_seed;
use problem_fwd_sens_seed::problem_fwd_sens_seed;
mod problem_adjoint_sens;
use problem_adjoint_sens::problem_adjoint_sens;
mod problem_adjoint_sens_stop;
use problem_adjoint_sens_stop::problem_adjoint_sens_stop;
mod problem_sparse;
use problem_sparse::problem_sparse;
mod solve;
use solve::solve;
mod solve_dense;
use solve_dense::solve_dense;
mod solve_interpolate;
use solve_interpolate::solve_interpolate;
mod solve_step;
use solve_step::solve_step;
mod solve_match_step;
use solve_match_step::solve_match_step;
mod solve_fwd_sens;
use solve_fwd_sens::solve_fwd_sens;
mod solve_fwd_sens_seed;
use solve_fwd_sens_seed::solve_fwd_sens_seed;
mod solve_fwd_sens_step;
use solve_fwd_sens_step::solve_fwd_sens_step;
mod print_jacobian;
mod solve_adjoint_sens;
use solve_adjoint_sens::solve_adjoint_sens;
mod solve_adjoint_sens_sum_squares;
use print_jacobian::print_jacobian;
use solve_adjoint_sens_sum_squares::solve_adjoint_sens_sum_squares;
mod solve_adjoint_sens_stop;
use solve_adjoint_sens_stop::solve_adjoint_sens_stop;
mod solve_discrete_adjoint_sens;
use solve_discrete_adjoint_sens::solve_discrete_adjoint_sens;
mod create_solvers;
use create_solvers::create_solvers;
mod create_solvers_generic;
use create_solvers_generic::create_solvers_generic;
mod create_solvers_uninit;
use create_solvers_uninit::create_solvers_uninit;
mod create_solvers_tableau;
use create_solvers_tableau::create_solvers_tableau;
mod solver_options;
use solver_options::solver_options;
mod solve_error_handling;
use solve_error_handling::solve_error_handling;
type M = NalgebraMat<f64>;
type V = NalgebraVec<f64>;
type T = f64;
type LS = NalgebraLU<f64>;
type C = NalgebraContext;

fn main() {
    //
    // SPECIFYING THE PROBLEM
    //
    // ANCHOR: builder_intro
    type M = NalgebraMat<f64>;
    let _problem = OdeBuilder::<M>::new()
        .p(vec![1.0, 10.0])
        .rhs(|x, p, _t, y| y[0] = p[0] * x[0] * (1.0 - x[0] / p[1]))
        .init(|_p, _t, y| y.fill(0.1), 1)
        .build()
        .unwrap();
    // ANCHOR_END: builder_intro

    let problem = problem_fwd_sens();
    let mut solver = problem.bdf_sens::<LS>().unwrap();
    solve_fwd_sens(&mut solver);
    let mut solver = problem.bdf_sens::<LS>().unwrap();
    solve_fwd_sens_step(&mut solver);
    let problem = problem_fwd_sens_seed();
    let mut solver = problem.bdf_sens::<LS>().unwrap();
    solve_fwd_sens_seed(&mut solver);
    let problem = problem_adjoint_sens(false);
    let mut solver = problem.bdf::<LS>().unwrap();
    solve_adjoint_sens_sum_squares(&mut solver);
    let mut solver = problem.bdf::<LS>().unwrap();
    solve_discrete_adjoint_sens(&mut solver);
    let problem = problem_adjoint_sens(true);
    let mut solver = problem.bdf::<LS>().unwrap();
    solve_adjoint_sens(&mut solver);
    let problem = problem_adjoint_sens_stop();
    let mut solver = problem.bdf::<LS>().unwrap();
    solve_adjoint_sens_stop(&mut solver);
    let _problem = problem_root();
    let _problem = problem_mass();
    let _problem = problem_explicit();
    let problem = problem_sparse();
    print_jacobian(&problem);
    let problem = problem_implicit();
    let mut solver = problem.bdf::<LS>().unwrap();
    solve_match_step(&mut solver);

    //
    // CHOOSING A SOLVER
    //
    create_solvers();
    create_solvers_generic();
    create_solvers_uninit();
    create_solvers_tableau();
    solver_options();

    //
    // SOLVING THE PROBLEM
    //
    let mut solver = problem.bdf::<LS>().unwrap();
    solve(&mut solver);
    let mut solver = problem.bdf::<LS>().unwrap();
    solve_dense(&mut solver);
    let mut solver = problem.bdf::<LS>().unwrap();
    solve_step(&mut solver);
    let mut solver = problem.bdf::<LS>().unwrap();
    solve_interpolate(&mut solver);
    solve_error_handling();
}
