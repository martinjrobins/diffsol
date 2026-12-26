use crate::{C, LS, M, T, V};
use diffsol::{
    AdjointOdeSolverMethod, DenseMatrix, Matrix, MatrixCommon, OdeEquationsImplicitAdjoint,
    OdeSolverMethod, OdeSolverState, Vector,
};

pub fn solve_adjoint_sens_stop<'a, Solver, Eqn>(solver: &mut Solver)
where
    Solver: OdeSolverMethod<'a, Eqn>,
    Eqn: OdeEquationsImplicitAdjoint<T = T, V = V, C = C, M = M> + 'a,
{
    // ANCHOR: data
    let t_data = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let y_data = [
        0.1, 0.3245, 1.0019, 2.699, 4.0248, 4.0248, 4.0248, 4.0248, 4.0248,
    ];
    // ANCHOR_END: data

    // ANCHOR: forward
    let (checkpointing, soln, _stop_reason) = solver
        .solve_dense_with_checkpointing(&t_data, None)
        .unwrap();
    let ncols = soln.ncols();
    let stop_col = ncols - 1;
    // ANCHOR_END: forward

    // ANCHOR: dgdu
    let mut dgdu = M::zeros(1, ncols, *solver.problem().eqn().context());
    for (k, d) in y_data.iter().enumerate() {
        let col = k.min(stop_col);
        let u = soln.get_index(0, col);
        dgdu.set_index(0, col, dgdu.get_index(0, col) + 2.0 * (u - d));
    }
    // ANCHOR_END: dgdu

    // ANCHOR: backward
    let adjoint_solver = solver
        .problem()
        .bdf_solver_adjoint::<LS, _>(checkpointing, Some(solver.clone()), Some(1))
        .unwrap();
    let (final_state, _) = adjoint_solver
        .solve_adjoint_backwards_pass(&t_data[..ncols], &[&dgdu])
        .unwrap();
    println!("dG/dp = {:?}", final_state.as_ref().sg.clone_as_vec());
    // ANCHOR_END: backward
}
