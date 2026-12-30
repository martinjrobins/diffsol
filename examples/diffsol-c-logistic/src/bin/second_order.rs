//! The second derivatives of the logistic equation, with the second-order forward sensitivities
//! and with the second-order adjoint. This needs an LLVM backend, for example:
//!
//! `cargo run -p diffsol-c-logistic --features diffsl-llvm17 --bin second_order`
use diffsol_c::tensor::TensorView;
use diffsol_c::{
    JitBackendType, LinearSolverType, MatrixType, OdeSolverType, OdeWrapper, ScalarType,
};

fn main() {
    let code = "
        in_i { r = 2.0 }
        u_i { y = 0.1 }
        F_i { r * y * (1 - y) }
        out_i { y }
    ";
    // ANCHOR: create
    let ode = OdeWrapper::new_jit(
        code,
        JitBackendType::Llvm,
        ScalarType::F64,
        MatrixType::NalgebraDense,
        LinearSolverType::Default,
        OdeSolverType::Bdf,
        true, // also compile the second derivatives
        1,
    )
    .unwrap();
    // ANCHOR_END: create
    ode.set_rtol(1e-8).unwrap();
    ode.set_atol(1e-8).unwrap();

    let times = [0.25, 0.5, 0.75, 1.0];
    let nt = times.len();
    let params = TensorView::from_slice(&[2.0], &[1, 1]);
    let t_eval = TensorView::from_slice(&times, &[nt]);

    // ANCHOR: forward
    // no seed: the directions are the parameters. No pairs: use all the pairs of directions
    let solution = ode.solve_fwd_sens2(params, t_eval, None, None).unwrap();
    // one `[nout, nt, nbatch]` array for each parameter, and for each pair of parameters
    let sens = solution.get_sens().unwrap();
    let sens2 = solution.get_sens2().unwrap();
    // ANCHOR_END: forward

    // ANCHOR: adjoint
    // the loss is the sum of y^2 / 2 over the times
    let (solution, checkpoint) = ode.solve_adjoint2_fwd(params, t_eval, None).unwrap();
    let ys = solution.get_ys().unwrap();
    // the first derivatives of the loss with respect to y at each time: `[nout, nt, nbatch]`
    let dgdu = ys.view();
    // the second derivatives: one `[nout, nout]` block for each time
    let d2gdu2 = vec![1.0; nt];
    let d2gdu2 = TensorView::from_slice(&d2gdu2, &[1, nt, 1]);
    // the gradient, and the Hessian of the loss (its products with the parameter directions)
    let (gradient, hessian) = ode.solve_adjoint2_bkwd(&checkpoint, dgdu, d2gdu2).unwrap();
    // ANCHOR_END: adjoint

    let (r, y0) = (2.0f64, 0.1f64);
    let (mut expected_gradient, mut expected_hessian) = (0.0, 0.0);
    for (i, &t) in times.iter().enumerate() {
        let y = y0 * (r * t).exp() / (1.0 - y0 + y0 * (r * t).exp());
        let dy = t * y * (1.0 - y);
        let d2y = t * dy * (1.0 - 2.0 * y);
        assert!((sens[0].index::<f64>([0, i, 0]).unwrap() - dy).abs() < 1e-5);
        assert!((sens2[0].index::<f64>([0, i, 0]).unwrap() - d2y).abs() < 1e-5);
        expected_gradient += y * dy;
        expected_hessian += dy * dy + y * d2y;
    }
    let gradient = gradient.index::<f64>([0, 0, 0]).unwrap();
    let hessian = hessian.index::<f64>([0, 0, 0]).unwrap();
    println!("gradient {gradient:.6}, exact {expected_gradient:.6}");
    println!("hessian  {hessian:.6}, exact {expected_hessian:.6}");
    assert!((gradient - expected_gradient).abs() < 1e-4);
    assert!((hessian - expected_hessian).abs() < 1e-4);
}
