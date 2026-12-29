//! Losses for the adjoint tests, and their gradients.

use diffsol::{
    Context, DefaultDenseMatrix, DefaultSolver, DenseMatrix, Matrix, MatrixCommon, OdeEquations,
    OdeEquationsImplicit, OdeSolverProblem, Op, Vector, VectorRef,
};
use diffsol_la::MatrixRef;

use super::{
    columns, derivative, directions, params, relative_derivative_of_solve, second_derivative,
    to_vec, unit,
};

/// The losses of a backward pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Loss {
    /// Two data losses
    Data,
    /// The integral of each output
    Integral,
    /// The integral of each output, plus a data loss
    Both,
    /// As [Self::Both], and one more data loss
    MoreThanOutputs,
}

impl Loss {
    pub const ALL: [Self; 3] = [Self::Data, Self::Integral, Self::Both];

    pub fn has_data(self) -> bool {
        !matches!(self, Self::Integral)
    }

    pub fn has_integral(self) -> bool {
        !matches!(self, Self::Data)
    }

    pub fn nlosses(self, nout: usize) -> usize {
        match self {
            Self::Data => 2,
            Self::Integral => nout,
            Self::Both => nout,
            Self::MoreThanOutputs => nout + 1,
        }
    }
}

/// The weight of output `i` at time `j` in the data loss `loss` of `lane`. The data loss is
/// `Σ_ij weight(lane, loss, i, j) g_i(t_j)`. The solvers use a loss only through its gradient with
/// respect to the outputs, so a linear loss is sufficient.
pub fn weight(lane: usize, loss: usize, i: usize, j: usize) -> f64 {
    (1.0 + (5 * lane + 3 * loss + 2 * i + 7 * j) as f64).sin()
}

/// The data loss `loss` of `lane`, for the outputs `out(j)` at each of `ntimes` times.
pub fn data_loss(lane: usize, loss: usize, ntimes: usize, out: impl Fn(usize) -> Vec<f64>) -> f64 {
    let at = |j| {
        let out = out(j).into_iter().enumerate();
        out.map(|(i, g)| weight(lane, loss, i, j) * g).sum::<f64>()
    };
    (0..ntimes).map(at).sum()
}

/// The gradients of `nlosses` data losses with respect to the outputs, as the adjoint passes use
/// them, multiplied by `scale`.
pub fn data_loss_gradients<Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>>(
    problem: &OdeSolverProblem<Eqn>,
    nlosses: usize,
    ntimes: usize,
    scale: f64,
) -> Vec<<Eqn::V as DefaultDenseMatrix>::M> {
    let ctx = problem.context();
    let nout = problem.eqn.nout();
    let gradient = |loss| {
        let mut m = <Eqn::V as DefaultDenseMatrix>::M::zeros(nout, ntimes, ctx.clone());
        for lane in 0..diffsol::Context::nbatch(ctx) {
            for j in 0..ntimes {
                for i in 0..nout {
                    m.set_index_batch(lane, i, j, scale * weight(lane, loss, i, j));
                }
            }
        }
        m
    };
    (0..nlosses).map(gradient).collect()
}

/// The gradients of the losses `loss(lane, k, p)` with respect to the parameters, for all the
/// lanes: `[k][lane * nparams + param]`.
pub fn gradients_of<Eqn: OdeEquations<T = f64>>(
    problem: &OdeSolverProblem<Eqn>,
    nlosses: usize,
    loss: impl Fn(usize, usize, &[f64]) -> f64,
) -> Vec<Vec<f64>> {
    let p = params(problem);
    let gradient = |k: usize| {
        let lanes = p.iter().enumerate().flat_map(|(lane, p)| {
            let loss = &loss;
            (0..p.len()).flat_map(move |i| {
                derivative(|p| vec![loss(lane, k, p)], p, &unit(p.len(), i), 1e-5)
            })
        });
        lanes.collect()
    };
    (0..nlosses).map(gradient).collect()
}

/// The entry `(i, l)` of the Hessian of the quadratic loss `loss` with respect to the outputs at one
/// time, the same for all the times and lanes.
pub fn curvature(loss: usize, i: usize, l: usize) -> f64 {
    (1.0 + loss as f64) * if i == l { 1.0 } else { 0.2 }
}

/// `Σ_j g(t_j)ᵀ C g(t_j) / 2`, with `C` the [curvature]. The tests of second derivatives add this
/// to the data loss.
pub fn quadratic_loss(loss: usize, ntimes: usize, out: impl Fn(usize) -> Vec<f64>) -> f64 {
    let mut value = 0.0;
    for g in (0..ntimes).map(out) {
        for (i, a) in g.iter().enumerate() {
            for (l, b) in g.iter().enumerate() {
                value += 0.5 * curvature(loss, i, l) * a * b;
            }
        }
    }
    value
}

/// The gradients of `nlosses` data losses plus [quadratic_loss] at the outputs `ys`.
pub fn quadratic_loss_gradients<Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>>(
    problem: &OdeSolverProblem<Eqn>,
    nlosses: usize,
    ys: &<Eqn::V as DefaultDenseMatrix>::M,
) -> Vec<<Eqn::V as DefaultDenseMatrix>::M> {
    let nout = problem.eqn.nout();
    let mut gradients = data_loss_gradients(problem, nlosses, ys.ncols(), 1.0);
    for (loss, m) in gradients.iter_mut().enumerate() {
        for (j, y) in columns(ys).iter().enumerate() {
            for (lane, y) in to_vec(y).chunks(nout).enumerate() {
                for i in 0..nout {
                    let cy = (0..nout).map(|l| curvature(loss, i, l) * y[l]).sum::<f64>();
                    m.set_index_batch(lane, i, j, weight(lane, loss, i, j) + cy);
                }
            }
        }
    }
    gradients
}

/// The Hessians of the losses of [quadratic_loss_gradients] with respect to the outputs, or zeros
/// for linear losses: the block of columns `j * nout..(j + 1) * nout` is for time `j`.
pub fn loss_hessians<Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>>(
    problem: &OdeSolverProblem<Eqn>,
    nlosses: usize,
    ntimes: usize,
    quadratic: bool,
) -> Vec<<Eqn::V as DefaultDenseMatrix>::M> {
    let (ctx, nout) = (problem.context(), problem.eqn.nout());
    let hessian = |loss| {
        let mut m = <Eqn::V as DefaultDenseMatrix>::M::zeros(nout, nout * ntimes, ctx.clone());
        for lane in (0..diffsol::Context::nbatch(ctx)).filter(|_| quadratic) {
            for j in 0..ntimes {
                for i in 0..nout {
                    for l in 0..nout {
                        m.set_index_batch(lane, i, j * nout + l, curvature(loss, i, l));
                    }
                }
            }
        }
        m
    };
    (0..nlosses).map(hessian).collect()
}

/// The products of the Hessians of the losses `loss(lane, i, p)` with respect to the parameters and
/// the directions of the sensitivities of `problem`, for all the lanes:
/// `[i][direction][lane * nparams + param]`.
pub fn hessian_products_of<Eqn: OdeEquations<T = f64>>(
    problem: &OdeSolverProblem<Eqn>,
    nlosses: usize,
    loss: impl Fn(usize, usize, &[f64]) -> f64,
) -> Vec<Vec<Vec<f64>>> {
    let p = params(problem);
    let product = |i: usize, direction: &Vec<Vec<f64>>| {
        let lanes = p.iter().zip(direction).enumerate();
        let entries = lanes.flat_map(|(lane, (p, direction))| {
            let loss = &loss;
            (0..p.len()).flat_map(move |l| {
                let f = |p: &[f64]| vec![loss(lane, i, p)];
                second_derivative(f, p, &unit(p.len(), l), direction, 2e-4)
            })
        });
        entries.collect()
    };
    let directions = directions(problem);
    (0..nlosses)
        .map(|i| directions.iter().map(|d| product(i, d)).collect())
        .collect()
}

/// `gradients`, multiplied by the parameters.
pub fn relative_gradients<Eqn: OdeEquations<T = f64>>(
    problem: &OdeSolverProblem<Eqn>,
    mut gradients: Vec<Eqn::V>,
) -> Vec<Eqn::V> {
    let p = problem.context().vector_from_vec(params(problem).concat());
    for gradient in &mut gradients {
        gradient.component_mul_assign(&p);
    }
    gradients
}

/// The gradients of `nlosses` data losses, multiplied by the parameters, from accurate solves.
pub fn relative_gradients_of_solve<Eqn>(
    problem: &mut OdeSolverProblem<Eqn>,
    t_eval: &[f64],
) -> Vec<Vec<f64>>
where
    Eqn: OdeEquationsImplicit<T = f64, V: DefaultDenseMatrix, M: DefaultSolver>,
    for<'b> &'b Eqn::V: VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: MatrixRef<Eqn::M>,
{
    let (nstates, nparams) = (problem.eqn.nstates(), problem.eqn.nparams());
    let dys: Vec<_> = (0..nparams)
        .map(|i| relative_derivative_of_solve(problem, i, t_eval))
        .collect();
    let gradient = |k| {
        let entries = (0..problem.context().nbatch()).flat_map(|lane| {
            dys.iter().map(move |dys| {
                let states = lane * nstates..(lane + 1) * nstates;
                data_loss(lane, k, dys.len(), |j| dys[j][states.clone()].to_vec())
            })
        });
        entries.collect()
    };
    (0..Loss::Data.nlosses(0)).map(gradient).collect()
}

/// The matrices `gradients`, one for each loss, as one matrix with a lane for each batch and loss.
pub fn in_lanes<Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>>(
    problem: &OdeSolverProblem<Eqn>,
    gradients: &[<Eqn::V as DefaultDenseMatrix>::M],
) -> <Eqn::V as DefaultDenseMatrix>::M {
    let (ctx, nout, nlosses) = (problem.context(), problem.eqn.nout(), gradients.len());
    let ctx = ctx.clone_with_nbatch(ctx.nbatch() * nlosses).unwrap();
    let ncols = gradients[0].ncols();
    let mut lanes = <Eqn::V as DefaultDenseMatrix>::M::zeros(nout, ncols, ctx);
    for (loss, m) in gradients.iter().enumerate() {
        for (j, column) in columns(m).iter().enumerate() {
            for (b, column) in to_vec(column).chunks(nout).enumerate() {
                for (i, &x) in column.iter().enumerate() {
                    lanes.set_index_batch(b * nlosses + loss, i, j, x);
                }
            }
        }
    }
    lanes
}

/// The products of the Hessians of the losses of [quadratic_loss_gradients] with the derivatives
/// `dys` of the outputs, which have a lane for each direction. The result has a lane for each
/// batch, loss and direction.
pub fn quadratic_loss_products<Eqn: OdeEquations<T = f64, V: DefaultDenseMatrix>>(
    problem: &OdeSolverProblem<Eqn>,
    nlosses: usize,
    dys: &<Eqn::V as DefaultDenseMatrix>::M,
) -> <Eqn::V as DefaultDenseMatrix>::M {
    let (ctx, nout) = (problem.context(), problem.eqn.nout());
    let ndirections = dys.context().nbatch() / ctx.nbatch();
    let ctx = dys
        .context()
        .clone_with_nbatch(dys.context().nbatch() * nlosses);
    let mut products = <Eqn::V as DefaultDenseMatrix>::M::zeros(nout, dys.ncols(), ctx.unwrap());
    for (j, dy) in columns(dys).iter().enumerate() {
        for (m, dy) in to_vec(dy).chunks(nout).enumerate() {
            let (b, k) = (m / ndirections, m % ndirections);
            for loss in 0..nlosses {
                let lane = (b * nlosses + loss) * ndirections + k;
                for i in 0..nout {
                    let c_dy = (0..nout).map(|l| curvature(loss, i, l) * dy[l]).sum();
                    products.set_index_batch(lane, i, j, c_dy);
                }
            }
        }
    }
    products
}
