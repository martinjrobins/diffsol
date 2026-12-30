use std::cell::RefCell;

use crate::{
    error::DiffsolError,
    scalar::{IndexType, Scalar},
    NonLinearOp, Vector, VectorView,
};

use num_traits::{abs, FromPrimitive, One, Zero};

#[derive(Clone)]
pub struct RootFinder<V: Vector> {
    t0: RefCell<V::T>,
    g0: RefCell<V>,
    g1: RefCell<V>,
    gmid: RefCell<V>,
    ymid: RefCell<V>,
}

impl<V: Vector> RootFinder<V> {
    pub fn new(nroots: usize, nstates: usize, ctx: V::C) -> Self {
        Self {
            t0: RefCell::new(V::T::zero()),
            g0: RefCell::new(V::zeros(nroots, ctx.clone())),
            g1: RefCell::new(V::zeros(nroots, ctx.clone())),
            gmid: RefCell::new(V::zeros(nroots, ctx.clone())),
            ymid: RefCell::new(V::zeros(nstates, ctx)),
        }
    }

    /// Set the lower boundary of the root search.
    /// This function should be called first after [Self::new]
    pub fn init(&self, root_fn: &impl NonLinearOp<V = V, T = V::T>, y: &V, t: V::T) {
        root_fn.call_inplace(y, t, &mut self.g0.borrow_mut());
        self.t0.replace(t);
    }

    fn find_zero_index(g: &V) -> usize {
        // one copy to the host, because `get_index` copies each value from a device
        let g = g.get_batch(0).into_owned().clone_as_vec();
        let mut min_idx = 0usize;
        let mut min_val = abs(g[0]);
        for (i, &v) in g.iter().enumerate().skip(1) {
            let v = abs(v);
            if v < min_val {
                min_val = v;
                min_idx = i;
            }
        }
        min_idx
    }

    /// Set the upper boundary of the root search and checks for a zero crossing.
    /// If a zero crossing is found, the index of the crossing and the index of the root is returned
    ///
    /// This function assumes that g0 and t0 have already beeen set via [Self::init]
    /// or previous iterations of [Self::check_root]
    ///
    /// # Errors
    /// Returns an error if the batches do not have the same root at the same time, or if the
    /// interpolation fails.
    ///
    /// We find the root of a function using the method proposed by Sundials [docs](https://sundials.readthedocs.io/en/latest/cvode/Mathematics_link.html#rootfinding)
    pub fn check_root(
        &self,
        interpolate_inplace: &impl Fn(V::T, &mut V) -> Result<(), DiffsolError>,
        root_fn: &impl NonLinearOp<V = V, T = V::T>,
        y: &V,
        t: V::T,
    ) -> Result<Option<(V::T, usize)>, DiffsolError> {
        let g1 = &mut *self.g1.borrow_mut();
        let g0 = &mut *self.g0.borrow_mut();
        let gmid = &mut *self.gmid.borrow_mut();
        let ymid = &mut *self.ymid.borrow_mut();
        root_fn.call_inplace(y, t, g1);

        let (rootfnd, _gfracmax, imax) = g0.root_finding(g1)?;

        // if no sign change we don't need to find the root
        if imax < 0 {
            // setup g0 for next iteration
            std::mem::swap(g0, g1);
            self.t0.replace(t);
            return if rootfnd {
                // found a root at the upper boundary and no other sign change, return the root
                let idx = Self::find_zero_index(g0); // g0 now holds the newly-swapped g1
                Ok(Some((t, idx)))
            } else {
                // no root found or sign change, return None
                Ok(None)
            };
        }

        // otherwise we need to do the modified secant method to find the root
        let mut imax = IndexType::try_from(imax).unwrap();
        let mut alpha = V::T::one();
        let mut sign_change = [false, true];
        let mut i = 0;
        let mut t1 = t;
        let mut t0 = *self.t0.borrow();
        let tol = V::T::from_f64(100.0).unwrap() * V::T::EPSILON * (abs(t1) + abs(t1 - t0));
        let half = V::T::from_f64(0.5).unwrap();
        let double = V::T::from_f64(2.0).unwrap();
        let five = V::T::from_f64(5.0).unwrap();
        let pntone = V::T::from_f64(0.1).unwrap();
        while abs(t1 - t0) > tol {
            let g1_val = g1.get_batch(0).get_index(imax);
            let g0_val = g0.get_batch(0).get_index(imax);
            let mut t_mid = t1 - (t1 - t0) * g1_val / (g1_val - alpha * g0_val);

            // adjust t_mid away from the boundaries
            if abs(t_mid - t0) < half * tol {
                let fracint = abs(t1 - t0) / tol;
                let fracsub = if fracint > five {
                    pntone
                } else {
                    half / fracint
                };
                t_mid = t0 + fracsub * (t1 - t0);
            }
            if abs(t1 - t_mid) < half * tol {
                let fracint = abs(t1 - t0) / tol;
                let fracsub = if fracint > five {
                    pntone
                } else {
                    half / fracint
                };
                t_mid = t1 - fracsub * (t1 - t0);
            }

            interpolate_inplace(t_mid, ymid)?;
            root_fn.call_inplace(ymid, t_mid, gmid);

            let (rootfnd, _gfracmax, imax_i32) = g0.root_finding(gmid)?;
            let lower = imax_i32 >= 0;

            if lower {
                // Sign change found in (tlo,tmid); replace thi with tmid.
                t1 = t_mid;
                imax = IndexType::try_from(imax_i32).unwrap();
                std::mem::swap(g1, gmid);
            } else if rootfnd {
                // we are returning so make sure g0 is set for next iteration
                root_fn.call_inplace(y, t, g0);

                // No sign change in (tlo,tmid), but g = 0 at tmid; return root tmid.
                return Ok(Some((t_mid, imax)));
            } else {
                // No sign change in (tlo,tmid), and no zero at tmid. Sign change must be in (tmid,thi).  Replace tlo with tmid.
                t0 = t_mid;
                std::mem::swap(g0, gmid);
            }

            sign_change[i % 2] = lower;
            if i >= 2 {
                alpha = if sign_change[0] != sign_change[1] {
                    V::T::one()
                } else if sign_change[0] {
                    half * alpha
                } else {
                    double * alpha
                };
            }
            i += 1;
        }
        // we are returning so make sure g0 is set for next iteration
        root_fn.call_inplace(y, t, g0);
        Ok(Some((t1, imax)))
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        error::DiffsolError, matrix::dense_nalgebra_serial::NalgebraMat, op::ParameterisedOp,
        ClosureNoJac, Context, NalgebraContext, NalgebraVec, RootFinder, Vector,
    };

    #[test]
    fn test_root() {
        type V = NalgebraVec<f64>;
        type M = NalgebraMat<f64>;
        let ctx = NalgebraContext::default();
        let interpolate_inplace = |t: f64, y: &mut V| -> Result<(), DiffsolError> {
            y[0] = t;
            Ok(())
        };
        let p = V::zeros(0, ctx);
        let root_fn = ClosureNoJac::<M, _>::new(
            |y: &[f64], _p: &[f64], _t: f64, g: &mut [f64]| {
                g[0] = y[0] - 0.4;
            },
            1,
            1,
            p.len(),
            ctx,
        );
        let root_fn = ParameterisedOp::new(&root_fn, &p);

        // check no root
        let root_finder = RootFinder::new(1, 1, ctx);
        root_finder.init(&root_fn, &Vector::from_vec(vec![0.0], ctx), 0.0);
        let root = root_finder.check_root(
            &interpolate_inplace,
            &root_fn,
            &Vector::from_vec(vec![0.3], ctx),
            0.3,
        );
        assert_eq!(root.unwrap(), None);

        // check root
        let root_finder = RootFinder::new(1, 1, ctx);
        root_finder.init(&root_fn, &Vector::from_vec(vec![0.0], ctx), 0.0);
        let root = root_finder.check_root(
            &interpolate_inplace,
            &root_fn,
            &Vector::from_vec(vec![1.3], ctx),
            1.3,
        );
        if let Some((root, _idx)) = root.unwrap() {
            assert!((root - 0.4).abs() < 1e-10);
        } else {
            unreachable!();
        }
    }

    #[test]
    fn roots_of_batches() {
        type V = NalgebraVec<f64>;
        type M = NalgebraMat<f64>;
        let ctx = NalgebraContext::default().clone_with_nbatch(2).unwrap();
        // `g = scale * (t - root)` with `(scale, root)` for each batch
        let check = |p: [f64; 4]| {
            let p = V::from_vec(p.to_vec(), ctx);
            let root_fn = ClosureNoJac::<M, _>::new(
                |_y: &[f64], p: &[f64], t: f64, g: &mut [f64]| g[0] = p[0] * (t - p[1]),
                1,
                1,
                2,
                ctx,
            );
            let root_fn = ParameterisedOp::new(&root_fn, &p);
            let y = V::zeros(1, ctx);
            let root_finder = RootFinder::new(1, 1, ctx);
            root_finder.init(&root_fn, &y, 0.0);
            root_finder.check_root(&|_, _: &mut V| Ok(()), &root_fn, &y, 1.0)
        };
        // the fractions of the batches differ by rounding
        for i in 1..100 {
            let root = f64::from(i) / 100.0;
            let (t, idx) = check([1.0, root, 3.0, root]).unwrap().unwrap();
            assert!((t - root).abs() < 1e-12);
            assert_eq!(idx, 0);
        }
        // the batches have roots in the same step, at different times
        for (root0, root1) in [(0.4, 0.7), (0.7, 0.4), (0.4, 0.4 + 1e-9), (0.4 + 1e-9, 0.4)] {
            let err = check([1.0, root0, 1.0, root1]).unwrap_err().to_string();
            assert!(err.contains("differ across batches"), "{err}");
        }
    }
}
