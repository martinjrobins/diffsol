//! C callbacks from one Rust function for each part of a model, for tests. The callbacks calculate
//! all the first and second derivatives of the function with hyper-dual numbers, so the
//! derivatives need no formulas.

use std::ffi::c_void;
use std::ops::{Add, Mul, Neg, Sub};

use diffsol_c::ode_callbacks::for_each_batch;
use diffsol_c::scalar_type::Scalar;
use diffsol_c::tensor::{TensorView, TensorViewMut};
use diffsol_c::OdeCallbacksDesc;

/// `v + a e1 + b e2 + ab e1 e2`, with `e1^2 = e2^2 = 0`. For an input with the directions `a` and
/// `b`, a function has its directional derivatives in `a` and `b`, and its second derivative along
/// the two directions in `ab`.
#[derive(Clone, Copy, Default)]
pub struct Dual {
    v: f64,
    a: f64,
    b: f64,
    ab: f64,
}

impl From<f64> for Dual {
    fn from(v: f64) -> Self {
        Self {
            v,
            ..Default::default()
        }
    }
}

impl Add for Dual {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            a: self.a + o.a,
            b: self.b + o.b,
            ab: self.ab + o.ab,
        }
    }
}

impl Mul for Dual {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            a: self.v * o.a + self.a * o.v,
            b: self.v * o.b + self.b * o.v,
            ab: self.v * o.ab + self.a * o.b + self.b * o.a + self.ab * o.v,
        }
    }
}

impl Neg for Dual {
    type Output = Self;
    fn neg(self) -> Self {
        self * Dual::from(-1.0)
    }
}

impl Sub for Dual {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        self + -o
    }
}

impl Mul<Dual> for f64 {
    type Output = Dual;
    fn mul(self, o: Dual) -> Dual {
        Dual::from(self) * o
    }
}

/// One function `F(x, p, t)` of a model. For the initial state, `x` is empty.
pub trait Function {
    fn eval(x: &[Dual], p: &[Dual], t: f64) -> Vec<Dual>;
}

/// The scalar types of the callbacks, `f32` and `f64`.
pub trait Real: Scalar + Into<f64> {}

impl<T: Scalar + Into<f64>> Real for T {}

type View<'a> = *const TensorView<'a>;
type ViewMut<'a> = *mut TensorViewMut<'a>;

/// The values `v`, with the directions `a` and `b` (zero if they are empty).
fn duals<T: Real>(v: &[T], a: &[T], b: &[T]) -> Vec<Dual> {
    let get = |d: &[T], i: usize| d.get(i).map_or(0.0, |&d| d.into());
    (0..v.len())
        .map(|i| Dual {
            v: get(v, i),
            a: get(a, i),
            b: get(b, i),
            ab: 0.0,
        })
        .collect()
}

fn write<T: Real>(y: &mut [T], values: impl ExactSizeIterator<Item = f64>) {
    assert_eq!(y.len(), values.len());
    for (y, value) in y.iter_mut().zip(values) {
        *y = T::from_f64(value).unwrap();
    }
}

/// `y_i = -sum_j w_j d(f_j)`, where `d(f_j)` is `part` of the function along the unit direction
/// `i` in `a` of the first argument of `eval`.
fn write_adjoint<T: Real>(
    y: &mut [T],
    w: &[T],
    mut inputs: Vec<Dual>,
    eval: impl Fn(&[Dual]) -> Vec<Dual>,
    part: impl Fn(&Dual) -> f64,
) {
    assert_eq!(y.len(), inputs.len());
    for (i, y) in y.iter_mut().enumerate() {
        inputs[i].a = 1.0;
        let f = eval(&inputs);
        inputs[i].a = 0.0;
        assert_eq!(f.len(), w.len());
        let sum: f64 = f
            .iter()
            .zip(w)
            .map(|(f, w)| part(f) * Into::<f64>::into(*w))
            .sum();
        *y = T::from_f64(-sum).unwrap();
    }
}

pub unsafe extern "C" fn call<F: Function, T: Real>(
    x: View<'_>,
    p: View<'_>,
    t: T,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    let t: f64 = t.into();
    unsafe {
        for_each_batch([x, p], y, |[x, p]: [&[T]; 2], y, _| {
            let f = F::eval(&duals(x, &[], &[]), &duals(p, &[], &[]), t);
            write(y, f.iter().map(|f| f.v));
        })
    };
    0
}

pub unsafe extern "C" fn jac<F: Function, T: Real>(
    x: View<'_>,
    p: View<'_>,
    t: T,
    v: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    let t: f64 = t.into();
    unsafe {
        for_each_batch([x, p, v], y, |[x, p, v]: [&[T]; 3], y, _| {
            assert_eq!(v.len(), x.len());
            let f = F::eval(&duals(x, v, &[]), &duals(p, &[], &[]), t);
            write(y, f.iter().map(|f| f.a));
        })
    };
    0
}

pub unsafe extern "C" fn sens<F: Function, T: Real>(
    x: View<'_>,
    p: View<'_>,
    t: T,
    v: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    let t: f64 = t.into();
    unsafe {
        for_each_batch([x, p, v], y, |[x, p, v]: [&[T]; 3], y, _| {
            assert_eq!(v.len(), p.len());
            let f = F::eval(&duals(x, &[], &[]), &duals(p, v, &[]), t);
            write(y, f.iter().map(|f| f.a));
        })
    };
    0
}

pub unsafe extern "C" fn adjoint<F: Function, T: Real>(
    x: View<'_>,
    p: View<'_>,
    t: T,
    w: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    let t: f64 = t.into();
    unsafe {
        for_each_batch([x, p, w], y, |[x, p, w]: [&[T]; 3], y, _| {
            let (x, p) = (duals(x, &[], &[]), duals(p, &[], &[]));
            write_adjoint(y, w, x, |x| F::eval(x, &p, t), |f| f.a);
        })
    };
    0
}

pub unsafe extern "C" fn sens_adjoint<F: Function, T: Real>(
    x: View<'_>,
    p: View<'_>,
    t: T,
    w: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    let t: f64 = t.into();
    unsafe {
        for_each_batch([x, p, w], y, |[x, p, w]: [&[T]; 3], y, _| {
            let (x, p) = (duals(x, &[], &[]), duals(p, &[], &[]));
            write_adjoint(y, w, p, |p| F::eval(&x, p, t), |f| f.a);
        })
    };
    0
}

pub unsafe extern "C" fn hess<F: Function, T: Real>(
    x: View<'_>,
    p: View<'_>,
    t: T,
    u1: View<'_>,
    v1: View<'_>,
    u2: View<'_>,
    v2: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    let t: f64 = t.into();
    unsafe {
        for_each_batch([x, p, u1, v1, u2, v2], y, |inputs: [&[T]; 6], y, _| {
            let [x, p, u1, v1, u2, v2] = inputs;
            assert_eq!([u1.len(), u2.len()], [x.len(); 2]);
            assert_eq!([v1.len(), v2.len()], [p.len(); 2]);
            let f = F::eval(&duals(x, u1, u2), &duals(p, v1, v2), t);
            write(y, f.iter().map(|f| f.ab));
        })
    };
    0
}

pub unsafe extern "C" fn hess_adjoint<F: Function, T: Real>(
    x: View<'_>,
    p: View<'_>,
    t: T,
    w: View<'_>,
    u: View<'_>,
    v: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    let t: f64 = t.into();
    unsafe {
        for_each_batch([x, p, w, u, v], y, |[x, p, w, u, v]: [&[T]; 5], y, _| {
            assert_eq!([u.len(), v.len()], [x.len(), p.len()]);
            let (x, p) = (duals(x, &[], u), duals(p, &[], v));
            write_adjoint(y, w, x, |x| F::eval(x, &p, t), |f| f.ab);
        })
    };
    0
}

pub unsafe extern "C" fn sens_hess_adjoint<F: Function, T: Real>(
    x: View<'_>,
    p: View<'_>,
    t: T,
    w: View<'_>,
    u: View<'_>,
    v: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    let t: f64 = t.into();
    unsafe {
        for_each_batch([x, p, w, u, v], y, |[x, p, w, u, v]: [&[T]; 5], y, _| {
            assert_eq!([u.len(), v.len()], [x.len(), p.len()]);
            let (x, p) = (duals(x, &[], u), duals(p, &[], v));
            write_adjoint(y, w, p, |p| F::eval(&x, p, t), |f| f.ab);
        })
    };
    0
}

pub unsafe extern "C" fn init<F: Function, T: Real>(
    p: View<'_>,
    t: T,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    let t: f64 = t.into();
    unsafe {
        for_each_batch([p], y, |[p]: [&[T]; 1], y, _| {
            let f = F::eval(&[], &duals(p, &[], &[]), t);
            write(y, f.iter().map(|f| f.v));
        })
    };
    0
}

pub unsafe extern "C" fn init_sens<F: Function, T: Real>(
    p: View<'_>,
    t: T,
    v: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    let t: f64 = t.into();
    unsafe {
        for_each_batch([p, v], y, |[p, v]: [&[T]; 2], y, _| {
            let f = F::eval(&[], &duals(p, v, &[]), t);
            write(y, f.iter().map(|f| f.a));
        })
    };
    0
}

pub unsafe extern "C" fn init_sens_adjoint<F: Function, T: Real>(
    p: View<'_>,
    t: T,
    w: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    let t: f64 = t.into();
    unsafe {
        for_each_batch([p, w], y, |[p, w]: [&[T]; 2], y, _| {
            write_adjoint(y, w, duals(p, &[], &[]), |p| F::eval(&[], p, t), |f| f.a);
        })
    };
    0
}

pub unsafe extern "C" fn init_hess<F: Function, T: Real>(
    p: View<'_>,
    t: T,
    v1: View<'_>,
    v2: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    let t: f64 = t.into();
    unsafe {
        for_each_batch([p, v1, v2], y, |[p, v1, v2]: [&[T]; 3], y, _| {
            assert_eq!([v1.len(), v2.len()], [p.len(); 2]);
            let f = F::eval(&[], &duals(p, v1, v2), t);
            write(y, f.iter().map(|f| f.ab));
        })
    };
    0
}

pub unsafe extern "C" fn init_sens_hess_adjoint<F: Function, T: Real>(
    p: View<'_>,
    t: T,
    w: View<'_>,
    v: View<'_>,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    let t: f64 = t.into();
    unsafe {
        for_each_batch([p, w, v], y, |[p, w, v]: [&[T]; 3], y, _| {
            assert_eq!(v.len(), p.len());
            write_adjoint(y, w, duals(p, &[], v), |p| F::eval(&[], p, t), |f| f.ab);
        })
    };
    0
}

/// The equations with the functions `Rhs` and `Init`, and all their derivatives.
pub fn desc<Rhs: Function, Init: Function, T: Real>(
    nstates: usize,
    nparams: usize,
) -> OdeCallbacksDesc<T> {
    let mut d = OdeCallbacksDesc::new(nstates, nparams, call::<Rhs, T>, init::<Init, T>);
    d.rhs_jac = Some(jac::<Rhs, T>);
    d.rhs_sens = Some(sens::<Rhs, T>);
    d.rhs_adjoint = Some(adjoint::<Rhs, T>);
    d.rhs_sens_adjoint = Some(sens_adjoint::<Rhs, T>);
    d.rhs_hess = Some(hess::<Rhs, T>);
    d.rhs_hess_adjoint = Some(hess_adjoint::<Rhs, T>);
    d.rhs_sens_hess_adjoint = Some(sens_hess_adjoint::<Rhs, T>);
    d.init_sens = Some(init_sens::<Init, T>);
    d.init_sens_adjoint = Some(init_sens_adjoint::<Init, T>);
    d.init_hess = Some(init_hess::<Init, T>);
    d.init_sens_hess_adjoint = Some(init_sens_hess_adjoint::<Init, T>);
    d
}

/// Define a function that sets a part of the equations and all its derivatives.
macro_rules! set_function {
    ($name:ident, $f:ident) => {
        paste::paste! {
        pub fn $name<F: Function, T: Real>(d: &mut OdeCallbacksDesc<T>) {
            d.$f = Some(call::<F, T>);
            d.[<$f _jac>] = Some(jac::<F, T>);
            d.[<$f _sens>] = Some(sens::<F, T>);
            d.[<$f _adjoint>] = Some(adjoint::<F, T>);
            d.[<$f _sens_adjoint>] = Some(sens_adjoint::<F, T>);
            d.[<$f _hess>] = Some(hess::<F, T>);
            d.[<$f _hess_adjoint>] = Some(hess_adjoint::<F, T>);
            d.[<$f _sens_hess_adjoint>] = Some(sens_hess_adjoint::<F, T>);
        }
        }
    };
}

set_function!(set_out, out);
set_function!(set_root, root);
set_function!(set_reset, reset);

/// The mass matrix `diag(2, 0)` and its transpose.
unsafe extern "C" fn dae_mass<T: Real>(
    v: View<'_>,
    _: View<'_>,
    _: T,
    beta: T,
    y: ViewMut<'_>,
    _: *mut c_void,
) -> i32 {
    unsafe {
        for_each_batch([v], y, |[v]: [&[T]; 1], y, _| {
            y[0] = v[0] + v[0] + beta * y[0];
            y[1] = beta * y[1];
        })
    };
    0
}

/// Make the second state algebraic.
pub fn set_dae_mass<T: Real>(d: &mut OdeCallbacksDesc<T>) {
    d.mass = Some(dae_mass::<T>);
    d.mass_adjoint = Some(dae_mass::<T>);
}
