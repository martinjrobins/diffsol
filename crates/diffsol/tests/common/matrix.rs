//! The test matrix: each check on each solver and each linear algebra backend.

/// The solver method `$solver` with the linear solver `$ls`.
macro_rules! method {
    (bdf, $ls:ty) => {
        diffsol::BdfMethod::<$ls>::new()
    };
    (tr_bdf2, $ls:ty) => {
        diffsol::SdirkMethod::<$ls, _>::tr_bdf2()
    };
    (esdirk34, $ls:ty) => {
        diffsol::SdirkMethod::<$ls, _>::esdirk34()
    };
    (tsit45, $ls:ty) => {
        diffsol::ExplicitRkMethod::tsit45()
    };
}
pub(crate) use method;

/// Makes one test for each check and each solver of a group, for example
/// `nalgebra::bdf::stops_on_root`. A test must not have the name of a function that its arguments
/// use, because it hides that function.
///
/// ```ignore
/// solver_tests! {
///     // module name, matrix type, linear solver type, solvers
///     mod nalgebra<NalgebraMat<f64>, NalgebraLU<f64>> for [bdf, tsit45] {
///         // calls `check_stops_on_root(&method, problem)`; `M` is the matrix type
///         stops_on_root: check_stops_on_root(exponential_decay_problem_with_root::<M>(true));
///     }
/// }
/// ```
macro_rules! solver_tests {
    ($(
        $(#[$meta:meta])*
        mod $group:ident<$m:ty, $ls:ty> for $solvers:tt $tests:tt
    )*) => {$(
        $(#[$meta])*
        #[allow(unused_imports, dead_code)]
        mod $group {
            use super::*;
            type M = $m;
            type LS = $ls;
            solver_tests!(@solvers $solvers $tests);
        }
    )*};
    (@solvers [$($solver:ident),+] $tests:tt) => {
        $(solver_tests!(@tests $solver $tests);)+
    };
    (@tests $solver:ident {$(
        $(#[$meta:meta])*
        $name:ident: $($check:ident)::+($($arg:expr),* $(,)?);
    )*}) => {
        mod $solver {
            use super::*;
            $(
                $(#[$meta])*
                #[test]
                fn $name() {
                    let _scope = SolverScope::new(stringify!($solver));
                    let _ = $($check)::+(&method!($solver, LS), $($arg),*);
                }
            )*
        }
    };
}
pub(crate) use solver_tests;
