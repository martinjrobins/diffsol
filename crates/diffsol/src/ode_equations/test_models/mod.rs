pub mod ad_test_model;
pub mod dydt_y2;
pub mod exponential_decay;
pub mod exponential_decay_with_algebraic;
pub mod foodweb;
pub mod gaussian_decay;
pub mod heat1d;
pub mod heat2d;
#[cfg(test)]
pub(crate) mod hessian_check;
pub mod hessian_models;
pub mod logistic;
#[cfg(feature = "cuda")]
pub mod logistic_cuda;
pub mod nonlinear_algebraic;
pub mod nonlinear_failure;
pub mod robertson;
pub mod robertson_ode;
