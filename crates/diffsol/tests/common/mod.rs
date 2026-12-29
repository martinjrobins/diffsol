//! Shared parts of the solver tests. The test models are in
//! [diffsol::ode_equations::test_models].

// each test file uses only some of these
#![allow(dead_code, unused_imports, unused_macros)]

pub mod check;
pub mod drive;
pub mod loss;
pub mod matrix;
pub mod problems;
mod reference;
pub mod stats;

pub use check::*;
pub use drive::*;
pub use loss::*;
pub use matrix::*;
pub use problems::*;
pub use reference::*;
pub use stats::*;
