//! The GPU CI job runs the tests with `cuda` in their path (.github/workflows/cuda.yml).
#![cfg(feature = "cuda")]

#[path = "../common/mod.rs"]
mod common;
mod logistic_cuda;
