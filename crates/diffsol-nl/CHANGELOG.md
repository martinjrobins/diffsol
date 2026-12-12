# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0](https://github.com/martinjrobins/diffsol/compare/diffsol-nl-v0.4.0...diffsol-nl-v0.5.0) - 2026-12-12

### Added

- turn on undoc_unsafe_blocks, missing_safety_doc and mlt_unsafe_ops_per_block lints ([#497](https://github.com/martinjrobins/diffsol/pull/497))

### Fixed

- *(diffsol-la)* [**breaking**] return on error on linear solver factorisation failure ([#483](https://github.com/martinjrobins/diffsol/pull/483))

## [0.4.0](https://github.com/martinjrobins/diffsol/compare/diffsol-nl-v0.3.0...diffsol-nl-v0.4.0) - 2026-11-07

### Added

- *(diffsol)* [**breaking**] improve step_vjp accuracy, add benchmarks ([#422](https://github.com/martinjrobins/diffsol/pull/422))

### Fixed

- *(diffsol)* scale adjoint atol by the magnitude of the loss function ([#439](https://github.com/martinjrobins/diffsol/pull/439))

## [0.3.0](https://github.com/martinjrobins/diffsol/compare/diffsol-nl-v0.2.0...diffsol-nl-v0.3.0) - 2026-10-20

### Added

- *(diffsol)* vjp and jvp of step for OdeSolverMethods ([#409](https://github.com/martinjrobins/diffsol/pull/409))

## [0.2.0](https://github.com/martinjrobins/diffsol/compare/diffsol-nl-v0.1.1...diffsol-nl-v0.2.0) - 2026-09-21

### Added

- *(diffsol-la)* [**breaking**] for_each_batch, for_each_elem + device/host variants ([#375](https://github.com/martinjrobins/diffsol/pull/375))
- *(diffsol-la)* new cuda-oxide LA backend ([#374](https://github.com/martinjrobins/diffsol/pull/374))
- *(diffsol)* [**breaking**] sensitivity/adjoints calculated by batching ([#373](https://github.com/martinjrobins/diffsol/pull/373))

### Other

- *(diffsol-na)* add fast pow path for newton convergence ([#366](https://github.com/martinjrobins/diffsol/pull/366))

## [0.1.1](https://github.com/martinjrobins/diffsol/compare/diffsol-nl-v0.1.0...diffsol-nl-v0.1.1) - 2026-08-18

### Other

- updated the following local packages: diffsol-la
