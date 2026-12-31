# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.0](https://github.com/martinjrobins/diffsol/compare/diffsol-c-v0.10.2...diffsol-c-v0.11.0) - 2026-12-31

### Added

- *(diffsol)* diffsl cuda backend ([#540](https://github.com/martinjrobins/diffsol/pull/540))
- *(diffsol, diffsol-c)* solver descriptor traits OdeMethod ([#535](https://github.com/martinjrobins/diffsol/pull/535))
- *(diffsol)* [**breaking**] add linear solver type to OdeSolverMethod ([#533](https://github.com/martinjrobins/diffsol/pull/533))
- *(diffsol)* resets and stops for second-order discrete adjoint ([#532](https://github.com/martinjrobins/diffsol/pull/532))
- *(diffsol)* staged step_vjp with resets ([#531](https://github.com/martinjrobins/diffsol/pull/531))
- *(diffsol)* resets and stops for the first-order discrete adjoint  ([#529](https://github.com/martinjrobins/diffsol/pull/529))
- *(diffsl-c)* hessian support for diffsl and callbacks ([#527](https://github.com/martinjrobins/diffsol/pull/527))
- staged hessian support, break up sens and adjoint resets into before/after stages ([#525](https://github.com/martinjrobins/diffsol/pull/525))
- *(diffsol)* apply terminal root correction to gradients ([#519](https://github.com/martinjrobins/diffsol/pull/519))
- *(diffsol)* forward-over-adjoint hessians ([#518](https://github.com/martinjrobins/diffsol/pull/518))
- *(diffsol-c)* expose fwd sens seed feature ([#508](https://github.com/martinjrobins/diffsol/pull/508))
- *(diffsol-c)* [**breaking**] add cuda backend ([#505](https://github.com/martinjrobins/diffsol/pull/505))
- *(diffsol)* [**breaking**] consistantly set dy, ds, dg in IC and resets ([#498](https://github.com/martinjrobins/diffsol/pull/498))
- turn on undoc_unsafe_blocks, missing_safety_doc and mlt_unsafe_ops_per_block lints ([#497](https://github.com/martinjrobins/diffsol/pull/497))
- *(diffsol, diffsol-c)* validate tolerances each >= 0, either > 0, and finite ([#496](https://github.com/martinjrobins/diffsol/pull/496))
- *(diffsol-c, diffsol-la)* run weekly miri UB test ([#489](https://github.com/martinjrobins/diffsol/pull/489))

### Other

- slim down cuda and intel mac ci ([#541](https://github.com/martinjrobins/diffsol/pull/541))

## [0.10.2](https://github.com/martinjrobins/diffsol/compare/diffsol-c-v0.10.1...diffsol-c-v0.10.2) - 2026-12-01

### Added

- *(diffsol-c)* Tensor and views Send and Sync ([#475](https://github.com/martinjrobins/diffsol/pull/475))

## [0.10.1](https://github.com/martinjrobins/diffsol/compare/diffsol-c-v0.10.0...diffsol-c-v0.10.1) - 2026-12-01

### Added

- *(diffsol-c)* serialise SolutionWrapper same as memory layout, no copy ([#471](https://github.com/martinjrobins/diffsol/pull/471))

## [0.10.0](https://github.com/martinjrobins/diffsol/compare/diffsol-c-v0.9.0...diffsol-c-v0.10.0) - 2026-11-24

### Added

- *(diffsol-c)* add include dir for use as a Cargo dependency ([#468](https://github.com/martinjrobins/diffsol/pull/468))
- *(diffsol-c)* expose the maximum number of timesteps ([#460](https://github.com/martinjrobins/diffsol/pull/460))

### Other

- *(diffsol-c)* speed up creation of TensorViews from diffsol Vectors ([#453](https://github.com/martinjrobins/diffsol/pull/453))

## [0.9.0](https://github.com/martinjrobins/diffsol/compare/diffsol-c-v0.8.0...diffsol-c-v0.9.0) - 2026-11-12

### Added

- *(diffsol-c)* [**breaking**] expose vjp from diffsol ([#452](https://github.com/martinjrobins/diffsol/pull/452))
- *(diffsol-c)* [**breaking**] ode callbacks use TensorView, TensorViewMut and operate over all lanes ([#448](https://github.com/martinjrobins/diffsol/pull/448))
- *(diffsol-c)* [**breaking**] HostArray -> Tensor, and add TensorView ([#447](https://github.com/martinjrobins/diffsol/pull/447))
- *(diffsol-c)* [**breaking**] expose batching ([#446](https://github.com/martinjrobins/diffsol/pull/446))

### Fixed

- *(diffsol-c)* mem leak in test ([#450](https://github.com/martinjrobins/diffsol/pull/450))

## [0.8.0](https://github.com/martinjrobins/diffsol/compare/diffsol-c-v0.7.0...diffsol-c-v0.8.0) - 2026-11-07

### Added

- *(diffsol-c)* add callback equations ([#443](https://github.com/martinjrobins/diffsol/pull/443))
- *(diffsol-c)* expose nonlinear solver failure limit ([#420](https://github.com/martinjrobins/diffsol/pull/420))

### Fixed

- default to batch 0 in sens_atol ([#433](https://github.com/martinjrobins/diffsol/pull/433))

## [0.7.0](https://github.com/martinjrobins/diffsol/compare/diffsol-c-v0.6.1...diffsol-c-v0.7.0) - 2026-10-20

### Added

- *(diffsol)* vjp and jvp of step for OdeSolverMethods ([#409](https://github.com/martinjrobins/diffsol/pull/409))
- *(diffsol-la)* support f32 for cuda-oxide, deprecate C cuda feature ([#387](https://github.com/martinjrobins/diffsol/pull/387))

## [0.6.1](https://github.com/martinjrobins/diffsol/compare/diffsol-c-v0.6.0...diffsol-c-v0.6.1) - 2026-09-28

### Other

- updated the following local packages: diffsol

## [0.6.0](https://github.com/martinjrobins/diffsol/compare/diffsol-c-v0.5.2...diffsol-c-v0.6.0) - 2026-09-21

### Added

- *(diffsol)* [**breaking**] sensitivity/adjoints calculated by batching ([#373](https://github.com/martinjrobins/diffsol/pull/373))

## [0.5.2](https://github.com/martinjrobins/diffsol/compare/diffsol-c-v0.5.1...diffsol-c-v0.5.2) - 2026-08-18

### Added

- autodiff closures and examples ([#302](https://github.com/martinjrobins/diffsol/pull/302))

### Fixed

- use parameter-scaled sens_atol for forward sensitivity ([#339](https://github.com/martinjrobins/diffsol/pull/339))
- consistent capitalisation of diffsol ([#336](https://github.com/martinjrobins/diffsol/pull/336))

### Other

- builder and tolerances sections ([#346](https://github.com/martinjrobins/diffsol/pull/346))
- bdf uses LS param instead of NLS, always uses NewtonNonlinearSolver ([#332](https://github.com/martinjrobins/diffsol/pull/332))
