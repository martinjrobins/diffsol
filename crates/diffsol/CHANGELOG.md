# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.21.0](https://github.com/martinjrobins/diffsol/compare/diffsol-v0.20.3...diffsol-v0.21.0) - 2026-12-31

### Added

- *(diffsol)* diffsl cuda backend ([#540](https://github.com/martinjrobins/diffsol/pull/540))
- *(diffsol)* mid sample in checkpointing increases interpolation accuracy ([#539](https://github.com/martinjrobins/diffsol/pull/539))
- *(diffsol)* [**breaking**] refactor integration tests ([#536](https://github.com/martinjrobins/diffsol/pull/536))
- *(diffsol, diffsol-c)* solver descriptor traits OdeMethod ([#535](https://github.com/martinjrobins/diffsol/pull/535))
- *(diffsol)* [**breaking**] add linear solver type to OdeSolverMethod ([#533](https://github.com/martinjrobins/diffsol/pull/533))
- *(diffsol)* resets and stops for second-order discrete adjoint ([#532](https://github.com/martinjrobins/diffsol/pull/532))
- *(diffsol)* staged step_vjp with resets ([#531](https://github.com/martinjrobins/diffsol/pull/531))
- *(diffsol)* resets and stops for the first-order discrete adjoint  ([#529](https://github.com/martinjrobins/diffsol/pull/529))
- *(diffsol)* step_vjp2 ([#528](https://github.com/martinjrobins/diffsol/pull/528))
- *(diffsl-c)* hessian support for diffsl and callbacks ([#527](https://github.com/martinjrobins/diffsol/pull/527))
- staged hessian support, break up sens and adjoint resets into before/after stages ([#525](https://github.com/martinjrobins/diffsol/pull/525))
- *(diffsol)* hessian terminal root support ([#524](https://github.com/martinjrobins/diffsol/pull/524))
- *(diffsol)* support dae mass matrix for adjoint2 ([#522](https://github.com/martinjrobins/diffsol/pull/522))
- *(diffsol)* adjoint gradient with resets supports DAE mass matrix ([#521](https://github.com/martinjrobins/diffsol/pull/521))
- *(diffsol)* apply terminal root correction to gradients ([#519](https://github.com/martinjrobins/diffsol/pull/519))
- *(diffsol)* forward-over-adjoint hessians ([#518](https://github.com/martinjrobins/diffsol/pull/518))
- *(diffsol)* apply resets to sens2 equations ([#515](https://github.com/martinjrobins/diffsol/pull/515))
- *(diffsol)* add mixed time second order grads, reset and stop grads for diffsl ([#514](https://github.com/martinjrobins/diffsol/pull/514))
- *(diffsol)* forward-over-forward sensitivities ([#512](https://github.com/martinjrobins/diffsol/pull/512))
- *(diffsol)* diffsl equations impl second order gradient traits ([#511](https://github.com/martinjrobins/diffsol/pull/511))
- *(diffsol)* hessian traits for second order gradients ([#509](https://github.com/martinjrobins/diffsol/pull/509))
- *(diffsol)* generalise forward sensitivities to over a set of user-defined directions ([#506](https://github.com/martinjrobins/diffsol/pull/506))
- *(diffsol-c)* [**breaking**] add cuda backend ([#505](https://github.com/martinjrobins/diffsol/pull/505))
- *(diffsol)* set_consistent rejects a mass matrix with off-diagonal non-zeros for algebraic block ([#503](https://github.com/martinjrobins/diffsol/pull/503))
- *(diffsol)* [**breaking**] time partial now a provided method on the nonlinear op trait
- *(diffsol)* [**breaking**] consistantly set dy, ds, dg in IC and resets ([#498](https://github.com/martinjrobins/diffsol/pull/498))
- turn on undoc_unsafe_blocks, missing_safety_doc and mlt_unsafe_ops_per_block lints ([#497](https://github.com/martinjrobins/diffsol/pull/497))
- *(diffsol, diffsol-c)* validate tolerances each >= 0, either > 0, and finite ([#496](https://github.com/martinjrobins/diffsol/pull/496))
- add maximum adaptive timestep ([#442](https://github.com/martinjrobins/diffsol/pull/442))
- *(diffsol)* make BacktrackingLineSearch::line_search pub ([#494](https://github.com/martinjrobins/diffsol/pull/494))
- *(diffsol-la)* [**breaking**] un-deprecate cuda backend and align to cuda-oxide kernels ([#477](https://github.com/martinjrobins/diffsol/pull/477))

### Fixed

- *(diffsol)* misc solver fixes from integration test refactor ([#538](https://github.com/martinjrobins/diffsol/pull/538))
- hessian checker uses M::T instead of f64 ([#510](https://github.com/martinjrobins/diffsol/pull/510))
- *(diffsol-la)* [**breaking**] return on error on linear solver factorisation failure ([#483](https://github.com/martinjrobins/diffsol/pull/483))

### Other

- slim down cuda and intel mac ci ([#541](https://github.com/martinjrobins/diffsol/pull/541))
- *(diffsol)* update gradient benchmarks to include second order resets ([#534](https://github.com/martinjrobins/diffsol/pull/534))
- *(diffsol-la)* fuse gemv_cols for faer and nalgebra ([#517](https://github.com/martinjrobins/diffsol/pull/517))

## [0.20.3](https://github.com/martinjrobins/diffsol/compare/diffsol-v0.20.2...diffsol-v0.20.3) - 2026-12-01

### Fixed

- *(diffsol)* minor fixes ([#474](https://github.com/martinjrobins/diffsol/pull/474))

## [0.20.2](https://github.com/martinjrobins/diffsol/compare/diffsol-v0.20.1...diffsol-v0.20.2) - 2026-12-01

### Fixed

- *(diffsol)* adjoint, if dgdu_eval is empty and integrate_out is false give an error ([#472](https://github.com/martinjrobins/diffsol/pull/472))

## [0.20.1](https://github.com/martinjrobins/diffsol/compare/diffsol-v0.20.0...diffsol-v0.20.1) - 2026-11-24

### Added

- *(docs)* add release-plz workflow to update readme version ([#465](https://github.com/martinjrobins/diffsol/pull/465))

### Other

- *(diffsol)* reduce duplicated code ([#457](https://github.com/martinjrobins/diffsol/pull/457))
- *(diffsol)* reverse-mode AD ([#455](https://github.com/martinjrobins/diffsol/pull/455))
- *(README)* update diffsol version number

## [0.20.0](https://github.com/martinjrobins/diffsol/compare/diffsol-v0.19.0...diffsol-v0.20.0) - 2026-11-12

### Added

- *(diffsol-c)* [**breaking**] expose vjp from diffsol ([#452](https://github.com/martinjrobins/diffsol/pull/452))
- *(diffsol)* fixed time step ([#444](https://github.com/martinjrobins/diffsol/pull/444))

## [0.19.0](https://github.com/martinjrobins/diffsol/compare/diffsol-v0.18.0...diffsol-v0.19.0) - 2026-11-07

### Added

- *(diffsol-c)* add callback equations ([#443](https://github.com/martinjrobins/diffsol/pull/443))
- *(diffsol)* [**breaking**] add max_number_timesteps option ([#434](https://github.com/martinjrobins/diffsol/pull/434))
- *(diffsol)* add interpolate_vjp ([#425](https://github.com/martinjrobins/diffsol/pull/425))
- *(diffsol)* [**breaking**] improve step_vjp accuracy, add benchmarks ([#422](https://github.com/martinjrobins/diffsol/pull/422))

### Fixed

- *(diffsol)* scale adjoint atol by the magnitude of the loss function ([#439](https://github.com/martinjrobins/diffsol/pull/439))
- *(diffsol)* on tstop or root, do jacobian checks on next step instead ([#438](https://github.com/martinjrobins/diffsol/pull/438))
- *(diffsol)* propogate nans across batches so solver fails ([#436](https://github.com/martinjrobins/diffsol/pull/436))
- *(diffsol, bdf)* if tstop within 2h, split into two balanced steps ([#430](https://github.com/martinjrobins/diffsol/pull/430))
- default min_timestep to the scalar's epsilon ([#402](https://github.com/martinjrobins/diffsol/pull/402))
- count nonlinear solver failures per step and lower the default limit to 10 ([#397](https://github.com/martinjrobins/diffsol/pull/397))

### Other

- *(diffsol-la)* native impls of ger_cols, speed-ups on faer and nalgebra fill ([#429](https://github.com/martinjrobins/diffsol/pull/429))
- *(diffsol)* consolidate batched/non-batched test_models ([#426](https://github.com/martinjrobins/diffsol/pull/426))

## [0.18.0](https://github.com/martinjrobins/diffsol/compare/diffsol-v0.17.1...diffsol-v0.18.0) - 2026-10-20

### Added

- *(diffsol)* [**breaking**] vjp for runge-kutta ([#413](https://github.com/martinjrobins/diffsol/pull/413))
- *(diffsol)* vjp and jvp of step for OdeSolverMethods ([#409](https://github.com/martinjrobins/diffsol/pull/409))
- *(diffsol-la)* add transposed linear solve ([#406](https://github.com/martinjrobins/diffsol/pull/406))
- *(diffsol-la)* support f32 for cuda-oxide, deprecate C cuda feature ([#387](https://github.com/martinjrobins/diffsol/pull/387))
- *(diffsol-la)* make cuda-oxide containers generic on ScalarCuda ([#386](https://github.com/martinjrobins/diffsol/pull/386))
- *(diffsol-la)* generic cuda-oxide kernels ([#381](https://github.com/martinjrobins/diffsol/pull/381))

### Fixed

- *(ic)* re-evaluate the ic jacobian at the current iterate ([#392](https://github.com/martinjrobins/diffsol/pull/392))

### Other

- *(diffsol-la)* [**breaking**] remove old nalgebra LU solver keeping only non-allocating LU ([#417](https://github.com/martinjrobins/diffsol/pull/417))
- *(readme)* add closure example ([#388](https://github.com/martinjrobins/diffsol/pull/388))
- *(contributing)* add LLM summary to readme

## [0.17.1](https://github.com/martinjrobins/diffsol/compare/diffsol-v0.17.0...diffsol-v0.17.1) - 2026-09-28

### Added

- *(docs.rs)* remove llvm feature on docs build to fix OOM ([#379](https://github.com/martinjrobins/diffsol/pull/379))

## [0.17.0](https://github.com/martinjrobins/diffsol/compare/diffsol-v0.16.2...diffsol-v0.17.0) - 2026-09-21

### Added

- *(diffsol-la)* [**breaking**] for_each_batch, for_each_elem + device/host variants ([#375](https://github.com/martinjrobins/diffsol/pull/375))
- *(diffsol-la)* new cuda-oxide LA backend ([#374](https://github.com/martinjrobins/diffsol/pull/374))
- *(diffsol)* [**breaking**] sensitivity/adjoints calculated by batching ([#373](https://github.com/martinjrobins/diffsol/pull/373))
- *(diffsol-la)* [**breaking**] allow grouped batching B -> C * B, owned side has priority, then lhs ([#370](https://github.com/martinjrobins/diffsol/pull/370))
- *(diffsol)* [**breaking**] refactor Tableau and Bdf to use new SmallVec and SmallMat ([#369](https://github.com/martinjrobins/diffsol/pull/369))
- *(diffsol-la)* add batching for cpu backends ([#361](https://github.com/martinjrobins/diffsol/pull/361))

### Fixed

- use black_blox to prevent benchmark over-optimisation ([#359](https://github.com/martinjrobins/diffsol/pull/359))

### Other

- examples for cpu + gpu parallel ensembles, example for batching and book sections ([#377](https://github.com/martinjrobins/diffsol/pull/377))
- remove unused colog
- *(diffsol-la)* use native faer matmul for sparse gemv ([#367](https://github.com/martinjrobins/diffsol/pull/367))
- *(diffsol)* add a fast pow for common exponents in pi controller ([#365](https://github.com/martinjrobins/diffsol/pull/365))
- *(diffsol-la)* non-allocating nalgebra lu solver ([#364](https://github.com/martinjrobins/diffsol/pull/364))
- *(diffsol-la)* use new rustc algebraic floating point ops for reductions (feature gated for now) ([#363](https://github.com/martinjrobins/diffsol/pull/363))
- *(diffsol-la)* replace column_axpy kernel with fused backwards_diff_update ([#362](https://github.com/martinjrobins/diffsol/pull/362))

## [0.16.2](https://github.com/martinjrobins/diffsol/compare/diffsol-v0.16.1...diffsol-v0.16.2) - 2026-08-18

### Added

- autodiff closures and examples ([#302](https://github.com/martinjrobins/diffsol/pull/302))
- add discrete event performance example and book section ([#338](https://github.com/martinjrobins/diffsol/pull/338))

### Fixed

- use parameter-scaled sens_atol for forward sensitivity ([#339](https://github.com/martinjrobins/diffsol/pull/339))
- consistent capitalisation of diffsol ([#336](https://github.com/martinjrobins/diffsol/pull/336))

### Other

- bdf uses LS param instead of NLS, always uses NewtonNonlinearSolver ([#332](https://github.com/martinjrobins/diffsol/pull/332))
