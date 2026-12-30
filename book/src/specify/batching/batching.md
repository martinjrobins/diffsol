# Batching

All the matrix and vector traits in diffsol are implemented using batching, similar to the batching that you might be used to in several machine learning frameworks. This allows diffsol to solve `nbatch` ODEs in lockstep, which is particularly useful for solving many ODEs in parallel on the GPU.

This section covers configuring batches with `OdeBuilder` and working with batched vectors.

[DiffSL](../diffsl/diffsl.md) models also support batching. Give the builder a context with `nbatch` lanes and the parameters of all the lanes, one lane after the other. The matrix type selects where the model runs:

- With `CudaMat` (the `cuda` feature) and the `LlvmModule` backend, the model is compiled for the GPU, and all the lanes run in one kernel launch.
- With the other matrix types, the model runs on the CPU. With more than one thread (`DiffSlCompileOptions::nthreads`), the lanes run in parallel.

All the lanes must stop at the same times. The solver returns an error if the `stop` tensor (or the root function) has its roots at different times in two lanes, for example because it depends on the state. The `reset` tensor can be different in each lane.
