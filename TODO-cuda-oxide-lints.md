# TODO: unsafe lints for the cuda-oxide and cuda code (issue #491)

Do these steps on a machine that has a GPU, the CUDA toolkit and the cuda-oxide toolchain.
Delete this file before you merge the branch.

## Background

This branch adds these lints to `[workspace.lints]` in the root `Cargo.toml`:

- `unsafe_op_in_unsafe_fn`
- `clippy::undocumented_unsafe_blocks`
- `clippy::missing_safety_doc`
- `clippy::multiple_unsafe_ops_per_block`

CI runs clippy with `-D warnings`, so each warning is an error. The `cuda-oxide-compile` job in
`.github/workflows/rust.yml` runs:

```sh
cargo +${OXIDE_NIGHTLY} clippy --workspace --features cuda-oxide --all-targets -- -D warnings -A unused-imports
```

The cuda-oxide code cannot compile on the development machine (`cuda-bindings` needs the CUDA
headers). Thus the cuda-oxide code was checked only by reading it, and
`crates/diffsol-la/src/cuda_oxide_kernels.rs` was not changed. That job will probably fail.

## 1. Set up

Follow the `cuda-oxide-compile` job in `.github/workflows/rust.yml`:

1. Install the pinned nightly (`OXIDE_NIGHTLY`), with `rust-src,rustc-dev,llvm-tools,clippy`.
2. Enable the git dependencies:
   ```sh
   sed -i -e '/^cuda-oxide = /d' -e 's/^#oxide# //' crates/diffsol-la/Cargo.toml
   ```
   Do not commit this change to `crates/diffsol-la/Cargo.toml`.
3. Install `cargo-oxide`, and build the codegen backend. Set `CUDA_OXIDE_BACKEND`, `LIBRARY_PATH`
   and `LD_LIBRARY_PATH` as the job does.

## 2. Run clippy and get the list of warnings

```sh
RUSTFLAGS="-Znext-solver=coherence" \
  cargo +${OXIDE_NIGHTLY} clippy --workspace --features cuda-oxide --all-targets -- -D warnings -A unused-imports
```

(The job sets `RUSTFLAGS=-Znext-solver=coherence`. Use the same value.)

## 3. Fix `crates/diffsol-la/src/cuda_oxide_kernels.rs`

The file has about 40 `unsafe` blocks. They all have a SAFETY comment, but the lints will find
these problems:

### 3.1 SAFETY comment in a location that clippy does not find

Clippy finds a SAFETY comment only on the lines directly above the `unsafe` block, or directly
above the statement that starts on the same line as the block.

- **Line ~1542**: `unsafe { *swarp.add(lane) }` is in the `if` arm of `let slot = if ... {`.
  The comment is above the `let`. Move the comment into the `if` arm, directly above `unsafe`.
- **Line ~1624**: rustfmt put `core::array::from_fn(|k| unsafe { ... })` on the line after
  `let o =`. Put the comment inside the closure, or bind the closure first, so that the comment
  is directly above the `unsafe` line.
- **Lines ~1582, 1588, 1627, 1683, 1726, 1772, 1820**: `let x = core::array::from_fn(|i| unsafe {`
  with the comment above the `let`. Clippy can accept this. If it does not, put the comment in
  the closure, directly above the `unsafe` block.

### 3.2 More than one unsafe operation in a block

Most blocks do pointer arithmetic and a dereference in one block. Examples:

- Line ~186: `*lhs.as_mut_ptr().add(di) = value;` has `add` and a write through a raw pointer.
- Line ~1582: `from_raw_parts_mut(outs.ptr[i].add(b * n), n)` has `add` and `from_raw_parts_mut`.
- Line ~1438: `*smax.add(0)`, and line ~1505: `*sdata.add(base + j)`.

Use one of these fixes:

1. **Split the block** (this is the procedure for the other crates of this branch):
   ```rust
   // SAFETY: `di < lhs.len()` (checked above), so the offset is in the allocation
   let slot = unsafe { lhs.as_mut_ptr().add(di) };
   // SAFETY: each lane writes its own slot
   unsafe { *slot = value };
   ```
   Do not change `.add` to `.wrapping_add` in kernels: these pointers point into device
   allocations that the kernel reads, so `add` is correct.
2. **Allow the lint for this file only**, with a reason comment. The plan permits an `allow` only
   at a generated-code boundary. Use this fix only if the `#[kernel]` macro makes the split
   impossible:
   ```rust
   // The `#[kernel]` bodies ... (reason)
   #![allow(clippy::multiple_unsafe_ops_per_block)]
   ```

### 3.3 Code from the `#[kernel]` and `#[launch_contract]` macros

If clippy reports a lint at a span inside the code that these macros generate, you cannot add a
comment there. Put an `#[allow(...)]` on the item, with a reason comment. Do this only for the
lint and the item that clippy reports.

## 4. Check the other cuda-oxide host files

These files were changed or read without a compiler. Make sure that clippy is clean for them:

- `crates/diffsol-la/src/linear_solver/cuda_oxide/lu.rs`: `.add` became `.wrapping_add` on
  device pointers, and the `cusolverDnCreate` call is split from `assume_init`.
- `crates/diffsol-la/src/context/cuda_oxide.rs`, `vector/cuda_oxide.rs`, `matrix/cuda_oxide.rs`:
  not changed. Each `unsafe` block already has a SAFETY comment.
- `crates/diffsol-la/src/cuda_common.rs`: shared with the `cuda` feature.

## 5. Check the `cuda` feature with the real toolkit

The `cuda` feature was checked only with a stub `nvcc` and `DIFFSOL_SKIP_NVCC=1`. Run the
`cuda.yml` job commands with the real toolkit:

```sh
export RUSTFLAGS="-D warnings -A unused-imports"
F="--features diffsl-llvm17 --features diffsl-cranelift --features suitesparse --features cuda"
cargo clippy $F --workspace
cargo test $F --workspace
```

(`F` is the `ADDITIONAL_FEATURES_FLAGS` value of `cuda.yml`. In zsh, write the flags out, because
zsh does not split `$F`.)

Look specially at `crates/diffsol-la/src/linear_solver/cuda/lu.rs` (`.wrapping_add` on device
pointers) and `crates/diffsol-la/src/vector/cuda.rs` (the reduction readback is split into three
blocks).

## 6. Run the tests

```sh
cargo +${OXIDE_NIGHTLY} oxide test --arch ${OXIDE_ARCH} -- --workspace --features cuda-oxide
```

The changes must not change the behaviour. All tests must pass as they did before the change.
