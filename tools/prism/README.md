# Rust LoRA storage sharing

`bonsai-prism` implements bounded immutable `LoRA` B-vector sharing in pure safe
Rust (`#![forbid(unsafe_code)]`). The sharing policy in `src/pool.rs` tracks
canonical tensor metadata and payload digests with zero runtime dependencies and
no C/C++ or CMake build boundary.

Only ordinary CPU-buffer, contiguous rank-one F32 B vectors are eligible.
Context, buffer type, dimensions, strides and every payload byte must match;
signed zero and NaN payload bits remain distinct. Each candidate is at most
64 KiB; the cache holds at most 64 entries and 1 MiB. Existing matches remain
usable at either cap. Failed cache allocations retain independent storage.

For 129 identical 20,480-byte B vectors, sharing avoids 2,621,440 payload bytes
(2.5 MiB). The [Rust CPU runtime](../../docs/runtime-contracts.md) consumes
this policy directly.

## Retired C++ overlay

The former external `PrismML-Eng/llama.cpp` C++ overlay (`engine-loader`,
`native-tests`, `cbindgen` header generation, `src/loader.rs`,
`tests/native.rs`, `Apply-Overlay.ps1`, `Build-PrismEngine.ps1`, and
`CMakeLists.txt`) is retired. `PRISM-LICENSE.txt` and `source.lock.json` remain
as provenance records.

## Checks

For a focused policy check from an external working directory:

```powershell
cargo +nightly-2026-11-09 test --locked --offline --release --manifest-path <repo>/tools/prism/Cargo.toml --config <repo>/.cargo/config.toml --target-dir <temp>/build --test policy pool_policy_preserves_existing_cpp_cases -- --exact
```

Full suites remain CI-only.
