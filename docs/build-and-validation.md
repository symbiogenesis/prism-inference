# Building and validation

[Documentation index](index.md) · [CLI and workers](cli-and-workers.md)

## Install from source

Use the compiler pinned in [rust-toolchain.toml](../rust-toolchain.toml).
Its next-generation trait solver is enabled globally by default: there is no
per-trait opt-in. Workspace crates, dependencies, build scripts, procedural macros
and rustdoc use the selected compiler's solver without extra flags. Keep external
builds and consumers on the pinned compiler; `--manifest-path` alone does not
select a toolchain. The [compiler gates](../tools/rust-trial/tests/compiler.rs)
and `SupportsLogitsView` doctest check the default behavior. Stable and
coherence-only solver selections belong to the isolated
[compiler comparison controls](../tools/rust-trial/README.md).

Install the CLI and two JSONL workers from a checkout:

```powershell
cargo +nightly-2026-12-25 install --path <absolute-repo> --config <absolute-repo>/.cargo/config.toml --locked
prism-inference --help
```

The pinned nightly enables Polonius Alpha and the next trait solver by default.
[Compiler gates](../tools/rust-trial/tests/compiler.rs) require their behavior
under ordinary Cargo compilation. Keep those defaults for production builds;
disabled-component and stable invocations belong to the isolated
[compiler controls](../tools/rust-trial/README.md).

Prefer borrowing cached output before a miss refills or inserts, including
borrowed-key lookups before allocating owned keys. Avoid copies or interior
mutability used only to satisfy the borrow checker. Retain ownership required by
snapshots, rollback, shared model storage and asynchronous work; compiler adoption
alone establishes no performance improvement.

The private server and GGUF tool are separate workspace packages. To build all
five executables, use [Build a checkout](#build-a-checkout). Prebuilt consumers
should verify source, target and file hashes from the bundle receipt.

## Use the Rust library

The package name is `prism-inference`; its Rust import path is
`bonsai_prism_runtime`. For a sibling source checkout:

```toml
[dependencies]
bonsai-prism-runtime = { package = "prism-inference", path = "../prism-inference", default-features = false }
```

Pin the same compiler and retain the consuming application's `Cargo.lock`.
Enable `experimental-neon` for eligible Windows ARM64 kernels. JSON chat and
`swift_session::SwiftSession` require `cli`.

This example verifies the original-PQ2 artifact and reuses its tokenizer without
loading weights or constructing a graph:

```rust
use std::path::Path;

use bonsai_prism_runtime::{
    Result,
    model::swift::{MODEL_BYTES, MODEL_SHA256},
    special_input::SpecialInputPolicy,
    tokenization::{
        SpecialTokenInsertion, TextTokenizationPolicy, TokenBudget, TokenizationSession,
    },
};

fn prompt_ids(model: &Path, text: &str) -> Result<Vec<u32>> {
    let tokenizer = TokenizationSession::load(
        model,
        MODEL_BYTES,
        MODEL_SHA256,
        256 * 1024 * 1024,
    )?;
    let policy = TextTokenizationPolicy {
        special_input: SpecialInputPolicy::Literal,
        insert_special: SpecialTokenInsertion::None,
        budget: TokenBudget { context: 8192, reserved_output_tokens: 512 },
    };
    Ok(tokenizer.encode(text, policy)?.token_ids)
}
```

Pass an absolute model path. Verification reads the entire file; the metadata
budget does not bound whole-process memory. Retain `TokenizationSession` for
repeated prompts. This API applies no chat template.

For generation, `SwiftSession::load` verifies the model, `prepare` renders and
reserves a complete chat request, and `complete` takes an absolute deadline,
shared cancellation and a fallible text callback. See
[session profiles](swift-session-profiles.md) for model/adapter selection and
[runtime contracts](runtime-contracts.md) for ownership and rollback.

## Cargo features

| Selection | Result |
| --- | --- |
| Defaults: `cli`, `experimental-neon` | JSON driver and eligible Windows ARM64 NEON |
| `--features parallel-rows` | Persistent packed-row pool; worker count still defaults to one |
| `--features experimental-early-row-park` | Native Windows ARM64 comparison build with `parallel-rows` and a 256-spin background worker wait |
| `--no-default-features --features experimental-neon --lib` | NEON library without JSON APIs |
| `--no-default-features --lib` | Scalar library |
| `--no-default-features --features cli` | Scalar JSON driver |

See [row workers](parallel-rows.md) for execution budgets and configuration.
[Cargo.toml](../Cargo.toml) is authoritative for package versions and dependencies.
[Native hashing](../tools/native-hash/README.md) documents artifact verification.

Keep `--target aarch64-pc-windows-msvc` or `CARGO_BUILD_TARGET=aarch64-pc-windows-msvc`
consistent across `build`, `test`, `clippy`, and `doc` when reusing a `--target-dir`. Mixing
explicit `--target` with omitted `--target` changes Cargo's unit hash and output layout and
forces a full dependency rebuild.

Standardize on one feature set for daily development: either default features, or
`--features prism-inference/parallel-rows,prism-inference-server/parallel-rows` when iterating on
row-parallel or server code. Use a separate `--target-dir` when testing `--no-default-features`
or switching feature sets. Keep package selections consistent when alternating between
`prism-inference` and `prism-inference-server` (or pass both `-p` flags together), because server
and tool crates enable extra `windows-sys`, `serde_json`, and `syn` features. A `workspace-hack`
crate is omitted so publishable crates pass `cargo package` without path dependencies and
`--no-default-features --lib` stays minimal.

Omit `--release` during local inner-loop `check`, `build`, `clippy`, and focused `test`
invocations. `[profile.dev]` and `[profile.test]` share `opt-level = 1`,
`debug = "line-tables-only"`, and incremental workspace compilation with `opt-level = 2`,
`debug = 0` dependencies. That lets `build` and `test` reuse compiled dependencies, cuts
Windows `.pdb` I/O while keeping `file:line` backtraces, and avoids full O3 rebuilds and
the AArch64 Windows incremental + O3 SEH unwind bug; reserve `--release` for CI and
production builds.

Native Windows ARM64 linking uses the pinned Rust sysroot's bundled `rust-lld`
in its MSVC-compatible COFF mode, including debug and Release executables,
unit/integration tests, host build scripts, procedural macros and Cargo
doctests. Keep the dedicated linker configuration separate from `rustflags`:
the release bundle still selects a static target CRT and the host compiler
artifacts retain their ordinary runtime policy. The Windows SDK and native
MSVC-compatible libraries are still needed; an absent bundled linker is a
build failure, not permission to use `link.exe` instead. Other platforms keep
their existing linker selection.

Run ordinary local Cargo commands inside the checkout so Cargo discovers
[its configuration](../.cargo/config.toml). When building from external scratch,
pass the absolute configuration file explicitly as shown below; `--manifest-path`
alone does not load it. Hosted toolchain setup verifies the bundled linker and
pins its absolute path using `CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_LINKER`,
which also propagates to external source-package consumers. The supported
external local check adapters pin the selected native nightly's linker the same
way. Preserve this policy when integrating Prism as a path or registry dependency:
consumer Cargo controls linking, not dependency configuration.

Hosted verification of cold and cached native host/target links, test binaries,
doctests, source-package checks and static CRT bundle admission remains pending
against the exact migrated source. No linker speed comparison is claimed.

## Build a checkout

Run builds and checks from a unique system-temp directory, with absolute
manifest and target paths. Fetch locked dependencies before using `--offline`.

```powershell
$repo = 'C:\Users\symbi\source\repos\prism-inference'
$lane = Join-Path ([IO.Path]::GetTempPath()) ('PrismInference-' + [guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($lane) | Out-Null
$previous = [Environment]::CurrentDirectory
Push-Location $lane
try {
    [Environment]::CurrentDirectory = $lane
    cargo +nightly-2026-12-25-aarch64-pc-windows-msvc build --workspace --bins --locked --offline --release `
        --target aarch64-pc-windows-msvc `
        --manifest-path (Join-Path $repo 'Cargo.toml') `
        --config (Join-Path $repo '.cargo/config.toml') `
        --target-dir (Join-Path $lane 'build')
    if ($LASTEXITCODE) { throw 'Prism Inference build failed.' }
    & (Join-Path $lane 'build/aarch64-pc-windows-msvc/release/prism-inference.exe') --help
} finally {
    [Environment]::CurrentDirectory = $previous
    Pop-Location
}
```

## Correctness checks

Foundation runs formatting, strict Release Clippy/rustdoc and selected workspace
correctness tests on Windows ARM64 and x64, plus applicable native-overlay,
codec and source-package checks. Synthetic fixtures cover loading, arithmetic,
state, checkpoints and recovery; they do not establish full-model parity.

Full suites and benchmarks run only in CI. Local checks should name the affected
regression, for example:

```powershell
cargo +nightly-2026-12-25-aarch64-pc-windows-msvc test --locked --offline `
    --target aarch64-pc-windows-msvc `
    --config <repo>/.cargo/config.toml `
    --manifest-path <repo>/Cargo.toml --target-dir <temp>/build `
    --test runtime edited_turns_restore_complete_recurrent_prefix_and_failed_stream_rolls_back -- --exact
```

### Owner-device budgets

Follow [AGENTS.md](../AGENTS.md#owner-device-execution-budgets) for aggregate
allowances and [CI ownership](../AGENTS.md#ci-ownership-and-completion).
Record AC power before and after each workload and each comparison arm, with
battery saver and charge when available. Unknown or mismatched power conditions
cannot qualify performance comparisons; equal endpoints do not prove stability
throughout a run. Existing narrower tool limits remain binding.

Prepare source-bound native capture helpers before the device allowance starts.
Retain only replay inputs, identities and actionable diagnostics required by the
gate; routine source checks need commands, results and limits in the delivery
message rather than a new evidence bundle.

### Owning workflows

The [impact map](../.github/ci/impact.json) combines changed paths with Cargo
dependencies. Shared or unclassified inputs select full validation. Planning
uses the latest successful ancestor; unavailable history falls back to full
selection. Aggregate gates require every selected job to succeed.

Foundation schedules production builds, scalar and row-parallel feature checks,
and the ARM64 mutation catalog alongside the default Cargo correctness shards.
The production build lane owns the release-bundle compiler cache and artifacts.

Foundation skips changes limited to root Markdown and `docs/`; Source checks
still validates Markdown. Manual dispatch selects the workflow's complete scope.
Caches store compiler outputs or verified immutable inputs, never verdicts.
Every selected check and generated receipt runs afresh.

A release bump changes `Cargo.lock` even when no external dependency changes.
Foundation, Source checks and the dedicated release bundle first seek an exact
lockfile cache, then reuse Cargo downloads from the same OS and architecture.
Cargo still resolves the locked versions and fetches missing inputs. Policy
builds may also reuse compiler outputs across lock changes on the same image
and compiler, with content fingerprints and a fresh locked build.

### Workflow inventory

| Workflow | Responsibility |
| --- | --- |
| [Foundation](../.github/workflows/foundation.yml) | Selected workspace, cross-target, overlay, regression, codec and source-package checks |
| [Source checks](../.github/workflows/source-checks.yml) | Workflow preflight, Markdown, scripts, compiler probes and model-free parity |
| [Foundation bundle](../.github/workflows/foundation-bundle.yml) | Exact-source hosted ARM64 bundle preparation |
| [Runtime conformance](../.github/workflows/runtime-conformance.yml) | Complete upstream source/reference and backend gate |
| [Focused reference](../.github/workflows/prism-focused.yml) | One named source contract or backend plan |
| [Private-service acceptance](../.github/workflows/private-service-acceptance.yml) | Source-bound service lifecycle and receipt checks |
| [Request timing preparation](../.github/workflows/request-timing-preparation.yml) | Standalone actual-model diagnostic tool preparation |

Choose `model_free: efficiency` in Source checks for the
[exact efficiency controls](inference-efficiency.md); its default parity matrix
does not substitute for them. Neither matrix loads the full model.
See the [CI failure audit](ci-failure-audit.md) for recurring failures and their
source controls. Before main promotion, the owner can dispatch Foundation and
Source checks in parity mode on a staging branch at the reviewed commit.
Require both aggregate jobs and confirm their recorded head SHA matches the
candidate. Release admission uses the required exact main-push runs.

See [runtime conformance](prism-upstream-tests.md) for complete reference coverage
and [server acceptance](../server/README.md) for the private-service protocol.

### Local source sanity

The tracked [pre-push hook](../.githooks/pre-push) checks the immutable outgoing
branch and tag commits supplied by Git, including non-HEAD refs. A private
temporary index materializes each distinct commit; staged or unstaged repairs
cannot conceal a broken outgoing commit. Annotated tags peel to commits,
deletions introduce no source, and an absent remote base selects the full tree.
Checks for a shared tip combine the paths selected by every ref that sends it.
Git replacement refs cannot redirect bootstrap or outgoing-object inspection.

Enable the hook once in this clone:

```powershell
git config core.hooksPath .githooks
```

The [native checker](../tools/source-sanity/README.md) requires Windows ARM64,
PowerShell 7.6+, Git, the pinned Rust toolchain and cached locked dependencies.
The hook verifies the cached executable's SHA-256 and its receipt against the
committed manifest, lockfile, compiler pin, Cargo configuration and checker
source. The hook loads policy from the same committed `HEAD`.

A missing, stale or corrupt checker triggers one supervised offline rebuild
within the push's original allowance. The hook uses the prebuilt Runner
maintenance supervisor and the local Cargo cache, then verifies the rebuilt
checker before screening the original outgoing refs. Failed repair blocks the
push. The checker guide covers supervisor discovery and manual preparation.

The screen checks changed PowerShell syntax and script contracts without executing
the source, checks workspace Rust formatting when Rust/build/formatter inputs
change, and uses the existing workflow syntax, local-action-input and immutable
reference checks when workflow inputs change. A supplied `PRISM_ACTIONLINT_PATH` is a trusted, preprovisioned
actionlint 1.7.12 executable; otherwise the existing workflow adapter verifies
its pinned release archive. The screen invokes no Python or model workloads.
The hosted standards job uses the same PowerShell script contract across the
repository, then applies pinned PSScriptAnalyzer and the strict C# policy.

Commands run inside native Windows Jobs with bounded output and one aggregate
allowance, including bootstrap and snapshot intake. New work stops at 270
seconds to reserve time for cleanup inside five minutes. AC power and charge
are observed before and after; unavailable battery-saver status stays unknown.
These correctness checks make no performance-comparison claim.

Foundation retains compilation, strict analyzers and complete correctness
acceptance. The helper is registered in the ordinary Rust package checks.
Do not bypass a failing hook; repair missing prerequisites or the outgoing
commit. The owner retains push and CI authority.

### Focused checks before local delivery

Before committing a workflow or composite action, run:

```powershell
pwsh -NoLogo -NoProfile -File .github/ci/Test-Workflow.ps1 -CheckFixtures
```

This compiler-free preflight runs checksum-pinned actionlint, validates action
references and local inputs, and exercises rejection and PowerShell exit-status
controls. Use `-ActionlintPath <absolute-path>` for a trusted offline binary.
A local preflight supplies no hosted verdict.

For cfg-sensitive Rust changes, follow
[the cross-target policy](../AGENTS.md#cross-target-lint-checks).
A dependency build does not lint a helper's tests. Select changed packages
explicitly with `--all-targets`, covering native and fallback branches:

```powershell
cargo +nightly-2026-12-25-aarch64-pc-windows-msvc clippy --locked --offline --release `
    --config <repo>/.cargo/config.toml `
    --manifest-path <repo>/Cargo.toml --target-dir <temp>/build `
    --target aarch64-pc-windows-msvc -p bonsai-neon-dot -p bonsai-hexagon-native `
    -p bonsai-hexagon-runtime --all-targets -- -D warnings
cargo +nightly-2026-12-25-aarch64-pc-windows-msvc clippy --locked --offline --release `
    --config <repo>/.cargo/config.toml `
    --manifest-path <repo>/Cargo.toml --target-dir <temp>/build `
    --target x86_64-pc-windows-msvc -p bonsai-neon-dot -p bonsai-hexagon-native `
    -p bonsai-hexagon-runtime --all-targets -- -D warnings
```

Cross-target Clippy checks types without executing the other architecture.
Report unavailable targets and pending native hosted checks.

## Bounded actual-model correctness captures

Build `swift_model_check` explicitly before a device capture. Use absolute
external paths and process/Job/deadline supervision. The
[checker](../examples/swift_model_check.rs) enforces artifact identities and
capture bounds; a successful source build alone qualifies no model behavior.

| Mode | Scope |
| --- | --- |
| `forward` | Logits and complete logical state for 1–16 supplied token IDs |
| `trajectory` | Final prompt state and 1–16 fed-back greedy steps within 8,192 tokens; 8 GiB snapshot cap |
| `rollback` | Committed state, cancelled provisional step, exact restoration and fresh one-token continuation; 2 GiB snapshot cap |
| `request-timing` | One production SwiftSession request, at most 128 rendered prompt tokens and 1–16 output tokens |

```text
swift_model_check trajectory <absolute-model> <existing-absolute-evidence-dir> <scalar|auto|neon> <absolute-prompt-ids.json> <greedy-steps>
swift_model_check --row-workers 4 --rank-one-adapter <absolute-approved-adapter> 1.3 rollback <absolute-original-PQ2> <new-existing-absolute-evidence-dir> auto 248045
```

Rollback must return `Interrupted`, preserve committed token IDs and restore
every captured logit/state bit before reset. Its stop-token probe inspects
existing logits without advancing the graph. Greedy captures include special
IDs and qualify neither production stop behavior nor sampling. Cancellation
occurs after a model step, not inside a kernel.

These numerical captures retain their five-minute aggregate owner allowance;
the general fifteen-minute ceiling does not extend them. Include setup,
loading, comparison, power observations, cleanup and retention in that clock.

### Model and adapter selection

Prefix a command with `--use-repacked-ptq1` to select the exact current-weight
PTQ1 export. [swift.rs](../src/model/swift.rs) defines its accepted size, hash and
inventory. The prefix applies to `inspect`, `load`, `forward`, `trajectory`,
`rollback` and `request-timing`; the ordinary loader selects original PQ2.

Compare PTQ1 against the same file in the pinned native engine using frozen
same-format tolerances and matched tokens, context, transforms and state types.
Scalar/NEON self-comparison is insufficient. PQ2 and PTQ1 use different activation
quantization, so cross-representation quality is a separate decision.

The optional `--rank-one-adapter <absolute-approved-adapter> <scale>` follows
the representation prefix. See [rank-one adapters](rank-one-adapter.md) for
verification, residual-writer basis and native numerical controls, and
[session profiles](swift-session-profiles.md) for private-service selection.
Loading an adapter or changing generated text does not qualify its arithmetic.

### Request timing

The [preparation workflow](../.github/workflows/request-timing-preparation.yml)
checks model-free controls and produces a Windows ARM64 checker with
`parallel-rows` and a source/run/compiler/file-hash receipt. It executes no model.

```text
swift_model_check --use-repacked-ptq1 --row-workers 4 --rank-one-adapter <absolute-approved-adapter> 1.3 request-timing <absolute-current-PTQ1> <new-existing-evidence-dir> auto <absolute-messages.json> 1 <original-work-deadline-unix-ms> <exact-hosted-source-commit>
```

The absolute deadline must leave 1–240 seconds at entry and maps once to a
monotonic clock before intake, hashing and loading. The external owner binds
the executable to its hosted receipt, supervises blocking load, and reserves
receipt writing and teardown inside the five-minute aggregate allowance.

The request uses SwiftSampler, seed 42, native stops, thinking disabled and no
prefix reuse. Create-new `request-timing-started.json` and `request-timing.json`
record input/executable hashes, selected profile and completed phase timings,
including returned failures. A missing final receipt leaves completion unknown.
They omit prompt/output text, token IDs, paths and raw errors.

Provisional callbacks differ from committed output, sampled stops and text
chunks. The no-op consumer measures neither HTTP nor backpressure. These
timings attribute session work; they do not qualify app throughput, model parity
or service lifecycle. For a controlled multi-arm experiment, use the
[CPU bundle comparison protocol](cpu-bundle-comparison.md).

### Multi-site FFN recovery

The selective loader accepts either a single schema-2 artifact or a
schema-3 recovery set in `--ffn-compensation`. Pair the set with the
exact schema-1 `--compacted-ffn-plan` supplied to Runner's
`calibration-manifest compose-recovery`. The ordered plan includes every
omitted layer with its sorted groups and effective recovery rank. Rank-zero
sites consume no factors. Every positive rank consumes one embedded,
byte-pinned schema-2 artifact in layer order. The set holds 2–64 artifacts
up to 8 MiB each, with a 256 MiB aggregate cap. It grants no access to
additional paths. Plan, factors and ordered sites participate in the same
selective graph and checkpoint identity as single-site compaction.

For attribution, use the plan alone on the omission arm and both files on
the compensated arm. Omit both options and create a new session for the
original graph. Match the primary adapter and request scale to the frozen
source. The loader checks member consistency and the physical inventory.
Independent replay, composed drift, application behavior and process memory
still require their own acceptance evidence.

### FFN layer attribution

The source-only checker also accepts `ffn-timing` with the same representation,
worker and approved-adapter prefixes:

```text
swift_model_check --row-workers 4 --rank-one-adapter <absolute-approved-adapter> 1.3 ffn-timing <absolute-original-PQ2> <new-existing-evidence-dir> auto <absolute-token-ids.json> <original-work-deadline-unix-ms> <exact-source-commit>
```

Supply a JSON array of 1–16 fixed public token IDs. Every token computes full
logits; this is neither narrowed/tiled prompt ingestion nor sampled generation.
The original deadline leaves 1–240 seconds and includes intake, executable
hashing, loading, evaluation and model destruction. Prebuild the source-bound
checker; use native process supervision and reserve receipt/descendant cleanup
within the original owner allowance. The helper cannot preempt blocking loads
or projections. Retain aggregate and per-arm power externally.

Create-new `ffn-timing-started.json` and `ffn-timing.json` retain the exact input
and executable hashes, declared source commit, selected model/adapter/scale,
graph, workers and every layer observation, including returned failures.
Bind the executable to its separately reviewed build identity; a declared commit
alone authenticates no build. Missing or empty final output means incomplete
evidence. Receipts omit token IDs, tensor values, logits and output text. Preserve
the original token input separately for replay; after reviewing a successful
final receipt, the redundant started receipt need not be retained.

Attention brackets include input normalization and attention. FFN brackets
include attention residual addition, post-attention normalization, the selected
FFN/fusion/standard adapter and FFN residual addition. Embedding, vocabulary
projection and state commit remain outside these disjoint layer brackets.
Attempted/completed brackets describe provisional work; only a successful token
establishes graph-state commit. Unentered brackets have unknown time, not measured
zero. The fixed record supports at most 64 layers. Untimed entry points read no
timing clocks and retain their numerical and checkpoint identities.

Predeclare one useful bounded workload and retain all sites. Report the first
token separately from later tokens. These observations may nominate an FFN
capacity screen; they establish no statistical site ranking, long-context,
tiled/accelerator, useful-answer latency, unloaded-weight memory or quality gain.
The helper intentionally reports performance comparison as ineligible.

## Binary bundles

A bundle contains `prism-inference`, `bonsai-token-worker`,
`bonsai-swift-worker`, `prism-inference-server` and `bonsai-gguf`, plus root
licenses and notices. The root package supplies the first three executables;
the server and GGUF tool are separate packages.

Packaging rejects dirty source, revision/target mismatches, inconsistent
runtime/server versions and an unexpected compiler. Receipts bind source,
target, features, executable hashes and archive bytes. PE checks enforce
architecture and static Microsoft runtime linkage. Source-to-binary trust
still depends on the reviewed hosted build.

The [Foundation bundle workflow](../.github/workflows/foundation-bundle.yml)
requires the exact main revision and a unique 1–48-character operation ID:
letters, digits, underscores or hyphens, starting with a letter or digit.
The checks job runs packaging controls, strict analyzers, scalar compilation
and seven named unwind, drain and context regressions. In parallel, the
bundle job verifies server cache ordering, then links and packages the five
executables. Publication requires both jobs to pass. The internal
`bundle-scope.json` (schema 2) distinguishes required companion checks from
results observed by the bundle job. The published receipt and lock retain
schema 1. Complete Foundation, model acceptance and performance remain
unqualified. Follow [CI ownership](../AGENTS.md#ci-ownership-and-completion)
for authorization and hosted execution limits.

Each successful bundle job emits a distinct artifact ID and its producing
attempt. A publication rerun uses those original outputs to fetch only that
archive and checks both receipts against its operation, run and attempt.
If the archive expires before any bytes have been published, rerun the bundle
job for the same operation. Publication reuses an exact prerelease and fills
missing assets only when all existing names, sizes and digests agree. It
checks the complete inventory before promoting a recovered draft. A changed
asset, final release or uncertain lookup stops publication. Recover partial
uploads with the original artifact because rebuilding can change archive bytes.

Foundation's independent source-package matrix verifies normalized archives and
external scalar/default/parallel-row consumers on Windows ARM64, Windows x64 and
Linux ARM64. Archive hashes, source identity, consumer locks and commands are
retained in its receipt. Registry publication requires dependency helpers to be
available first; package and binary verification remain separate gates.

The [crates.io publisher](../.github/workflows/publish-crates.yml) checks every
publishable version before and after upload. An absent version selects work in
preparation. After upload, absence gives the index up to four additional reads
after 2, 4, 8 and 16 seconds. A missing helper, wrong provenance, ambiguous entry
or yank blocks completion. Resume the same release after a partial upload to
recheck the entire inventory and prepare only the remaining packages.

The server is not registry-publishable while it depends on unpublished Hexagon
helpers. Use a verified bundle or exact source checkout. Worker names, readiness
identity `bonsai-prism-runtime` and library import `bonsai_prism_runtime` are
the current protocol identifiers.
