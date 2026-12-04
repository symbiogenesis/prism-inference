# Runtime conformance

Prism owns the upstream source/backend catalog, codec parity and CI orchestration.
Runner owns application integration. Source-level conformance, full-model
numerical parity and target-device performance are separate gates.

## Source and assertion ownership

[source.lock.json](../tools/prism/source.lock.json) pins the upstream archive,
length and SHA-256. CI verifies and extracts it into fresh external storage.
[PRISM-LICENSE.txt](../tools/prism/PRISM-LICENSE.txt) supplies upstream terms.

The [catalog](../tools/prism/upstream/catalog.json) records all 71 recursive
`tests/**/test-*.cpp`, `.c`, `.py` and `.sh` files, their identities and
digests, and the test-registration CMake digest. This measures source-file
coverage, not assertion counts. Helpers, diagnostics and benchmark-only sources
remain visible.

The [migration inventory](../tools/prism/upstream/migration.json) is the canonical
per-source account of assertions, prerequisites and adapter status. The executable
adapter list in [harness.rs](../tests/upstream_prism/harness.rs) must match it.
All 70 Windows-applicable sources have safe Rust adapters; Apple-only wired
memory remains unsupported and never counts as a pass.

Safe Rust owns inputs, reference calculations, assertions and tolerances.
Each adapter runs the same assertions against an independent reference and the Rust
runtime. References use pinned native Prism except for explicitly migrated
model-free families. MTP's six exact bounds predicates use an independent
capacity-minus-reserved-anchors calculation. Reasoning-budget's complete 71-condition source contract
uses a separate Rust active-prefix/event-ordinal state machine; its former native
header and dispatch are retired. The complete eight-worker logger smoke source
uses a separate bounded-channel Rust reference with joined producers, explicit
flush/free and owned-consumer teardown; its native header and dispatch are also
retired. The production Rust logger remains independently exercised. The source
has no output-content assertions. MTMD's 29 tiling/temporal-grouping assertions
use a separate exact nearest-lattice/run-partition Rust provider, preserving the
ties-to-even boundary and independently counted surviving bitmap positions; its
native header/include/dispatch is retired. Reports and retained case details identify the
provider without claiming native replay. Native bridges provide bounded serialization and production
calls; they contain no expected outputs, random generators or acceptance policy.
Upstream test executables and fixture exporters are not built.

The PQ2/PTQ1 GGML bridge is Rust linked to pinned production ggml; its reference
target is named `cpp`. The separate common API bridge is native.
[Bridge documentation](../tools/prism/upstream/README.md) covers build commands,
protocols and boundary checks.

## What runs

| Lane | Scope | Exclusions |
| --- | --- | --- |
| [Foundation regression](../.github/workflows/foundation.yml) | 23 selected Rust source contracts; affected native codec parity | No native reference replay, external model/tokenizer corpus, exhaustive backend matrix or long timed schedules |
| [Runtime conformance](../.github/workflows/runtime-conformance.yml) | Complete source/reference and CPU backend gate | Benchmarks and gradients require explicit selection |
| [Focused reference](../.github/workflows/prism-focused.yml) | One named source or `BackendPlan` diagnostic | Does not satisfy the complete gate |

The [regression selector](../tools/source-sanity/src/bin/prism-runtime-regression.rs) covers codecs,
tensor arithmetic, sampling, grammar, templates, allocation, GGUF and PEG.
It permits 120 seconds after compilation and 30 seconds per source, with up to
four source cases running in separate processes at a time.
Every selected result must pass; missing, duplicate, failed or unsupported
results reject the job. Receipts explicitly record `FullSourceGate=false`
and `NativeReferenceReplay=false`.

Complete conformance runs on `main` with four ordinary source partitions,
16 backend planning partitions and 32 execution partitions. It requires every
source group and backend partition. A green routine or focused result cannot
replace it. CI dispatch and local budgets follow [AGENTS.md](../AGENTS.md);
see [workflow selection](build-and-validation.md#owning-workflows).

## Backend matrix

The backend source includes 112 active CPU classes and 22,817 ordered geometries
in each evaluation and support mode. Rust interprets the pinned source program,
builds inputs and computes reference metrics. Plans bind complete geometry sets,
source-order random offsets and logged reproducible seeds before execution.

CPU selection is explicit. The selected runtime receives the source thread
count; the reference retains its production default. Each native partition uses
a bounded persistent process with fresh state per geometry. Transport controls
check file/pipe equivalence, state isolation and malformed-input rejection.

Compact `record.json` handoffs bind revision, identities, ordering and
full-result digests. Complete case receipts and diagnostics remain in the
separate backend evidence artifacts. Fan-in rejects absent, duplicate,
changed or incomplete results.

The default gate requires evaluation and support preflight. The 1,530 performance
workloads and complete gradient matrix are explicit CI opt-ins. The pinned
backward builder supports split SWIGLU but aborts on GEGLU; that upstream failure
remains a diagnostic, not a passing gradient result.

## Reference corrections and scope

The reference applies two hash-verified production corrections to external
translation units; receipts identify their resulting bytes:

- [DSpark saver](../tools/prism/upstream/patches/dspark-saver.patch) adds metadata
  and global tensors needed to reload a saved DSpark model.
- [Llama 3 decoding](../tools/prism/upstream/patches/llama3-cleanup.patch)
  preserves punctuation bytes for `llama3`, `llama-v3` and `llama-bpe`.

The immutable archive and original assertions remain unchanged.
[Input provenance](../tests/upstream_prism/INPUTS.md) and the
[locked BPE acceptance inputs](../tools/prism/upstream/BPE-ACCEPTANCE.md)
define generated fixtures, native random streams and tokenizer exceptions.

Interpret source results according to the inventory:

- A compile-only or diagnostic source with zero numerical assertions does not
  establish numerical correctness. Reports distinguish workload completion,
  diagnostic mismatches and strict reference equality.
- Model sources need their exact model, vocabulary and reference assets.
  A current Swift artifact cannot substitute for another source's fixture.
- Benchmark timings include the reported transport/metadata work and do not
  measure isolated native kernels. All timed sources run only in CI.
- CPU transcriptions of CUDA/Metal-oriented sources qualify only their stated
  host-side assertions. GPU execution remains separate.
- The optional upstream Python schema oracle records `PythonReference.Status=skip`
  and zero oracle assertions under the tooling-language policy. The pinned
  source and 78 shared fixtures preserve its provenance. Live oracle coverage
  requires an independent reference in a supported tooling language.
  The production and clean-room reference paths still run the mandatory schema
  conversions, string probes and expected-grammar checks.
- `TokenizerPython` retains the upstream selector and filename. Its safe Rust
  port reads the pinned script as input text and exports tokens through the
  independent Rust reference vocabulary.
- Defined corrections, platform exclusions and capability skips remain visible.
  Missing prerequisites or unsupported Rust operations stay red.

## Floor and retained evidence

[baseline.json](../tools/prism/upstream/baseline.json) binds the catalog digest,
upstream revision, minimum green count and required passing IDs.
`RequiredReferencePassedIds` protects reference controls independently of Rust
progress. For each complete run:

1. Verify the unchanged source inventory and catalog binding.
2. Require one Rust and one reference result for every implemented adapter,
   preserving the named provider for migrated source families.
3. Expand remaining sources to `unsupported` for Rust.
4. Count only `pass` as green; `fail`, `skip` and `unsupported` stay red.
5. Require every protected ID and the minimum integer ratio. New passes cannot
   compensate for an existing regression.

Missing adapters, duplicate/unknown IDs, malformed reports, compilation/process
failures and timeouts reject the gate. Expected Rust failures are tolerated only
within the committed floor; reference failures always reject it.

Retain `report.json`, `gate.json`, source/runtime receipts, separate target
results and bridge inputs needed for replay. Keep nonempty compiler/process
diagnostics when required to diagnose failure. Cache only verified immutable
inputs or compiler outputs; results and generated observations must be fresh.

## Growing the baseline

Preserve original inputs, assertions and tolerances when adding an adapter.
Keep policy in safe Rust and extend native bridges only with production calls
and serialization. Prove the shared assertions against pinned Prism, add the
stable ID to `AdapterIds`, and update catalog/baseline bindings together.

After complete hosted acceptance, review the retained report before increasing
`MinimumPassed` and `RequiredPassedIds`. Keep every protected ID and record
the tested revision/run identity in baseline provenance. CI never rewrites the
floor automatically. Review upstream pin changes and exceptions explicitly.

## Focused local checks

The [Qwen 4 text chat fixture](../tests/fixtures/qwen4-text-chat.json) preserves
both complete token-ID sequences from the publisher's
[chat encoding example](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README-tokenizer.md#chat-encoding)
and the four boundary IDs from its
[tokenizer configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/tokenizer_config.json).
The `qwen4_reference` integration tests replay both sequences through the
published pieces and encode the fixture's input turn through
`tokenizer::gguf::qwen4::Qwen4ChatTokenizer`. The encoder validates the `qwen4`
GGUF tokenizer metadata and assembles the plain-text protocol directly as IDs.
It emits the fixture's `reference_ids` with literal user content and a separate
assistant reasoning delimiter. The reduced vocabulary uses the published
output IDs, single-byte tokens and synthetic intermediate ranks for `Reasoning`.
Full-vocabulary, release-artifact and model execution acceptance require their
own exact inputs.

Full catalogs and benchmarks remain CI-only. A focused policy check is:

```powershell
./tests/Test-PrismBaseline.ps1 -Case Ratchet
```

One adapter can run with the pinned archive, locked dependencies and a C++
toolchain. Expand all paths below to absolute paths outside Git:

```powershell
./tests/Test-PrismUpstream.ps1 -SourceArchive $archive `
    -EvidenceDirectory $freshEvidence -TargetDirectory $externalCargoTarget `
    -Case Pq2RowShapes -Generator 'Visual Studio 18 2026' -NativePlatform x64
```

An x64 reference under Windows ARM64 emulation supplies correctness evidence,
not native-device performance. Hosted acceptance uses native Windows ARM64.
Use `Ninja` for Linux or a configured compiler environment.
