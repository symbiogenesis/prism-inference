# Inference execution

This reference describes CPU/host execution and its invariants. Source work and
storage counts do not establish machine traffic, latency, process-memory savings
or permission to lower admission limits. Selection/resource contracts live in
[runtime contracts](runtime-contracts.md), [row workers](parallel-rows.md),
[CPU tiles](cpu-tiled-prefill.md) and [session profiles](swift-session-profiles.md).

## Projection preparation

Scoped prepared matvecs share activation preparation only for identical borrowed
input, transform/permutation, width and quantizer contract. Complete-input finite
validation precedes mutation. Its borrowed proof permits Q8_K/Q8_0/pinned PTQ1
maximum scans to omit repeated finite predicates; scale/code/rounding checks
remain. Standalone encoders validate their own input.

The NEON Q8_K path adds the rounding constant 12,582,912. Its binary32
encoding ends in 16 zero bits and its spacing is one. The low byte of each
rounded word therefore holds the signed code. A block-wide extrema check on
the complete words guards publication, with scalar fallback for outliers.
Pinned and source paths retain their fused and separate operations.

BF16 projection reads immutable two-byte weights after geometry validation.
Activation rounding, separately rounded F32 products, F64 accumulation and final
F32 rounding retain their order. Every stored weight receives a finite check;
malformed/nonfinite/overflowing work clears output. One-column F32 adapter
projections use the same streaming principle without decoded-row materialization.

### Packed PQ2 consumption layout

Eligible baseline-NEON PQ2 projections prepare activation bytes in weight-digit
consumption order once per `PreparedMatvec`. Four two-bit fields of sixteen
packed weight bytes pair directly with four activation vectors. Two integer
accumulators preserve exact dots without DOTPROD/I8MM.

Selection requires original PQ2 and columns divisible by 256. Original Q8_K
blocks/scales/sums remain available to other formats/executors; PQ2's fourth
symbol is +2. Odd-group PQ2 and PTQ1 use Q8_0. Unsupported/scalar builds allocate
no derived layout.

Preparation resets logical layout length even before rejected dispatch; addresses
or retained capacity never authorize content reuse. Growth is fallible and errors
clear layout/output. Row workers borrow the single immutable allocation.

Each 128-weight block retains its scale order (pinned FMA; generic multiply/add)
and complete-dot absolute bound 32,768. Derived payload for `C` columns is
`C + 4 * C / 128` bytes: 5,280 bytes at width 5,120, additional to Q8_K scratch.
Capacity remains at its high water; weights are neither repacked nor expanded.

Tiled sibling projections use the largest eligible sibling's row count to
decide whether to prepare shared PQ2 data. A short first sibling can therefore
share preparation with a later eight-row kernel. CPU feature detection still
gates SDOT and I8MM. Batched row scheduling keeps complete eight-row groups
together even when there are more workers than groups. Each worker splits
only the active token outputs and binds its weight range once.

The PQ2 SDOT kernels enter the second half of their two-block loop for odd
counts. This shares the instruction body while preserving the number and
order of weight reads. PTQ1 recovers the first four trits from adjacent
base-three residues. For byte `v` and `n = (3 * v) mod 256`, the trit is
`(v >> 7) + (n < v) - 1`. The two terms count carries from doubling and
adding. The last trit keeps its threshold comparisons.

On I8MM, eight-row PQ2 kernels stream decoded row pairs into two- through
eight-token and sixteen-token panel dots. Each integer dot starts with the
negated activation sum modulo 2³². The native row and token pairs stay
together across blocks until final storage. Larger groups of complete
eight-token chunks retain their shared expanded weight tile.
An eligible singleton PQ2 or Q8_0 tail uses the
SDOT row path. Sixteen-row Q8_0 dots load each activation block once for
both groups of eight, following the supplied views even for nonadjacent
blocks. Scale application and finite-result checks still cover every lane.

## Packed KV validation

Packed-row encoding checks each input coordinate during the existing ordered
binary64 norm accumulation, before normalization or record publication. Portable
value accumulation checks each binary32 result during its update traversal,
omitting a separate read of the complete output row. Neither changes arithmetic
order, record bytes, cache precision, scratch admission or native ISA selection.
The public single-row helper still stages its complete result; scan-owned sums
remain private and permanently reject publication after a failed append.

After weight, complete record and weighted-scale validation, a scan-owned value
sum skips code decoding and channel updates when the weighted scale rounds to
either signed zero, including product underflow. Its initial positive-zero sum
and separate finite binary32 additions cannot create a negative-zero accumulator.
Public accumulation retains its ordinary arithmetic for caller-owned negative
zero. Corrupt zero-probability rows still reject and poison the private scan.

On ARM64, grouped K3/K4 scoring converts the current key directly to binary64
in the same loop used for cached keys. Heads and paired prompt queries share
that conversion. For two or four active K4 keys the scanner processes pairs
of 16-channel strips with one load of each widened query vector. Each key
and head retains its own sum and overflow result. For V4,
two active eight-channel strips fill one 16-code NEON lookup. Offsets identify
the next active rows even across gaps. An odd final row uses the single-row
decoder. Products and sums round separately in the original row order.

These source reductions require exact record/arithmetic and failure controls,
complete-model state/adapters/cancellation acceptance and matched whole-request
measurement before claiming X1 or X2 benefit.

## Finite logits and sampling

Complete decoder-output validation creates an immutable `FiniteLogits` view.
`Decoder::evaluate_finite_into` lets native/projected Qwen35 pass that proof to
Runtime, which verifies storage pointer, full extent and vocabulary size.
Custom decoders use a validating default. Foreign/partial views reject before
sampling/publication.

Greedy and fixed Swift top-20 selection can omit duplicate finite predicates.
Public sampling validates the entire slice, including losing candidates, before
RNG mutation. Custom `Sampler` implementations retain `sample` through the
default `sample_finite` adapter. Ingestion invalidates logits; failed continuation
restores validated output and sampler state.

Swift's bounded heap retains token-order ties and native probability/RNG order.
NEON visits winner-mask lanes in increasing token-ID order; nonfinite blocks
restore scalar rejection behavior. The fixed chain retains validated top-p
configuration, skips identity min-p-zero/temperature-one stages and reuses an
80-byte stack array of 20 unnormalized softmax weights. Top-p sums/divides in
F32; distribution resums retained weights in F64 and consumes its ordinary draw.
Singleton distributions still draw once. Generic stages remain independent.

## Attention locality

Pinned Swift has 24 query heads and four KV heads. Decode partitions workers by
complete six-head groups when the worker count does not exceed KV-head count;
larger policies retain finer partitions. Each group shares cached key conversion
and value traversal. Other geometries/source arithmetic use their own dispatch.

Six-head values use 64-channel tiles and 24 KiB of temporal accumulators.
The NEON packed path streams each cache row once per tile, widening two
rows of six probabilities together. It needs no context-sized list of row
references. Prompt softmax writes packed FP16 probabilities directly, and
the group checks their finiteness once before traversing channel tiles.
Paired prompt tokens use twelve 32-channel rows with the same payload. They share
the common FP16 prefix, while token one uses its F32 current value and token two
sees that position through committed FP16 plus its own F32 current value.
A single-token tail uses the six-head route. No future row is reachable.

Every channel retains sixteen temporal FMA lanes, padding signed-zero effects,
the native reduction tree, globally normalized F16 probabilities and sigmoid
gate order. Source arithmetic retains F32 products/F64 accumulation. Masked
attention runs the first zero FMA per affected lane (at most sixteen padding
steps); repeated zero FMAs are idempotent for finite values. Softmax retains the
partially masked score group and omits later all-zero groups.

Grouped reduction validates all heads before gated publication. Paired tiles
validate both rows before either output is published; malformed geometry rejects
before mutation. Eligible four-head NEON value tiles fuse the gate into their
final store, retaining their ordered partial-error publication. Scalar atomic
fallback retains its own failure boundary. These destinations are private graph
scratch; complete-request rollback governs committed state.

### Bounded attention score growth

Ordinary and tiled attention retain initialized score storage when the active
extent changes. Every consumed score is overwritten before softmax; unused
causal suffixes remain unread. Growth zeroes only newly exposed elements and
reserves geometrically, capped at the existing full-context score reservation.
Shrinking and retry reuse capacity. Allocation refusal preserves the old extent
and values; graph/request rollback keeps its existing ownership boundary.

Ordinary packed attention retains one row per worker partition; ordinary FP16
retains one per query head. Packed tiles reserve one row per token, and FP16 tiles
reserve four or six per token. A smaller call may retain capacity from a larger
admitted tile. No precision, head partition, ISA or admission charge changes.
Geometric growth can retain more capacity during early context than exact growth;
this change does not claim lower peak process RAM.

For sequential ingestion from empty state, fixed `R` score rows and `N` tokens,
the removed repeated zero initialization is `4 * R * N * (N - 1) / 2` bytes.
At four packed worker rows and 262,144 tokens this is 512 GiB minus 2 MiB of
source-level writes; four rows through 8,192 tokens remove 512 MiB minus 64 KiB.
The remaining newly exposed score initialization totals `4 * R * N` bytes.
These are operation counts, not measured memory traffic or request speedups;
allocator movement and all actual attention work remain separately charged.

Focused controls cover non-power-of-two ceilings, poisoned prior storage,
signed-zero/subnormal preservation, injected allocation refusal and retry, and
ordinary/tiled causal results across worker partitions, singleton and short
tails. Strict native/fallback compilation, full-model state/logits/adapters/
cancellation, resource/codegen review and matched X1/X2 complete-request benefit
remain pending before promotion of the selected execution path.

## Recurrent RMS weight admission

Each recurrent layer borrows its immutable RMS weights through one finite-weight
scope before traversing its value heads. Ordinary decode shares this borrow
across all heads; tiled prefill shares it across all heads and tokens in the
tile, including existing worker partitions. The square-accumulation pass omits
repeated weight loads and finite predicates. At Swift's 48 value heads and
128-channel normalization, ordinary decode replaces 6,144 such checks with 128
per recurrent layer. This source count establishes no device timing benefit.

The scope owns no allocation and keeps no pointer-keyed cache. Its immutable
borrow prevents weight mutation until all consumers join. Geometry, epsilon,
activation and result checks remain per operation; binary32 products, ordered
binary64 square sums, scale rounding, source/pinned multiply order and SwiGLU
remain unchanged. Public normalization retains defensive validation. Graph
loading already rejects nonfinite normalization vectors; private malformed
weight injection now rejects before recurrent matrix work. Failed disposable
deltas never alter committed state and valid retry replaces dirty scratch.

Focused controls compare both arithmetic profiles with independent normalization,
exercise scalar/NEON tails, signed zero/subnormals, invalid input/weights/epsilon,
failure publication and stale admission. A direct recurrent-layer control uses
defensive per-row/per-head kernels, serial execution and four workers when
enabled, malformed weights and late recurrence failure followed by recovery.
Native/fallback compilation, complete
model state/logit/adapter/cancellation parity, codegen/resources and matched
complete-request benefit remain independent qualification gates.

## Provisional GDN decode state

Pinned Swift CPU decode writes eight recurrent rows into unpublished
`LayerDelta::Recurrent.matrix`. Eligible baseline NEON uses that destination
for decay/update, avoiding a separate staging array and flush. Committed state
and checkpoints remain immutable sources. Unsupported/portable/tiled recurrence
uses defensive helpers.

Native refusal/nonfinite work replays the defensive helper from committed rows,
preserving error precedence. Failed deltas never become recurrence inputs;
retry overwrites dirty scratch. Arithmetic retains separate decay, four-register
FMA dots, `(value - dot_k) * beta`, fused update/query, with all eight key dots
before updates. Two four-row phases reuse sixteen accumulators.

Other one/four/eight-row helpers use staging capacity eight through width 128
and sixteen through width 256. Multi-token helpers reuse staging for decay/
update and combine finite masks before grouped publication. Floating pass/order
and scalar partial-failure replay remain intact. Direct convolution tiles read
immutable projection rows and write convolved SiLU values; unsupported shapes
retain complete raw staging. Conservative stack/scratch charges are unchanged.

Exact pinned tiled prefill admits each complete square 128/256-row head once,
including every immutable token's Q/K/V extent, and selects baseline NEON once.
Eight-row groups reuse the unchanged temporal kernel and private staging. A
failed group replays the existing defensive row-major path from committed source;
prior successful groups retain their ordinary publication. Source arithmetic,
unsupported geometry and feature-disabled targets retain their existing grouping.

For a multi-token provisional head the NEON kernel works through each group
in row pairs. It retains the first 16 cells of each row across steps, writes
the remaining blocks into the unpublished matrix, and flushes the retained
cells at the end. An intermediate overflow still triggers defensive replay
from committed state, even if a later step would yield a finite result.

### GDN Q/K normalization identity

Recurrent query and key normalization (`l2_norm_in_place` in
`src/kernels.rs`) retains the pinned clamped L2 formula (`ClampedL2`):
`scale = 1.0 / sqrt(sum(x^2)).max(epsilon)`. This preserves the pinned
`PrismML-Eng/llama.cpp` reference contract
(`73bfe6cc485554822f80c473a3c0c4f25e80f41b`) and pinned Swift model profile,
and intentionally rejects switching to `ggml-org/llama.cpp@5fdfa628`'s
additive-epsilon `rsqrt(sum(x^2) + epsilon)` (`AdditiveRsqrt`) formula. Any
future normalization change requires an explicit representation bump and paired
full-model parity controls.

## Suffix proposals

The opt-in suffix drafter uses reverse-Z matching with a maximum 64-token window
and 64-byte prefix table, alongside an online Ukkonen `SuffixTree` (`sync` /
`propose_into`) that maintains longest-match, most-recent-start proposals across
incremental extensions without re-scanning full token history. Both paths
preserve overlap and bound token equalities below
`2 * (history tokens + maximum match tokens)`.
`propose_lookup_then_fallback` composes suffix/lookup drafting ahead of a
secondary fallback drafter without allocating redundant scratch.
`AdaptiveSuffixDraft` gates low-confidence candidates, and `DraftTreeTopology`
computes 64-bit ancestor masks for parallel tree verification.

## Prefix-cache Marconi utility eviction

`Runtime` (`src/runtime.rs`) replaces pure FIFO checkpoint eviction with
Marconi/GDSF utility-driven selection using a monotonic aging floor and base
utility scaled from saved prefill/decode work (`tokens * (tokens + 64)`), reuse
frequency, and retained checkpoint bytes (`MARCONI_UTILITY_SCALE`), breaking ties
by least-recent `last_used_epoch`. `Runtime::prefix_cache_stats` exposes
cumulative `PrefixCacheStats` (`hits`, `misses`, `evictions`, `reused_tokens`)
across live-prefix, reusable-checkpoint, and prompt-end restorations.

## Constrained-decoding GSS and radix mask cache

Constrained decoding in `src/grammar/` pairs a Graph-Structured Stack
(`GrammarGss` with `GssCheckpoint` rollback for speculative branches), a shared
UTF-8 prefix trie over vocabulary spellings (`VocabularyRadixTrie`) that
evaluates common token prefixes once per step, and a state-keyed `BitSet` cache
(`GrammarMaskCache`) for allowed-token masks while preserving partial UTF-8
scalar semantics (`GrammarState::partial_utf8`).

Runtime copies at most eight proposals into a reused stack buffer and tracks
warm-buffer vs growth behavior through `Runtime::reallocation_witness`
(`ReallocationWitness`); public `SuffixDrafter::propose` returns independently
owned fallible storage. `SpeculativeStats` and `VerifiedRound` record
`draft_tokens_verified`, per-position `position_proposed`/`position_accepted`,
`accepted_len_histogram`, `bonus_tokens`, `correction_tokens`,
`fallback_tokens`, `replay_steps`, `replay_tokens`, `mean_accepted_length` and
`position_acceptance_rate`, exposed on `SwiftSession::last_speculative_stats`
(while `complete_with_timings` still rejects CPU speculation).
`cumulative_rejection_complement` computes `1.0 - prod_i(1.0 - r_i)` stably via
`ln_1p` and `exp_m1` over validated `[0.0, 1.0]` probabilities.

`Runtime::verify_draft_block_bounded` enforces `VerificationLimits`
(`max_new_tokens` and `stop_tokens`), and `GdnVerifyTape::replay_accepted_prefix`
stages replayed outputs atomically and rejects nonfinite elements before
mutating live recurrent matrices. A rejected proposal retains its validated
correction token without a second greedy vocabulary scan. Cancellation remains
checked around proposal/verification/correction, and request rollback includes
sampler state. [Sampled suffix verification](cpu-tiled-prefill.md#explicit-sampled-suffix-consumer)
defines the separate target-sampling contract.

## Adreno decode submissions

An eligible single-token decode can reuse one compact top-k Vulkan command
program. Its cutoff, attention path, adapter and residual activity and buffer
generation must still match. Flash decode switches from direct to split-K at
64 positions. From two through 32 splits, reusable commands read the checked
dispatch grid from the same per-token parameters as the partial and combine
kernels. Growth and rollback within that range reuse the recorded program.
Staged uploads use direct dispatch. Undrained tiles and adapter withdrawal
taper steps bypass reuse. Full logits and argmax retain separate entries.

Packed PQ2 shaders reduce independent integer dot products before applying
each half-block scale. Partial 16- and 32-token prefill tiles predicate the
inactive rows' dot products while keeping staging and both workgroup barriers
uniform across the workgroup.

Layer ranges are generated as needed. Host transfers on non-coherent memory
flush or invalidate the transferred range rounded out to device atom
boundaries and capped at the allocation end.

## Native-Q2 prefill and decode packets

Resident native-Q2 parameters are solved at preparation and reused by immutable
handles. Packet construction serializes each distinct resident geometry once,
then relocates member offsets/indices. Validation, activation deduplication,
output poisoning and operation order remain mandatory.

`NativeQ2Submitter::maximum_resident_token_batch` advertises single-packet
support. The default is one. Native sessions advertise ten when the existing
mapping fits the extended packet and eight otherwise. Accepted limits are
1/2/3/4/8/10. Unknown values select scalar submission without probing.
Only a limit of ten admits six- and ten-operation packets.

Resident sibling projections reuse the validated weight slots for each
group. Pairs and triples fill packets in token-major order, including across
token boundaries when the submitter supports four or more inputs. Six tokens
with three projections each use packets of 10 and 8 operations on an extended
session or 8, 8 and 2 on an eight-operation submitter. Smaller or unknown
multi-input limits keep each shared-input group together.

For a single projection with eight-operation support, `T` weight tiles and
`n` tokens, queue writes are
`T * (n / 8 + ceil((n % 8) / 4))` (integer division), while logical operations
remain `T * n`. Each token preserves column-tile addition order. Transient weights
pack once per token tile but retain single-operation queue submission.

Decode and singleton prefill batch consecutive resident weight tiles of
equal input width. A narrow column tail starts a new packet. The executor
reuses the caller's provisional output and preserves tile addition order.
Preparation releases packed scratch before allocating up to ten padded
output rows. For padded extent `P`, the resulting `40 * P` bytes fit the
existing `36 * P + 4 * P` reservation. Caller output and metadata remain charged.
Native descriptors validate dimensions, registry ownership, operation capacity,
sequence, ranges and finite output. Runtime checks padding and partial sums.
Counters advance only after packet validation/accumulation; later failure clears
all output and faults the executor without CPU replay.

These packets do not implement `N > 1` matrix solving.
`hvx_mv_params`, kernel `HTP_MM_KERNEL_HVX_QUANT_ROW_N1` (7), eight HVX workers,
VTCM layout and one-row descriptors are specific to `N=1`. Multirow solving
requires separate kernel/solver/stride/scratch/numerical and signed-device review.

### Native-Q2 finite-output evidence

Scalar and two/three-sibling resident single-token projections carry borrowed
evidence from the session's checked output copy. Exact ordered pointers/lengths
must match every output. Arbitrary submitters use a validating default; foreign,
reordered or partial evidence cannot waive checks. Nonfinite reported success
rejects as `native-rpc-contract-failed`, clears output and publishes no successful
counters. Submission errors preserve their own diagnostics.

The same evidence checks apply when the last one to three operations of a
sibling tile share a single token. Multi-input packets, transient weights,
fused FFN and partial rows retain independent validation. Fake-arena/queue
controls do not open a driver or execute a DSP graph.

## Exact hosted correctness gate

The owner-operated [Source checks workflow](../.github/workflows/source-checks.yml)
with `model_free: efficiency` selects hosted Windows ARM64/x64 and Linux ARM64.
Its exact-name inventory rejects missing, ignored, duplicate or failed controls.
Receipts bind revision, source/executable hashes and raw results. Strict Release
all-target Clippy and production linking remain separate workflow steps.

Independent controls cover decoded-row projections, full-vocabulary sampling,
attention padding/grouped values, checkpoint ownership, adapter provenance,
suffix search, GDN arithmetic/failure, bounded tokenization and mock native-Q2
layout/queue behavior. Synthetic controls do not establish full-model or
signed-device qualification.

## Post-0.1.59 source acceleration integration

Additional source-level headroom work integrated on `main` (awaiting hosted CI
and physical X1/X2 device qualification; no measured latency or throughput gain
is claimed from source reductions alone):

- **GDN and recurrent decode/prefill:** Single-pass 128-column GDN decode
  retaining six blocks in NEON registers plus two blocks in L1 stack with
  `prfm pldl1strm` lookahead and `stnp` non-temporal stores (`gdn128_aarch64`),
  register-resident multi-token temporal GDN prefill (`gdn_step_temporal_head_provisional`),
  and single-barrier 16-group `Conv1D + SiLU + ClampedL2 + GDN + Hadamard`
  decode dispatch in `graph.rs`.
- **NEON projections, quantization, Trellis and LoRA:** Single-pass fused
  `F32 -> Pq2Activation` NEON quantizer (`quantize_pq2_activation_pair`),
  bounded `prfm` lookahead in `PTQ1`/`PQ2`/`Q8_0` 8x8/row kernels, compile-time
  constant schedule specialization (`bits in {2, 3, 4}`) and 8-token batching in
  `trellis.rs`/`aarch64.rs`, 4-token batched and `RowParallelism` sparse LoRA A
  evaluation (`sparse.rs`), and 4-token batched `LoRA B` in-place prefill (`lora_fast.rs`).
- **Packed KV and FFN preparation:** Bounds-checked `prfm pldl1strm` lookahead
  in strided `K4`/`V4` scanners (`kv_quant.rs`), single-pass parallel
  `SwiGLU + Signed-FWHT-1024` per block across decode and prefill tiles
  (`ffn_preparation.rs`/`prefill.rs`), and eliminated per-page/inner-loop setup
  overhead in `quantized_kv.rs` and `attention_six.rs`.
- **Adreno Vulkan (`bonsai-adreno-vulkan`):** Opt-in `use_coopmat_prefill`
  wiring sharing one `pack_b_f16` across `PQ2_0` sibling projections, multi-token
  (`1..=32`) fused `FFN gate+up+SwiGLU` SPIR-V/dispatch tiling, non-blocking
  sibling projection and LoRA A/B barriers, and `staged_bank`-keyed pipelined
  decode command-buffer caching.
- **Hexagon NPU (`bonsai-hexagon-runtime` / `bonsai-hexagon-native`):** Byte-exact
  NEON `PQ2_0`/`PTQ1_0` HVX tile packers (`hexagon_pack.rs`) wired into
  `pack_native_chunk`, multi-rank (`1..=16`) VTCM FFN-chain LoRA side-branch
  interfaces, and `OverlappedPrefill` two-bank coordination on
  `CompositeProjectionExecutor`.
- **Worker pool, sampling, grammar and speculation:** `NativeRowPool` static
  no-wait dispatch specialization (`wait_for_workers<const HAS_WAIT: bool>`),
  `DECODE_ROW_ALIGN = 16` static row partitioning, parallel bit-exact 248K
  vocabulary scanning (`select_top_k_with_parallelism`,
  `greedy_argmax_with_parallelism`, `log_sum_exp_with_parallelism`), 64-bit
  word-skipping grammar logit masking (`apply_bitmask_to_logits`), and
  zero-reallocation warm-round `batch_rows` reuse in `sampled_speculation.rs`.

## Qualification

Before selecting an execution profile, retain exact-source PQ2 and separately
scoped PTQ1/adapter logits and complete-state comparisons, zero/nonzero adapter
scales, seeded output, reset, rollback and original-PQ2 recovery. Measure matched
complete requests/resources on the intended target, separating prompt ingestion,
first-token latency and generation intervals. ARM64 code generation/spills and
effective accelerator placement require independent review.

Use [building and validation](build-and-validation.md) for acceptance procedures
and [AGENTS.md](../AGENTS.md) for CI ownership and owner-device limits.
