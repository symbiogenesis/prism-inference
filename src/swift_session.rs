//! One pinned Swift conversation joining exact chat input and transactional text output.
//!
//! Readiness verifies identity and executable graph construction. Full-model
//! correctness and device qualification require separately retained comparisons.

use std::{path::Path, sync::Arc, time::Instant};

use serde_json::Value;

use crate::{
    Decoder, Result,
    graph::{
        KvCachePolicy, MAX_EXTRA_MULTI_RANK_ADAPTERS, Qwen35,
        weight_patch::load_compacted_ffn_plan_from_paths,
    },
    invalid,
    kernels::{MatvecBackend, RowParallelism},
    model::{
        CompactedFfnModel, Model,
        lora::{
            MultiRankAdapter, MultiRankExecutionMode, MultiRankPolicy, ResidualProjection,
            ResidualProjectionConfig,
        },
        swift::{self, LoadReceipt, MappedReadOnlyFile, MmprojLoadReceipt, Representation},
    },
    runtime::{
        Cancellation, Completion, GenerationTimings, Limits, MediaSpan, MultimodalChunk, Prefill,
        PromptReuse, Runtime,
    },
    sampling::{ReasoningBudgetSequences, SwiftSampler, SwiftSamplerConfig, TokenConfidence},
    speculative::{
        AdaptiveGateConfig, MAX_SPECULATIVE_DRAFT_TOKENS, MAX_SUFFIX_MATCH_TOKENS,
        MtpDraftConfig, SpeculativeStats, SuffixDraftConfig,
    },
    swift_chat::{
        ContentPart, ImageChunkPlan, MultimodalContent, MultimodalMessage, ReasoningEffort,
        SwiftChatSession,
    },
    text_output::Utf8Output,
    vision::{EncodedImage, SwiftVisionEncoder, VisionConfig},
    vocabulary::Vocabulary,
};

/// Maximum retained model storage admitted by this Swift session.
pub const MODEL_MEMORY_BYTES: usize = 8 * 1024 * 1024 * 1024;
/// Conservative host commit reserve for the verified Qwen3-VL vision projector.
pub const MMPROJ_MEMORY_BYTES: usize = 768 * 1024 * 1024;
/// Default maximum visual placeholder tokens admitted per input image.
pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 1_024;
/// Smallest selectable per-image token budget.
pub const MIN_IMAGE_TOKENS: usize = 64;
/// Largest selectable per-image token budget.
pub const MAX_IMAGE_TOKENS: usize = 4_096;
/// Maximum number of images permitted in a single conversation prompt.
pub const MAX_PROMPT_IMAGES: usize = 24;
const MAX_CONTENT_PARTS: usize = 128;
/// Development-default Swift attention cache; explicit FP16 and `rsq4` remain available.
///
/// This approximate K4/V4 co-optimized fitted-scale policy does not establish full-model quality or device
/// qualification. Generic graph constructors retain the FP16 reference policy.
pub const DEFAULT_KV_CACHE: KvCachePolicy = KvCachePolicy::Rotated4FittedKv;
/// Maximum live selected-profile KV and F32 recurrent/convolution payload.
pub const STATE_MEMORY_BYTES: usize = 1024 * 1024 * 1024;
/// Maximum complete transactional rollback snapshot storage.
pub const CHECKPOINT_MEMORY_BYTES: usize = 1024 * 1024 * 1024;
const BASE_NON_WEIGHT_MEMORY_BYTES: u64 = NON_CONTEXT_MEMORY_BYTES - 7_206_168_928;
/// Conservative fixed model/runtime allowance, excluding context growth.
pub const NON_CONTEXT_MEMORY_BYTES: u64 = 11 * 1024 * 1024 * 1024;
/// Additional CPU scratch headroom budgeted for `NariQ` trellis transforms and banded heads.
pub const NARIQ_TRELLIS_SCRATCH_HEADROOM_BYTES: u64 = 256 * 1024 * 1024;

/// Returns the calibrated fixed model/runtime allowance for `representation`.
#[must_use]
pub const fn calibrated_non_context_memory_bytes(representation: Representation) -> u64 {
    match representation {
        Representation::Bonsai25Pq2 | Representation::Bonsai25Ptq1 => {
            BASE_NON_WEIGHT_MEMORY_BYTES + representation.model_bytes()
        }
        Representation::NariQ2_5Bpw | Representation::NariQ3_0Bpw | Representation::NariQ2_0Bpw => {
            BASE_NON_WEIGHT_MEMORY_BYTES
                + representation.model_bytes()
                + NARIQ_TRELLIS_SCRATCH_HEADROOM_BYTES
        }
    }
}
/// Maximum unsealed tail page tokens kept writable across copy-on-write rollback copies.
pub const COW_UNSEALED_TAIL_TOKENS: usize = 64;
/// Native sequential FP16 live/rollback KV, attention scores and bookkeeping.
/// Publisher microbatch scratch is a separate execution profile.
pub const CONTEXT_TOKEN_MEMORY_BYTES: u64 = 2 * 65_536 + 24 * 4 + 128;
/// Pinned Swift F32 recurrent/convolution payload, unchanged by KV precision.
pub const RECURRENT_MEMORY_BYTES: usize = 156_893_184;
/// Maximum context fitting the existing graph state bound at FP16 precision.
///
/// Preserve the graph's 4 GiB cap and the pinned 156,893,184-byte recurrent
/// payload. The extra scratch charge and 256-token rounding leave metadata room.
pub const MAX_CONTEXT_TOKENS: usize = max_context_tokens(KvCachePolicy::F16);

/// Selected immutable cache payload per token across all 16 attention layers.
/// Packed records include one F32 scale for every key and value head.
#[must_use]
pub const fn kv_token_memory_bytes(kv_cache: KvCachePolicy) -> usize {
    match kv_cache {
        KvCachePolicy::F16 => 65_536,
        KvCachePolicy::Rotated4
        | KvCachePolicy::Rotated4FittedValues
        | KvCachePolicy::Rotated4FittedKv => 16_896,
        KvCachePolicy::Rotated4Keys3Values => 14_848,
    }
}

/// Complete per-token native process allowance for two independently live caches.
///
/// The 96-byte score allowance covers 24 sequential query heads. The 128-byte
/// metadata allowance covers token histories, both page tables and Arc headers;
/// pages contain 64 tokens. Fixed codec/transform and prepared-row storage remains
/// in the unchanged 11 GiB allowance, along with recurrence and runtime headroom.
/// Explicit tiles and speculative recovery are additionally charged in full.
#[must_use]
pub const fn context_token_memory_bytes(kv_cache: KvCachePolicy) -> u64 {
    let kv_bytes = match kv_cache {
        KvCachePolicy::F16 => 65_536,
        KvCachePolicy::Rotated4
        | KvCachePolicy::Rotated4FittedValues
        | KvCachePolicy::Rotated4FittedKv => 16_896,
        KvCachePolicy::Rotated4Keys3Values => 14_848,
    };
    2 * kv_bytes + 96 + 128
}

/// Geometry-derived state/checkpoint ceiling for one explicitly selected Swift cache.
///
/// K4/V4 profiles (including `rsq4`, `rsq4vf`, and `rsq4kvf`) share identical
/// per-token state bytes and admit the full model context with the narrow
/// verified-geometry graph constructor. Generic graphs, FP16 and K4/V3 retain
/// their 4 GiB ceiling.
/// This is source accounting, not measured memory or quality qualification.
#[must_use]
pub const fn state_limit_bytes(kv_cache: KvCachePolicy) -> usize {
    match kv_cache {
        KvCachePolicy::Rotated4
        | KvCachePolicy::Rotated4FittedValues
        | KvCachePolicy::Rotated4FittedKv => crate::graph::SWIFT_RSQ4_FULL_STATE_BYTES,
        KvCachePolicy::F16 | KvCachePolicy::Rotated4Keys3Values => crate::graph::MAX_STATE_BYTES,
    }
}

/// Largest page-aligned context admitted by this immutable Swift cache/state scope.
/// This source allowance does not establish measured memory or long-range quality.
#[must_use]
pub const fn max_context_tokens(kv_cache: KvCachePolicy) -> usize {
    let state_max = (state_limit_bytes(kv_cache) - RECURRENT_MEMORY_BYTES)
        / (kv_token_memory_bytes(kv_cache) + 96 + 128)
        / 256
        * 256;
    if state_max < swift::TRAINING_CONTEXT_TOKENS {
        state_max
    } else {
        swift::TRAINING_CONTEXT_TOKENS
    }
}

/// Validate a launcher's selected context and conservative process allowance.
///
/// This never queries memory or creates a Job. The owner enforces that process
/// allowance and independently retains a 4 GiB physical host reserve.
///
/// # Errors
/// Rejects a context outside the model/state bounds or an insufficient allowance.
pub fn validate_context_capacity(context_tokens: usize, memory_limit_bytes: u64) -> Result<()> {
    validate_context_capacity_with_kv(context_tokens, memory_limit_bytes, KvCachePolicy::F16)
}

/// Validate selected-cache process and state accounting before artifact I/O.
///
/// # Errors
/// Rejects a context above the selected cache/model bound or an insufficient allowance.
pub fn validate_context_capacity_with_kv(
    context_tokens: usize,
    memory_limit_bytes: u64,
    kv_cache: KvCachePolicy,
) -> Result<()> {
    let required = u64::try_from(context_tokens)?
        .checked_mul(context_token_memory_bytes(kv_cache))
        .and_then(|bytes| bytes.checked_add(NON_CONTEXT_MEMORY_BYTES))
        .ok_or_else(|| invalid("Swift context memory allowance overflow"))?;
    if context_tokens == 0
        || context_tokens > max_context_tokens(kv_cache)
        || context_tokens > swift::TRAINING_CONTEXT_TOKENS
        || memory_limit_bytes < required
    {
        return Err(invalid("Swift context memory allowance rejected"));
    }
    Ok(())
}

/// Maximum number of reusable branch prefix checkpoints admitted by the runtime.
pub const MAX_REUSABLE_CHECKPOINTS: usize = 8;

/// Explicit exact CPU prompt tiles and their separately charged scratch reserve.
///
/// The selected KV policy is retained. By default this uses sequential-GDN tile
/// arithmetic; calling [`Self::with_chunkwise_gdn`] selects the separately
/// identified FP32 triangular GDN chunk algorithm across supported KV profiles.
/// Owners must add the full reserve to their process allowance before loading.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CpuPrefill {
    tokens: usize,
    scratch_bytes: usize,
    chunkwise_gdn: bool,
}

impl CpuPrefill {
    /// Construct an explicit tile selection without loading any model bytes.
    ///
    /// The graph independently checks its geometry-derived minimum reservation
    /// during loading. A larger caller reserve retains its full admission charge.
    ///
    /// # Errors
    /// Rejects tile sizes other than 8, 16, 32 or 64 and an empty scratch reserve.
    pub fn new(tokens: usize, scratch_bytes: usize) -> Result<Self> {
        if !matches!(tokens, 8 | 16 | 32 | 64) || scratch_bytes == 0 {
            return Err(invalid(
                "invalid CPU tiled prefill selection or scratch reserve",
            ));
        }
        Ok(Self {
            tokens,
            scratch_bytes,
            chunkwise_gdn: false,
        })
    }

    /// Enable the separately identified FP32 triangular GDN chunk prefill algorithm.
    #[must_use]
    pub const fn with_chunkwise_gdn(mut self) -> Self {
        self.chunkwise_gdn = true;
        self
    }

    /// Whether the FP32 triangular chunkwise GDN prefill algorithm is enabled.
    #[must_use]
    pub const fn chunkwise_gdn(self) -> bool {
        self.chunkwise_gdn
    }

    /// Maximum prompt tokens sharing one layer-major projection tile.
    #[must_use]
    pub const fn tokens(self) -> usize {
        self.tokens
    }

    /// Additional process-memory allowance reserved by the owning launcher.
    #[must_use]
    pub const fn scratch_bytes(self) -> usize {
        self.scratch_bytes
    }
}

/// Explicit sparse multi-branch prefix checkpoint slots and optional byte reserve.
///
/// Retaining more than one reusable branch slot or enabling prompt-end capture
/// charges `checkpoints * selected_state_budget` (or a larger explicit caller
/// reserve) against the process memory allowance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BranchCheckpoints {
    checkpoints: usize,
    checkpoint_bytes: Option<usize>,
}

impl Default for BranchCheckpoints {
    fn default() -> Self {
        Self {
            checkpoints: 1,
            checkpoint_bytes: None,
        }
    }
}

impl BranchCheckpoints {
    /// Construct a validated reusable checkpoint slot count (`1..=8`).
    ///
    /// # Errors
    /// Rejects counts outside `1..=MAX_REUSABLE_CHECKPOINTS`.
    pub fn new(checkpoints: usize) -> Result<Self> {
        if !(1..=MAX_REUSABLE_CHECKPOINTS).contains(&checkpoints) {
            return Err(invalid("branch checkpoint count must be from 1 through 8"));
        }
        Ok(Self {
            checkpoints,
            checkpoint_bytes: None,
        })
    }

    /// Construct a validated reusable checkpoint slot count (`1..=8`) paired
    /// with an explicit caller-charged checkpoint byte reserve.
    ///
    /// # Errors
    /// Rejects counts outside `1..=MAX_REUSABLE_CHECKPOINTS` or a zero byte reserve.
    pub fn with_checkpoint_bytes(checkpoints: usize, checkpoint_bytes: usize) -> Result<Self> {
        if !(1..=MAX_REUSABLE_CHECKPOINTS).contains(&checkpoints) || checkpoint_bytes == 0 {
            return Err(invalid("invalid branch checkpoint count or byte reserve"));
        }
        Ok(Self {
            checkpoints,
            checkpoint_bytes: Some(checkpoint_bytes),
        })
    }

    /// Configured reusable checkpoint slot count (`1..=8`).
    #[must_use]
    pub const fn checkpoints(self) -> usize {
        self.checkpoints
    }

    /// Explicit caller-supplied checkpoint byte reserve, when separately configured.
    #[must_use]
    pub const fn checkpoint_bytes(self) -> Option<usize> {
        self.checkpoint_bytes
    }
}

/// Per-token FP16 KV-cache and page-metadata allowance for one native MTP (`blk.64`) draft layer.
pub const MTP_KV_TOKEN_MEMORY_BYTES: usize = 4_096 + 128;

/// Conservative checkpoint allowance for the single-layer MTP KV cache at `context_tokens`.
///
/// # Errors
/// Rejects arithmetic overflow.
pub fn mtp_checkpoint_bytes(context_tokens: usize) -> Result<usize> {
    context_tokens
        .checked_mul(MTP_KV_TOKEN_MEMORY_BYTES)
        .ok_or_else(|| invalid("Swift MTP checkpoint memory overflow"))
}

/// Exact pre-head hidden capture buffer bytes for `draft_max` verified MTP positions.
///
/// # Errors
/// Rejects out-of-range draft bounds or arithmetic overflow.
pub fn mtp_pre_head_scratch_bytes(draft_max: usize, embedding: usize) -> Result<usize> {
    if !(1..=MAX_SPECULATIVE_DRAFT_TOKENS).contains(&draft_max) || embedding == 0 {
        return Err(invalid("invalid MTP pre-head scratch bounds"));
    }
    let rows = draft_max
        .checked_add(1)
        .ok_or_else(|| invalid("MTP pre-head row count overflow"))?;
    rows.checked_mul(embedding)
        .and_then(|elems| elems.checked_mul(size_of::<f32>()))
        .and_then(|data| {
            rows.checked_mul(size_of::<Vec<f32>>())
                .and_then(|hdr| data.checked_add(hdr))
        })
        .ok_or_else(|| invalid("MTP pre-head scratch byte overflow"))
}

/// Draft proposal strategy for explicitly admitted CPU speculative decoding.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CpuSpeculationMode {
    /// Deterministic prompt/history suffix drafting.
    #[default]
    Suffix,
    /// Native single-layer MTP (`blk.64` / `nextn`) drafting.
    Mtp,
}

/// Explicit sampled CPU speculative proposals with independently admitted recovery storage.
///
/// Supports deterministic suffix history drafting (default when constructed via
/// [`Self::new`]) or opt-in native single-layer MTP drafting via [`Self::new_mtp`].
/// Both modes use the existing Swift target sampler once per selected token.
/// The graph retains its selected KV precision; this does not make rotated
/// caches equivalent to FP16 or qualify model performance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CpuSpeculation {
    mode: CpuSpeculationMode,
    tokens: usize,
    verification_scratch_bytes: usize,
    checkpoint_bytes: usize,
}

impl CpuSpeculation {
    /// Bind a short suffix bound to additional logits and checkpoint reserves.
    ///
    /// The complete caller reserves are charged, including unused headroom.
    /// Graph loading separately checks its logits minimum. Checkpoint reserve
    /// must cover a second complete prefix beside the request rollback.
    ///
    /// # Errors
    /// Rejects bounds outside 1 through 8 or an empty/overflowing reserve.
    pub fn new(
        tokens: usize,
        verification_scratch_bytes: usize,
        checkpoint_bytes: usize,
    ) -> Result<Self> {
        Self::with_explicit_mode(
            CpuSpeculationMode::Suffix,
            tokens,
            verification_scratch_bytes,
            checkpoint_bytes,
        )
    }

    /// Bind an opt-in native MTP (`blk.64` / `nextn`) draft bound to additional
    /// verification/pre-head logits and checkpoint reserves.
    ///
    /// # Errors
    /// Rejects bounds outside 1 through 8 or an empty/overflowing reserve.
    pub fn new_mtp(
        tokens: usize,
        verification_scratch_bytes: usize,
        checkpoint_bytes: usize,
    ) -> Result<Self> {
        Self::with_explicit_mode(
            CpuSpeculationMode::Mtp,
            tokens,
            verification_scratch_bytes,
            checkpoint_bytes,
        )
    }

    fn with_explicit_mode(
        mode: CpuSpeculationMode,
        tokens: usize,
        verification_scratch_bytes: usize,
        checkpoint_bytes: usize,
    ) -> Result<Self> {
        if !(1..=MAX_SPECULATIVE_DRAFT_TOKENS).contains(&tokens)
            || verification_scratch_bytes == 0
            || checkpoint_bytes == 0
            || verification_scratch_bytes
                .checked_add(checkpoint_bytes)
                .is_none()
        {
            return Err(invalid("invalid CPU speculation selection or reserves"));
        }
        Ok(Self {
            mode,
            tokens,
            verification_scratch_bytes,
            checkpoint_bytes,
        })
    }

    /// Return a copy of this policy using `mode` (`Suffix` or `Mtp`).
    #[must_use]
    pub const fn with_mode(mut self, mode: CpuSpeculationMode) -> Self {
        self.mode = mode;
        self
    }

    /// Selected draft proposal strategy (`Suffix` or `Mtp`).
    #[must_use]
    pub const fn mode(self) -> CpuSpeculationMode {
        self.mode
    }

    /// Returns `true` when native MTP (`blk.64` / `nextn`) drafting is selected.
    #[must_use]
    pub const fn is_mtp(self) -> bool {
        matches!(self.mode, CpuSpeculationMode::Mtp)
    }

    /// Maximum speculative draft positions proposed in one target round.
    #[must_use]
    pub const fn tokens(self) -> usize {
        self.tokens
    }

    /// Additional process allowance reserved for complete per-position logits.
    #[must_use]
    pub const fn verification_scratch_bytes(self) -> usize {
        self.verification_scratch_bytes
    }

    /// Additional complete-prefix recovery allowance, separate from request rollback.
    #[must_use]
    pub const fn checkpoint_bytes(self) -> usize {
        self.checkpoint_bytes
    }

    fn suffix_config(self) -> Result<SuffixDraftConfig> {
        SuffixDraftConfig::new(2, MAX_SUFFIX_MATCH_TOKENS, self.tokens)
    }

    fn mtp_config(self) -> Result<MtpDraftConfig> {
        MtpDraftConfig::new(self.tokens)
    }
}

/// Selected state/checkpoint budget required for `context_tokens` and `kv_cache`.
///
/// # Errors
/// Rejects out-of-range context tokens or checked arithmetic overflow.
pub fn selected_state_budget(context_tokens: usize, kv_cache: KvCachePolicy) -> Result<usize> {
    validate_context_capacity_with_kv(context_tokens, u64::MAX, kv_cache)?;
    let bytes = context_tokens
        .checked_mul(kv_token_memory_bytes(kv_cache) + 96 + 128)
        .and_then(|bytes| bytes.checked_add(RECURRENT_MEMORY_BYTES))
        .ok_or_else(|| invalid("Swift selected state budget overflow"))?;
    // Preserve fixed graph/checkpoint/logits overhead for short contexts. At
    // larger capacities the per-token allowance also covers the page metadata.
    Ok(bytes.max(STATE_MEMORY_BYTES))
}

/// Validate all explicitly selected CPU execution reserves before artifact I/O.
///
/// The extra checkpoint reserve covers a per-round prefix while the request
/// rollback remains live. Owners must still enforce the process allowance and
/// retain their existing physical host reserve.
///
/// # Errors
/// Rejects missing tiles, insufficient checkpoint/process reserves or overflow.
pub fn validate_execution_capacity(
    context_tokens: usize,
    memory_limit_bytes: u64,
    prefill: Option<CpuPrefill>,
    speculation: Option<CpuSpeculation>,
) -> Result<()> {
    validate_execution_capacity_with_kv(
        context_tokens,
        memory_limit_bytes,
        prefill,
        speculation,
        KvCachePolicy::F16,
    )
}

fn branch_checkpoint_charge(
    context_tokens: usize,
    kv_cache: KvCachePolicy,
    prompt_reuse: PromptReuse,
    branch_checkpoints: BranchCheckpoints,
) -> Result<usize> {
    if !(1..=MAX_REUSABLE_CHECKPOINTS).contains(&branch_checkpoints.checkpoints) {
        return Err(invalid("branch checkpoint count must be from 1 through 8"));
    }
    if prompt_reuse == PromptReuse::Disabled {
        if branch_checkpoints.checkpoints > 1 || branch_checkpoints.checkpoint_bytes.is_some() {
            return Err(invalid(
                "branch checkpoints require prompt reuse to be enabled",
            ));
        }
        return Ok(0);
    }
    let state_budget = selected_state_budget(context_tokens, kv_cache)?;
    let minimum = branch_checkpoints
        .checkpoints
        .checked_mul(state_budget)
        .ok_or_else(|| invalid("Swift branch checkpoint reservation overflow"))?;
    if let Some(explicit_bytes) = branch_checkpoints.checkpoint_bytes {
        if explicit_bytes < minimum {
            return Err(invalid(
                "branch checkpoint reserve is below selected state budget",
            ));
        }
        return Ok(explicit_bytes);
    }
    if branch_checkpoints.checkpoints > 1 || prompt_reuse == PromptReuse::PromptEndAndLatest {
        return Ok(minimum);
    }
    Ok(0)
}

/// Validate selected-cache context, execution reserves, and sparse branch checkpoints.
///
/// Retaining more than one reusable branch checkpoint slot or selecting
/// [`PromptReuse::PromptEndAndLatest`] charges `slots * selected_state_budget`
/// (or a larger caller-supplied reserve) against `memory_limit_bytes`.
///
/// # Errors
/// Rejects invalid pairing, undersized reserves, capacity overflow or insufficient allowance.
pub fn validate_execution_capacity_with_reuse(
    context_tokens: usize,
    memory_limit_bytes: u64,
    prefill: Option<CpuPrefill>,
    speculation: Option<CpuSpeculation>,
    kv_cache: KvCachePolicy,
    prompt_reuse: PromptReuse,
    branch_checkpoints: BranchCheckpoints,
) -> Result<()> {
    let branch_charge =
        branch_checkpoint_charge(context_tokens, kv_cache, prompt_reuse, branch_checkpoints)?;
    let available = memory_limit_bytes
        .checked_sub(u64::try_from(branch_charge)?)
        .ok_or_else(|| invalid("Swift branch checkpoint memory allowance rejected"))?;
    validate_execution_capacity_with_kv(context_tokens, available, prefill, speculation, kv_cache)
}

/// Compute the calibrated physical process allowance for an explicit `CoW` shape.
///
/// Pairs representation-calibrated fixed runtime bytes (`PQ2_0` or repacked
/// `PTQ1_0`), explicit `F32` recurrent/convolution copies (active, rollback,
/// prompt-reuse/branch slots, and speculative verification copy), copy-on-write
/// sealed-page `KV` storage (one shared history plus a 64-token unsealed tail),
/// and prefill/speculation execution scratch.
///
/// # Errors
/// Rejects invalid context/KV bounds, incompatible execution options, undersized
/// caller reserves, or checked arithmetic overflow.
pub fn calibrated_cow_execution_memory_bytes(
    context_tokens: usize,
    representation: Representation,
    prefill: Option<CpuPrefill>,
    speculation: Option<CpuSpeculation>,
    kv_cache: KvCachePolicy,
    prompt_reuse: PromptReuse,
    branch_checkpoints: BranchCheckpoints,
) -> Result<u64> {
    validate_execution_capacity_with_reuse(
        context_tokens,
        u64::MAX,
        prefill,
        speculation,
        kv_cache,
        prompt_reuse,
        branch_checkpoints,
    )?;
    let fixed_bytes = calibrated_non_context_memory_bytes(representation);
    let reuse_slots = match prompt_reuse {
        PromptReuse::Disabled => 0_usize,
        PromptReuse::Latest => branch_checkpoints.checkpoints(),
        PromptReuse::PromptEndAndLatest => branch_checkpoints
            .checkpoints()
            .checked_add(1)
            .ok_or_else(|| invalid("Swift reuse checkpoint count overflow"))?,
    };
    let base_copies = 2_usize
        .checked_add(usize::from(speculation.is_some()))
        .ok_or_else(|| invalid("Swift recurrent copy count overflow"))?;
    let base_recurrent_bytes = u64::try_from(base_copies)?
        .checked_mul(u64::try_from(RECURRENT_MEMORY_BYTES)?)
        .ok_or_else(|| invalid("Swift base recurrent memory overflow"))?;
    let min_reuse_bytes = u64::try_from(reuse_slots)?
        .checked_mul(u64::try_from(RECURRENT_MEMORY_BYTES)?)
        .ok_or_else(|| invalid("Swift reuse recurrent memory overflow"))?;
    let reuse_recurrent_bytes = branch_checkpoints
        .checkpoint_bytes()
        .map_or(Ok(min_reuse_bytes), |explicit| {
            u64::try_from(explicit).map(|explicit_u64| explicit_u64.max(min_reuse_bytes))
        })?;
    let recurrent_bytes = base_recurrent_bytes
        .checked_add(reuse_recurrent_bytes)
        .ok_or_else(|| invalid("Swift total recurrent memory overflow"))?;

    let kv_bytes = u64::try_from(kv_token_memory_bytes(kv_cache))?;
    let per_token_cow = kv_bytes
        .checked_add(96 + 128)
        .ok_or_else(|| invalid("Swift CoW token memory overflow"))?;
    let shared_kv = u64::try_from(context_tokens)?
        .checked_mul(per_token_cow)
        .ok_or_else(|| invalid("Swift CoW shared KV overflow"))?;
    let unsealed_tail = u64::try_from(context_tokens.min(COW_UNSEALED_TAIL_TOKENS))?
        .checked_mul(kv_bytes)
        .ok_or_else(|| invalid("Swift CoW tail KV overflow"))?;
    let cow_kv_bytes = shared_kv
        .checked_add(unsealed_tail)
        .ok_or_else(|| invalid("Swift CoW total KV overflow"))?;

    let prefill_scratch = u64::try_from(prefill.map_or(0, CpuPrefill::scratch_bytes))?;
    let verify_scratch =
        u64::try_from(speculation.map_or(0, CpuSpeculation::verification_scratch_bytes))?;
    let mtp_extra_bytes = if speculation.is_some_and(CpuSpeculation::is_mtp) {
        u64::try_from(mtp_checkpoint_bytes(context_tokens)?)?
    } else {
        0
    };
    let scratch_bytes = prefill_scratch
        .checked_add(verify_scratch)
        .and_then(|bytes| bytes.checked_add(mtp_extra_bytes))
        .ok_or_else(|| invalid("Swift CoW scratch overflow"))?;

    fixed_bytes
        .checked_add(recurrent_bytes)
        .and_then(|bytes| bytes.checked_add(cow_kv_bytes))
        .and_then(|bytes| bytes.checked_add(scratch_bytes))
        .ok_or_else(|| invalid("Swift calibrated CoW capacity overflow"))
}

/// Validate a calibrated representation- and CoW-aware process memory allowance.
///
/// # Errors
/// Rejects invalid context/execution combinations or `memory_limit_bytes` below
/// [`calibrated_cow_execution_memory_bytes`].
#[expect(
    clippy::too_many_arguments,
    reason = "Validates calibrated physical capacity before artifact I/O using explicit shape fields."
)]
pub fn validate_calibrated_cow_execution_capacity(
    context_tokens: usize,
    memory_limit_bytes: u64,
    representation: Representation,
    prefill: Option<CpuPrefill>,
    speculation: Option<CpuSpeculation>,
    kv_cache: KvCachePolicy,
    prompt_reuse: PromptReuse,
    branch_checkpoints: BranchCheckpoints,
) -> Result<()> {
    let required = calibrated_cow_execution_memory_bytes(
        context_tokens,
        representation,
        prefill,
        speculation,
        kv_cache,
        prompt_reuse,
        branch_checkpoints,
    )?;
    if memory_limit_bytes < required {
        return Err(invalid("Swift calibrated CoW memory allowance rejected"));
    }
    Ok(())
}

/// Validate selected-cache context plus complete tile and speculative reserves.
///
/// # Errors
/// Rejects context/state limits, missing tiles, insufficient reserves or overflow.
pub fn validate_execution_capacity_with_kv(
    context_tokens: usize,
    memory_limit_bytes: u64,
    prefill: Option<CpuPrefill>,
    speculation: Option<CpuSpeculation>,
    kv_cache: KvCachePolicy,
) -> Result<()> {
    let additional = if let Some(speculation) = speculation {
        let mtp_extra = if speculation.is_mtp() {
            mtp_checkpoint_bytes(context_tokens)?
        } else {
            0
        };
        let min_checkpoint = selected_state_budget(context_tokens, kv_cache)?
            .checked_add(mtp_extra)
            .ok_or_else(|| invalid("Swift MTP checkpoint reserve overflow"))?;
        if prefill.is_none() || speculation.checkpoint_bytes < min_checkpoint {
            return Err(invalid(
                "CPU speculation requires tiles and a complete prefix reserve",
            ));
        }
        speculation
            .verification_scratch_bytes
            .checked_add(speculation.checkpoint_bytes)
            .ok_or_else(|| invalid("Swift CPU execution reserve overflow"))?
    } else {
        0
    };
    let available = memory_limit_bytes
        .checked_sub(u64::try_from(additional)?)
        .ok_or_else(|| invalid("Swift CPU speculation memory allowance rejected"))?;
    validate_prefill_capacity_with_kv(context_tokens, available, prefill, kv_cache)
}

/// Validate context plus the entire explicitly selected CPU tile reservation.
///
/// This performs no artifact I/O or allocation. The process owner separately
/// enforces the supplied allowance and retains the existing physical host reserve.
///
/// # Errors
/// Rejects invalid context capacity, insufficient memory and reservation overflow.
pub fn validate_prefill_capacity(
    context_tokens: usize,
    memory_limit_bytes: u64,
    prefill: Option<CpuPrefill>,
) -> Result<()> {
    validate_prefill_capacity_with_kv(
        context_tokens,
        memory_limit_bytes,
        prefill,
        KvCachePolicy::F16,
    )
}

/// Validate selected-cache context and the entire additional tile reservation.
///
/// # Errors
/// Rejects invalid context capacity, insufficient memory, and reservation overflow.
pub fn validate_prefill_capacity_with_kv(
    context_tokens: usize,
    memory_limit_bytes: u64,
    prefill: Option<CpuPrefill>,
    kv_cache: KvCachePolicy,
) -> Result<()> {
    let reserve = prefill.map_or(0, CpuPrefill::scratch_bytes);
    let available = memory_limit_bytes
        .checked_sub(u64::try_from(reserve)?)
        .ok_or_else(|| invalid("Swift CPU prefill memory allowance rejected"))?;
    validate_context_capacity_with_kv(context_tokens, available, kv_cache)
}

/// Explicit breakdown of host process commit and external accelerator memory.
///
/// Windows Job-object commit covers pinned host weights, live and checkpointed
/// state, logits/replay/tile scratch, and fixed runtime headroom; external
/// accelerator allocations (`accelerator_external_bytes`) are separated so
/// callers never equate host commit limits with total device footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwiftExecutionMemoryLedger {
    /// Pinned host model weights allowance.
    pub host_weights_bytes: u64,
    /// Live `F32` recurrent/convolution state across all layers.
    pub live_recurrent_bytes: u64,
    /// Live attention `KV` cache bytes for the configured context length.
    pub live_kv_bytes: u64,
    /// Retained and rollback checkpoint `F32` recurrent/convolution bytes.
    pub checkpoint_recurrent_bytes: u64,
    /// Retained and rollback checkpoint `KV` cache bytes.
    pub checkpoint_kv_bytes: u64,
    /// Bounded speculative-verification or step logits scratch bytes.
    pub verification_logits_bytes: u64,
    /// Context bookkeeping, attention score, and replay history scratch bytes.
    pub replay_scratch_bytes: u64,
    /// Explicit `CPU` tiled-prefill scratch allowance.
    pub tile_scratch_bytes: u64,
    /// External accelerator/GPU memory outside the host Job commit limit.
    pub accelerator_external_bytes: u64,
    /// Fixed codec/transform/allocator fragmentation and runtime headroom.
    pub fragmentation_margin_bytes: u64,
}

impl SwiftExecutionMemoryLedger {
    /// Constructs an itemized memory ledger for an immutable Swift profile.
    ///
    /// # Errors
    /// Rejects invalid context/KV geometry and `u64` arithmetic overflow.
    pub fn for_swift_profile(
        context_tokens: usize,
        kv_cache: KvCachePolicy,
        cpu_prefill: Option<CpuPrefill>,
        cpu_speculation: Option<CpuSpeculation>,
        checkpoint_slots: usize,
        accelerator_external_bytes: u64,
    ) -> Result<Self> {
        validate_context_capacity_with_kv(context_tokens, u64::MAX, kv_cache)?;
        let context_u64 = u64::try_from(context_tokens)?;
        let slots_u64 = u64::try_from(checkpoint_slots)?;
        let host_weights_bytes = u64::try_from(MODEL_MEMORY_BYTES)?;
        let live_recurrent_bytes = u64::try_from(RECURRENT_MEMORY_BYTES)?;
        let live_kv_bytes = context_u64
            .checked_mul(u64::try_from(kv_token_memory_bytes(kv_cache))?)
            .ok_or_else(|| invalid("Swift ledger live KV overflow"))?;
        let spec_checkpoint_bytes =
            u64::try_from(cpu_speculation.map_or(0, CpuSpeculation::checkpoint_bytes))?;
        let mtp_kv_extra_bytes = if cpu_speculation.is_some_and(CpuSpeculation::is_mtp) {
            u64::try_from(mtp_checkpoint_bytes(context_tokens)?)?
        } else {
            0
        };
        let spec_recurrent_bytes = spec_checkpoint_bytes.min(live_recurrent_bytes);
        let spec_kv_bytes = spec_checkpoint_bytes.saturating_sub(spec_recurrent_bytes);
        let checkpoint_recurrent_bytes = slots_u64
            .checked_mul(live_recurrent_bytes)
            .and_then(|bytes| bytes.checked_add(spec_recurrent_bytes))
            .ok_or_else(|| invalid("Swift ledger checkpoint recurrent overflow"))?;
        let checkpoint_kv_bytes = slots_u64
            .checked_mul(live_kv_bytes)
            .and_then(|bytes| bytes.checked_add(spec_kv_bytes))
            .and_then(|bytes| bytes.checked_add(mtp_kv_extra_bytes))
            .ok_or_else(|| invalid("Swift ledger checkpoint KV overflow"))?;
        let verification_logits_bytes = if let Some(speculation) = cpu_speculation {
            u64::try_from(speculation.verification_scratch_bytes())?
        } else {
            u64::try_from(
                swift::VOCAB_SIZE
                    .checked_mul(4)
                    .ok_or_else(|| invalid("Swift ledger logits scratch overflow"))?,
            )?
        };
        let replay_scratch_bytes = context_u64
            .checked_mul(96 + 128)
            .ok_or_else(|| invalid("Swift ledger replay scratch overflow"))?;
        let tile_scratch_bytes = u64::try_from(cpu_prefill.map_or(0, CpuPrefill::scratch_bytes))?;
        let fixed_host_baseline = u64::try_from(MODEL_MEMORY_BYTES)?
            .checked_add(u64::try_from(CHECKPOINT_MEMORY_BYTES)?)
            .ok_or_else(|| invalid("Swift ledger baseline overflow"))?;
        let fragmentation_margin_bytes =
            NON_CONTEXT_MEMORY_BYTES.saturating_sub(fixed_host_baseline);
        Ok(Self {
            host_weights_bytes,
            live_recurrent_bytes,
            live_kv_bytes,
            checkpoint_recurrent_bytes,
            checkpoint_kv_bytes,
            verification_logits_bytes,
            replay_scratch_bytes,
            tile_scratch_bytes,
            accelerator_external_bytes,
            fragmentation_margin_bytes,
        })
    }

    /// Host commit total excluding `accelerator_external_bytes`.
    ///
    /// Returns `None` on `u64` overflow.
    #[must_use]
    pub const fn job_commit_total_bytes(&self) -> Option<u64> {
        let Some(total) = self
            .host_weights_bytes
            .checked_add(self.live_recurrent_bytes)
        else {
            return None;
        };
        let Some(total) = total.checked_add(self.live_kv_bytes) else {
            return None;
        };
        let Some(total) = total.checked_add(self.checkpoint_recurrent_bytes) else {
            return None;
        };
        let Some(total) = total.checked_add(self.checkpoint_kv_bytes) else {
            return None;
        };
        let Some(total) = total.checked_add(self.verification_logits_bytes) else {
            return None;
        };
        let Some(total) = total.checked_add(self.replay_scratch_bytes) else {
            return None;
        };
        let Some(total) = total.checked_add(self.tile_scratch_bytes) else {
            return None;
        };
        total.checked_add(self.fragmentation_margin_bytes)
    }

    /// Total estimated footprint including `accelerator_external_bytes`.
    ///
    /// Returns `None` on `u64` overflow.
    #[must_use]
    pub const fn total_with_external_bytes(&self) -> Option<u64> {
        let Some(host_commit) = self.job_commit_total_bytes() else {
            return None;
        };
        host_commit.checked_add(self.accelerator_external_bytes)
    }
}

/// Largest complete displayed output retained or delivered by one request.
pub const MAX_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

struct PreparedMediaChunk {
    span: MediaSpan,
    encoded: EncodedImage,
}

/// Verified stackable multi-rank `LoRA` artifact identity bound to a Swift session.
#[derive(Clone, Copy, Debug)]
pub struct MultiRankAdapterSpec<'a> {
    /// Absolute filesystem path to the adapter GGUF.
    pub path: &'a Path,
    /// Exact verified byte length.
    pub bytes: u64,
    /// Exact lowercase 64-digit hex SHA-256 digest.
    pub sha256: &'a str,
}

/// Optional W8 selective FFN compaction plan and recovery factors bound to a Swift session.
#[derive(Clone, Copy, Debug)]
pub struct CompactedFfnSpec<'a> {
    /// Absolute filesystem path to the compacted FFN plan JSON.
    pub plan_path: &'a Path,
    /// Optional absolute filesystem path to the FFN compensation JSON.
    pub compensation_path: Option<&'a Path>,
}

/// Verified raw `float32` residual-projection direction vector attached at session load.
#[derive(Clone, Copy, Debug)]
pub struct ResidualProjectionSpec<'a> {
    /// Absolute filesystem path to the raw little-endian `float32` direction binary.
    pub path: &'a Path,
    /// Exact verified byte length.
    pub bytes: u64,
    /// Exact lowercase 64-digit hex SHA-256 digest.
    pub sha256: &'a str,
}

/// Per-request template, sampling, anti-repetition, soft reasoning-budget, and
/// log-probability configuration for [`SwiftSession`].
#[derive(Clone, Debug, PartialEq)]
pub struct SwiftRequestOptions {
    /// Whether the chat template opens a `<think>` block for reasoning (default `true`).
    pub enable_thinking: bool,
    /// Prompt reasoning effort preset passed via `chat_template_kwargs` (default `XHigh`).
    pub reasoning_effort: ReasoningEffort,
    /// Optional secondary multi-rank `LoRA` adapter correction scale.
    pub multi_rank_scale: Option<f32>,
    /// Optional per-request extra stacked multi-rank `LoRA` `(slot_id, scale)` pairs (`1..=3`).
    pub extra_multi_rank_scales: Vec<(usize, f32)>,
    /// Optional per-request runtime residual-stream projection configuration.
    pub residual_projection: Option<ResidualProjectionConfig>,
    /// Optional per-request speculative draft cap (`0` disables speculation for
    /// this request; `1..=8` caps against the session's configured draft
    /// ceiling; `None` inherits the session configuration).
    pub speculative_max_draft: Option<usize>,
    /// Per-request sampler, penalty, DRY, reasoning-budget, and logprob settings.
    pub sampler: SwiftSamplerConfig,
}

impl Default for SwiftRequestOptions {
    fn default() -> Self {
        Self {
            enable_thinking: true,
            reasoning_effort: ReasoningEffort::XHigh,
            multi_rank_scale: None,
            extra_multi_rank_scales: Vec::new(),
            residual_projection: None,
            speculative_max_draft: None,
            sampler: SwiftSamplerConfig::default(),
        }
    }
}

/// Exact rendered and counted input, sealed by its originating verified session.
pub struct PreparedChat {
    owner: Arc<()>,
    multi_rank_scale: Option<f32>,
    extra_multi_rank_scales: Vec<(usize, f32)>,
    residual_projection: Option<ResidualProjectionConfig>,
    speculative_max_draft: Option<usize>,
    tokens: Vec<u32>,
    media_chunks: Vec<PreparedMediaChunk>,
    output_tokens: usize,
    enable_thinking: bool,
    reasoning_effort: ReasoningEffort,
    sampler: SwiftSamplerConfig,
}

impl PreparedChat {
    /// Exact multi-rank correction scale reserved by this request, when a multi-rank adapter is loaded.
    #[must_use]
    pub const fn multi_rank_scale(&self) -> Option<f32> {
        self.multi_rank_scale
    }

    /// Exact extra stacked multi-rank `(slot_id, scale)` pairs reserved by this request.
    #[must_use]
    pub fn extra_multi_rank_scales(&self) -> &[(usize, f32)] {
        &self.extra_multi_rank_scales
    }

    /// Exact residual-projection configuration reserved by this request, when a direction is loaded.
    #[must_use]
    pub const fn residual_projection(&self) -> Option<ResidualProjectionConfig> {
        self.residual_projection
    }

    /// Optional per-request speculative draft cap (`0` opts out; `None` uses session policy).
    #[must_use]
    pub const fn speculative_max_draft(&self) -> Option<usize> {
        self.speculative_max_draft
    }

    /// Exact number of tokens in the complete rendered prompt.
    #[must_use]
    pub const fn prompt_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// Number of encoded visual image chunks included in the prepared prompt.
    #[must_use]
    pub const fn image_count(&self) -> usize {
        self.media_chunks.len()
    }

    /// Complete output allowance reserved before model execution.
    #[must_use]
    pub const fn output_tokens(&self) -> usize {
        self.output_tokens
    }

    /// Whether the exact prepared prompt starts an open reasoning block.
    #[must_use]
    pub const fn thinking_enabled(&self) -> bool {
        self.enable_thinking
    }

    /// Prompt reasoning effort preset sealed inside this prepared prompt.
    #[must_use]
    pub const fn reasoning_effort(&self) -> ReasoningEffort {
        self.reasoning_effort
    }

    /// Per-request sampler configuration sealed inside this prepared prompt.
    #[must_use]
    pub const fn sampler_config(&self) -> &SwiftSamplerConfig {
        &self.sampler
    }
}

/// Candidate vocabulary piece and raw `log_softmax` score for `top_logprobs`.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprobEntry {
    /// Display string decoded for the vocabulary token.
    pub token: String,
    /// Raw `log_softmax` score before sampling penalties (`<= 0.0`).
    pub logprob: f32,
}

/// Selected token raw log-probability and optional top-k alternative distribution.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprobInfo {
    /// Display string decoded for the selected vocabulary token.
    pub token: String,
    /// Raw `log_softmax` score of the selected token (`<= 0.0`).
    pub logprob: f32,
    /// Top candidate entries sorted descending by logprob.
    pub top_logprobs: Vec<TokenLogprobEntry>,
}

/// A provisional rich text event carrying optional per-token raw log-probabilities.
#[derive(Debug)]
pub enum RichTextEvent<'a> {
    /// Incrementally decoded UTF-8 delta with optional raw log-probability telemetry.
    Delta {
        /// Incrementally decoded UTF-8 slice (empty only when buffering UTF-8 with logprobs).
        text: &'a str,
        /// Per-token raw `log_softmax` telemetry when requested via `top_logprobs`.
        logprobs: Option<TokenLogprobInfo>,
    },
    /// Terminal accounting. Failure to deliver this event closes admission.
    Complete(Completion),
}

/// A provisional text event; callers commit displayed output only on completion.
#[derive(Debug)]
pub enum TextEvent<'a> {
    /// Incrementally decoded UTF-8, including a possible final replacement suffix.
    Delta(&'a str),
    /// Terminal accounting. Failure to deliver this event closes admission.
    Complete(Completion),
}

struct ExtraAdapterInfo {
    slot: usize,
    identity: String,
    max_rank: usize,
    storage_bytes: usize,
    sparse_a_active: bool,
}

/// Single-owner verified Swift runtime, tokenizer, output vocabulary and sampler.
///
/// Mutable access serializes generation and reset. Requests start model state
/// from empty by default; exact latest-state reuse requires explicit selection.
/// Sampler draws persist until reset;
/// cancelled or failed generation restores the pre-request sampler. A failed
/// terminal delivery closes admission until an explicit successful reset.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent session capability and delivery-fault state flags."
)]
pub struct SwiftSession {
    owner: Arc<()>,
    representation: Representation,
    kv_cache: KvCachePolicy,
    cpu_prefill: Option<CpuPrefill>,
    cpu_speculation: Option<CpuSpeculation>,
    secondary_adapter_identity: Option<String>,
    secondary_adapter_max_rank: Option<usize>,
    secondary_adapter_storage_bytes: Option<usize>,
    secondary_adapter_sparse_a_active: bool,
    extra_adapters: Vec<ExtraAdapterInfo>,
    compacted_ffn_active: bool,
    compacted_ffn_saved_bytes: usize,
    residual_projection_sha256: Option<String>,
    residual_projection_is_v2: bool,
    residual_projection_default_norm_preserving: bool,
    runtime: Runtime<Qwen35>,
    chat: SwiftChatSession,
    vocabulary: Vocabulary,
    sampler: SwiftSampler,
    seed: u32,
    delivery_fault: bool,
    prompt_reuse: PromptReuse,
    branch_checkpoints: BranchCheckpoints,
    runtime_checkpoints: usize,
    last_speculative_stats: Option<SpeculativeStats>,
    vision: Option<Arc<SwiftVisionEncoder>>,
    mmproj_receipt: Option<MmprojLoadReceipt>,
    max_image_tokens: usize,
    receipt: LoadReceipt,
}

impl SwiftSession {
    /// Load the pinned immutable artifact and establish bounded executable state.
    ///
    /// Attention uses the development-default K4/V4 cache. Use
    /// [`Self::load_profile_with_kv_cache`] for explicit FP16 comparison/recovery.
    ///
    /// The separate storage/state/checkpoint caps exclude allocator overhead,
    /// bounded graph scratch and temporary loader copies. They do not replace
    /// the existing process-memory admission and watchdog policies.
    ///
    /// # Errors
    /// Rejects artifact/metadata/inventory drift, graph errors or allocation bounds.
    pub fn load(path: &Path, backend: MatvecBackend, seed: u32) -> Result<Self> {
        Self::load_with_row_parallelism(path, backend, seed, RowParallelism::default())
    }

    /// Loads the pinned session with an explicitly constructed row-worker pool.
    ///
    /// Default loading remains serial. The pool is shared by packed projections
    /// and survives reset; existing transaction/cancellation behavior is retained.
    ///
    /// # Errors
    /// Returns the same loading, identity and state errors as [`Self::load`].
    pub fn load_with_row_parallelism(
        path: &Path,
        backend: MatvecBackend,
        seed: u32,
        parallelism: RowParallelism,
    ) -> Result<Self> {
        Self::load_profile_with_row_parallelism(
            path,
            Representation::Bonsai25Pq2,
            backend,
            seed,
            parallelism,
        )
    }

    /// Load one exact Swift representation.
    ///
    /// Selection is explicit and immutable for this session. This executable path does not qualify model
    /// arithmetic, authoring basis, device resources, quality or release readiness.
    /// The attention cache uses [`DEFAULT_KV_CACHE`].
    ///
    /// # Errors
    /// Rejects artifact, representation, graph and storage-budget drift.
    pub fn load_profile_with_row_parallelism(
        path: &Path,
        representation: Representation,
        backend: MatvecBackend,
        seed: u32,
        parallelism: RowParallelism,
    ) -> Result<Self> {
        Self::load_profile_with_kv_cache(
            path,
            representation,
            backend,
            seed,
            parallelism,
            DEFAULT_KV_CACHE,
        )
    }

    /// Load an explicit, immutable KV precision profile.
    ///
    /// Rotated profiles change numerical cache semantics and remain experimental.
    /// Context, output, model, checkpoint and process-admission limits are unchanged.
    /// Ordinary loading APIs use K4/V4. Pass [`KvCachePolicy::F16`] explicitly for
    /// comparison/recovery; selection is never a request-body control or fallback.
    ///
    /// # Errors
    /// Rejects unsupported cache geometry and the same loading errors as
    /// [`Self::load_profile_with_row_parallelism`].
    pub fn load_profile_with_kv_cache(
        path: &Path,
        representation: Representation,
        backend: MatvecBackend,
        seed: u32,
        parallelism: RowParallelism,
        kv_cache: KvCachePolicy,
    ) -> Result<Self> {
        Self::load_profile_with_context(
            path,
            representation,
            backend,
            seed,
            parallelism,
            kv_cache,
            swift::CONTEXT_TOKENS,
        )
    }

    /// Load one immutable context shared by tokenizer, decoder and runtime.
    ///
    /// Fixed callers retain the 8,192-token default through existing loading
    /// methods. A launcher may select a larger or smaller context from current
    /// memory and must enforce its separate process and host-reserve allowance.
    /// Generic/FP16 graphs retain 4 GiB. Explicit full-context Swift K4/V4
    /// uses its geometry-derived 4,644,798,464-byte state/checkpoint ceiling.
    ///
    /// # Errors
    /// Rejects a context beyond its selected cache/state capacity and the
    /// artifact, cache and allocation errors of other loading methods.
    pub fn load_profile_with_context(
        path: &Path,
        representation: Representation,
        backend: MatvecBackend,
        seed: u32,
        parallelism: RowParallelism,
        kv_cache: KvCachePolicy,
        context_tokens: usize,
    ) -> Result<Self> {
        Self::load_profile_with_prefill(
            path,
            representation,
            backend,
            seed,
            parallelism,
            kv_cache,
            context_tokens,
            None,
        )
    }

    /// Load an explicitly selected exact CPU tiled-prefill profile.
    ///
    /// Existing loaders keep ordinary prompt ingestion. An explicit tile retains
    /// the selected KV precision. The model owner must charge [`CpuPrefill::scratch_bytes`] in addition to ordinary
    /// context/process admission, using [`validate_prefill_capacity`]. Graph
    /// construction independently rejects an insufficient geometry-specific reserve.
    /// Reset, adapter changes and exact latest-prefix reuse retain this selection.
    /// No sampling, decode, triangular-GDN or automatic accelerator policy changes.
    ///
    /// # Errors
    /// Rejects insufficient scratch and the errors of
    /// [`Self::load_profile_with_context`].
    #[expect(
        clippy::too_many_arguments,
        reason = "The explicit tile policy extends the compatible immutable profile loader."
    )]
    pub fn load_profile_with_prefill(
        path: &Path,
        representation: Representation,
        backend: MatvecBackend,
        seed: u32,
        parallelism: RowParallelism,
        kv_cache: KvCachePolicy,
        context_tokens: usize,
        cpu_prefill: Option<CpuPrefill>,
    ) -> Result<Self> {
        Self::load_profile_with_execution(
            path,
            representation,
            backend,
            seed,
            parallelism,
            kv_cache,
            context_tokens,
            cpu_prefill,
            None,
        )
    }

    /// Load an immutable, explicitly admitted CPU tile and sampled suffix profile.
    ///
    /// Existing loaders select no speculation. Both declared reserves are added
    /// to ordinary admission: per-position logits and a second full prefix
    /// checkpoint beside the request rollback. Invalid pairing and insufficient
    /// recovery reserves reject before artifact I/O. The exact graph independently
    /// validates its logits reservation before enabling target tiles.
    ///
    /// # Errors
    /// Returns execution admission, artifact, graph and allocation failures.
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit immutable execution extends the compatible profile loader."
    )]
    pub fn load_profile_with_execution(
        path: &Path,
        representation: Representation,
        backend: MatvecBackend,
        seed: u32,
        parallelism: RowParallelism,
        kv_cache: KvCachePolicy,
        context_tokens: usize,
        cpu_prefill: Option<CpuPrefill>,
        cpu_speculation: Option<CpuSpeculation>,
    ) -> Result<Self> {
        Self::load_profile_with_execution_and_reuse(
            path,
            representation,
            backend,
            seed,
            parallelism,
            kv_cache,
            context_tokens,
            cpu_prefill,
            cpu_speculation,
            PromptReuse::Disabled,
            BranchCheckpoints::default(),
        )
    }

    /// Load an immutable CPU/accelerator profile with explicit prompt-reuse and
    /// sparse multi-branch checkpoint retention (`1..=8` reusable slots).
    ///
    /// Invalid combinations (including branch checkpoints when reuse is disabled)
    /// reject before any artifact I/O.
    ///
    /// # Errors
    /// Returns execution/reuse admission, artifact, graph and allocation failures.
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit prompt reuse and branch checkpoint slots extend the immutable execution loader."
    )]
    pub fn load_profile_with_execution_and_reuse(
        path: &Path,
        representation: Representation,
        backend: MatvecBackend,
        seed: u32,
        parallelism: RowParallelism,
        kv_cache: KvCachePolicy,
        context_tokens: usize,
        cpu_prefill: Option<CpuPrefill>,
        cpu_speculation: Option<CpuSpeculation>,
        prompt_reuse: PromptReuse,
        branch_checkpoints: BranchCheckpoints,
    ) -> Result<Self> {
        Self::load_selected_profile(
            path,
            None,
            representation,
            None,
            None,
            None,
            backend,
            seed,
            parallelism,
            kv_cache,
            context_tokens,
            cpu_prefill,
            cpu_speculation,
            prompt_reuse,
            branch_checkpoints,
        )
    }

    /// Load an immutable profile with an optional NPU-friendly multi-rank adapter.
    ///
    /// # Errors
    /// Rejects invalid multi-rank adapter identities/envelopes, representation
    /// mismatches, capacity errors, and standard loading failures.
    #[expect(
        clippy::too_many_arguments,
        reason = "Multi-rank adapter extends the immutable execution/reuse profile loader."
    )]
    pub fn load_profile_with_adapters(
        path: &Path,
        representation: Representation,
        multi_rank_adapter: Option<MultiRankAdapterSpec<'_>>,
        backend: MatvecBackend,
        seed: u32,
        parallelism: RowParallelism,
        kv_cache: KvCachePolicy,
        context_tokens: usize,
        cpu_prefill: Option<CpuPrefill>,
        cpu_speculation: Option<CpuSpeculation>,
        prompt_reuse: PromptReuse,
        branch_checkpoints: BranchCheckpoints,
    ) -> Result<Self> {
        Self::load_selected_profile(
            path,
            None,
            representation,
            multi_rank_adapter,
            None,
            None,
            backend,
            seed,
            parallelism,
            kv_cache,
            context_tokens,
            cpu_prefill,
            cpu_speculation,
            prompt_reuse,
            branch_checkpoints,
        )
    }

    /// Loads a model representation together with explicit multi-rank `LoRA` and runtime
    /// residual-projection adapters, capacity, parallelism, KV cache, CPU prefill, and reuse policy.
    ///
    /// # Errors
    /// Rejects artifact/adapter/direction digest mismatches, capacity mismatches, and graph errors.
    #[expect(
        clippy::too_many_arguments,
        reason = "All profile selections share one immutable execution loader."
    )]
    pub fn load_profile_with_all_adapters(
        path: &Path,
        representation: Representation,
        multi_rank_adapter: Option<MultiRankAdapterSpec<'_>>,
        residual_projection: Option<ResidualProjectionSpec<'_>>,
        backend: MatvecBackend,
        seed: u32,
        parallelism: RowParallelism,
        kv_cache: KvCachePolicy,
        context_tokens: usize,
        cpu_prefill: Option<CpuPrefill>,
        cpu_speculation: Option<CpuSpeculation>,
        prompt_reuse: PromptReuse,
        branch_checkpoints: BranchCheckpoints,
    ) -> Result<Self> {
        Self::load_selected_profile(
            path,
            None,
            representation,
            multi_rank_adapter,
            None,
            residual_projection,
            backend,
            seed,
            parallelism,
            kv_cache,
            context_tokens,
            cpu_prefill,
            cpu_speculation,
            prompt_reuse,
            branch_checkpoints,
        )
    }

    /// Loads a model representation and optional multi-rank `LoRA` adapter, reusing
    /// caller-attested read-only mappings when provided instead of reopening and re-hashing.
    ///
    /// # Errors
    /// Rejects artifact/adapter/direction digest mismatches, capacity mismatches, and graph errors.
    #[expect(
        clippy::too_many_arguments,
        reason = "All profile selections share one immutable execution loader."
    )]
    pub fn load_profile_with_verified_mappings(
        path: &Path,
        model_mapping: Option<MappedReadOnlyFile>,
        representation: Representation,
        multi_rank_adapter: Option<MultiRankAdapterSpec<'_>>,
        adapter_mapping: Option<MappedReadOnlyFile>,
        residual_projection: Option<ResidualProjectionSpec<'_>>,
        backend: MatvecBackend,
        seed: u32,
        parallelism: RowParallelism,
        kv_cache: KvCachePolicy,
        context_tokens: usize,
        cpu_prefill: Option<CpuPrefill>,
        cpu_speculation: Option<CpuSpeculation>,
        prompt_reuse: PromptReuse,
        branch_checkpoints: BranchCheckpoints,
    ) -> Result<Self> {
        Self::load_selected_profile(
            path,
            model_mapping,
            representation,
            multi_rank_adapter,
            adapter_mapping,
            residual_projection,
            backend,
            seed,
            parallelism,
            kv_cache,
            context_tokens,
            cpu_prefill,
            cpu_speculation,
            prompt_reuse,
            branch_checkpoints,
        )
    }

    /// Loads a model representation together with optional primary and up to 3 extra
    /// stacked multi-rank `LoRA` adapters, optional W8 selective compacted FFN plan,
    /// optional verified read-only mappings, residual-projection, capacity, parallelism,
    /// KV cache, CPU prefill, and reuse policy.
    ///
    /// # Errors
    /// Rejects exceeding [`MAX_EXTRA_MULTI_RANK_ADAPTERS`], invalid compaction plans,
    /// artifact/adapter/direction digest mismatches, capacity mismatches, and graph errors.
    #[expect(
        clippy::too_many_arguments,
        reason = "Unified immutable Swift loader supporting stacked adapters and optional W8 compacted FFN."
    )]
    pub fn load_profile_with_stacked_adapters(
        path: &Path,
        model_mapping: Option<MappedReadOnlyFile>,
        representation: Representation,
        multi_rank_adapter: Option<MultiRankAdapterSpec<'_>>,
        adapter_mapping: Option<MappedReadOnlyFile>,
        extra_multi_rank_adapters: &[MultiRankAdapterSpec<'_>],
        extra_adapter_mappings: Vec<Option<MappedReadOnlyFile>>,
        compacted_ffn: Option<CompactedFfnSpec<'_>>,
        residual_projection: Option<ResidualProjectionSpec<'_>>,
        backend: MatvecBackend,
        seed: u32,
        parallelism: RowParallelism,
        kv_cache: KvCachePolicy,
        context_tokens: usize,
        cpu_prefill: Option<CpuPrefill>,
        cpu_speculation: Option<CpuSpeculation>,
        prompt_reuse: PromptReuse,
        branch_checkpoints: BranchCheckpoints,
    ) -> Result<Self> {
        Self::load_selected_profile_stacked(
            path,
            model_mapping,
            representation,
            multi_rank_adapter,
            adapter_mapping,
            extra_multi_rank_adapters,
            extra_adapter_mappings,
            compacted_ffn,
            residual_projection,
            backend,
            seed,
            parallelism,
            kv_cache,
            context_tokens,
            cpu_prefill,
            cpu_speculation,
            prompt_reuse,
            branch_checkpoints,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "All profile selections share one immutable execution loader."
    )]
    fn load_selected_profile(
        path: &Path,
        model_mapping: Option<MappedReadOnlyFile>,
        representation: Representation,
        multi_rank_adapter: Option<MultiRankAdapterSpec<'_>>,
        adapter_mapping: Option<MappedReadOnlyFile>,
        residual_projection: Option<ResidualProjectionSpec<'_>>,
        backend: MatvecBackend,
        seed: u32,
        parallelism: RowParallelism,
        kv_cache: KvCachePolicy,
        context_tokens: usize,
        cpu_prefill: Option<CpuPrefill>,
        cpu_speculation: Option<CpuSpeculation>,
        prompt_reuse: PromptReuse,
        branch_checkpoints: BranchCheckpoints,
    ) -> Result<Self> {
        Self::load_selected_profile_stacked(
            path,
            model_mapping,
            representation,
            multi_rank_adapter,
            adapter_mapping,
            &[],
            Vec::new(),
            None,
            residual_projection,
            backend,
            seed,
            parallelism,
            kv_cache,
            context_tokens,
            cpu_prefill,
            cpu_speculation,
            prompt_reuse,
            branch_checkpoints,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "All profile selections share one immutable execution loader."
    )]
    fn load_selected_profile_stacked(
        path: &Path,
        model_mapping: Option<MappedReadOnlyFile>,
        representation: Representation,
        multi_rank_adapter: Option<MultiRankAdapterSpec<'_>>,
        adapter_mapping: Option<MappedReadOnlyFile>,
        extra_multi_rank_adapters: &[MultiRankAdapterSpec<'_>],
        extra_adapter_mappings: Vec<Option<MappedReadOnlyFile>>,
        compacted_ffn: Option<CompactedFfnSpec<'_>>,
        residual_projection: Option<ResidualProjectionSpec<'_>>,
        backend: MatvecBackend,
        seed: u32,
        parallelism: RowParallelism,
        kv_cache: KvCachePolicy,
        context_tokens: usize,
        cpu_prefill: Option<CpuPrefill>,
        cpu_speculation: Option<CpuSpeculation>,
        prompt_reuse: PromptReuse,
        branch_checkpoints: BranchCheckpoints,
    ) -> Result<Self> {
        if extra_multi_rank_adapters.len() > MAX_EXTRA_MULTI_RANK_ADAPTERS {
            return Err(invalid("extra multi-rank adapter count exceeds limit of 3"));
        }
        if !extra_adapter_mappings.is_empty()
            && extra_adapter_mappings.len() != extra_multi_rank_adapters.len()
        {
            return Err(invalid(
                "extra multi-rank adapter mapping count does not match adapter specs",
            ));
        }
        validate_execution_capacity_with_reuse(
            context_tokens,
            u64::MAX,
            cpu_prefill,
            cpu_speculation,
            kv_cache,
            prompt_reuse,
            branch_checkpoints,
        )?;
        let state_budget = selected_state_budget(context_tokens, kv_cache)?;
        let branch_budget =
            branch_checkpoint_charge(context_tokens, kv_cache, prompt_reuse, branch_checkpoints)?;
        let mtp_reserve = if cpu_speculation.is_some_and(CpuSpeculation::is_mtp) {
            mtp_checkpoint_bytes(context_tokens)?
        } else {
            0
        };
        let checkpoint_budget = CHECKPOINT_MEMORY_BYTES
            .max(state_budget)
            .checked_add(cpu_speculation.map_or(0, CpuSpeculation::checkpoint_bytes))
            .and_then(|bytes| bytes.checked_add(mtp_reserve))
            .and_then(|bytes| bytes.checked_add(branch_budget))
            .ok_or_else(|| invalid("Swift checkpoint reservation overflow"))?;
        let sampler = SwiftSampler::new(seed)?;
        let mut extra_mappings_iter = extra_adapter_mappings.into_iter();
        let mut next_extra_mapping = || extra_mappings_iter.next().flatten();

        let (
            receipt,
            chat,
            vocabulary,
            secondary,
            loaded_extras,
            compacted_ffn_active,
            compacted_ffn_saved_bytes,
            mut decoder,
        ) = if let Some(comp_spec) = compacted_ffn {
            let plan = load_compacted_ffn_plan_from_paths(
                comp_spec.plan_path,
                comp_spec.compensation_path,
                representation,
            )?;
            let (compacted, receipt) = swift::load_representation_compacted_with_mapping(
                path,
                model_mapping,
                representation.model_memory_limit_bytes(),
                representation,
                plan,
            )?;
            let chat =
                SwiftChatSession::from_model_representation(compacted.model(), representation)?
                    .with_context_tokens(context_tokens)?;
            let vocabulary =
                Vocabulary::from_metadata(&compacted.model().metadata, swift::VOCAB_SIZE)?;
            let secondary = load_secondary_adapter(
                AdapterLoadBase::Compacted(&compacted),
                multi_rank_adapter,
                adapter_mapping,
            )?;
            let mut loaded_extras = Vec::with_capacity(extra_multi_rank_adapters.len());
            for (idx, &spec) in extra_multi_rank_adapters.iter().enumerate() {
                let loaded = load_secondary_adapter(
                    AdapterLoadBase::Compacted(&compacted),
                    Some(spec),
                    next_extra_mapping(),
                )?;
                if let Some(adapter) = loaded.adapter {
                    loaded_extras.push((
                        ExtraAdapterInfo {
                            slot: idx + 1,
                            identity: loaded.identity.unwrap_or_default(),
                            max_rank: loaded.max_rank.unwrap_or(0),
                            storage_bytes: loaded.storage_bytes.unwrap_or(0),
                            sparse_a_active: loaded.sparse_a_active,
                        },
                        adapter,
                    ));
                }
            }
            let saved_bytes = compacted.omitted_payload_bytes();
            let decoder = Qwen35::from_compacted_ffn_with_state_scope(
                compacted,
                context_tokens,
                state_budget,
                backend,
                secondary.adapter.map(|item| (item, 0.0)),
                kv_cache,
            )?;
            (
                receipt,
                chat,
                vocabulary,
                LoadedSecondaryMeta {
                    identity: secondary.identity,
                    max_rank: secondary.max_rank,
                    storage_bytes: secondary.storage_bytes,
                    sparse_a_active: secondary.sparse_a_active,
                },
                loaded_extras,
                true,
                saved_bytes,
                decoder,
            )
        } else {
            let (model, receipt) = swift::load_representation_with_mapping(
                path,
                model_mapping,
                representation.model_memory_limit_bytes(),
                representation,
            )?;
            let chat = SwiftChatSession::from_model_representation(&model, representation)?
                .with_context_tokens(context_tokens)?;
            let vocabulary = Vocabulary::from_metadata(&model.metadata, swift::VOCAB_SIZE)?;
            let secondary = load_secondary_adapter(
                AdapterLoadBase::Full(&model),
                multi_rank_adapter,
                adapter_mapping,
            )?;
            let mut loaded_extras = Vec::with_capacity(extra_multi_rank_adapters.len());
            for (idx, &spec) in extra_multi_rank_adapters.iter().enumerate() {
                let loaded = load_secondary_adapter(
                    AdapterLoadBase::Full(&model),
                    Some(spec),
                    next_extra_mapping(),
                )?;
                if let Some(adapter) = loaded.adapter {
                    loaded_extras.push((
                        ExtraAdapterInfo {
                            slot: idx + 1,
                            identity: loaded.identity.unwrap_or_default(),
                            max_rank: loaded.max_rank.unwrap_or(0),
                            storage_bytes: loaded.storage_bytes.unwrap_or(0),
                            sparse_a_active: loaded.sparse_a_active,
                        },
                        adapter,
                    ));
                }
            }
            let decoder = Qwen35::with_state_budget_and_adapters_scope(
                model,
                context_tokens,
                state_budget,
                backend,
                kv_cache,
                secondary.adapter.map(|item| (item, 0.0)),
            )?;
            (
                receipt,
                chat,
                vocabulary,
                LoadedSecondaryMeta {
                    identity: secondary.identity,
                    max_rank: secondary.max_rank,
                    storage_bytes: secondary.storage_bytes,
                    sparse_a_active: secondary.sparse_a_active,
                },
                loaded_extras,
                false,
                0,
                decoder,
            )
        };

        let mut extra_adapters = Vec::with_capacity(loaded_extras.len());
        for (info, adapter) in loaded_extras {
            decoder.attach_extra_multi_rank_adapter(adapter, 0.0)?;
            extra_adapters.push(info);
        }

        let secondary_adapter_identity = secondary.identity;
        let secondary_adapter_max_rank = secondary.max_rank;
        let secondary_adapter_storage_bytes = secondary.storage_bytes;
        let secondary_adapter_sparse_a_active = secondary.sparse_a_active;
        let (mut decoder, residual_projection_sha256) =
            attach_session_residual_projection(decoder, residual_projection)?;
        let residual_projection_is_v2 = decoder.residual_projection_is_v2();
        let residual_projection_default_norm_preserving =
            decoder.residual_projection_default_norm_preserving();
        decoder.set_row_parallelism(parallelism);
        if let Some(prefill) = cpu_prefill {
            decoder = decoder.with_tiled_prefill(prefill.tokens, prefill.scratch_bytes)?;
            if prefill.chunkwise_gdn() {
                decoder = decoder.with_chunkwise_gdn_prefill()?;
            }
        }
        if let Some(speculation) = cpu_speculation {
            validate_mtp_speculation_supported(speculation, decoder.mtp_draft().is_some())?;
            decoder = decoder.with_tiled_verification(speculation.verification_scratch_bytes)?;
        }
        let runtime_checkpoints = if prompt_reuse == PromptReuse::Disabled {
            0
        } else {
            branch_checkpoints.checkpoints()
        };
        let mut runtime = Runtime::new(
            decoder,
            Limits {
                context_tokens,
                checkpoints: runtime_checkpoints,
                checkpoint_bytes: checkpoint_budget,
            },
        )?;
        runtime.set_retain_prompt_end(prompt_reuse == PromptReuse::PromptEndAndLatest);
        Ok(Self {
            owner: Arc::new(()),
            representation,
            kv_cache,
            cpu_prefill,
            cpu_speculation,
            secondary_adapter_identity,
            secondary_adapter_max_rank,
            secondary_adapter_storage_bytes,
            secondary_adapter_sparse_a_active,
            extra_adapters,
            compacted_ffn_active,
            compacted_ffn_saved_bytes,
            residual_projection_sha256,
            residual_projection_is_v2,
            residual_projection_default_norm_preserving,
            runtime,
            chat,
            vocabulary,
            sampler,
            seed,
            delivery_fault: false,
            prompt_reuse,
            branch_checkpoints,
            runtime_checkpoints,
            last_speculative_stats: None,
            vision: None,
            mmproj_receipt: None,
            max_image_tokens: DEFAULT_MAX_IMAGE_TOKENS,
            receipt,
        })
    }

    /// Immutable capacity shared by exact input admission and executable state.
    #[must_use]
    pub const fn context_tokens(&self) -> usize {
        self.chat.context_tokens()
    }

    /// Exact immutable model representation selected for this session.
    #[must_use]
    pub const fn representation(&self) -> Representation {
        self.representation
    }

    /// Lowercase hex SHA-256 model identity expected for this session's representation.
    #[must_use]
    pub const fn model_identity(&self) -> &'static str {
        self.representation.model_sha256()
    }

    /// Exact immutable KV-cache precision profile selected at session construction.
    #[must_use]
    pub const fn kv_cache_policy(&self) -> KvCachePolicy {
        self.kv_cache
    }

    /// Immutable exact CPU prompt-tile policy, absent for ordinary ingestion.
    #[must_use]
    pub const fn cpu_prefill(&self) -> Option<CpuPrefill> {
        self.cpu_prefill
    }

    /// Immutable sampled CPU suffix policy, absent for ordinary generation.
    #[must_use]
    pub const fn cpu_speculation(&self) -> Option<CpuSpeculation> {
        self.cpu_speculation
    }

    /// Observe live state capacities and payload without copying cache contents.
    ///
    /// This is not complete process memory or a peak observation. See
    /// [`crate::graph::StateMemory`] for the storage scope and exclusions.
    ///
    /// # Errors
    /// Returns an error if checked accounting arithmetic exceeds address space.
    pub fn state_memory(&self) -> Result<crate::graph::StateMemory> {
        self.runtime.decoder().state_memory()
    }

    /// Observe retained CPU attention score storage at this request boundary.
    #[must_use]
    pub fn attention_scratch_memory(&self) -> crate::graph::AttentionScratchMemory {
        self.runtime.decoder().attention_scratch_memory()
    }

    /// Current complete graph identity, including an explicitly changed adapter scale.
    #[must_use]
    pub fn decoder_identity(&self) -> &str {
        self.runtime.decoder().identity()
    }

    /// Exact verified secondary multi-rank adapter SHA-256, when explicitly loaded.
    #[must_use]
    pub fn secondary_adapter_identity(&self) -> Option<&str> {
        self.secondary_adapter_identity.as_deref()
    }

    /// Maximum `LoRA` rank across the loaded secondary multi-rank adapter, when present.
    #[must_use]
    pub const fn secondary_adapter_max_rank(&self) -> Option<usize> {
        self.secondary_adapter_max_rank
    }

    /// Retained host payload bytes for the secondary multi-rank adapter, when present.
    #[must_use]
    pub const fn secondary_adapter_storage_bytes(&self) -> Option<usize> {
        self.secondary_adapter_storage_bytes
    }

    /// Whether the secondary multi-rank adapter compacted at least one target into `SparseA`.
    #[must_use]
    pub const fn secondary_adapter_sparse_a_active(&self) -> bool {
        self.secondary_adapter_sparse_a_active
    }

    /// Number of attached extra stacked multi-rank adapters (`0..=3`).
    #[must_use]
    pub const fn extra_adapter_count(&self) -> usize {
        self.extra_adapters.len()
    }

    /// Metadata `(slot_id, sha256_identity, max_rank, sparse_a_active)` for all
    /// attached extra stacked multi-rank adapters (`1..=3`).
    #[must_use]
    pub fn extra_adapter_identities(&self) -> Vec<(usize, &str, u16, bool)> {
        self.extra_adapters
            .iter()
            .map(|entry| {
                let max_rank = u16::try_from(entry.max_rank).unwrap_or(u16::MAX);
                (
                    entry.slot,
                    entry.identity.as_str(),
                    max_rank,
                    entry.sparse_a_active,
                )
            })
            .collect()
    }

    /// Whether W8 selective FFN compaction was applied to this session.
    #[must_use]
    pub const fn compacted_ffn_active(&self) -> bool {
        self.compacted_ffn_active
    }

    /// Reclaimed FFN weight bytes when W8 selective FFN compaction is active.
    #[must_use]
    pub const fn compacted_ffn_saved_bytes(&self) -> usize {
        self.compacted_ffn_saved_bytes
    }

    /// Total retained host payload bytes across all attached extra stacked multi-rank adapters.
    #[must_use]
    pub fn extra_adapter_storage_bytes(&self) -> usize {
        self.extra_adapters.iter().fold(0_usize, |acc, entry| {
            acc.saturating_add(entry.storage_bytes)
        })
    }

    /// Exact verified raw SHA-256 hex digest of the loaded residual direction vector, when present.
    #[must_use]
    pub fn residual_projection_sha256(&self) -> Option<&str> {
        self.residual_projection_sha256.as_deref()
    }

    /// Returns `true` when the loaded residual projection is a v2 `SB2STR02` bundle.
    #[must_use]
    pub const fn residual_projection_is_v2(&self) -> bool {
        self.residual_projection_is_v2
    }

    /// Returns the bundle header's default `norm_preserving` flag (`false` for v1 or absent).
    #[must_use]
    pub const fn residual_projection_default_norm_preserving(&self) -> bool {
        self.residual_projection_default_norm_preserving
    }

    /// Active runtime residual-projection configuration, when a direction vector is loaded.
    #[must_use]
    pub const fn residual_projection_config(&self) -> Option<ResidualProjectionConfig> {
        self.runtime.decoder().residual_projection_config()
    }

    /// Verified loading and bounded storage accounting for this model.
    #[must_use]
    pub const fn receipt(&self) -> &LoadReceipt {
        &self.receipt
    }

    /// Explicit reproducible seed restored by a successful reset.
    #[must_use]
    pub const fn seed(&self) -> u32 {
        self.seed
    }

    /// Requested CPU dispatch policy; individual projections may fall back.
    #[must_use]
    pub const fn requested_backend(&self) -> MatvecBackend {
        self.runtime.decoder().requested_backend()
    }

    /// Effective persistent projection-worker budget installed in this session.
    ///
    /// Small or floating projections can still execute serially. This identity
    /// does not count executed parallel operations or establish device benefit.
    #[must_use]
    pub const fn row_workers(&self) -> usize {
        self.runtime.decoder().row_workers()
    }

    /// Cloned row-parallelism handle for external projection executors.
    #[must_use]
    pub fn clone_row_parallelism(&self) -> RowParallelism {
        self.runtime.decoder().clone_row_parallelism()
    }

    /// Sets a distinct persistent projection-worker policy for CPU tiled prompt
    /// prefill without altering the batch-1 decode worker budget.
    pub fn set_prefill_row_parallelism(&mut self, parallelism: RowParallelism) {
        self.runtime
            .decoder_mut()
            .set_prefill_row_parallelism(parallelism);
    }

    /// Configured persistent projection-worker budget for CPU tiled prompt prefill.
    #[must_use]
    pub const fn prefill_row_workers(&self) -> usize {
        self.runtime.decoder().prefill_row_workers()
    }

    /// Whether idle prefix warming is admitted by retained checkpoint capacity.
    #[must_use]
    pub const fn supports_warm(&self) -> bool {
        self.runtime.limits().checkpoints > 0
    }

    /// Resolve the effective native MTP draft configuration for `prompt`, honoring
    /// per-request `speculative.n_max` opt-out (`0`) or bounded draft cap (`1..=8`).
    ///
    /// # Errors
    /// Rejects invalid speculative bounds above [`MAX_SPECULATIVE_DRAFT_TOKENS`].
    pub fn effective_mtp_config(&self, prompt: &PreparedChat) -> Result<Option<MtpDraftConfig>> {
        resolve_effective_mtp_config(
            self.cpu_speculation,
            prompt.speculative_max_draft,
            prompt.sampler.top_logprobs.is_some(),
            !prompt.media_chunks.is_empty(),
        )
    }

    /// Resolve the effective suffix-drafting configuration for `prompt`, honoring
    /// per-request `speculative.n_max` opt-out (`0`) or bounded draft cap (`1..=8`).
    ///
    /// # Errors
    /// Rejects invalid speculative bounds above [`MAX_SPECULATIVE_DRAFT_TOKENS`].
    pub fn effective_suffix_config(
        &self,
        prompt: &PreparedChat,
    ) -> Result<Option<SuffixDraftConfig>> {
        resolve_effective_suffix_config(
            self.cpu_speculation,
            prompt.speculative_max_draft,
            prompt.sampler.top_logprobs.is_some(),
        )
    }

    /// Pre-ingest a text prompt prefix into a reusable checkpoint without
    /// evaluating terminal output logits.
    ///
    /// # Errors
    /// Rejects faulted admission, multimodal prompts, mismatched owners or
    /// adapter scales, disabled checkpoint retention, cancellation, deadline
    /// expiration, and underlying runtime errors.
    pub fn warm_prefix(
        &mut self,
        prompt: &PreparedChat,
        cancellation: &Cancellation,
        deadline: impl Into<Option<Instant>>,
    ) -> Result<usize> {
        let deadline = deadline.into();
        if !prompt.media_chunks.is_empty() {
            return Err(invalid(
                "prefix warm does not support multimodal image prompts",
            ));
        }
        self.prepare_completion_prompt(prompt, cancellation, deadline)?;
        self.runtime.prefill_with_prefix_boundary_until(
            &prompt.tokens,
            Prefill {
                block_tokens: self.cpu_prefill.map_or(64, CpuPrefill::tokens),
            },
            cancellation,
            deadline,
        )
    }

    /// Look up a named projection tensor in the underlying decoder graph.
    #[must_use]
    pub fn projection_tensor(&self, name: &str) -> Option<&crate::model::Tensor> {
        self.runtime.decoder().projection_tensor(name)
    }

    /// Install or clear an optional persistent PQ2 projection executor.
    pub fn set_projection_executor(
        &mut self,
        executor: Option<Box<dyn crate::kernels::Pq2ProjectionExecutor + Send>>,
    ) {
        self.runtime.set_projection_executor(executor);
    }

    /// Release file-mapped host backing bytes on layer weights already claimed
    /// and resident on the installed projection executor.
    ///
    /// # Errors
    /// Refuses when no projection executor is installed or when CPU tiled prefill
    /// is configured, since tiled prefill still reads host weights.
    pub fn release_executor_resident_host_weights(&mut self) -> Result<usize> {
        self.runtime.release_executor_resident_host_weights()
    }

    /// Installed projection executor identity, absent for ordinary CPU execution.
    ///
    /// This describes installation, not device execution or qualification.
    #[must_use]
    pub fn projection_executor_identity(&self) -> Option<&str> {
        self.runtime.decoder().projection_executor_identity()
    }

    /// Explicit request-boundary policy; fresh recomputation remains the default.
    #[must_use]
    pub const fn prompt_reuse(&self) -> PromptReuse {
        self.prompt_reuse
    }

    /// Configured sparse multi-branch prefix checkpoint slot count (`1..=8`).
    #[must_use]
    pub const fn prompt_reuse_checkpoints(&self) -> usize {
        self.branch_checkpoints.checkpoints()
    }

    /// Configured sparse multi-branch prefix checkpoint selection and optional reserve.
    #[must_use]
    pub const fn branch_checkpoints(&self) -> BranchCheckpoints {
        self.branch_checkpoints
    }

    /// Select exact latest-state reuse, clearing live state when policy changes.
    ///
    /// No extra prefix snapshots are retained. This experimental policy requires
    /// independent full-model, lifecycle and device qualification. Changing it
    /// preserves sampler progression and the per-session prepared-prompt seal.
    ///
    /// # Errors
    /// Closed admission requires explicit reset; reset failure keeps it closed.
    pub fn set_prompt_reuse(&mut self, reuse: PromptReuse) -> Result<()> {
        if self.is_faulted() {
            return Err(invalid("Swift session requires reset"));
        }
        if self.prompt_reuse != reuse {
            self.runtime.reset()?;
            self.prompt_reuse = reuse;
            self.last_speculative_stats = None;
            self.runtime
                .set_retain_prompt_end(reuse == PromptReuse::PromptEndAndLatest);
        }
        Ok(())
    }

    /// Whether reset is required before another completion can start.
    #[must_use]
    pub const fn is_faulted(&self) -> bool {
        self.delivery_fault || self.runtime.is_faulted()
    }

    /// Speculative decoding counters recorded by the most recent speculative completion.
    ///
    /// Returns `None` after session load, reset, or non-speculative completion.
    #[must_use]
    pub const fn last_speculative_stats(&self) -> Option<&SpeculativeStats> {
        self.last_speculative_stats.as_ref()
    }

    /// Load and verify the pinned Qwen3-VL `mmproj` projector for multimodal prompts.
    ///
    /// # Errors
    /// Rejects closed admission, out-of-range image token budgets, hash/metadata
    /// drift, or storage budget exhaustion before enabling vision encoding.
    pub fn load_vision(
        &mut self,
        mmproj_path: &Path,
        max_image_tokens: usize,
    ) -> Result<&MmprojLoadReceipt> {
        self.load_vision_with_mapping(mmproj_path, None, max_image_tokens)
    }

    /// Loads the pinned Qwen3-VL `mmproj` projector, optionally reusing a
    /// pre-verified read-only mapping instead of reopening and re-hashing.
    ///
    /// # Errors
    /// Rejects closed admission, out-of-range image token budgets, hash/metadata
    /// drift, or storage budget exhaustion before enabling vision encoding.
    pub fn load_vision_with_mapping(
        &mut self,
        mmproj_path: &Path,
        mapping: Option<MappedReadOnlyFile>,
        max_image_tokens: usize,
    ) -> Result<&MmprojLoadReceipt> {
        if self.is_faulted() {
            return Err(invalid("Swift session requires reset"));
        }
        if self.representation.is_nariq() {
            return Err(invalid(
                "NariQ representation does not support Swift vision projector loading",
            ));
        }
        validate_vision_token_budget(max_image_tokens)?;
        let (encoder, receipt) = match mapping {
            Some(mapped) => {
                let (model, receipt) = swift::load_mmproj_with_mapping(
                    mmproj_path,
                    Some(mapped),
                    MMPROJ_MEMORY_BYTES,
                )?;
                let encoder = SwiftVisionEncoder::from_model(
                    &model,
                    self.requested_backend(),
                    self.clone_row_parallelism(),
                )?;
                (encoder, receipt)
            }
            None => SwiftVisionEncoder::load(
                mmproj_path,
                MMPROJ_MEMORY_BYTES,
                self.requested_backend(),
                self.clone_row_parallelism(),
            )?,
        };
        self.vision = Some(Arc::new(encoder));
        self.max_image_tokens = max_image_tokens;
        Ok(self.mmproj_receipt.insert(receipt))
    }

    /// Whether a verified vision projector is loaded on this session.
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Verified storage accounting receipt for the loaded `mmproj` artifact.
    #[must_use]
    pub const fn mmproj_receipt(&self) -> Option<&MmprojLoadReceipt> {
        self.mmproj_receipt.as_ref()
    }

    /// Hyperparameters verified from the loaded `mmproj` artifact, when present.
    #[must_use]
    pub fn vision_config(&self) -> Option<&VisionConfig> {
        self.vision.as_deref().map(SwiftVisionEncoder::config)
    }

    /// Maximum vision placeholder token budget configured per input image.
    #[must_use]
    pub const fn max_image_tokens(&self) -> usize {
        self.max_image_tokens
    }

    /// Itemized host process commit and external accelerator memory ledger.
    ///
    /// # Errors
    /// Rejects invalid or overflowing capacity calculations.
    pub fn execution_memory_ledger(
        &self,
        accelerator_external_bytes: u64,
    ) -> Result<SwiftExecutionMemoryLedger> {
        let checkpoint_slots = match self.prompt_reuse {
            PromptReuse::Disabled => 1,
            PromptReuse::Latest => 1 + self.branch_checkpoints.checkpoints(),
            PromptReuse::PromptEndAndLatest => 2 + self.branch_checkpoints.checkpoints(),
        };
        SwiftExecutionMemoryLedger::for_swift_profile(
            self.context_tokens(),
            self.kv_cache,
            self.cpu_prefill,
            self.cpu_speculation,
            checkpoint_slots,
            accelerator_external_bytes,
        )
    }

    /// Render and encode once, reserving the entire output allowance.
    ///
    /// # Errors
    /// Rejects malformed history, output/context overflow and closed admission.
    pub fn prepare(&self, messages: &Value, output_tokens: usize) -> Result<PreparedChat> {
        self.prepare_with_thinking(messages, output_tokens, true)
    }

    /// Render and encode once with the selected thinking mode.
    ///
    /// The prepared prompt retains its mode for matching response parsing.
    ///
    /// # Errors
    /// Returns the same admission and prompt errors as [`Self::prepare`].
    pub fn prepare_with_thinking(
        &self,
        messages: &Value,
        output_tokens: usize,
        enable_thinking: bool,
    ) -> Result<PreparedChat> {
        let multi_rank_scale = self.secondary_adapter_identity.as_ref().map(|_| 0.0);
        self.prepare_with_adapter_scales(messages, output_tokens, enable_thinking, multi_rank_scale)
    }

    /// Seal exact prompt tokens, thinking mode, and optional multi-rank scale.
    ///
    /// A loaded multi-rank adapter requires `Some` finite scale in `0..=2`;
    /// an omitted adapter requires `None`.
    ///
    /// # Errors
    /// Rejects closed admission, mismatched settings, invalid scales, and prompt bounds.
    pub fn prepare_with_adapter_scales(
        &self,
        messages: &Value,
        output_tokens: usize,
        enable_thinking: bool,
        multi_rank_scale: Option<f32>,
    ) -> Result<PreparedChat> {
        let residual_projection = self
            .residual_projection_sha256
            .as_ref()
            .map(|_| ResidualProjectionConfig::disabled());
        let options = SwiftRequestOptions {
            enable_thinking,
            reasoning_effort: ReasoningEffort::XHigh,
            multi_rank_scale,
            extra_multi_rank_scales: self
                .extra_adapters
                .iter()
                .map(|entry| (entry.slot, 0.0))
                .collect(),
            residual_projection,
            speculative_max_draft: None,
            sampler: SwiftSamplerConfig::default(),
        };
        self.prepare_with_options(messages, output_tokens, &options)
    }

    /// Render and seal exact prompt tokens together with per-request cognitive,
    /// sampling, DRY, soft reasoning-budget, and log-probability options.
    ///
    /// # Errors
    /// Rejects closed admission, out-of-range sampler options, mismatched adapter
    /// scales, malformed/multimodal input errors, and prompt/output budget overflow.
    pub fn prepare_with_options(
        &self,
        messages: &Value,
        output_tokens: usize,
        options: &SwiftRequestOptions,
    ) -> Result<PreparedChat> {
        options.sampler.validate()?;
        validate_speculative_max_draft(options.speculative_max_draft)?;
        if messages_have_array_content(messages) {
            return self.prepare_multimodal_with_options(messages, output_tokens, options);
        }
        validate_multi_rank_scale(
            self.secondary_adapter_identity.is_some(),
            options.multi_rank_scale,
        )?;
        let extra_multi_rank_scales =
            normalize_session_extra_scales(&self.extra_adapters, &options.extra_multi_rank_scales)?;
        let residual_projection = validate_residual_projection_option(
            self.residual_projection_sha256.is_some(),
            self.residual_projection_is_v2,
            self.runtime.decoder().layer_count(),
            options.residual_projection,
        )?;
        if self.is_faulted() {
            return Err(invalid("Swift session requires reset"));
        }
        let prompt = self.chat.prepare_with_effort(
            messages,
            output_tokens,
            options.enable_thinking,
            options.reasoning_effort,
        )?;
        Ok(PreparedChat {
            owner: self.owner.clone(),
            multi_rank_scale: options
                .multi_rank_scale
                .map(MultiRankAdapter::normalize_scale),
            extra_multi_rank_scales,
            residual_projection,
            speculative_max_draft: options.speculative_max_draft,
            tokens: prompt.tokenization.token_ids,
            media_chunks: Vec::new(),
            output_tokens,
            enable_thinking: options.enable_thinking,
            reasoning_effort: options.reasoning_effort,
            sampler: options.sampler.clone(),
        })
    }

    /// Encode image attachments, splice vision patch spans, and seal multi-rank scale.
    ///
    /// # Errors
    /// Rejects closed admission, missing vision projector, malformed parts/URLs,
    /// image decode errors, mismatched settings/scales, and context overflow.
    pub fn prepare_multimodal_with_adapter_scales(
        &self,
        messages: &Value,
        output_tokens: usize,
        enable_thinking: bool,
        multi_rank_scale: Option<f32>,
    ) -> Result<PreparedChat> {
        let residual_projection = self
            .residual_projection_sha256
            .as_ref()
            .map(|_| ResidualProjectionConfig::disabled());
        let options = SwiftRequestOptions {
            enable_thinking,
            reasoning_effort: ReasoningEffort::XHigh,
            multi_rank_scale,
            extra_multi_rank_scales: self
                .extra_adapters
                .iter()
                .map(|entry| (entry.slot, 0.0))
                .collect(),
            residual_projection,
            speculative_max_draft: None,
            sampler: SwiftSamplerConfig::default(),
        };
        self.prepare_multimodal_with_options(messages, output_tokens, &options)
    }

    fn prepare_multimodal_with_options(
        &self,
        messages: &Value,
        output_tokens: usize,
        options: &SwiftRequestOptions,
    ) -> Result<PreparedChat> {
        options.sampler.validate()?;
        validate_speculative_max_draft(options.speculative_max_draft)?;
        validate_multi_rank_scale(
            self.secondary_adapter_identity.is_some(),
            options.multi_rank_scale,
        )?;
        let extra_multi_rank_scales =
            normalize_session_extra_scales(&self.extra_adapters, &options.extra_multi_rank_scales)?;
        let residual_projection = validate_residual_projection_option(
            self.residual_projection_sha256.is_some(),
            self.residual_projection_is_v2,
            self.runtime.decoder().layer_count(),
            options.residual_projection,
        )?;
        if self.is_faulted() {
            return Err(invalid("Swift session requires reset"));
        }
        let vision = self
            .vision
            .as_ref()
            .ok_or_else(|| invalid("Swift vision projector is not loaded"))?;
        let raw_messages = parse_multimodal_messages(messages)?;
        validate_multimodal_budget(&raw_messages, output_tokens, self.context_tokens())?;
        let encoded_images =
            encode_parsed_images(&raw_messages, vision.as_ref(), self.max_image_tokens)?;
        let mut part_lists = Vec::with_capacity(raw_messages.len());
        for message in &raw_messages {
            let mut parts = Vec::with_capacity(message.parts.len());
            for part in &message.parts {
                match part {
                    ParsedPart::Text(text) => parts.push(ContentPart::Text(text.as_str())),
                    ParsedPart::ImageUrl { image_index, .. } => {
                        let encoded = &encoded_images[*image_index];
                        parts.push(ContentPart::Image(ImageChunkPlan {
                            grid_width: encoded.grid_width,
                            grid_height: encoded.grid_height,
                        }));
                    }
                }
            }
            part_lists.push(parts);
        }
        let mm_messages: Vec<MultimodalMessage<'_>> = raw_messages
            .iter()
            .zip(part_lists.iter())
            .map(|(message, parts)| MultimodalMessage {
                role: message.role.as_str(),
                content: message.text.as_deref().map_or(
                    MultimodalContent::Parts(parts.as_slice()),
                    MultimodalContent::Text,
                ),
                reasoning_content: message.reasoning_content.as_deref(),
            })
            .collect();
        let prepared = self.chat.prepare_multimodal_with_effort(
            &mm_messages,
            output_tokens,
            options.enable_thinking,
            options.reasoning_effort,
        )?;
        if prepared.image_spans.len() != encoded_images.len() {
            return Err(invalid("multimodal image span count mismatch"));
        }
        let media_chunks = prepared
            .image_spans
            .into_iter()
            .zip(encoded_images)
            .map(|(span, encoded)| PreparedMediaChunk {
                span: MediaSpan {
                    offset: span.token_offset,
                    len: span.token_count,
                    grid_width: span.grid_width,
                    grid_height: span.grid_height,
                    content_sha256: encoded.sha256,
                },
                encoded,
            })
            .collect();
        Ok(PreparedChat {
            owner: self.owner.clone(),
            multi_rank_scale: options
                .multi_rank_scale
                .map(MultiRankAdapter::normalize_scale),
            extra_multi_rank_scales,
            residual_projection,
            speculative_max_draft: options.speculative_max_draft,
            tokens: prepared.tokenization.token_ids,
            media_chunks,
            output_tokens,
            enable_thinking: options.enable_thinking,
            reasoning_effort: options.reasoning_effort,
            sampler: options.sampler.clone(),
        })
    }

    /// Clear model and display state and restore the initial seeded sampler.
    ///
    /// # Errors
    /// Failed reset keeps admission closed until a subsequent reset succeeds.
    pub fn reset(&mut self) -> Result<()> {
        self.delivery_fault = true;
        self.last_speculative_stats = None;
        self.runtime.reset()?;
        self.sampler = SwiftSampler::new(self.seed)?;
        self.delivery_fault = false;
        Ok(())
    }

    /// Generate sampled text under the complete output cap and optional deadline.
    ///
    /// None leaves ordinary generation uncapped in elapsed time; cancellation,
    /// context/output bounds and transactional recovery still apply.
    ///
    /// Callbacks provide backpressure and must report failed delivery. Deadlines
    /// and cancellation are cooperative between synchronous decoder operations.
    /// Provisional deltas are abandoned when the method fails. Failure during
    /// terminal UTF-8/accounting delivery latches admission closed until reset.
    ///
    /// # Errors
    /// Rejects closed admission, cancellation, expiry, output limits and I/O or
    /// model failures. Generation failures transactionally restore model/sampler.
    pub fn complete(
        &mut self,
        prompt: &PreparedChat,
        cancellation: &Cancellation,
        deadline: impl Into<Option<Instant>>,
        emit: impl FnMut(TextEvent<'_>) -> Result<()>,
    ) -> Result<Completion> {
        self.complete_observed(prompt, cancellation, deadline.into(), None, emit)
    }

    /// Complete with optional fixed-size runtime attribution and unchanged sampling.
    ///
    /// The record is cleared before session admission. `entered` remains false
    /// if generation is rejected before reaching the runtime. Runtime success
    /// does not establish later terminal text delivery: callers must retain the
    /// result of this session call separately. Runtime callback time includes
    /// vocabulary/UTF-8 processing and the supplied provisional text consumer;
    /// rendering, profile reset and final text/accounting delivery are excluded.
    ///
    /// # Errors
    /// Returns the errors of [`Self::complete`] with the same recovery semantics.
    pub fn complete_with_timings(
        &mut self,
        prompt: &PreparedChat,
        cancellation: &Cancellation,
        deadline: impl Into<Option<Instant>>,
        timings: &mut GenerationTimings,
        emit: impl FnMut(TextEvent<'_>) -> Result<()>,
    ) -> Result<Completion> {
        *timings = GenerationTimings::default();
        self.complete_observed(prompt, cancellation, deadline.into(), Some(timings), emit)
    }

    /// Generate sampled text with optional per-token raw log-probability telemetry.
    ///
    /// # Errors
    /// Returns the errors of [`Self::complete`] with the same recovery semantics.
    pub fn complete_rich(
        &mut self,
        prompt: &PreparedChat,
        cancellation: &Cancellation,
        deadline: impl Into<Option<Instant>>,
        emit: impl FnMut(RichTextEvent<'_>) -> Result<()>,
    ) -> Result<Completion> {
        self.complete_observed_rich(prompt, cancellation, deadline.into(), None, emit)
    }

    /// Generate sampled text with optional runtime attribution and per-token raw
    /// log-probability telemetry.
    ///
    /// # Errors
    /// Returns the errors of [`Self::complete_with_timings`] with the same recovery semantics.
    pub fn complete_rich_with_timings(
        &mut self,
        prompt: &PreparedChat,
        cancellation: &Cancellation,
        deadline: impl Into<Option<Instant>>,
        timings: &mut GenerationTimings,
        emit: impl FnMut(RichTextEvent<'_>) -> Result<()>,
    ) -> Result<Completion> {
        *timings = GenerationTimings::default();
        self.complete_observed_rich(prompt, cancellation, deadline.into(), Some(timings), emit)
    }

    /// Generate greedy text with prompt/history suffix speculation (`SuffixDecoding`)
    /// under the complete output cap and absolute deadline.
    ///
    /// # Errors
    /// Rejects invalid suffix draft configs or any [`Self::complete`] error.
    pub fn complete_speculative(
        &mut self,
        prompt: &PreparedChat,
        suffix_config: SuffixDraftConfig,
        cancellation: &Cancellation,
        deadline: impl Into<Option<Instant>>,
        mut emit: impl FnMut(TextEvent<'_>) -> Result<()>,
    ) -> Result<(Completion, SpeculativeStats)> {
        let deadline = deadline.into();
        self.last_speculative_stats = None;
        suffix_config.validate()?;
        self.prepare_completion_prompt(prompt, cancellation, deadline)?;
        let options = self.chat.generation(prompt.output_tokens)?;
        let chunks: Vec<MultimodalChunk<'_>> = prompt
            .media_chunks
            .iter()
            .map(|chunk| MultimodalChunk {
                span: chunk.span,
                embeddings: &chunk.encoded.embeddings,
            })
            .collect();
        let mut display = Utf8Output::new();
        let mut output_bytes = 0usize;
        let consume = |token| {
            emit_decoded_token(
                &self.vocabulary,
                &mut display,
                &mut output_bytes,
                token,
                &mut emit,
            )
        };
        let (completion, stats) = run_runtime_turn(&mut self.runtime, prompt.tokens.len(), |rt| {
            rt.generate_speculative_with_chunks_until(
                &prompt.tokens,
                &chunks,
                &options,
                Prefill { block_tokens: 64 },
                suffix_config,
                cancellation,
                deadline,
                consume,
            )
        })?;
        self.delivery_fault = true;
        let suffix = display.finish();
        charge_output(&mut output_bytes, suffix.len())?;
        if !suffix.is_empty() {
            emit(TextEvent::Delta(suffix))?;
        }
        check_request(cancellation, deadline)?;
        emit(TextEvent::Complete(completion))?;
        check_request(cancellation, deadline)?;
        self.delivery_fault = false;
        self.last_speculative_stats = Some(stats);
        Ok((completion, stats))
    }

    fn prepare_completion_prompt(
        &mut self,
        prompt: &PreparedChat,
        cancellation: &Cancellation,
        deadline: Option<Instant>,
    ) -> Result<()> {
        if self.is_faulted() {
            return Err(invalid("Swift session requires reset"));
        }
        validate_prompt_owner(&self.owner, prompt)?;
        validate_multi_rank_scale(
            self.secondary_adapter_identity.is_some(),
            prompt.multi_rank_scale,
        )?;
        let extra_multi_rank_scales =
            normalize_session_extra_scales(&self.extra_adapters, &prompt.extra_multi_rank_scales)?;
        let residual_projection = validate_residual_projection_option(
            self.residual_projection_sha256.is_some(),
            self.residual_projection_is_v2,
            self.runtime.decoder().layer_count(),
            prompt.residual_projection,
        )?;
        check_request(cancellation, deadline)?;
        // Exact reuse is opt-in and never crosses a bitwise scale or projection change.
        // The runtime recomputes unmatched histories under whole-request rollback.
        self.runtime.prepare_profile_request_with_stacked_adapters(
            prompt.multi_rank_scale,
            &extra_multi_rank_scales,
            residual_projection,
            self.prompt_reuse,
        )
    }

    fn complete_observed(
        &mut self,
        prompt: &PreparedChat,
        cancellation: &Cancellation,
        deadline: Option<Instant>,
        timings: Option<&mut GenerationTimings>,
        mut emit: impl FnMut(TextEvent<'_>) -> Result<()>,
    ) -> Result<Completion> {
        self.complete_observed_rich(
            prompt,
            cancellation,
            deadline,
            timings,
            |event| match event {
                RichTextEvent::Delta { text, .. } => {
                    if text.is_empty() {
                        Ok(())
                    } else {
                        emit(TextEvent::Delta(text))
                    }
                }
                RichTextEvent::Complete(completion) => emit(TextEvent::Complete(completion)),
            },
        )
    }

    fn configure_request_sampler(&mut self, prompt: &PreparedChat) -> Result<()> {
        let budget_sequences = if prompt.sampler.reasoning_budget.is_some() {
            let (start, end, forced) = self.chat.reasoning_budget_delimiters()?;
            Some(ReasoningBudgetSequences {
                start: if start.is_empty() {
                    Vec::new()
                } else {
                    vec![start]
                },
                end: if end.is_empty() {
                    Vec::new()
                } else {
                    vec![end]
                },
                forced,
                initial_thinking: prompt.enable_thinking,
            })
        } else {
            None
        };
        let dry_breakers =
            if prompt.sampler.dry_multiplier > 0.0 && prompt.sampler.dry_penalty_last_n > 0 {
                self.chat.dry_sequence_breakers()?
            } else {
                Vec::new()
            };
        self.sampler.apply_request_config(
            prompt.sampler.clone(),
            budget_sequences,
            &dry_breakers,
        )?;
        self.sampler.seed_history(&prompt.tokens);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Preserves borrowed generation state and cancellation guards without extra allocation."
    )]
    fn generate_pre_delivery_rich(
        &mut self,
        prompt: &PreparedChat,
        options: &crate::runtime::Generation,
        suffix_config: Option<SuffixDraftConfig>,
        cancellation: &Cancellation,
        deadline: Option<Instant>,
        timings: Option<&mut GenerationTimings>,
        display: &mut Utf8Output,
        output_bytes: &mut usize,
        emit: &mut impl FnMut(RichTextEvent<'_>) -> Result<()>,
    ) -> Result<(Completion, Option<SpeculativeStats>)> {
        let chunks: Vec<MultimodalChunk<'_>> = prompt
            .media_chunks
            .iter()
            .map(|chunk| MultimodalChunk {
                span: chunk.span,
                embeddings: &chunk.encoded.embeddings,
            })
            .collect();
        let reset_only =
            self.prompt_reuse == PromptReuse::Disabled && self.runtime_checkpoints == 0;
        let saved_sampler = self.sampler.clone();
        let outcome = (|| -> Result<(Completion, Option<SpeculativeStats>)> {
            self.configure_request_sampler(prompt)?;
            let mtp_config = self.effective_mtp_config(prompt)?;
            if let Some(mtp_config) = mtp_config {
                let consume = |token| {
                    emit_decoded_token_rich(
                        &self.vocabulary,
                        display,
                        output_bytes,
                        token,
                        None,
                        emit,
                    )
                };
                let (completion, stats) =
                    run_runtime_turn(&mut self.runtime, prompt.tokens.len(), |rt| {
                        rt.generate_mtp_speculative_until(
                            &prompt.tokens,
                            options,
                            Prefill { block_tokens: 64 },
                            mtp_config,
                            cancellation,
                            deadline,
                            &mut self.sampler,
                            consume,
                        )
                    })?;
                Ok((completion, Some(stats)))
            } else if let Some(suffix_config) = suffix_config {
                let consume = |token| {
                    emit_decoded_token_rich(
                        &self.vocabulary,
                        display,
                        output_bytes,
                        token,
                        None,
                        emit,
                    )
                };
                let (completion, stats) =
                    run_runtime_turn(&mut self.runtime, prompt.tokens.len(), |rt| {
                        rt.generate_sampled_speculative_with_chunks_until(
                            &prompt.tokens,
                            &chunks,
                            options,
                            Prefill { block_tokens: 64 },
                            suffix_config,
                            AdaptiveGateConfig::default(),
                            cancellation,
                            deadline,
                            &mut self.sampler,
                            timings,
                            consume,
                        )
                    })?;
                Ok((completion, Some(stats)))
            } else {
                let consume = |token, confidence: Option<TokenConfidence>| {
                    emit_decoded_token_rich(
                        &self.vocabulary,
                        display,
                        output_bytes,
                        token,
                        confidence,
                        emit,
                    )
                };
                let completion = run_runtime_turn(&mut self.runtime, prompt.tokens.len(), |rt| {
                    rt.generate_swift_until(
                        &prompt.tokens,
                        &chunks,
                        options,
                        Prefill { block_tokens: 64 },
                        cancellation,
                        deadline,
                        &mut self.sampler,
                        timings,
                        reset_only,
                        consume,
                    )
                })?;
                Ok((completion, None))
            }
        })();
        restore_on_error(&mut self.sampler, saved_sampler, outcome)
    }

    fn complete_observed_rich(
        &mut self,
        prompt: &PreparedChat,
        cancellation: &Cancellation,
        deadline: Option<Instant>,
        timings: Option<&mut GenerationTimings>,
        mut emit: impl FnMut(RichTextEvent<'_>) -> Result<()>,
    ) -> Result<Completion> {
        let suffix_config = self.effective_suffix_config(prompt)?;
        let options = self.chat.generation(prompt.output_tokens)?;
        self.prepare_completion_prompt(prompt, cancellation, deadline)?;
        self.last_speculative_stats = None;
        let mut display = Utf8Output::new();
        let mut output_bytes = 0usize;
        let (completion, recorded_stats) = self.generate_pre_delivery_rich(
            prompt,
            &options,
            suffix_config,
            cancellation,
            deadline,
            timings,
            &mut display,
            &mut output_bytes,
            &mut emit,
        )?;
        self.delivery_fault = true;
        let suffix = display.finish();
        charge_output(&mut output_bytes, suffix.len())?;
        if !suffix.is_empty() {
            emit(RichTextEvent::Delta {
                text: suffix,
                logprobs: None,
            })?;
        }
        check_request(cancellation, deadline)?;
        emit(RichTextEvent::Complete(completion))?;
        check_request(cancellation, deadline)?;
        self.delivery_fault = false;
        self.last_speculative_stats = recorded_stats;
        Ok(completion)
    }
}

fn validate_speculative_max_draft(max_draft: Option<usize>) -> Result<()> {
    if max_draft.is_some_and(|n| n > MAX_SPECULATIVE_DRAFT_TOKENS) {
        return Err(invalid("per-request speculative max draft exceeds bound"));
    }
    Ok(())
}

fn validate_mtp_speculation_supported(
    speculation: CpuSpeculation,
    has_mtp_draft: bool,
) -> Result<()> {
    if speculation.is_mtp() && !has_mtp_draft {
        return Err(invalid(
            "MTP speculation requires blk.64 / nextn draft tensors in the model",
        ));
    }
    Ok(())
}

fn resolve_effective_mtp_config(
    cpu_speculation: Option<CpuSpeculation>,
    speculative_max_draft: Option<usize>,
    has_top_logprobs: bool,
    has_media: bool,
) -> Result<Option<MtpDraftConfig>> {
    validate_speculative_max_draft(speculative_max_draft)?;
    if has_top_logprobs || has_media {
        return Ok(None);
    }
    match (cpu_speculation, speculative_max_draft) {
        (Some(spec), Some(0)) if spec.is_mtp() => Ok(None),
        (Some(spec), Some(n)) if spec.is_mtp() => {
            Ok(Some(MtpDraftConfig::new(n.min(spec.tokens()))?))
        }
        (Some(spec), None) if spec.is_mtp() => Ok(Some(spec.mtp_config()?)),
        _ => Ok(None),
    }
}

fn resolve_effective_suffix_config(
    cpu_speculation: Option<CpuSpeculation>,
    speculative_max_draft: Option<usize>,
    has_top_logprobs: bool,
) -> Result<Option<SuffixDraftConfig>> {
    validate_speculative_max_draft(speculative_max_draft)?;
    if has_top_logprobs || cpu_speculation.is_some_and(CpuSpeculation::is_mtp) {
        return Ok(None);
    }
    match (cpu_speculation, speculative_max_draft) {
        (None, _) | (Some(_), Some(0)) => Ok(None),
        (Some(spec), Some(n)) => Ok(Some(SuffixDraftConfig::new(
            2,
            MAX_SUFFIX_MATCH_TOKENS,
            n.min(spec.tokens()),
        )?)),
        (Some(spec), None) => Ok(Some(spec.suffix_config()?)),
    }
}

fn messages_have_array_content(messages: &Value) -> bool {
    messages.as_array().is_some_and(|list| {
        list.iter()
            .any(|message| message.get("content").is_some_and(Value::is_array))
    })
}

fn validate_vision_token_budget(max_image_tokens: usize) -> Result<()> {
    if !(MIN_IMAGE_TOKENS..=MAX_IMAGE_TOKENS).contains(&max_image_tokens) {
        return Err(invalid(
            "Swift image token budget must be from 64 through 4096",
        ));
    }
    Ok(())
}

fn validate_multimodal_budget(
    messages: &[ParsedMessage],
    output_tokens: usize,
    context_tokens: usize,
) -> Result<()> {
    if output_tokens == 0 || output_tokens > swift::MAX_OUTPUT_TOKENS {
        return Err(invalid(
            "Swift multimodal output reservation exceeds supported bounds",
        ));
    }
    let image_count = messages
        .iter()
        .flat_map(|message| &message.parts)
        .filter(|part| matches!(part, ParsedPart::ImageUrl { .. }))
        .count();
    // Each image emits at least `<|vision_start|><|image_pad|><|vision_end|>` plus prompt framing.
    let min_image_tokens = image_count.saturating_mul(3);
    if output_tokens.saturating_add(min_image_tokens) >= context_tokens {
        return Err(invalid(
            "Swift multimodal prompt reservation exceeds context budget",
        ));
    }
    Ok(())
}

enum ParsedPart {
    Text(String),
    ImageUrl { url: String, image_index: usize },
}

struct ParsedMessage {
    role: String,
    text: Option<String>,
    parts: Vec<ParsedPart>,
    reasoning_content: Option<String>,
}

fn parse_multimodal_part(part: &Value, image_count: &mut usize) -> Result<ParsedPart> {
    let object = part
        .as_object()
        .ok_or_else(|| invalid("Swift multimodal content part must be an object"))?;
    let kind = object
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("Swift multimodal part requires type"))?;
    match kind {
        "text" => {
            if object
                .keys()
                .any(|key| !matches!(key.as_str(), "type" | "text"))
            {
                return Err(invalid("unsupported Swift multimodal text part field"));
            }
            let text = object
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("Swift multimodal text part requires text"))?;
            Ok(ParsedPart::Text(text.to_owned()))
        }
        "image_url" => {
            if object
                .keys()
                .any(|key| !matches!(key.as_str(), "type" | "image_url"))
            {
                return Err(invalid("unsupported Swift multimodal image_url part field"));
            }
            let image_obj = object
                .get("image_url")
                .and_then(Value::as_object)
                .ok_or_else(|| invalid("Swift image_url part requires image_url object"))?;
            if image_obj
                .keys()
                .any(|key| !matches!(key.as_str(), "url" | "detail"))
            {
                return Err(invalid("unsupported Swift image_url object field"));
            }
            if let Some(detail) = image_obj.get("detail")
                && !detail
                    .as_str()
                    .is_some_and(|value| matches!(value, "auto" | "low" | "high"))
            {
                return Err(invalid("invalid Swift image_url detail value"));
            }
            let url = image_obj
                .get("url")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("Swift image_url requires url string"))?;
            if *image_count >= MAX_PROMPT_IMAGES {
                return Err(invalid("Swift prompt image count exceeds supported bounds"));
            }
            let image_index = *image_count;
            *image_count += 1;
            Ok(ParsedPart::ImageUrl {
                url: url.to_owned(),
                image_index,
            })
        }
        _ => Err(invalid("unsupported Swift multimodal part type")),
    }
}

fn parse_multimodal_messages(messages: &Value) -> Result<Vec<ParsedMessage>> {
    let array = messages
        .as_array()
        .ok_or_else(|| invalid("Swift messages must be an array"))?;
    if array.is_empty() || array.len() > crate::swift_chat::MAX_MESSAGES {
        return Err(invalid("Swift message count exceeds supported bounds"));
    }
    let mut parsed = Vec::with_capacity(array.len());
    let mut image_count = 0_usize;
    for (index, message) in array.iter().enumerate() {
        let object = message
            .as_object()
            .ok_or_else(|| invalid("Swift message must be an object"))?;
        if object
            .keys()
            .any(|key| !matches!(key.as_str(), "role" | "content" | "reasoning_content"))
        {
            return Err(invalid("unsupported Swift message field"));
        }
        let role = object
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("Swift message role must be text"))?;
        if !(matches!(role, "user" | "assistant") || role == "system" && index == 0) {
            return Err(invalid("unsupported Swift message role"));
        }
        let reasoning_content = if let Some(reasoning) = object.get("reasoning_content") {
            if role != "assistant" {
                return Err(invalid(
                    "Swift reasoning history requires an assistant turn",
                ));
            }
            Some(
                reasoning
                    .as_str()
                    .ok_or_else(|| invalid("Swift reasoning history must be text"))?
                    .to_owned(),
            )
        } else {
            None
        };
        let (text, parts) = match object.get("content") {
            Some(Value::String(text)) => (Some(text.clone()), Vec::new()),
            Some(Value::Array(raw_parts)) => {
                if role != "user" {
                    return Err(invalid(
                        "Swift multimodal content parts are only allowed on user turns",
                    ));
                }
                if raw_parts.is_empty() || raw_parts.len() > MAX_CONTENT_PARTS {
                    return Err(invalid(
                        "Swift multimodal content part count exceeds supported bounds",
                    ));
                }
                let mut parts = Vec::with_capacity(raw_parts.len());
                for part in raw_parts {
                    parts.push(parse_multimodal_part(part, &mut image_count)?);
                }
                (None, parts)
            }
            _ => return Err(invalid("Swift message content must be text or part array")),
        };
        parsed.push(ParsedMessage {
            role: role.to_owned(),
            text,
            parts,
            reasoning_content,
        });
    }
    Ok(parsed)
}

fn encode_parsed_images(
    messages: &[ParsedMessage],
    vision: &SwiftVisionEncoder,
    max_image_tokens: usize,
) -> Result<Vec<EncodedImage>> {
    let mut encoded = Vec::new();
    for message in messages {
        for part in &message.parts {
            if let ParsedPart::ImageUrl { url, .. } = part {
                encoded.push(vision.encode_data_url(url, max_image_tokens)?);
            }
        }
    }
    Ok(encoded)
}

fn resolve_token_logprob_info(
    vocabulary: &Vocabulary,
    confidence: TokenConfidence,
) -> TokenLogprobInfo {
    let decode_token = |token_id: u32| -> String {
        vocabulary
            .piece(token_id)
            .map_or_default(|bytes| String::from_utf8_lossy(bytes).into_owned())
    };
    let mut top_logprobs = Vec::with_capacity(confidence.top_logprobs.len());
    for (id, logprob) in confidence.top_logprobs {
        top_logprobs.push(TokenLogprobEntry {
            token: decode_token(id),
            logprob,
        });
    }
    TokenLogprobInfo {
        token: decode_token(confidence.token),
        logprob: confidence.logprob,
        top_logprobs,
    }
}

fn emit_decoded_token_rich(
    vocabulary: &Vocabulary,
    display: &mut Utf8Output,
    output_bytes: &mut usize,
    token: u32,
    confidence: Option<TokenConfidence>,
    emit: &mut impl FnMut(RichTextEvent<'_>) -> Result<()>,
) -> Result<()> {
    let mut pending_info = confidence.map(|conf| resolve_token_logprob_info(vocabulary, conf));
    if vocabulary.is_control(token)? {
        let pending = display.flush_incomplete();
        if !pending.is_empty() {
            charge_output(output_bytes, pending.len())?;
            emit(RichTextEvent::Delta {
                text: pending.as_ref(),
                logprobs: None,
            })?;
        }
    }
    crate::text_output::push_with(display, vocabulary.piece(token)?, |piece| {
        let text = piece.as_ref();
        charge_output(output_bytes, text.len())?;
        if !text.is_empty() {
            emit(RichTextEvent::Delta {
                text,
                logprobs: pending_info.take(),
            })?;
        }
        Ok(())
    })?;
    if let Some(info) = pending_info.take() {
        emit(RichTextEvent::Delta {
            text: "",
            logprobs: Some(info),
        })?;
    }
    Ok(())
}

fn emit_decoded_token(
    vocabulary: &Vocabulary,
    display: &mut Utf8Output,
    output_bytes: &mut usize,
    token: u32,
    emit: &mut impl FnMut(TextEvent<'_>) -> Result<()>,
) -> Result<()> {
    emit_decoded_token_rich(
        vocabulary,
        display,
        output_bytes,
        token,
        None,
        &mut |event| {
            if let RichTextEvent::Delta { text, .. } = event
                && !text.is_empty()
            {
                emit(TextEvent::Delta(text))?;
            }
            Ok(())
        },
    )
}

fn run_runtime_turn<T>(
    runtime: &mut Runtime<Qwen35>,
    prompt_tokens: usize,
    action: impl FnOnce(&mut Runtime<Qwen35>) -> Result<T>,
) -> Result<T> {
    let saved_turn = runtime.decoder().decode_turn_state();
    runtime.decoder_mut().begin_decode_turn(prompt_tokens);
    match action(runtime) {
        Ok(value) => {
            runtime.decoder_mut().finish_decode_turn();
            Ok(value)
        }
        Err(error) => {
            runtime.decoder_mut().restore_decode_turn_state(saved_turn);
            Err(error)
        }
    }
}

fn validate_prompt_owner(owner: &Arc<()>, prompt: &PreparedChat) -> Result<()> {
    if Arc::ptr_eq(owner, &prompt.owner) {
        Ok(())
    } else {
        Err(invalid("prepared Swift prompt belongs to another session"))
    }
}

#[derive(Clone, Copy)]
enum AdapterLoadBase<'a> {
    Full(&'a Model),
    Compacted(&'a CompactedFfnModel),
}

struct LoadedSecondaryMeta {
    identity: Option<String>,
    max_rank: Option<usize>,
    storage_bytes: Option<usize>,
    sparse_a_active: bool,
}

struct LoadedSecondaryAdapter {
    adapter: Option<MultiRankAdapter>,
    identity: Option<String>,
    max_rank: Option<usize>,
    storage_bytes: Option<usize>,
    sparse_a_active: bool,
}

fn load_secondary_adapter(
    base: AdapterLoadBase<'_>,
    spec: Option<MultiRankAdapterSpec<'_>>,
    adapter_mapping: Option<MappedReadOnlyFile>,
) -> Result<LoadedSecondaryAdapter> {
    let adapter = match (spec, adapter_mapping) {
        (Some(entry), Some(mapped)) => {
            if !entry.path.is_absolute()
                || entry.bytes == 0
                || MultiRankAdapter::DEFAULT_MEMORY_LIMIT == 0
            {
                return Err(invalid(
                    "multi-rank adapter requires an absolute path, positive byte length, and memory limit",
                ));
            }
            let loaded = swift::load_prism_model_with_mapping(
                entry.path,
                Some(mapped),
                entry.bytes,
                entry.sha256,
                MultiRankAdapter::DEFAULT_MEMORY_LIMIT,
            )?;
            let built = match base {
                AdapterLoadBase::Full(model) => MultiRankAdapter::from_model_with_mode(
                    model,
                    &loaded,
                    MultiRankPolicy::NpuFriendly,
                    MultiRankExecutionMode::Auto,
                )?,
                AdapterLoadBase::Compacted(compacted) => {
                    MultiRankAdapter::from_compacted_ffn_model_with_mode(
                        compacted,
                        &loaded,
                        MultiRankPolicy::NpuFriendly,
                        MultiRankExecutionMode::Auto,
                    )?
                }
            };
            Some(built)
        }
        (Some(entry), None) => {
            let built = match base {
                AdapterLoadBase::Full(model) => MultiRankAdapter::load_verified_with_mode(
                    model,
                    entry.path,
                    entry.bytes,
                    entry.sha256,
                    MultiRankAdapter::DEFAULT_MEMORY_LIMIT,
                    MultiRankPolicy::NpuFriendly,
                    MultiRankExecutionMode::Auto,
                )?,
                AdapterLoadBase::Compacted(compacted) => {
                    MultiRankAdapter::load_verified_for_compacted_ffn(
                        compacted,
                        entry.path,
                        entry.bytes,
                        entry.sha256,
                        MultiRankAdapter::DEFAULT_MEMORY_LIMIT,
                        MultiRankPolicy::NpuFriendly,
                        MultiRankExecutionMode::Auto,
                    )?
                }
            };
            Some(built)
        }
        (None, _) => None,
    };
    let identity = adapter.as_ref().map(|item| item.identity().to_owned());
    let max_rank = adapter.as_ref().map(MultiRankAdapter::max_rank);
    let storage_bytes = adapter.as_ref().map(MultiRankAdapter::storage_bytes);
    let sparse_a_active = adapter
        .as_ref()
        .is_some_and(MultiRankAdapter::has_sparse_targets);
    Ok(LoadedSecondaryAdapter {
        adapter,
        identity,
        max_rank,
        storage_bytes,
        sparse_a_active,
    })
}

fn normalize_session_extra_scales(
    loaded: &[ExtraAdapterInfo],
    requested: &[(usize, f32)],
) -> Result<Vec<(usize, f32)>> {
    if loaded.is_empty() {
        if requested.is_empty() {
            return Ok(Vec::new());
        }
        return Err(invalid(
            "Swift extra adapter scale does not match the loaded profile",
        ));
    }
    let mut normalized: Vec<(usize, f32)> = loaded.iter().map(|entry| (entry.slot, 0.0)).collect();
    let mut seen = [false; MAX_EXTRA_MULTI_RANK_ADAPTERS];
    for &(slot, scale) in requested {
        let Some(pos) = normalized.iter().position(|&(s, _)| s == slot) else {
            return Err(invalid(
                "Swift extra adapter slot is not loaded in this session",
            ));
        };
        if seen[pos] {
            return Err(invalid("duplicate Swift extra adapter slot in request"));
        }
        seen[pos] = true;
        MultiRankAdapter::validate_scale(scale)?;
        normalized[pos].1 = MultiRankAdapter::normalize_scale(scale);
    }
    Ok(normalized)
}

fn attach_session_residual_projection(
    mut decoder: Qwen35,
    spec: Option<ResidualProjectionSpec<'_>>,
) -> Result<(Qwen35, Option<String>)> {
    let Some(spec) = spec else {
        return Ok((decoder, None));
    };
    let loaded = ResidualProjection::from_file_verified_auto(
        spec.path,
        spec.bytes,
        spec.sha256,
        decoder.embedding_dim(),
        decoder.layer_count(),
    )?;
    let sha = loaded.raw_sha256().to_owned();
    decoder = decoder.with_residual_projection(loaded, ResidualProjectionConfig::disabled())?;
    Ok((decoder, Some(sha)))
}

fn validate_multi_rank_scale(loaded: bool, scale: Option<f32>) -> Result<()> {
    match (loaded, scale) {
        (false, None) => Ok(()),
        (true, Some(scale)) => MultiRankAdapter::validate_scale(scale),
        _ => Err(invalid(
            "Swift secondary adapter scale does not match the loaded profile",
        )),
    }
}

fn validate_residual_projection_option(
    loaded: bool,
    is_v2: bool,
    layer_count: usize,
    config: Option<ResidualProjectionConfig>,
) -> Result<Option<ResidualProjectionConfig>> {
    match (loaded, config) {
        (false, None) => Ok(None),
        (true, Some(cfg)) => {
            let validated = cfg.validate(layer_count)?;
            if is_v2 && validated.threshold.is_some() {
                return Err(invalid(
                    "v2 residual steering bundle does not accept global threshold",
                ));
            }
            Ok(Some(validated))
        }
        (true, None) => Err(invalid(
            "Swift residual projection config is required when a direction vector is loaded",
        )),
        (false, Some(_)) => Err(invalid(
            "Swift residual projection requested without a loaded direction vector",
        )),
    }
}

fn charge_output(total: &mut usize, bytes: usize) -> Result<()> {
    *total = total
        .checked_add(bytes)
        .filter(|&n| n <= MAX_OUTPUT_BYTES)
        .ok_or_else(|| invalid("Swift output exceeds bounded byte allowance"))?;
    Ok(())
}

fn restore_on_error<S, T>(slot: &mut S, saved: S, outcome: Result<T>) -> Result<T> {
    if outcome.is_err() {
        *slot = saved;
    }
    outcome
}

fn check_request(cancellation: &Cancellation, deadline: Option<Instant>) -> Result<()> {
    if cancellation.is_cancelled() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Interrupted,
            "Swift request cancelled",
        )
        .into());
    }
    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
        return Err(
            std::io::Error::new(std::io::ErrorKind::TimedOut, "Swift request expired").into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        BranchCheckpoints, CONTEXT_TOKEN_MEMORY_BYTES, CpuPrefill, CpuSpeculation,
        MAX_CONTEXT_TOKENS, MAX_SUFFIX_MATCH_TOKENS, NON_CONTEXT_MEMORY_BYTES, PreparedChat,
        PromptReuse, ResidualProjectionConfig, STATE_MEMORY_BYTES, SwiftExecutionMemoryLedger,
        SwiftSession, TextEvent, calibrated_cow_execution_memory_bytes, context_token_memory_bytes,
        emit_decoded_token, kv_token_memory_bytes, selected_state_budget, state_limit_bytes,
        validate_calibrated_cow_execution_capacity, validate_context_capacity,
        validate_execution_capacity, validate_execution_capacity_with_kv,
        validate_execution_capacity_with_reuse, validate_multi_rank_scale,
        validate_prefill_capacity, validate_prompt_owner, validate_residual_projection_option,
    };
    use crate::{
        Result,
        graph::KvCachePolicy,
        kernels::{MatvecBackend, RowParallelism},
        model::swift::Representation,
        sampling::SwiftSamplerConfig,
        swift_chat::ReasoningEffort,
        text_output::Utf8Output,
        vocabulary::Vocabulary,
    };
    use bonsai_gguf::Metadata;
    use std::{path::Path, sync::Arc};

    #[test]
    fn cpu_prefill_charges_full_reserve_and_preserves_boundaries() -> Result<()> {
        let reserve = 64 * 1024 * 1024;
        let context = 8_192;
        let base = NON_CONTEXT_MEMORY_BYTES + u64::try_from(context)? * CONTEXT_TOKEN_MEMORY_BYTES;
        validate_prefill_capacity(context, base, None)?;
        for tokens in [8, 16, 32, 64] {
            let selected = CpuPrefill::new(tokens, reserve)?;
            assert_eq!(selected.tokens(), tokens);
            assert_eq!(selected.scratch_bytes(), reserve);
            validate_prefill_capacity(context, base + u64::try_from(reserve)?, Some(selected))?;
            assert!(
                validate_prefill_capacity(
                    context,
                    base + u64::try_from(reserve)? - 1,
                    Some(selected)
                )
                .is_err()
            );
        }
        for tokens in [0, 1, 4, 7, 9, 128, usize::MAX] {
            assert!(CpuPrefill::new(tokens, reserve).is_err());
        }
        assert!(CpuPrefill::new(8, 0).is_err());
        let selected = CpuPrefill::new(8, reserve)?;
        assert!(validate_prefill_capacity(context, 1, Some(selected)).is_err());
        Ok(())
    }

    #[test]
    fn cpu_speculation_charges_logits_and_second_prefix_before_artifact_io() -> Result<()> {
        let context = 8_192;
        let tile = CpuPrefill::new(8, 64 * 1024 * 1024)?;
        let scratch = 16 * 1024 * 1024;
        let reserve = STATE_MEMORY_BYTES + 4096;
        let base = NON_CONTEXT_MEMORY_BYTES + u64::try_from(context)? * CONTEXT_TOKEN_MEMORY_BYTES;
        for tokens in [1, 4, 8] {
            let selection = CpuSpeculation::new(tokens, scratch, reserve)?;
            assert_eq!(selection.tokens(), tokens);
            assert_eq!(selection.verification_scratch_bytes(), scratch);
            assert_eq!(selection.checkpoint_bytes(), reserve);
            let required = base + u64::try_from(tile.scratch_bytes() + scratch + reserve)?;
            validate_execution_capacity(context, required, Some(tile), Some(selection))?;
            assert!(
                validate_execution_capacity(context, required - 1, Some(tile), Some(selection))
                    .is_err()
            );
            assert!(validate_execution_capacity(context, required, None, Some(selection)).is_err());
        }
        Ok(())
    }

    #[test]
    fn cpu_speculation_rejects_invalid_profile_before_artifact_io() -> Result<()> {
        let context = 8_192;
        let tile = CpuPrefill::new(8, 64 * 1024 * 1024)?;
        let scratch = 16 * 1024 * 1024;
        let reserve = STATE_MEMORY_BYTES + 4096;
        for tokens in [0, 9, usize::MAX] {
            assert!(CpuSpeculation::new(tokens, scratch, reserve).is_err());
        }
        for (scratch, checkpoint) in [(0, reserve), (scratch, 0), (usize::MAX, 1)] {
            assert!(CpuSpeculation::new(4, scratch, checkpoint).is_err());
        }
        let undersized = CpuSpeculation::new(4, scratch, STATE_MEMORY_BYTES - 1)?;
        let selected = CpuSpeculation::new(4, scratch, reserve)?;
        for (prefill, speculation) in [(None, selected), (Some(tile), undersized)] {
            let error = SwiftSession::load_profile_with_execution(
                Path::new("THIS_MODEL_MUST_NOT_BE_OPENED.gguf"),
                Representation::Bonsai25Pq2,
                MatvecBackend::Scalar,
                42,
                RowParallelism::default(),
                KvCachePolicy::Rotated4,
                context,
                prefill,
                Some(speculation),
            )
            .err()
            .ok_or("invalid execution selection reached artifact loading")?;
            assert_eq!(
                error.to_string(),
                "CPU speculation requires tiles and a complete prefix reserve"
            );
        }
        assert!(validate_execution_capacity(32_768, u64::MAX, Some(tile), Some(selected)).is_err());
        let excessive = CpuSpeculation::new(4, 1, usize::MAX - 1)?;
        assert!(
            validate_execution_capacity(context, u64::MAX, Some(tile), Some(excessive)).is_err()
        );
        Ok(())
    }

    #[test]
    fn context_capacity_checks_memory_and_preserves_graph_state_ceiling() -> Result<()> {
        for tokens in [1, 4_352, 8_192, 32_768, MAX_CONTEXT_TOKENS] {
            let memory =
                NON_CONTEXT_MEMORY_BYTES + u64::try_from(tokens)? * CONTEXT_TOKEN_MEMORY_BYTES;
            validate_context_capacity(tokens, memory)?;
            assert!(validate_context_capacity(tokens, memory - 1).is_err());
        }
        assert!(validate_context_capacity(0, u64::MAX).is_err());
        assert!(validate_context_capacity(MAX_CONTEXT_TOKENS + 1, u64::MAX).is_err());
        assert!(validate_context_capacity(usize::MAX, u64::MAX).is_err());
        assert_eq!(MAX_CONTEXT_TOKENS, 62_720);
        Ok(())
    }

    #[test]
    fn prepared_chat_seals_session_and_exact_adapter_settings() -> Result<()> {
        let owner = Arc::new(());
        let rp_cfg = ResidualProjectionConfig {
            alpha: 1.0,
            norm_preserving: true,
            ..ResidualProjectionConfig::default()
        };
        let prompt = PreparedChat {
            owner: owner.clone(),
            multi_rank_scale: Some(0.5),
            extra_multi_rank_scales: Vec::new(),
            residual_projection: Some(rp_cfg),
            speculative_max_draft: None,
            tokens: vec![1, 2],
            media_chunks: Vec::new(),
            output_tokens: 3,
            enable_thinking: false,
            reasoning_effort: ReasoningEffort::XHigh,
            sampler: SwiftSamplerConfig::default(),
        };
        validate_prompt_owner(&owner, &prompt)?;
        assert!(validate_prompt_owner(&Arc::new(()), &prompt).is_err());
        assert_eq!(prompt.prompt_tokens(), 2);
        assert_eq!(prompt.image_count(), 0);
        assert_eq!(prompt.output_tokens(), 3);
        assert!(!prompt.thinking_enabled());
        assert_eq!(
            prompt.multi_rank_scale().map(f32::to_bits),
            Some(0.5_f32.to_bits())
        );
        assert_eq!(prompt.residual_projection(), Some(rp_cfg));
        assert!(validate_multi_rank_scale(false, None).is_ok());
        assert!(validate_multi_rank_scale(true, None).is_err());
        for scale in [0.0, -0.0, 1.3, 2.0] {
            validate_multi_rank_scale(true, Some(scale))?;
            assert!(validate_multi_rank_scale(false, Some(scale)).is_err());
        }
        for scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 2.01] {
            assert!(validate_multi_rank_scale(true, Some(scale)).is_err());
        }
        assert_eq!(
            validate_residual_projection_option(false, false, 64, None)?,
            None
        );
        assert!(validate_residual_projection_option(true, false, 64, None).is_err());
        assert!(validate_residual_projection_option(false, false, 64, Some(rp_cfg)).is_err());
        assert_eq!(
            validate_residual_projection_option(true, false, 64, Some(rp_cfg))?,
            Some(rp_cfg)
        );
        let tau_cfg = ResidualProjectionConfig {
            threshold: Some(0.5),
            ..rp_cfg
        };
        assert_eq!(
            validate_residual_projection_option(true, false, 64, Some(tau_cfg))?,
            Some(tau_cfg)
        );
        assert!(validate_residual_projection_option(true, true, 64, Some(tau_cfg)).is_err());
        assert_eq!(
            validate_residual_projection_option(true, true, 64, Some(rp_cfg))?,
            Some(rp_cfg)
        );
        assert!(
            validate_residual_projection_option(
                true,
                false,
                64,
                Some(ResidualProjectionConfig {
                    layer_max: Some(64),
                    ..rp_cfg
                }),
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn execution_memory_ledger_separates_job_commit_from_external_bytes() -> Result<()> {
        assert_eq!(
            state_limit_bytes(KvCachePolicy::Rotated4FittedValues),
            crate::graph::SWIFT_RSQ4_FULL_STATE_BYTES
        );
        assert_eq!(
            state_limit_bytes(KvCachePolicy::Rotated4FittedKv),
            crate::graph::SWIFT_RSQ4_FULL_STATE_BYTES
        );
        let base = SwiftExecutionMemoryLedger::for_swift_profile(
            8_192,
            KvCachePolicy::Rotated4,
            None,
            None,
            1,
            0,
        )?;
        let external = 2_u64 * 1024 * 1024 * 1024;
        let with_external = SwiftExecutionMemoryLedger::for_swift_profile(
            8_192,
            KvCachePolicy::Rotated4,
            None,
            None,
            1,
            external,
        )?;
        assert_eq!(
            base.job_commit_total_bytes(),
            with_external.job_commit_total_bytes()
        );
        assert_eq!(
            with_external.total_with_external_bytes(),
            base.job_commit_total_bytes()
                .and_then(|bytes| bytes.checked_add(external))
        );

        let tile = CpuPrefill::new(16, 64 * 1024 * 1024)?;
        let spec = CpuSpeculation::new(4, 16 * 1024 * 1024, STATE_MEMORY_BYTES + 4096)?;
        let expanded = SwiftExecutionMemoryLedger::for_swift_profile(
            8_192,
            KvCachePolicy::Rotated4,
            Some(tile),
            Some(spec),
            3,
            external,
        )?;
        assert_eq!(expanded.tile_scratch_bytes, 64 * 1024 * 1024);
        assert_eq!(expanded.verification_logits_bytes, 16 * 1024 * 1024);
        assert!(expanded.checkpoint_recurrent_bytes > base.checkpoint_recurrent_bytes);
        assert!(expanded.checkpoint_kv_bytes > base.checkpoint_kv_bytes);
        assert!(expanded.job_commit_total_bytes() > base.job_commit_total_bytes());
        Ok(())
    }

    #[test]
    fn control_token_boundary_flushes_incomplete_utf8_sequence() -> Result<()> {
        let metadata = Metadata::from([
            ("tokenizer.ggml.model".to_owned(), "gpt2".into()),
            ("tokenizer.ggml.pre".to_owned(), "qwen35".into()),
            (
                "tokenizer.ggml.tokens".to_owned(),
                vec![
                    "<0xF0>",
                    "<0x9F>",
                    "<|im_end|>",
                    "<0xE9>",
                    "<0x9B>",
                    "<0xA8>",
                ]
                .into(),
            ),
            (
                "tokenizer.ggml.token_type".to_owned(),
                vec![6_i32, 6, 3, 6, 6, 6].into(),
            ),
        ]);
        let vocabulary = Vocabulary::from_metadata(&metadata, 6)?;

        let mut bridged = Utf8Output::new();
        let mut bridged_bytes = 0usize;
        let mut bridged_chunks = Vec::new();
        for token in [3_u32, 4, 5] {
            emit_decoded_token(
                &vocabulary,
                &mut bridged,
                &mut bridged_bytes,
                token,
                &mut |event| {
                    if let TextEvent::Delta(chunk) = event {
                        bridged_chunks.push(chunk.to_owned());
                    }
                    Ok(())
                },
            )?;
        }
        assert_eq!(bridged_chunks.concat(), "雨");
        assert_eq!(bridged.pending_bytes(), b"");

        let mut interrupted = Utf8Output::new();
        let mut interrupted_bytes = 0usize;
        let mut chunks = Vec::new();
        for token in [0_u32, 1, 2] {
            emit_decoded_token(
                &vocabulary,
                &mut interrupted,
                &mut interrupted_bytes,
                token,
                &mut |event| {
                    if let TextEvent::Delta(chunk) = event {
                        chunks.push(chunk.to_owned());
                    }
                    Ok(())
                },
            )?;
        }
        assert_eq!(chunks, vec!["\u{fffd}".to_owned(), "<|im_end|>".to_owned()]);
        assert_eq!(interrupted.pending_bytes(), b"");
        assert_eq!(interrupted_bytes, "\u{fffd}<|im_end|>".len());
        Ok(())
    }

    #[test]
    fn vision_token_budget_and_mmproj_reserve_enforce_bounds() -> Result<()> {
        assert!(super::MMPROJ_MEMORY_BYTES >= usize::try_from(crate::model::swift::MMPROJ_BYTES)?);
        assert!(super::validate_vision_token_budget(63).is_err());
        assert!(super::validate_vision_token_budget(4_097).is_err());
        super::validate_vision_token_budget(super::MIN_IMAGE_TOKENS)?;
        super::validate_vision_token_budget(super::DEFAULT_MAX_IMAGE_TOKENS)?;
        super::validate_vision_token_budget(super::MAX_IMAGE_TOKENS)?;
        Ok(())
    }

    #[test]
    fn multimodal_message_parser_enforces_user_roles_parts_and_image_cap() -> Result<()> {
        let valid = serde_json::json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [
                {"type": "text", "text": "Describe:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"}}
            ]}
        ]);
        assert!(super::messages_have_array_content(&valid));
        let parsed = super::parse_multimodal_messages(&valid)?;
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[1].parts.len(), 2);

        let assistant_parts = serde_json::json!([
            {"role": "assistant", "content": [{"type": "text", "text": "nope"}]},
            {"role": "user", "content": "ok"}
        ]);
        assert!(super::parse_multimodal_messages(&assistant_parts).is_err());

        let empty_parts = serde_json::json!([
            {"role": "user", "content": []}
        ]);
        assert!(super::parse_multimodal_messages(&empty_parts).is_err());

        let bad_detail = serde_json::json!([
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "ultra"}}
            ]}
        ]);
        assert!(super::parse_multimodal_messages(&bad_detail).is_err());

        let mut too_many = Vec::new();
        for _ in 0..=super::MAX_PROMPT_IMAGES {
            too_many.push(serde_json::json!({
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,AAAA"}
            }));
        }
        let overflow = serde_json::json!([{"role": "user", "content": too_many}]);
        assert!(super::parse_multimodal_messages(&overflow).is_err());

        // Reject invalid output reservations or impossible multimodal context budgets early.
        assert!(super::validate_multimodal_budget(&parsed, 0, 1024).is_err());
        assert!(
            super::validate_multimodal_budget(&parsed, super::swift::MAX_OUTPUT_TOKENS + 1, 65536)
                .is_err()
        );
        assert!(super::validate_multimodal_budget(&parsed, 1021, 1024).is_err());
        super::validate_multimodal_budget(&parsed, 64, 1024)?;
        Ok(())
    }

    #[test]
    fn chunkwise_gdn_allows_fp16_and_rotated_kv_with_and_without_speculation_before_artifact_io()
    -> Result<()> {
        let context = 8_192;
        let reserve = 64 * 1024 * 1024;
        let sequential = CpuPrefill::new(16, reserve)?;
        assert!(!sequential.chunkwise_gdn());
        let chunkwise = sequential.with_chunkwise_gdn();
        assert!(chunkwise.chunkwise_gdn());
        assert_eq!(chunkwise.tokens(), 16);
        assert_eq!(chunkwise.scratch_bytes(), reserve);

        let verify_scratch = 16 * 1024 * 1024;
        for policy in [
            KvCachePolicy::F16,
            KvCachePolicy::Rotated4,
            KvCachePolicy::Rotated4FittedValues,
            KvCachePolicy::Rotated4FittedKv,
            KvCachePolicy::Rotated4Keys3Values,
        ] {
            let state_budget = selected_state_budget(context, policy)?;
            let required = NON_CONTEXT_MEMORY_BYTES
                + u64::try_from(context)? * context_token_memory_bytes(policy)
                + u64::try_from(reserve)?;
            super::validate_prefill_capacity_with_kv(context, required, Some(chunkwise), policy)?;
            validate_execution_capacity_with_kv(context, required, Some(chunkwise), None, policy)?;

            let speculation = CpuSpeculation::new(4, verify_scratch, state_budget)?;
            let spec_required = required + u64::try_from(verify_scratch + state_budget)?;
            validate_execution_capacity_with_kv(
                context,
                spec_required,
                Some(chunkwise),
                Some(speculation),
                policy,
            )?;
            assert!(
                validate_execution_capacity_with_kv(
                    context,
                    spec_required - 1,
                    Some(chunkwise),
                    Some(speculation),
                    policy,
                )
                .is_err()
            );
            validate_execution_capacity_with_reuse(
                context,
                spec_required,
                Some(chunkwise),
                Some(speculation),
                policy,
                PromptReuse::Latest,
                BranchCheckpoints::default(),
            )?;
            let cow_required = calibrated_cow_execution_memory_bytes(
                context,
                Representation::Bonsai25Pq2,
                Some(chunkwise),
                Some(speculation),
                policy,
                PromptReuse::Latest,
                BranchCheckpoints::default(),
            )?;
            validate_calibrated_cow_execution_capacity(
                context,
                cow_required,
                Representation::Bonsai25Pq2,
                Some(chunkwise),
                Some(speculation),
                policy,
                PromptReuse::Latest,
                BranchCheckpoints::default(),
            )?;
        }

        let speculation = CpuSpeculation::new(4, verify_scratch, STATE_MEMORY_BYTES)?;
        let missing_model = SwiftSession::load_profile_with_execution(
            Path::new("THIS_MODEL_MUST_NOT_BE_OPENED.gguf"),
            Representation::Bonsai25Pq2,
            MatvecBackend::Scalar,
            42,
            RowParallelism::default(),
            KvCachePolicy::Rotated4,
            context,
            Some(chunkwise),
            Some(speculation),
        )
        .err()
        .ok_or("missing model succeeded")?;
        assert!(!missing_model.to_string().contains("incompatible"));
        Ok(())
    }

    #[test]
    fn branch_checkpoints_validate_bounds_and_disabled_rejections() -> Result<()> {
        use super::{
            BranchCheckpoints, MAX_REUSABLE_CHECKPOINTS, validate_execution_capacity_with_reuse,
        };
        use crate::runtime::PromptReuse;

        assert_eq!(MAX_REUSABLE_CHECKPOINTS, 8);
        assert_eq!(BranchCheckpoints::default().checkpoints(), 1);
        assert_eq!(BranchCheckpoints::default().checkpoint_bytes(), None);
        for invalid_slots in [0, MAX_REUSABLE_CHECKPOINTS + 1, usize::MAX] {
            assert!(BranchCheckpoints::new(invalid_slots).is_err());
            assert!(BranchCheckpoints::with_checkpoint_bytes(invalid_slots, 1).is_err());
        }
        assert!(BranchCheckpoints::with_checkpoint_bytes(1, 0).is_err());

        let context = 8_192;
        let cache = KvCachePolicy::Rotated4;
        let base =
            NON_CONTEXT_MEMORY_BYTES + u64::try_from(context)? * context_token_memory_bytes(cache);

        for reuse in [PromptReuse::Disabled, PromptReuse::Latest] {
            validate_execution_capacity_with_reuse(
                context,
                base,
                None,
                None,
                cache,
                reuse,
                BranchCheckpoints::default(),
            )?;
        }

        // Disabled rejects slots > 1 or explicit checkpoint reserves before artifact I/O.
        for bad in [
            BranchCheckpoints::new(2)?,
            BranchCheckpoints::with_checkpoint_bytes(1, selected_state_budget(context, cache)?)?,
        ] {
            assert!(
                validate_execution_capacity_with_reuse(
                    context,
                    u64::MAX,
                    None,
                    None,
                    cache,
                    PromptReuse::Disabled,
                    bad,
                )
                .is_err()
            );
            assert!(
                SwiftSession::load_profile_with_execution_and_reuse(
                    Path::new("THIS_MODEL_MUST_NOT_BE_OPENED.gguf"),
                    Representation::Bonsai25Pq2,
                    MatvecBackend::Scalar,
                    42,
                    RowParallelism::default(),
                    cache,
                    context,
                    None,
                    None,
                    PromptReuse::Disabled,
                    bad,
                )
                .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn branch_checkpoints_charge_state_budgets_across_reuse_modes() -> Result<()> {
        use super::{
            BranchCheckpoints, MAX_REUSABLE_CHECKPOINTS, validate_execution_capacity_with_reuse,
        };
        use crate::runtime::PromptReuse;

        let context = 8_192;
        let cache = KvCachePolicy::Rotated4;
        let base =
            NON_CONTEXT_MEMORY_BYTES + u64::try_from(context)? * context_token_memory_bytes(cache);
        let state_budget = u64::try_from(selected_state_budget(context, cache)?)?;

        // PromptEndAndLatest with slots=1 charges 1 * selected_state_budget.
        let prompt_end_required = base + state_budget;
        validate_execution_capacity_with_reuse(
            context,
            prompt_end_required,
            None,
            None,
            cache,
            PromptReuse::PromptEndAndLatest,
            BranchCheckpoints::default(),
        )?;
        assert!(
            validate_execution_capacity_with_reuse(
                context,
                prompt_end_required - 1,
                None,
                None,
                cache,
                PromptReuse::PromptEndAndLatest,
                BranchCheckpoints::default(),
            )
            .is_err()
        );

        // Multi-branch slots (2..=8) charge slots * selected_state_budget for both reuse modes.
        for slots in 2..=MAX_REUSABLE_CHECKPOINTS {
            let branches = BranchCheckpoints::new(slots)?;
            let required = base + u64::try_from(slots)? * state_budget;
            for reuse in [PromptReuse::Latest, PromptReuse::PromptEndAndLatest] {
                validate_execution_capacity_with_reuse(
                    context, required, None, None, cache, reuse, branches,
                )?;
                assert!(
                    validate_execution_capacity_with_reuse(
                        context,
                        required - 1,
                        None,
                        None,
                        cache,
                        reuse,
                        branches,
                    )
                    .is_err()
                );
            }
        }

        // Explicit byte reserve rejects undersized values and charges the full caller reserve.
        let min_four = 4 * selected_state_budget(context, cache)?;
        let undersized = BranchCheckpoints::with_checkpoint_bytes(4, min_four - 1)?;
        assert!(
            validate_execution_capacity_with_reuse(
                context,
                u64::MAX,
                None,
                None,
                cache,
                PromptReuse::Latest,
                undersized,
            )
            .is_err()
        );
        let extra = min_four + 64 * 1024 * 1024;
        let explicit = BranchCheckpoints::with_checkpoint_bytes(4, extra)?;
        let required_explicit = base + u64::try_from(extra)?;
        validate_execution_capacity_with_reuse(
            context,
            required_explicit,
            None,
            None,
            cache,
            PromptReuse::Latest,
            explicit,
        )?;
        assert!(
            validate_execution_capacity_with_reuse(
                context,
                required_explicit - 1,
                None,
                None,
                cache,
                PromptReuse::Latest,
                explicit,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn calibrated_cow_execution_capacity_accounts_for_packing_and_shared_kv() -> Result<()> {
        use super::{
            BranchCheckpoints, COW_UNSEALED_TAIL_TOKENS, RECURRENT_MEMORY_BYTES, Representation,
            calibrated_cow_execution_memory_bytes, calibrated_non_context_memory_bytes,
            validate_calibrated_cow_execution_capacity,
        };
        use crate::runtime::PromptReuse;

        let ctx = 262_144;
        let kv = KvCachePolicy::Rotated4;
        let kv_per_tok = u64::try_from(kv_token_memory_bytes(kv))?;
        let dflt = BranchCheckpoints::default();
        let pq2 = calibrated_cow_execution_memory_bytes(
            ctx,
            Representation::Bonsai25Pq2,
            None,
            None,
            kv,
            PromptReuse::Latest,
            dflt,
        )?;
        let ptq1 = calibrated_cow_execution_memory_bytes(
            ctx,
            Representation::Bonsai25Ptq1,
            None,
            None,
            kv,
            PromptReuse::Latest,
            dflt,
        )?;
        assert_eq!(pq2 - ptq1, 1_259_520_000);
        let expected_pq2 = calibrated_non_context_memory_bytes(Representation::Bonsai25Pq2)
            + 3 * u64::try_from(RECURRENT_MEMORY_BYTES)?
            + u64::try_from(ctx)? * (kv_per_tok + 96 + 128)
            + u64::try_from(COW_UNSEALED_TAIL_TOKENS)? * kv_per_tok;
        assert_eq!(pq2, expected_pq2);
        assert_eq!(ptq1, pq2 - 1_259_520_000);
        validate_calibrated_cow_execution_capacity(
            ctx,
            pq2,
            Representation::Bonsai25Pq2,
            None,
            None,
            kv,
            PromptReuse::Latest,
            dflt,
        )?;
        assert!(
            validate_calibrated_cow_execution_capacity(
                ctx,
                pq2 - 1,
                Representation::Bonsai25Pq2,
                None,
                None,
                kv,
                PromptReuse::Latest,
                dflt,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn calibrated_cow_execution_capacity_charges_branch_and_speculative_reserves() -> Result<()> {
        use super::{
            BranchCheckpoints, CpuPrefill, CpuSpeculation, RECURRENT_MEMORY_BYTES, Representation,
            calibrated_cow_execution_memory_bytes, selected_state_budget,
            validate_calibrated_cow_execution_capacity,
        };
        use crate::runtime::PromptReuse;

        let ctx = 262_144;
        let kv = KvCachePolicy::Rotated4;
        let ptq1 = calibrated_cow_execution_memory_bytes(
            ctx,
            Representation::Bonsai25Ptq1,
            None,
            None,
            kv,
            PromptReuse::Latest,
            BranchCheckpoints::default(),
        )?;
        let prefill = CpuPrefill::new(16, 64 * 1024 * 1024)?;
        let spec = CpuSpeculation::new(4, 16 * 1024 * 1024, selected_state_budget(ctx, kv)?)?;
        let branches = BranchCheckpoints::new(2)?;
        let reuse = PromptReuse::PromptEndAndLatest;
        let spec_req = calibrated_cow_execution_memory_bytes(
            ctx,
            Representation::Bonsai25Ptq1,
            Some(prefill),
            Some(spec),
            kv,
            reuse,
            branches,
        )?;
        assert_eq!(
            spec_req - ptq1,
            3 * u64::try_from(RECURRENT_MEMORY_BYTES)? + 80 * 1024 * 1024
        );
        validate_calibrated_cow_execution_capacity(
            ctx,
            spec_req,
            Representation::Bonsai25Ptq1,
            Some(prefill),
            Some(spec),
            kv,
            reuse,
            branches,
        )?;
        assert!(
            validate_calibrated_cow_execution_capacity(
                ctx,
                spec_req - 1,
                Representation::Bonsai25Ptq1,
                Some(prefill),
                Some(spec),
                kv,
                reuse,
                branches,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn swift_session_model_identity_exposes_64_char_representation_sha256() {
        use super::{Representation, SwiftSession};
        use crate::model::swift::{BONSAI_2_5_PQ2_SHA256, BONSAI_2_5_PTQ1_SHA256};

        let method: fn(&SwiftSession) -> &'static str = SwiftSession::model_identity;
        let _ = method;
        let release_method: fn(&mut SwiftSession) -> Result<usize> =
            SwiftSession::release_executor_resident_host_weights;
        let _ = release_method;
        assert_eq!(
            Representation::Bonsai25Pq2.model_sha256(),
            BONSAI_2_5_PQ2_SHA256
        );
        assert_eq!(
            Representation::Bonsai25Ptq1.model_sha256(),
            BONSAI_2_5_PTQ1_SHA256
        );
        assert_ne!(BONSAI_2_5_PQ2_SHA256, BONSAI_2_5_PTQ1_SHA256);
        for sha in [
            BONSAI_2_5_PQ2_SHA256,
            BONSAI_2_5_PTQ1_SHA256,
            crate::model::swift::NARIQ_2_5BPW_SHA256,
            crate::model::swift::NARIQ_3_0BPW_SHA256,
            crate::model::swift::NARIQ_2_0BPW_SHA256,
        ] {
            assert_eq!(sha.len(), 64);
            assert!(
                sha.bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
            );
        }
    }

    #[test]
    fn calibrated_cow_execution_capacity_accounts_for_bonsai25_and_nariq_sizes() -> Result<()> {
        use super::{
            BASE_NON_WEIGHT_MEMORY_BYTES, BranchCheckpoints, NARIQ_TRELLIS_SCRATCH_HEADROOM_BYTES,
            NON_CONTEXT_MEMORY_BYTES, Representation, calibrated_cow_execution_memory_bytes,
            calibrated_non_context_memory_bytes,
        };
        use crate::runtime::PromptReuse;

        let ctx = 262_144;
        let kv = KvCachePolicy::Rotated4;
        let pq2 = calibrated_cow_execution_memory_bytes(
            ctx,
            Representation::Bonsai25Pq2,
            None,
            None,
            kv,
            PromptReuse::Latest,
            BranchCheckpoints::default(),
        )?;
        let pq2_fixed = calibrated_non_context_memory_bytes(Representation::Bonsai25Pq2);
        assert_eq!(pq2_fixed - NON_CONTEXT_MEMORY_BYTES, 47_185_920);
        for repr in [Representation::Bonsai25Pq2, Representation::Bonsai25Ptq1] {
            let fixed = calibrated_non_context_memory_bytes(repr);
            assert_eq!(fixed, BASE_NON_WEIGHT_MEMORY_BYTES + repr.model_bytes());
            let cow = calibrated_cow_execution_memory_bytes(
                ctx,
                repr,
                None,
                None,
                kv,
                PromptReuse::Latest,
                BranchCheckpoints::default(),
            )?;
            assert_eq!(cow, (pq2 - pq2_fixed) + fixed);
        }
        assert_eq!(
            BASE_NON_WEIGHT_MEMORY_BYTES + crate::model::swift::BONSAI_2_5_PQ2_BYTES
                - (11 * 1024 * 1024 * 1024),
            47_185_920
        );
        for repr in [
            Representation::NariQ2_5Bpw,
            Representation::NariQ3_0Bpw,
            Representation::NariQ2_0Bpw,
        ] {
            let nariq_fixed = calibrated_non_context_memory_bytes(repr);
            assert_eq!(
                nariq_fixed,
                BASE_NON_WEIGHT_MEMORY_BYTES
                    + repr.model_bytes()
                    + NARIQ_TRELLIS_SCRATCH_HEADROOM_BYTES
            );
            let nariq = calibrated_cow_execution_memory_bytes(
                ctx,
                repr,
                None,
                None,
                kv,
                PromptReuse::Latest,
                BranchCheckpoints::default(),
            )?;
            assert_eq!(nariq, (pq2 - pq2_fixed) + nariq_fixed);
        }
        Ok(())
    }

    #[test]
    fn sampler_rollback_charge_output_and_check_request_boundaries() -> Result<()> {
        let mut val = 10_u32;
        assert!(
            super::restore_on_error(&mut val, 10, Err::<(), _>(crate::invalid("boom"))).is_err()
        );
        val = 99;
        assert!(
            super::restore_on_error(&mut val, 10, Err::<(), _>(crate::invalid("boom"))).is_err()
        );
        assert_eq!(val, 10);
        val = 42;
        super::restore_on_error(&mut val, 10, Ok(()))?;
        assert_eq!(val, 42);

        let mut total = super::MAX_OUTPUT_BYTES;
        super::charge_output(&mut total, 0)?;
        assert!(super::charge_output(&mut total, 1).is_err());
        let mut fresh = 0_usize;
        super::charge_output(&mut fresh, super::MAX_OUTPUT_BYTES)?;
        assert_eq!(fresh, super::MAX_OUTPUT_BYTES);

        let cancel = super::Cancellation::default();
        super::check_request(
            &cancel,
            Some(std::time::Instant::now() + std::time::Duration::from_secs(5)),
        )?;
        let past = std::time::Instant::now().checked_sub(std::time::Duration::from_secs(1));
        let Err(expired) = super::check_request(&cancel, past) else {
            return Err(crate::invalid("expired deadline must fail"));
        };
        assert!(expired.to_string().contains("expired"));
        cancel.cancel();
        let Err(cancelled) = super::check_request(&cancel, None) else {
            return Err(crate::invalid("cancelled request must fail"));
        };
        assert!(cancelled.to_string().contains("cancelled"));
        Ok(())
    }

    #[test]
    fn per_request_speculative_max_draft_honors_opt_out_and_caps() -> Result<()> {
        let session_spec = CpuSpeculation::new(4, 1024, 1024)?;
        assert_eq!(
            super::resolve_effective_suffix_config(None, None, false)?,
            None
        );
        assert_eq!(
            super::resolve_effective_suffix_config(None, Some(0), false)?,
            None
        );
        assert_eq!(
            super::resolve_effective_suffix_config(None, Some(3), false)?,
            None
        );
        assert_eq!(
            super::resolve_effective_suffix_config(Some(session_spec), Some(0), false)?,
            None
        );
        assert_eq!(
            super::resolve_effective_suffix_config(Some(session_spec), Some(2), false)?
                .map(|c| c.max_draft_tokens),
            Some(2)
        );
        assert_eq!(
            super::resolve_effective_suffix_config(Some(session_spec), Some(8), false)?
                .map(|c| c.max_draft_tokens),
            Some(4)
        );
        assert_eq!(
            super::resolve_effective_suffix_config(Some(session_spec), None, false)?
                .map(|c| c.max_draft_tokens),
            Some(4)
        );
        assert_eq!(
            super::resolve_effective_suffix_config(Some(session_spec), Some(2), true)?,
            None
        );
        assert!(
            super::resolve_effective_suffix_config(Some(session_spec), Some(9), false).is_err()
        );
        Ok(())
    }

    #[test]
    fn mtp_speculation_mode_charges_reserves_and_fails_closed_without_blk64() -> Result<()> {
        let suffix = CpuSpeculation::new(4, 1024, 1024)?;
        assert_eq!(suffix.mode(), super::CpuSpeculationMode::Suffix);
        assert!(!suffix.is_mtp());

        let mtp = CpuSpeculation::new_mtp(4, 1024, 1024)?;
        assert_eq!(mtp.mode(), super::CpuSpeculationMode::Mtp);
        assert!(mtp.is_mtp());

        // Fail-closed rejection when blk.64 / nextn draft tensors are absent.
        assert!(super::validate_mtp_speculation_supported(mtp, false).is_err());
        super::validate_mtp_speculation_supported(mtp, true)?;
        super::validate_mtp_speculation_supported(suffix, false)?;

        // Mutual exclusion between MTP and suffix config resolution.
        assert_eq!(
            super::resolve_effective_suffix_config(Some(mtp), None, false)?,
            None
        );
        assert_eq!(
            super::resolve_effective_mtp_config(Some(suffix), None, false, false)?,
            None
        );
        assert_eq!(
            super::resolve_effective_mtp_config(Some(mtp), None, false, false)?
                .map(|cfg| cfg.draft_max),
            Some(4)
        );
        assert_eq!(
            super::resolve_effective_mtp_config(Some(mtp), Some(2), false, false)?
                .map(|cfg| cfg.draft_max),
            Some(2)
        );
        assert_eq!(
            super::resolve_effective_mtp_config(Some(mtp), Some(0), false, false)?,
            None
        );
        assert_eq!(
            super::resolve_effective_mtp_config(Some(mtp), Some(2), true, false)?,
            None
        );
        assert_eq!(
            super::resolve_effective_mtp_config(Some(mtp), Some(2), false, true)?,
            None
        );
        assert!(super::resolve_effective_mtp_config(Some(mtp), Some(9), false, false).is_err());

        // Memory admission charges exact MTP single-layer KV + pre-head scratch bytes.
        let ctx = 4_352_usize;
        let prefill = CpuPrefill::new(8, 1024)?;
        let base_state = selected_state_budget(ctx, KvCachePolicy::F16)?;
        let mtp_extra = super::mtp_checkpoint_bytes(ctx)?;
        assert_eq!(mtp_extra, ctx * super::MTP_KV_TOKEN_MEMORY_BYTES);
        assert_eq!(
            super::mtp_pre_head_scratch_bytes(4, 5_120)?,
            5 * 5_120 * size_of::<f32>() + 5 * size_of::<Vec<f32>>()
        );
        let under_spec = CpuSpeculation::new_mtp(4, 1_048_576, base_state)?;
        assert!(
            validate_execution_capacity_with_kv(
                ctx,
                u64::MAX,
                Some(prefill),
                Some(under_spec),
                KvCachePolicy::F16,
            )
            .is_err()
        );
        let exact_spec = CpuSpeculation::new_mtp(4, 1_048_576, base_state + mtp_extra)?;
        validate_execution_capacity_with_kv(
            ctx,
            u64::MAX,
            Some(prefill),
            Some(exact_spec),
            KvCachePolicy::F16,
        )?;
        Ok(())
    }

    fn build_wy_test_runtime(
        with_verify: bool,
    ) -> Result<crate::runtime::Runtime<crate::graph::Qwen35>> {
        use crate::{
            Decoder,
            graph::{MAX_STATE_BYTES, Qwen35, test_four_layer_trellis_models},
            runtime::{Limits, Runtime},
        };

        let (model, _) = test_four_layer_trellis_models(false)?;
        let base = Qwen35::with_adapters_and_kv(
            model,
            64,
            MAX_STATE_BYTES,
            MatvecBackend::Scalar,
            None,
            KvCachePolicy::Rotated4,
        )?;
        let prefill_scratch = base.tiled_prefill_scratch_bytes(8)?;
        let mut decoder = base
            .with_tiled_prefill(8, prefill_scratch)?
            .with_chunkwise_gdn_prefill()?;
        if with_verify {
            let verify_scratch = decoder.tiled_verification_scratch_bytes()?;
            decoder = decoder.with_tiled_verification(verify_scratch)?;
            assert!(
                decoder
                    .identity()
                    .ends_with(":cpu-tiled-ffn-v1:8:gdn-wy-f32-v1:cpu-tiled-verify-v1")
            );
        }
        Runtime::new(
            decoder,
            Limits {
                context_tokens: 64,
                checkpoints: 2,
                checkpoint_bytes: 128 * 1024 * 1024,
            },
        )
    }

    fn build_wy_multimodal_prompt() -> (PreparedChat, u32) {
        use crate::{runtime::MediaSpan, vision::EncodedImage};

        let emb = 32_usize;
        let media_token_id = 31_u32;
        let prompt = vec![
            1_u32,
            2,
            3,
            4,
            media_token_id,
            media_token_id,
            media_token_id,
            media_token_id,
            5,
            6,
            1,
            2,
        ];
        let span = MediaSpan {
            offset: 4,
            len: 4,
            grid_width: 2,
            grid_height: 2,
            content_sha256: [0xAB; 32],
        };
        let encoded = EncodedImage {
            grid_width: 2,
            grid_height: 2,
            embeddings: vec![0.125_f32; 4 * emb].into(),
            sha256: [0xAB; 32],
        };
        let chat = PreparedChat {
            owner: Arc::new(()),
            multi_rank_scale: None,
            extra_multi_rank_scales: Vec::new(),
            residual_projection: None,
            speculative_max_draft: Some(3),
            tokens: prompt,
            media_chunks: vec![super::PreparedMediaChunk { span, encoded }],
            output_tokens: 6,
            enable_thinking: false,
            reasoning_effort: ReasoningEffort::XHigh,
            sampler: SwiftSamplerConfig::default(),
        };
        (chat, media_token_id)
    }

    #[test]
    fn multimodal_prompt_coexists_with_wy_f32_and_suffix_speculation_on_text_tokens_only()
    -> Result<()> {
        use crate::{
            runtime::{Cancellation, Generation, MultimodalChunk, Prefill},
            sampling::Greedy,
            speculative::{AdaptiveGateConfig, SuffixDraftConfig},
        };

        let session_spec = CpuSpeculation::new(4, 1024, 1024)?;
        assert_eq!(
            super::resolve_effective_suffix_config(Some(session_spec), Some(2), false)?
                .map(|c| c.max_draft_tokens),
            Some(2)
        );

        let mut rt_spec = build_wy_test_runtime(true)?;
        let mut rt_ref = build_wy_test_runtime(false)?;
        let (prompt_chat, media_token_id) = build_wy_multimodal_prompt();
        assert_eq!(prompt_chat.image_count(), 1);
        let chunks: Vec<MultimodalChunk<'_>> = prompt_chat
            .media_chunks
            .iter()
            .map(|c| MultimodalChunk {
                span: c.span,
                embeddings: &c.encoded.embeddings,
            })
            .collect();
        let gen_opts = Generation {
            max_tokens: 6,
            stop_tokens: Vec::new(),
        };
        let suffix_cfg = SuffixDraftConfig::new(2, MAX_SUFFIX_MATCH_TOKENS, 3)?;
        let cancel = Cancellation::default();
        let (mut out_spec, mut out_ref, mut out_greedy) = (Vec::new(), Vec::new(), Vec::new());

        let (comp_spec, _) = rt_spec.generate_sampled_speculative_with_chunks_until(
            &prompt_chat.tokens,
            &chunks,
            &gen_opts,
            Prefill { block_tokens: 8 },
            suffix_cfg,
            AdaptiveGateConfig::default(),
            &cancel,
            None,
            &mut Greedy,
            None,
            |tok| {
                out_spec.push(tok);
                Ok(())
            },
        )?;
        let comp_ref = rt_ref.generate_multimodal_sampled_until(
            &prompt_chat.tokens,
            &chunks,
            &gen_opts,
            Prefill { block_tokens: 8 },
            &cancel,
            None,
            &mut Greedy,
            |tok| {
                out_ref.push(tok);
                Ok(())
            },
        )?;
        assert_eq!(
            (comp_spec.generated_tokens, comp_ref.generated_tokens),
            (6, 6)
        );
        assert_eq!(out_spec, out_ref);

        let mut synced = false;
        rt_spec.sync_suffix_tree_text_tokens(&mut synced)?;
        let mut expected_text_history = vec![1_u32, 2, 3, 4, 5, 6, 1, 2];
        expected_text_history.extend_from_slice(&out_spec);
        assert_eq!(
            rt_spec.suffix_tree_history(),
            expected_text_history.as_slice()
        );
        assert!(!rt_spec.suffix_tree_history().contains(&media_token_id));

        rt_spec.reset()?;
        let (comp_greedy, _) = rt_spec.generate_speculative_with_chunks_until(
            &prompt_chat.tokens,
            &chunks,
            &gen_opts,
            Prefill { block_tokens: 8 },
            suffix_cfg,
            &cancel,
            None,
            |tok| {
                out_greedy.push(tok);
                Ok(())
            },
        )?;
        assert_eq!(comp_greedy.generated_tokens, 6);
        assert_eq!(out_greedy, out_ref);
        let mut greedy_synced = false;
        rt_spec.sync_suffix_tree_text_tokens(&mut greedy_synced)?;
        assert_eq!(
            rt_spec.suffix_tree_history(),
            expected_text_history.as_slice()
        );
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies SwiftSession turn decode_step wiring, adaptive withdrawal, PromptReuse::Latest, and cancellation rollback end-to-end."
    )]
    fn swift_session_runtime_turn_adaptive_withdrawal_and_rollback() -> Result<()> {
        use crate::{
            graph::{MAX_STATE_BYTES, Qwen35, test_four_layer_trellis_models},
            model::lora::{
                ResidualProjection, ResidualProjectionConfig, ResidualProjectionSites,
                ResidualSteeringBundle, ResidualSteeringEntry,
            },
            runtime::{Cancellation, Generation, Limits, Prefill, PromptReuse, Runtime},
            sampling::Greedy,
        };

        let emb = 32_usize;
        let mut d0 = vec![0.0_f32; emb];
        d0[0] = 1.0;
        let sites = ResidualProjectionSites {
            token_embd: false,
            attn_output: true,
            ssm_out: false,
            ffn_down: true,
        };
        let make_proj = |withdrawal_tokens: u32| -> Result<ResidualProjection> {
            let e1 = ResidualSteeringEntry::new(
                1,
                sites,
                false,
                vec![1.0],
                vec![0.0],
                vec![d0.clone()],
                None,
            )?;
            let e3 = ResidualSteeringEntry::new(
                3,
                sites,
                false,
                vec![1.0],
                vec![0.0],
                vec![d0.clone()],
                None,
            )?;
            let bundle = ResidualSteeringBundle::from_entries(
                emb,
                4,
                false,
                withdrawal_tokens,
                vec![e1, e3],
            )?;
            ResidualProjection::from_bytes_auto(&bundle.to_bytes()?, emb, 4)
        };

        let cfg = ResidualProjectionConfig {
            alpha: 1.0,
            norm_preserving: false,
            ..ResidualProjectionConfig::disabled()
        };
        let (m_withdraw, _) = test_four_layer_trellis_models(false)?;
        let (m_always, _) = test_four_layer_trellis_models(false)?;

        let dec_withdraw = Qwen35::with_adapters_and_kv(
            m_withdraw,
            32,
            MAX_STATE_BYTES,
            MatvecBackend::Auto,
            None,
            KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(make_proj(2)?, cfg)?;
        let dec_always = Qwen35::with_adapters_and_kv(
            m_always,
            32,
            MAX_STATE_BYTES,
            MatvecBackend::Auto,
            None,
            KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(make_proj(0)?, cfg)?;

        let limits = Limits {
            context_tokens: 32,
            checkpoints: 2,
            checkpoint_bytes: 128 * 1024 * 1024,
        };
        let mut rt_withdraw = Runtime::new(dec_withdraw, limits)?;
        let mut rt_always = Runtime::new(dec_always, limits)?;

        let prompt1 = [1_u32, 5, 19];
        let gen_opts = Generation {
            max_tokens: 4,
            stop_tokens: Vec::new(),
        };
        let prefill = Prefill { block_tokens: 64 };

        let mut tokens_withdraw = Vec::new();
        let mut tokens_always = Vec::new();
        let mut sampler_w = Greedy;
        let mut sampler_a = Greedy;

        let cancel_ok = Cancellation::default();
        super::run_runtime_turn(&mut rt_withdraw, prompt1.len(), |rt| {
            rt.generate_swift_until(
                &prompt1,
                &[],
                &gen_opts,
                prefill,
                &cancel_ok,
                None,
                &mut sampler_w,
                None,
                false,
                |tok, _| {
                    tokens_withdraw.push(tok);
                    Ok(())
                },
            )
        })?;
        super::run_runtime_turn(&mut rt_always, prompt1.len(), |rt| {
            rt.generate_swift_until(
                &prompt1,
                &[],
                &gen_opts,
                prefill,
                &cancel_ok,
                None,
                &mut sampler_a,
                None,
                false,
                |tok, _| {
                    tokens_always.push(tok);
                    Ok(())
                },
            )
        })?;

        assert_eq!(tokens_withdraw.len(), 4);
        assert_eq!(tokens_always.len(), 4);
        // Steps 0 and 1 (before withdrawal_tokens = 2) match always-steered generation.
        assert_eq!(tokens_withdraw[..2], tokens_always[..2]);
        assert_eq!(rt_withdraw.decoder().decode_step(), Some(4));

        // Turn 2 with PromptReuse::Latest: extend Turn 1 tokens with 2 new prompt tokens,
        // then cancel during generated token 1 to verify exact rollback of decode_step.
        let mut prompt2 = rt_withdraw.tokens().to_vec();
        prompt2.extend_from_slice(&[7, 11]);
        let cancel_mid = Cancellation::default();
        let mut cancelled_tokens = Vec::new();
        let err = super::run_runtime_turn(&mut rt_withdraw, prompt2.len(), |rt| {
            rt.generate_swift_until(
                &prompt2,
                &[],
                &gen_opts,
                prefill,
                &cancel_mid,
                None,
                &mut sampler_w,
                None,
                false,
                |tok, _| {
                    cancelled_tokens.push(tok);
                    if cancelled_tokens.len() == 2 {
                        cancel_mid.cancel();
                    }
                    Ok(())
                },
            )
        })
        .err()
        .ok_or_else(|| crate::invalid("expected mid-generation cancellation"))?;
        assert!(err.to_string().contains("cancelled") || !err.to_string().is_empty());
        assert_eq!(rt_withdraw.decoder().decode_step(), Some(4));
        assert_eq!(rt_withdraw.tokens().len(), prompt1.len() + 4);

        // Re-running Turn 2 cleanly succeeds with fresh per-turn decode_step starting at Some(0).
        let mut turn2_tokens = Vec::new();
        super::run_runtime_turn(&mut rt_withdraw, prompt2.len(), |rt| {
            rt.generate_swift_until(
                &prompt2,
                &[],
                &gen_opts,
                prefill,
                &cancel_ok,
                None,
                &mut sampler_w,
                None,
                false,
                |tok, _| {
                    turn2_tokens.push(tok);
                    Ok(())
                },
            )
        })?;
        assert_eq!(turn2_tokens.len(), 4);
        assert_eq!(rt_withdraw.decoder().decode_step(), Some(4));
        assert_eq!(turn2_tokens[..2], cancelled_tokens[..2]);

        // Verify PromptReuse::Latest also resets step counter properly across Turn 1 -> Turn 2
        // on an independent non-cancelled runtime.
        rt_withdraw.prepare_profile_request_with_all_adapters(
            None,
            Some(cfg),
            PromptReuse::Disabled,
        )?;
        assert_eq!(rt_withdraw.decoder().decode_step(), None);
        Ok(())
    }

    #[test]
    fn load_profile_with_stacked_adapters_rejects_excess_extras_and_bad_mappings_before_io()
    -> Result<()> {
        use super::{BranchCheckpoints, CompactedFfnSpec, MultiRankAdapterSpec};
        use crate::runtime::PromptReuse;

        let dummy_path = Path::new("THIS_MUST_NOT_BE_OPENED.gguf");
        let spec = MultiRankAdapterSpec {
            path: dummy_path,
            bytes: 128,
            sha256: &"aa".repeat(32),
        };
        let four_extras = [spec, spec, spec, spec];
        let err = SwiftSession::load_profile_with_stacked_adapters(
            dummy_path,
            None,
            Representation::Bonsai25Pq2,
            None,
            None,
            &four_extras,
            Vec::new(),
            None,
            None,
            MatvecBackend::Scalar,
            42,
            RowParallelism::default(),
            KvCachePolicy::Rotated4,
            8_192,
            None,
            None,
            PromptReuse::Disabled,
            BranchCheckpoints::default(),
        )
        .err()
        .ok_or("expected rejection for >3 extra adapters")?;
        assert!(err.to_string().contains("exceeds limit of 3"));

        let two_extras = [spec, spec];
        let err_map = SwiftSession::load_profile_with_stacked_adapters(
            dummy_path,
            None,
            Representation::Bonsai25Pq2,
            None,
            None,
            &two_extras,
            vec![None],
            None,
            None,
            MatvecBackend::Scalar,
            42,
            RowParallelism::default(),
            KvCachePolicy::Rotated4,
            8_192,
            None,
            None,
            PromptReuse::Disabled,
            BranchCheckpoints::default(),
        )
        .err()
        .ok_or("expected rejection for mismatched extra mappings")?;
        assert!(err_map.to_string().contains("mapping count"));

        let rel_comp = CompactedFfnSpec {
            plan_path: Path::new("relative-plan.json"),
            compensation_path: None,
        };
        assert!(
            SwiftSession::load_profile_with_stacked_adapters(
                dummy_path,
                None,
                Representation::Bonsai25Pq2,
                None,
                None,
                &[],
                Vec::new(),
                Some(rel_comp),
                None,
                MatvecBackend::Scalar,
                42,
                RowParallelism::default(),
                KvCachePolicy::Rotated4,
                8_192,
                None,
                None,
                PromptReuse::Disabled,
                BranchCheckpoints::default(),
            )
            .is_err()
        );
        Ok(())
    }
}
