//! Batched multi-layer GPU graph executor and TDR chunk policy for Qualcomm Adreno Vulkan.
//!
//! Keeps token activations, residual streams, `F32` recurrent GDN/conv state, and `FP16`/`F32`
//! KV caches resident on the GPU across complete hybrid `Qwen35` recurrent and full-attention
//! layers, recording whole layers and multi-layer chunks into [`CommandBatchRecorder`] under an
//! explicit [`TdrChunkPolicy`] instead of synchronizing after every projection or operator.
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    ops::Range,
    path::{Path, PathBuf},
};

use bonsai_native_hash::Hasher;
use bonsai_prism_runtime::{
    Decoder, MAX_PREFILL_BLOCK_TOKENS, Result as RuntimeResult,
    kernels::{row_into, validate_tensor},
    model::{
        Model, Tensor,
        lora::{
            MultiRankAdapter, MultiRankPolicy, ResidualProjection, ResidualProjectionConfig,
            ResidualProjectionSite, ResidualProjectionSites,
        },
        swift::{BONSAI_2_5_PQ2_SHA256, BONSAI_2_5_PTQ1_SHA256},
    },
    sampling::{FiniteLogits, MAX_COMPACT_TOP_K},
    speculative::MAX_SPECULATIVE_DRAFT_TOKENS,
};
use bonsai_ternary::half_to_float;

use crate::{
    AdrenoAttentionPath, AttentionDescriptor, AttentionStrategy, Error, ProjectionKernelPath,
    VulkanDeviceCapabilities, attention_cache_key,
    device::{
        AdrenoVulkanDevice, BufferId, BufferSpan, CachedComputeChunk, CommandBatchRecorder,
        MAX_DESCRIPTOR_SETS_PER_SUBMIT, PipelineId, VulkanExecutionTimings, WeightArena,
    },
    executor::{
        BatchTokenPath, KIND_PQ2, KIND_PTQ1, KIND_Q8_0, MIN_SCRATCH_BYTES, PipelineCompileProfile,
        PreparedProjectionShaders, PreparedShaderSpec, ProjectionPipelines, Q8_0_WORDS_PER_BLOCK,
        Q8K_4PLANE_WORDS_PER_HALF, ShaderModuleDescriptor, attention_push_constants, checked_grid,
        checked_grid_limits, ensure_finite_f32, f32_slice_bytes, filter_prepared_specs,
        hadamard_norm_bits, prepare_shader_specs_parallel, repack_coalesced_into_bytes,
        repack_coalesced_word_count, should_use_gate_up_swiglu_splitk_limits,
        supports_32tok_128x32, supports_32tok_gemm, supports_splitk_gemv, u32_slice_bytes,
        validate_matrix,
    },
    hash_bytes, hash_str, hash_u32, hash_u64, hash_usize, select_attention_plan, spirv,
};

mod gdn_replay;

const WORKGROUP_X: u32 = 64;
const MAX_GRAPH_LAYERS: usize = 512;
const MAX_GRAPH_WIDTH: usize = 1_048_576;
const MIN_NORM_OR_BIAS_BYTES: u64 = 16;
const CHECKPOINT_READBACK_BYTES: u64 = 4 * 1024 * 1024;
const VOCAB_SORT_TILE: u32 = 256;
const COMPACT_PAIR_BYTES: usize = 2 * size_of::<u32>();
const FUSED_FFN_GATE_UP_SWIGLU_MAX_TOKENS: usize = 8;

/// Explicit Windows WDDM Timeout Detection and Recovery (`TDR`) chunking policy.
///
/// Controls how many transformer layers are recorded into each batched Vulkan command buffer
/// submission (`layers_per_submit`) and the maximum compute dispatches allowed per individual
/// queue submit (`max_stages_per_submit`), trading per-submit host latency against GPU preemption
/// margins under Windows' 2-second WDDM timeout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TdrChunkPolicy {
    /// Number of consecutive transformer layers recorded per GPU submit (`1..=64`, default `8`).
    pub layers_per_submit: usize,
    /// Maximum number of compute stages packed into any single GPU submit (`1..=4096`).
    pub max_stages_per_submit: usize,
}

impl TdrChunkPolicy {
    /// Default chunk size (`8` layers/submit reduces a 64-layer token from ~256+ submits to `<= 8`).
    pub const DEFAULT_LAYERS_PER_SUBMIT: usize = 8;
    /// Upper bound on layers bundled in one chunk submit.
    pub const MAX_LAYERS_PER_SUBMIT: usize = 64;
    /// Default stage cap per command-buffer submit safely below pool/descriptor limits.
    pub const DEFAULT_MAX_STAGES_PER_SUBMIT: usize = 2048;

    /// Constructs and validates an explicit [`TdrChunkPolicy`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if `layers_per_submit` or `max_stages_per_submit` is zero
    /// or exceeds crate bounds.
    pub fn new(layers_per_submit: usize, max_stages_per_submit: usize) -> Result<Self, Error> {
        let policy = Self {
            layers_per_submit,
            max_stages_per_submit,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Validates that chunking parameters are non-zero and bounded.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on out-of-range `layers_per_submit` or
    /// `max_stages_per_submit`.
    pub fn validate(&self) -> Result<(), Error> {
        if self.layers_per_submit == 0 || self.layers_per_submit > Self::MAX_LAYERS_PER_SUBMIT {
            return Err(Error::InvalidInput(format!(
                "layers_per_submit must be in 1..={}, got {}",
                Self::MAX_LAYERS_PER_SUBMIT,
                self.layers_per_submit
            )));
        }
        if self.max_stages_per_submit == 0
            || self.max_stages_per_submit > MAX_DESCRIPTOR_SETS_PER_SUBMIT
        {
            return Err(Error::InvalidInput(format!(
                "max_stages_per_submit must be in 1..={MAX_DESCRIPTOR_SETS_PER_SUBMIT}, got {}",
                self.max_stages_per_submit
            )));
        }
        Ok(())
    }

    /// Partitions `0..total_layers` into contiguous submit chunks bounded by `layers_per_submit`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if `self` fails validation.
    pub fn layer_chunk_ranges(&self, total_layers: usize) -> Result<Vec<Range<usize>>, Error> {
        Ok(self
            .layer_chunk_ranges_with_limit(total_layers, self.layers_per_submit)?
            .collect())
    }

    /// Returns the effective layers per submit for a batch of `tokens` tokens.
    ///
    /// Single-token decode (`tokens == 1`) under the default policy raises chunking to
    /// [`Self::MAX_LAYERS_PER_SUBMIT`] (`64`) to minimize per-token `vkQueueSubmit` overhead
    /// while remaining bounded by `max_stages_per_submit` and WDDM TDR margins. Explicit
    /// non-default policies (such as unit-test chunk overrides) are preserved verbatim.
    #[must_use]
    pub const fn effective_layers_per_submit(&self, tokens: usize) -> usize {
        if tokens == 1 && self.layers_per_submit == Self::DEFAULT_LAYERS_PER_SUBMIT {
            Self::MAX_LAYERS_PER_SUBMIT
        } else {
            self.layers_per_submit
        }
    }

    fn layer_chunk_ranges_for_tokens(
        self,
        total_layers: usize,
        tokens: usize,
    ) -> Result<impl ExactSizeIterator<Item = Range<usize>>, Error> {
        self.layer_chunk_ranges_with_limit(total_layers, self.effective_layers_per_submit(tokens))
    }

    // A decode program hit needs no ranges. Keep the schedule lazy so even
    // ordinary prefill and cache misses can record directly without a Vec.
    fn layer_chunk_ranges_with_limit(
        self,
        total_layers: usize,
        per_submit: usize,
    ) -> Result<impl ExactSizeIterator<Item = Range<usize>>, Error> {
        self.validate()?;
        Ok((0..total_layers)
            .step_by(per_submit)
            .map(move |start| start..start.saturating_add(per_submit).min(total_layers)))
    }

    /// Returns the expected number of layer-chunk submissions for `total_layers` assuming each
    /// chunk fits within `max_stages_per_submit`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if `self` fails validation.
    pub fn expected_submits_for_layers(&self, total_layers: usize) -> Result<usize, Error> {
        Ok(self
            .layer_chunk_ranges_with_limit(total_layers, self.layers_per_submit)?
            .len())
    }
}

impl Default for TdrChunkPolicy {
    fn default() -> Self {
        Self {
            layers_per_submit: Self::DEFAULT_LAYERS_PER_SUBMIT,
            max_stages_per_submit: Self::DEFAULT_MAX_STAGES_PER_SUBMIT,
        }
    }
}

/// GPU KV-cache storage representation for full-attention layers.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum VulkanKvPrecision {
    /// Packed IEEE binary16 words (`2 × f16` per `u32`), consumed directly by `#40` attention via `UnpackHalf2x16`.
    #[default]
    Fp16,
    /// Uncompressed `F32` storage holding binary16-rounded values directly consumable by `#40`.
    Fp32,
}

impl VulkanKvPrecision {
    /// Returns the canonical contract identifier of this KV storage format.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Fp32 => "fp32",
        }
    }
}

/// Multi-rank `LoRA` adapter input (`F16`/`F32`) for [`VulkanBatchedGraphExecutor`].
///
/// Accepts a GGUF adapter [`Model`] validated through [`MultiRankAdapter::from_model`] under
/// `policy` and uploads all `LoRA` `A` and `B` matrices into GPU resident memory.
#[derive(Debug)]
pub struct VulkanMultiRankAdapterSpec<'a> {
    /// Loaded GGUF adapter [`Model`] conforming to [`MultiRankAdapter`].
    pub adapter: &'a Model,
    /// Target admission policy enforced by [`MultiRankAdapter::from_model`].
    pub policy: MultiRankPolicy,
    /// Initial adapter scale multiplier (`0.0..=2.0`, finite; `0.0` bypasses execution).
    pub scale: f32,
}

/// Runtime residual-stream direction projection input for [`VulkanBatchedGraphExecutor`].
#[derive(Clone, Copy)]
pub struct VulkanResidualProjectionSpec<'a> {
    /// Loaded and verified unit-norm direction vector matching model hidden dimension.
    pub projection: &'a ResidualProjection,
    /// Projection scale, norm-preservation, and optional layer/site gating configuration.
    pub config: ResidualProjectionConfig,
}

impl std::fmt::Debug for VulkanResidualProjectionSpec<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanResidualProjectionSpec")
            .field("dim", &self.projection.dim())
            .field("raw_sha256", &self.projection.raw_sha256())
            .field("config", &self.config)
            .finish()
    }
}

/// Optional GPU-resident adapters attached at executor construction.
#[derive(Debug, Default)]
pub struct VulkanBatchedAdapters<'a> {
    /// Optional stackable multi-rank `LoRA` adapter (`F16`/`F32`).
    pub multi_rank: Option<VulkanMultiRankAdapterSpec<'a>>,
    /// Optional runtime residual-stream orthogonal projection (`y' = y - alpha * (y . d) * d`).
    pub residual_projection: Option<VulkanResidualProjectionSpec<'a>>,
}

/// Configuration for constructing [`VulkanBatchedGraphExecutor`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent opt-in Vulkan graph backend flags match explicit CLI configuration."
)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VulkanBatchedConfig {
    /// Chunking policy keeping each GPU submit comfortably inside Windows WDDM TDR bounds.
    pub tdr_policy: TdrChunkPolicy,
    /// Full-attention GPU KV-cache storage precision.
    pub kv_precision: VulkanKvPrecision,
    /// Attention execution strategy passed to the `#40` tile planner.
    pub attention_strategy: AttentionStrategy,
    /// Optional forced projection kernel path (`None` chooses device preferred path).
    pub kernel_path: Option<ProjectionKernelPath>,
    /// Optional override context length (`None` uses `min(train_context, 8192)`).
    pub context_limit: Option<usize>,
    /// Optional active layer count override (`None` loads all non-MTP model layers).
    pub max_layer_count: Option<usize>,
    /// Advisory device-memory budget for GPU scratch buffers in bytes.
    pub scratch_budget_bytes: u64,
    /// Optional explicit override for Prism `PinnedSwift` vs `Source` integer rounding/FMA contract.
    /// When `None`, auto-detects from verified Swift model SHA-256 identities.
    pub pinned_arithmetic: Option<bool>,
    /// Maximum prompt tokens evaluated together per batched GPU prefill tile (`1..=256`, default `64`).
    ///
    /// Setting `1` forces single-token evaluation inside [`Decoder::ingest_block`]. Larger values
    /// amortize weight reads across tokens while remaining bounded by `scratch_budget_bytes` and
    /// device `maxStorageBufferRange` limits.
    pub prefill_tile_tokens: usize,
    /// Experimental capacity for causal tiles that publish every row's logits.
    /// Zero disables the verification path. Nonzero `2..=8` values require
    /// independent exact single-token parity for the selected model and device.
    pub verification_tile_tokens: usize,
    /// Evaluate GDN gates in the Conv1D/SiLU/L2 epilogue for supported recurrent shapes.
    /// Defaults to `true` and activates automatically when `can_fuse_conv1d_silu_l2_norm_k4_d128` holds.
    pub fuse_gdn_gates: bool,
    /// Enable resident top-k selection for sampling cutoffs 2 through 20. Defaults to `true`.
    pub compact_sampled_top_k: bool,
    /// Enable `VK_KHR_cooperative_matrix` FP16 prefill GEMM dispatch for eligible `PQ2_0`/`PTQ1_0`
    /// projection subgroups when the device exposes a supported cooperative matrix shape.
    /// Defaults to `true` and falls back automatically when cooperative matrix support is unavailable.
    pub use_coopmat_prefill: bool,
    /// Enable chunkwise WY Gated `DeltaNet` prefill (`C = 16` tokens/chunk in LDS) for
    /// `ssm_head == 128` recurrent layers when `tokens >= 2`. Defaults to `true` and falls back
    /// automatically when shape or LDS limits (`<= 20.67 KiB`) do not apply.
    pub use_chunkwise_gdn_prefill: bool,
    /// Optional disk file path for persisting driver `VkPipelineCache` binaries across runs.
    ///
    /// When `Some`, [`VulkanBatchedGraphExecutor::open_with_adapters`] attempts to seed the
    /// Vulkan pipeline cache from this file and exports updated cache data after compilation.
    pub pipeline_cache_path: Option<PathBuf>,
}

impl Default for VulkanBatchedConfig {
    fn default() -> Self {
        Self {
            tdr_policy: TdrChunkPolicy::default(),
            kv_precision: VulkanKvPrecision::Fp16,
            attention_strategy: AttentionStrategy::Auto,
            kernel_path: None,
            context_limit: None,
            max_layer_count: None,
            scratch_budget_bytes: 256 * 1024 * 1024,
            pinned_arithmetic: None,
            prefill_tile_tokens: 64,
            verification_tile_tokens: 0,
            fuse_gdn_gates: true,
            compact_sampled_top_k: true,
            use_coopmat_prefill: true,
            use_chunkwise_gdn_prefill: true,
            pipeline_cache_path: None,
        }
    }
}

/// Selects adaptive lanes-per-row (`0 => 1`, `1 => 2`, `2 => 4`) for [`spirv::pq2_q8k_verify_mcr_gemv`].
#[must_use]
pub const fn select_verify_mcr_lpr_log2(rows: usize) -> u32 {
    if rows <= 4_096 {
        2
    } else if rows <= 16_384 {
        1
    } else {
        0
    }
}

/// Returns the preferred `VK_KHR_cooperative_matrix` FP16 tile shape when `PQ2` `CoopMat` prefill is eligible.
#[must_use]
pub fn can_use_coopmat_prefill(
    caps: &VulkanDeviceCapabilities,
    tokens: usize,
    rows: usize,
    cols: usize,
) -> Option<&crate::CoopMatShape> {
    if !caps.shader_float16 || tokens < 16 || rows < 64 || cols < 128 || !cols.is_multiple_of(128) {
        return None;
    }
    caps.preferred_fp16_coopmat_shape()
}

/// Optional `VK_KHR_cooperative_matrix` pipeline bundle compiled only on supported devices.
#[derive(Clone, Copy, Debug)]
struct CoopMatPipelines {
    pack_b_f16: PipelineId,
    pq2_q8k_gemm: PipelineId,
    ptq1_q8_0_gemm: PipelineId,
    m_tile: u32,
    n_tile: u32,
    k_tile: u32,
}

/// Compiled SPIR-V 1.6 compute pipelines used by [`VulkanBatchedGraphExecutor`].
///
/// Bundles `#39` projection pipelines, `#40` `F32` and direct packed-`FP16` attention pipelines,
/// `LoRA` accumulation pipelines, and whole-layer intra-GPU transformation/state pipelines alongside
/// a deterministic digest over all emitted SPIR-V words.
#[derive(Debug)]
pub struct VulkanLayerPipelines {
    proj: ProjectionPipelines,
    attn_qk_scores: PipelineId,
    attn_qk_scores_f16kv: PipelineId,
    attn_softmax_f16: PipelineId,
    attn_pv_accum: PipelineId,
    attn_pv_accum_f16kv: PipelineId,
    attn_fused_f16prob: PipelineId,
    attn_fused_f16prob_f16kv: PipelineId,
    attn_fused_gqa_prefill_f16kv: PipelineId,
    attn_flash_gqa6_prefill_f16kv: PipelineId,
    attn_flash_gqa6_prefill_bq4_f16kv: PipelineId,
    attn_flash_gqa6_decode_splitk_f16kv: PipelineId,
    attn_flash_gqa6_decode_splitk_uvec4_f16kv: PipelineId,
    attn_flash_gqa6_decode_uvec4_f16kv: PipelineId,
    attn_flash_decode_combine: PipelineId,
    attn_flash_gqa6_verify_splitk_f16kv: PipelineId,
    attn_flash_verify_combine: PipelineId,
    gdn_scan_batched_4row_d128_vec4_replay: PipelineId,
    gdn_wy_chunk_d128: Option<PipelineId>,
    soft_max_short_f32: PipelineId,
    sum_rows_short_f32: PipelineId,
    pq2_q8k_verify_mcr_gemv_4tok_pinned: [PipelineId; 3],
    pq2_q8k_verify_mcr_gemv_4tok_unpinned: [PipelineId; 3],
    pq2_q8k_verify_mcr_gemv_pinned: [PipelineId; 3],
    pq2_q8k_verify_mcr_gemv_unpinned: [PipelineId; 3],
    coopmat: Option<CoopMatPipelines>,
    rms_norm: PipelineId,
    rms_norm_vec4: PipelineId,
    add_rms_norm: PipelineId,
    add_rms_norm_vec4: PipelineId,
    gated_rms_norm_pinned: PipelineId,
    gated_rms_norm_unpinned: PipelineId,
    rope: PipelineId,
    rope_batched: PipelineId,
    mul_sigmoid: PipelineId,
    conv1d_silu: PipelineId,
    conv1d_silu_offset: PipelineId,
    conv1d_silu_batched_inplace: PipelineId,
    conv1d_silu_batched_inplace_k4: PipelineId,
    conv1d_silu_l2_norm_batched_inplace_k4_d128: PipelineId,
    conv1d_gdn_gates: Option<PipelineId>,
    l2_norm: PipelineId,
    l2_norm_batched_strided: PipelineId,
    gdn_step: PipelineId,
    gdn_step_batched_token: PipelineId,
    gdn_scan_batched: PipelineId,
    gdn_step_2row_vec4: PipelineId,
    gdn_scan_batched_2row_vec4: PipelineId,
    gdn_step_4row_d128_vec4: PipelineId,
    gdn_scan_batched_4row_d128_vec4: PipelineId,
    gdn_gates: PipelineId,
    gdn_gates_batched: PipelineId,
    deinterleave_q_gate: PipelineId,
    deinterleave_q_gate_batched: PipelineId,
    deinterleave_q_gate_rms_norm_rope: PipelineId,
    round_f16: PipelineId,
    kv_append_f32: PipelineId,
    kv_append_batched_f32: PipelineId,
    kv_append_f16: PipelineId,
    kv_append_batched_f16: PipelineId,
    rms_norm_rope_kv_append_f16: PipelineId,
    quant_q8_0_source: PipelineId,
    quant_q8_0_source_batched: PipelineId,
    quant_q8_0_pinned: PipelineId,
    quant_q8_0_pinned_batched: PipelineId,
    quant_q8_0_pinned_native: PipelineId,
    quant_q8_0_pinned_native_batched: PipelineId,
    fused_hadamard1024_q8k_pinned: PipelineId,
    fused_hadamard1024_q8k_unpinned: PipelineId,
    swiglu_hadamard1024_q8k_pinned: PipelineId,
    swiglu_hadamard1024_q8k_unpinned: PipelineId,
    swiglu_hadamard1024_q8_0_source: PipelineId,
    swiglu_hadamard1024_q8_0_pinned: PipelineId,
    swiglu_hadamard1024_q8_0_pinned_native: PipelineId,
    pq2_q8k_gate_up_swiglu_gemv_unpinned: PipelineId,
    pq2_q8k_gate_up_swiglu_gemv_pinned: PipelineId,
    pq2_q8k_gate_up_swiglu_splitk_unpinned: PipelineId,
    pq2_q8k_gate_up_swiglu_splitk_pinned: PipelineId,
    pq2_q8k_gate_up_swiglu_4tok_unpinned: PipelineId,
    pq2_q8k_gate_up_swiglu_4tok_pinned: PipelineId,
    pq2_q8_0_gate_up_swiglu_gemv_source: PipelineId,
    pq2_q8_0_gate_up_swiglu_gemv_pinned: PipelineId,
    pq2_q8_0_gate_up_swiglu_splitk_source: PipelineId,
    pq2_q8_0_gate_up_swiglu_splitk_pinned: PipelineId,
    pq2_q8_0_gate_up_swiglu_4tok_source: PipelineId,
    pq2_q8_0_gate_up_swiglu_4tok_pinned: PipelineId,
    ptq1_q8_0_gate_up_swiglu_gemv_source: PipelineId,
    ptq1_q8_0_gate_up_swiglu_gemv_pinned: PipelineId,
    ptq1_q8_0_gate_up_swiglu_splitk_source: PipelineId,
    ptq1_q8_0_gate_up_swiglu_splitk_pinned: PipelineId,
    ptq1_q8_0_gate_up_swiglu_4tok_source: PipelineId,
    ptq1_q8_0_gate_up_swiglu_4tok_pinned: PipelineId,
    pq2_q8k_gate_up_swiglu_h1024_q8k_decode_unpinned: PipelineId,
    pq2_q8k_gate_up_swiglu_h1024_q8k_decode_pinned: PipelineId,
    ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode_source: PipelineId,
    ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode_pinned: PipelineId,
    fused_hadamard1024_q8_0_source: PipelineId,
    fused_hadamard1024_q8_0_pinned: PipelineId,
    fused_hadamard1024_q8_0_pinned_native: PipelineId,
    add_rms_norm_hadamard1024_q8k_pinned: PipelineId,
    add_rms_norm_hadamard1024_q8k_unpinned: PipelineId,
    add_rms_norm_hadamard1024_q8_0_source: PipelineId,
    add_rms_norm_hadamard1024_q8_0_pinned: PipelineId,
    add_rms_norm_hadamard1024_q8_0_pinned_native: PipelineId,
    add_rms_norm_hadamard1024_512_q8k_pinned: PipelineId,
    add_rms_norm_hadamard1024_512_q8k_unpinned: PipelineId,
    add_rms_norm_hadamard1024_512_q8_0_source: PipelineId,
    add_rms_norm_hadamard1024_512_q8_0_pinned: PipelineId,
    add_rms_norm_hadamard1024_512_q8_0_pinned_native: PipelineId,
    gated_rms_norm_hadamard1024_q8k_pinned: PipelineId,
    gated_rms_norm_hadamard1024_q8k_unpinned: PipelineId,
    gated_rms_norm_hadamard1024_q8_0_source: PipelineId,
    gated_rms_norm_hadamard1024_q8_0_pinned: PipelineId,
    gated_rms_norm_hadamard1024_q8_0_pinned_native: PipelineId,
    mul_sigmoid_hadamard1024_q8k_pinned: PipelineId,
    mul_sigmoid_hadamard1024_q8k_unpinned: PipelineId,
    mul_sigmoid_hadamard1024_q8_0_source: PipelineId,
    mul_sigmoid_hadamard1024_q8_0_pinned: PipelineId,
    mul_sigmoid_hadamard1024_q8_0_pinned_native: PipelineId,
    hadamard_batched: PipelineId,
    f32_matvec: PipelineId,
    f32_matvec_vec4: PipelineId,
    f32_gemm_batched: PipelineId,
    f32_gemm_batched_vec4: PipelineId,
    f32_gemm_32tok_vec4: PipelineId,
    f16_matvec: PipelineId,
    f16_gemm_batched: PipelineId,
    lora_b_accum: PipelineId,
    lora_b_accum_batched: PipelineId,
    lora_b_accum_f16: PipelineId,
    lora_b_accum_batched_f16: PipelineId,
    mul_f32_elemwise: PipelineId,
    mul_f32_elemwise_batched: PipelineId,
    permute_ssm_heads: PipelineId,
    permute_ssm_heads_batched: PipelineId,
    copy_slice: PipelineId,
    copy_slice_offset: PipelineId,
    vocab_argmax_stage1: PipelineId,
    vocab_argmax_stage2: PipelineId,
    vocab_top_k_tiles: Option<PipelineId>,
    residual_project: PipelineId,
    residual_steer_v2: PipelineId,
    use_sdot: bool,
    attn_qk_digest: String,
    attn_qk_f16kv_digest: String,
    attn_softmax_digest: String,
    attn_pv_digest: String,
    attn_pv_f16kv_digest: String,
    attn_fused_digest: String,
    attn_fused_f16kv_digest: String,
    attn_fused_gqa_prefill_f16kv_digest: String,
    shader_digests_sha256: String,
}

struct PreparedLayerShaders {
    use_sdot: bool,
    use_wave64: bool,
    proj: PreparedProjectionShaders,
    modules: [PreparedShaderSpec; 145],
    conv1d_gdn_gates: Option<PreparedShaderSpec>,
    vocab_top_k_tiles: Option<PreparedShaderSpec>,
    gdn_wy_chunk_d128: Option<PreparedShaderSpec>,
    shader_digests_sha256: String,
}

#[derive(Clone, Copy, Default)]
struct ShaderExperiments {
    fuse_gdn_gates: bool,
    compact_sampled_top_k: bool,
    use_chunkwise_gdn_prefill: bool,
}

impl ShaderExperiments {
    const fn for_config(config: &VulkanBatchedConfig) -> Self {
        Self {
            fuse_gdn_gates: config.fuse_gdn_gates,
            compact_sampled_top_k: config.compact_sampled_top_k,
            use_chunkwise_gdn_prefill: config.use_chunkwise_gdn_prefill,
        }
    }
}

const fn resolve_projection_kernel(
    requested: Option<ProjectionKernelPath>,
    supports_sdot: bool,
) -> Result<ProjectionKernelPath, Error> {
    use ProjectionKernelPath::{IntegerDotPacked4x8, PortableIntegerFallback};

    match (requested, supports_sdot) {
        (Some(IntegerDotPacked4x8), false) => Err(Error::Unsupported),
        (Some(kernel), _) => Ok(kernel),
        (None, true) => Ok(IntegerDotPacked4x8),
        (None, false) => Ok(PortableIntegerFallback),
    }
}

impl VulkanLayerPipelines {
    fn prepare_for_capabilities(
        requested: Option<ProjectionKernelPath>,
        supports_sdot: bool,
        use_wave64: bool,
        experiments: ShaderExperiments,
    ) -> Result<PreparedLayerShaders, Error> {
        let kernel = resolve_projection_kernel(requested, supports_sdot)?;
        Self::prepare(
            kernel == ProjectionKernelPath::IntegerDotPacked4x8,
            use_wave64,
            experiments,
        )
    }

    /// Emits and digests every layer, projection, `LoRA`, and attention SPIR-V 1.6 module without
    /// yet opening a Vulkan device or invoking QGLC compilation.
    #[expect(
        clippy::too_many_lines,
        reason = "Emits and digests all whole-layer, projection, LoRA, batched prefill, and F32/packed-FP16 attention SPIR-V modules in parallel."
    )]
    fn prepare(
        use_sdot: bool,
        use_wave64_shuffle: bool,
        experiments: ShaderExperiments,
    ) -> Result<PreparedLayerShaders, Error> {
        let proj = ProjectionPipelines::prepare(use_sdot, use_wave64_shuffle)?;
        let mut hasher = Hasher::new().map_err(|err| Error::InvalidInput(err.to_string()))?;
        hash_bytes(&mut hasher, b"vulkan-layer-pipelines-v9:")?;
        hash_u32(&mut hasher, u32::from(use_sdot))?;
        // Preserve the v9 digest field for the retired shader variant.
        hash_u32(&mut hasher, 0)?;
        hash_u32(&mut hasher, u32::from(use_wave64_shuffle))?;
        hash_bytes(&mut hasher, b"proj_bundle:")?;
        hash_bytes(&mut hasher, proj.digest_sha256.as_bytes())?;

        let descriptors: [ShaderModuleDescriptor; 145] = [
            (b"attn_qk_scores", 3, 8, |_, _| spirv::attn_qk_scores()),
            (b"attn_qk_scores_f16kv", 3, 8, |_, _| {
                spirv::attn_qk_scores_f16kv()
            }),
            (b"attn_softmax_f16", 2, 8, |_, wave64| {
                spirv::attn_softmax_f16_with_subgroup(wave64)
            }),
            (b"attn_pv_accum", 3, 8, |_, _| spirv::attn_pv_accum()),
            (b"attn_pv_accum_f16kv", 3, 8, |_, _| {
                spirv::attn_pv_accum_f16kv()
            }),
            (b"attn_fused_f16prob", 4, 8, |_, wave64| {
                spirv::attn_fused_f16prob_with_subgroup(wave64)
            }),
            (b"attn_fused_f16prob_f16kv", 4, 8, |_, wave64| {
                spirv::attn_fused_f16prob_f16kv_with_subgroup(wave64)
            }),
            (b"attn_fused_gqa_prefill_f16kv", 4, 8, |_, wave64| {
                spirv::attn_fused_gqa_prefill_f16kv_with_subgroup(wave64)
            }),
            (b"attn_flash_gqa6_prefill_f16kv", 5, 9, |_, wave64| {
                spirv::attn_flash_gqa6_prefill_f16kv_with_subgroup(wave64)
            }),
            (b"attn_flash_gqa6_prefill_bq4_f16kv", 5, 9, |_, wave64| {
                spirv::attn_flash_gqa6_prefill_bq4_f16kv_with_subgroup(wave64)
            }),
            (
                b"attn_flash_gqa6_decode_splitk_f16kv",
                5,
                10,
                |_, wave64| spirv::attn_flash_gqa6_decode_splitk_f16kv_with_subgroup(wave64),
            ),
            (
                b"attn_flash_gqa6_decode_splitk_uvec4_f16kv",
                5,
                10,
                |_, wave64| spirv::attn_flash_gqa6_decode_splitk_uvec4_f16kv_with_subgroup(wave64),
            ),
            (b"attn_flash_gqa6_decode_uvec4_f16kv", 5, 10, |_, wave64| {
                spirv::attn_flash_gqa6_decode_uvec4_f16kv_with_subgroup(wave64)
            }),
            (b"attn_flash_decode_combine", 3, 3, |_, _| {
                spirv::attn_flash_decode_combine_with_params_f32()
            }),
            (b"rms_norm_f32", 3, 2, |_, wave64| {
                spirv::rms_norm_f32_with_subgroup(wave64)
            }),
            (b"rms_norm_vec4_f32", 3, 2, |_, wave64| {
                spirv::rms_norm_vec4_f32_with_subgroup(wave64)
            }),
            (b"add_rms_norm_f32", 4, 2, |_, wave64| {
                spirv::add_rms_norm_f32_with_subgroup(wave64)
            }),
            (b"add_rms_norm_vec4_f32", 4, 2, |_, wave64| {
                spirv::add_rms_norm_vec4_f32_with_subgroup(wave64)
            }),
            (b"gated_rms_norm_pinned_f32", 4, 2, |_, wave64| {
                spirv::gated_rms_norm_f32_with_subgroup(true, wave64)
            }),
            (b"gated_rms_norm_unpinned_f32", 4, 2, |_, wave64| {
                spirv::gated_rms_norm_f32_with_subgroup(false, wave64)
            }),
            (b"rope_f32", 2, 4, |_, _| spirv::rope_f32()),
            (b"rope_batched_f32", 2, 5, |_, _| spirv::rope_batched_f32()),
            (b"mul_sigmoid_f32", 2, 1, |_, _| spirv::mul_sigmoid_f32()),
            (b"conv1d_silu_tap_major_f32", 4, 2, |_, _| {
                spirv::conv1d_silu_tap_major_f32()
            }),
            (b"conv1d_silu_offset_tap_major_f32", 4, 3, |_, _| {
                spirv::conv1d_silu_offset_tap_major_f32()
            }),
            (
                b"conv1d_silu_batched_inplace_tap_major_f32",
                3,
                3,
                |_, _| spirv::conv1d_silu_batched_inplace_tap_major_f32(),
            ),
            (
                b"conv1d_silu_batched_inplace_tap_major_k4_f32",
                3,
                2,
                |_, _| spirv::conv1d_silu_batched_inplace_tap_major_k4_f32(),
            ),
            (
                b"conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32",
                3,
                4,
                |_, wave64| {
                    spirv::conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32_with_subgroup(
                        wave64,
                    )
                },
            ),
            (b"l2_norm_f32", 1, 3, |_, wave64| {
                spirv::l2_norm_f32_with_subgroup(wave64)
            }),
            (b"l2_norm_batched_strided_f32", 1, 5, |_, wave64| {
                spirv::l2_norm_batched_strided_f32_with_subgroup(wave64)
            }),
            (b"gdn_step_f32", 7, 4, |_, wave64| {
                spirv::gdn_step_f32_with_subgroup(wave64)
            }),
            (b"gdn_step_batched_token_f32", 5, 5, |_, wave64| {
                spirv::gdn_step_batched_token_f32_with_subgroup(wave64)
            }),
            (b"gdn_scan_batched_f32", 5, 5, |_, wave64| {
                spirv::gdn_scan_batched_f32_with_subgroup(wave64)
            }),
            (b"gdn_step_2row_vec4_f32", 5, 4, |_, wave64| {
                spirv::gdn_step_2row_vec4_f32_with_subgroup(wave64)
            }),
            (b"gdn_scan_batched_2row_vec4_f32", 5, 5, |_, wave64| {
                spirv::gdn_scan_batched_2row_vec4_f32_with_subgroup(wave64)
            }),
            (b"gdn_step_4row_d128_vec4_f32", 5, 4, |_, wave64| {
                spirv::gdn_step_4row_d128_vec4_f32_with_subgroup(wave64)
            }),
            (b"gdn_scan_batched_4row_d128_vec4_f32", 5, 5, |_, wave64| {
                spirv::gdn_scan_batched_4row_d128_vec4_f32_with_subgroup(wave64)
            }),
            (b"gdn_gates_f32", 4, 1, |_, _| spirv::gdn_gates_f32()),
            (b"gdn_gates_batched_f32", 4, 2, |_, _| {
                spirv::gdn_gates_batched_f32()
            }),
            (b"deinterleave_q_gate_f32", 3, 2, |_, _| {
                spirv::deinterleave_q_gate_f32()
            }),
            (b"deinterleave_q_gate_batched_f32", 3, 3, |_, _| {
                spirv::deinterleave_q_gate_batched_f32()
            }),
            (b"deinterleave_q_gate_rms_norm_rope", 5, 6, |_, wave64| {
                spirv::deinterleave_q_gate_rms_norm_rope_with_subgroup(wave64)
            }),
            (b"round_f16_f32", 1, 1, |_, _| spirv::round_f16_f32()),
            (b"kv_append_f32", 2, 2, |_, _| spirv::kv_append_f32()),
            (b"kv_append_batched_f32", 2, 3, |_, _| {
                spirv::kv_append_batched_f32()
            }),
            (b"kv_append_f16", 3, 3, |_, _| spirv::kv_append_f16()),
            (b"kv_append_batched_f16", 2, 3, |_, _| {
                spirv::kv_append_batched_f16()
            }),
            (b"rms_norm_rope_kv_append_f16", 5, 7, |_, wave64| {
                spirv::rms_norm_rope_kv_append_f16_with_subgroup(wave64)
            }),
            (b"quant_q8_0_source", 2, 1, |_, _| {
                spirv::quantize_f32_to_q8_0(false, false)
            }),
            (b"quant_q8_0_source_batched", 2, 2, |_, _| {
                spirv::quantize_f32_to_q8_0_batched(false, false)
            }),
            (b"quant_q8_0_pinned", 2, 1, |_, _| {
                spirv::quantize_f32_to_q8_0(true, false)
            }),
            (b"quant_q8_0_pinned_batched", 2, 2, |_, _| {
                spirv::quantize_f32_to_q8_0_batched(true, false)
            }),
            (b"quant_q8_0_pinned_native", 2, 1, |_, _| {
                spirv::quantize_f32_to_q8_0(true, true)
            }),
            (b"quant_q8_0_pinned_native_batched", 2, 2, |_, _| {
                spirv::quantize_f32_to_q8_0_batched(true, true)
            }),
            (b"fused_hadamard1024_q8k_pinned", 3, 7, |_, wave64| {
                spirv::fused_basis_hadamard1024_q8k_4plane_with_subgroup(true, wave64)
            }),
            (b"fused_hadamard1024_q8k_unpinned", 3, 7, |_, wave64| {
                spirv::fused_basis_hadamard1024_q8k_4plane_with_subgroup(false, wave64)
            }),
            (b"swiglu_hadamard1024_q8k_pinned", 5, 4, |_, wave64| {
                spirv::swiglu_hadamard1024_q8k_4plane_with_subgroup(true, wave64)
            }),
            (b"swiglu_hadamard1024_q8k_unpinned", 5, 4, |_, wave64| {
                spirv::swiglu_hadamard1024_q8k_4plane_with_subgroup(false, wave64)
            }),
            (b"swiglu_hadamard1024_q8_0_source", 5, 4, |_, wave64| {
                spirv::swiglu_hadamard1024_q8_0_with_subgroup(false, false, wave64)
            }),
            (b"swiglu_hadamard1024_q8_0_pinned", 5, 4, |_, wave64| {
                spirv::swiglu_hadamard1024_q8_0_with_subgroup(true, false, wave64)
            }),
            (
                b"swiglu_hadamard1024_q8_0_pinned_native",
                5,
                4,
                |_, wave64| spirv::swiglu_hadamard1024_q8_0_with_subgroup(true, true, wave64),
            ),
            (b"pq2_q8k_gate_up_swiglu_gemv_unpinned", 4, 4, |sdot, _| {
                spirv::pq2_q8k_gate_up_swiglu_gemv_coalesced(sdot, false, false)
            }),
            (b"pq2_q8k_gate_up_swiglu_gemv_pinned", 4, 4, |sdot, _| {
                spirv::pq2_q8k_gate_up_swiglu_gemv_coalesced(sdot, true, true)
            }),
            (
                b"pq2_q8k_gate_up_swiglu_splitk_unpinned",
                4,
                4,
                |sdot, _| spirv::pq2_q8k_gate_up_swiglu_gemv_splitk(sdot, false, false),
            ),
            (b"pq2_q8k_gate_up_swiglu_splitk_pinned", 4, 4, |sdot, _| {
                spirv::pq2_q8k_gate_up_swiglu_gemv_splitk(sdot, true, true)
            }),
            (b"pq2_q8k_gate_up_swiglu_4tok_unpinned", 4, 4, |sdot, _| {
                spirv::pq2_q8k_gate_up_swiglu_4tok_coalesced(sdot, false, false)
            }),
            (b"pq2_q8k_gate_up_swiglu_4tok_pinned", 4, 4, |sdot, _| {
                spirv::pq2_q8k_gate_up_swiglu_4tok_coalesced(sdot, true, true)
            }),
            (b"pq2_q8_0_gate_up_swiglu_gemv_source", 4, 4, |sdot, _| {
                spirv::pq2_q8_0_gate_up_swiglu_gemv_coalesced(sdot, false)
            }),
            (b"pq2_q8_0_gate_up_swiglu_gemv_pinned", 4, 4, |sdot, _| {
                spirv::pq2_q8_0_gate_up_swiglu_gemv_coalesced(sdot, true)
            }),
            (b"pq2_q8_0_gate_up_swiglu_splitk_source", 4, 4, |sdot, _| {
                spirv::pq2_q8_0_gate_up_swiglu_gemv_splitk(sdot, false)
            }),
            (b"pq2_q8_0_gate_up_swiglu_splitk_pinned", 4, 4, |sdot, _| {
                spirv::pq2_q8_0_gate_up_swiglu_gemv_splitk(sdot, true)
            }),
            (b"pq2_q8_0_gate_up_swiglu_4tok_source", 4, 4, |sdot, _| {
                spirv::pq2_q8_0_gate_up_swiglu_4tok_coalesced(sdot, false)
            }),
            (b"pq2_q8_0_gate_up_swiglu_4tok_pinned", 4, 4, |sdot, _| {
                spirv::pq2_q8_0_gate_up_swiglu_4tok_coalesced(sdot, true)
            }),
            (b"ptq1_q8_0_gate_up_swiglu_gemv_source", 4, 4, |sdot, _| {
                spirv::ptq1_q8_0_gate_up_swiglu_gemv_coalesced(sdot, false, false)
            }),
            (b"ptq1_q8_0_gate_up_swiglu_gemv_pinned", 4, 4, |sdot, _| {
                spirv::ptq1_q8_0_gate_up_swiglu_gemv_coalesced(sdot, true, true)
            }),
            (
                b"ptq1_q8_0_gate_up_swiglu_splitk_source",
                4,
                4,
                |sdot, _| spirv::ptq1_q8_0_gate_up_swiglu_gemv_splitk(sdot, false, false),
            ),
            (
                b"ptq1_q8_0_gate_up_swiglu_splitk_pinned",
                4,
                4,
                |sdot, _| spirv::ptq1_q8_0_gate_up_swiglu_gemv_splitk(sdot, true, true),
            ),
            (b"ptq1_q8_0_gate_up_swiglu_4tok_source", 4, 4, |sdot, _| {
                spirv::ptq1_q8_0_gate_up_swiglu_4tok_coalesced(sdot, false, false)
            }),
            (b"ptq1_q8_0_gate_up_swiglu_4tok_pinned", 4, 4, |sdot, _| {
                spirv::ptq1_q8_0_gate_up_swiglu_4tok_coalesced(sdot, true, true)
            }),
            (
                b"pq2_q8k_gate_up_swiglu_h1024_q8k_decode_unpinned",
                5,
                4,
                |sdot, wave64| spirv::pq2_q8k_gate_up_swiglu_h1024_q8k_decode(sdot, false, wave64),
            ),
            (
                b"pq2_q8k_gate_up_swiglu_h1024_q8k_decode_pinned",
                5,
                4,
                |sdot, wave64| spirv::pq2_q8k_gate_up_swiglu_h1024_q8k_decode(sdot, true, wave64),
            ),
            (
                b"ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode_source",
                5,
                4,
                |sdot, wave64| {
                    spirv::ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode(sdot, false, false, wave64)
                },
            ),
            (
                b"ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode_pinned",
                5,
                4,
                |sdot, wave64| {
                    spirv::ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode(sdot, true, true, wave64)
                },
            ),
            (b"fused_hadamard1024_q8_0_source", 3, 7, |_, wave64| {
                spirv::fused_basis_hadamard1024_q8_0_with_subgroup(false, false, wave64)
            }),
            (b"fused_hadamard1024_q8_0_pinned", 3, 7, |_, wave64| {
                spirv::fused_basis_hadamard1024_q8_0_with_subgroup(true, false, wave64)
            }),
            (
                b"fused_hadamard1024_q8_0_pinned_native",
                3,
                7,
                |_, wave64| spirv::fused_basis_hadamard1024_q8_0_with_subgroup(true, true, wave64),
            ),
            (
                b"add_rms_norm_hadamard1024_q8k_pinned",
                6,
                5,
                |_, wave64| spirv::add_rms_norm_hadamard1024_q8k_4plane_with_subgroup(true, wave64),
            ),
            (
                b"add_rms_norm_hadamard1024_q8k_unpinned",
                6,
                5,
                |_, wave64| {
                    spirv::add_rms_norm_hadamard1024_q8k_4plane_with_subgroup(false, wave64)
                },
            ),
            (
                b"add_rms_norm_hadamard1024_q8_0_source",
                6,
                5,
                |_, wave64| {
                    spirv::add_rms_norm_hadamard1024_q8_0_with_subgroup(false, false, wave64)
                },
            ),
            (
                b"add_rms_norm_hadamard1024_q8_0_pinned",
                6,
                5,
                |_, wave64| {
                    spirv::add_rms_norm_hadamard1024_q8_0_with_subgroup(true, false, wave64)
                },
            ),
            (
                b"add_rms_norm_hadamard1024_q8_0_pinned_native",
                6,
                5,
                |_, wave64| spirv::add_rms_norm_hadamard1024_q8_0_with_subgroup(true, true, wave64),
            ),
            (
                b"add_rms_norm_hadamard1024_512_q8k_pinned",
                6,
                5,
                |_, wave64| {
                    spirv::add_rms_norm_hadamard1024_q8k_4plane_512_with_subgroup(true, wave64)
                },
            ),
            (
                b"add_rms_norm_hadamard1024_512_q8k_unpinned",
                6,
                5,
                |_, wave64| {
                    spirv::add_rms_norm_hadamard1024_q8k_4plane_512_with_subgroup(false, wave64)
                },
            ),
            (
                b"add_rms_norm_hadamard1024_512_q8_0_source",
                6,
                5,
                |_, wave64| {
                    spirv::add_rms_norm_hadamard1024_q8_0_512_with_subgroup(false, false, wave64)
                },
            ),
            (
                b"add_rms_norm_hadamard1024_512_q8_0_pinned",
                6,
                5,
                |_, wave64| {
                    spirv::add_rms_norm_hadamard1024_q8_0_512_with_subgroup(true, false, wave64)
                },
            ),
            (
                b"add_rms_norm_hadamard1024_512_q8_0_pinned_native",
                6,
                5,
                |_, wave64| {
                    spirv::add_rms_norm_hadamard1024_q8_0_512_with_subgroup(true, true, wave64)
                },
            ),
            (
                b"gated_rms_norm_hadamard1024_q8k_pinned",
                5,
                8,
                |_, wave64| {
                    spirv::gated_rms_norm_hadamard1024_q8k_4plane_with_subgroup(true, wave64)
                },
            ),
            (
                b"gated_rms_norm_hadamard1024_q8k_unpinned",
                5,
                8,
                |_, wave64| {
                    spirv::gated_rms_norm_hadamard1024_q8k_4plane_with_subgroup(false, wave64)
                },
            ),
            (
                b"gated_rms_norm_hadamard1024_q8_0_source",
                5,
                8,
                |_, wave64| {
                    spirv::gated_rms_norm_hadamard1024_q8_0_with_subgroup(false, false, wave64)
                },
            ),
            (
                b"gated_rms_norm_hadamard1024_q8_0_pinned",
                5,
                8,
                |_, wave64| {
                    spirv::gated_rms_norm_hadamard1024_q8_0_with_subgroup(true, false, wave64)
                },
            ),
            (
                b"gated_rms_norm_hadamard1024_q8_0_pinned_native",
                5,
                8,
                |_, wave64| {
                    spirv::gated_rms_norm_hadamard1024_q8_0_with_subgroup(true, true, wave64)
                },
            ),
            (b"mul_sigmoid_hadamard1024_q8k_pinned", 5, 4, |_, wave64| {
                spirv::mul_sigmoid_hadamard1024_q8k_4plane_with_subgroup(true, wave64)
            }),
            (
                b"mul_sigmoid_hadamard1024_q8k_unpinned",
                5,
                4,
                |_, wave64| spirv::mul_sigmoid_hadamard1024_q8k_4plane_with_subgroup(false, wave64),
            ),
            (
                b"mul_sigmoid_hadamard1024_q8_0_source",
                5,
                4,
                |_, wave64| {
                    spirv::mul_sigmoid_hadamard1024_q8_0_with_subgroup(false, false, wave64)
                },
            ),
            (
                b"mul_sigmoid_hadamard1024_q8_0_pinned",
                5,
                4,
                |_, wave64| spirv::mul_sigmoid_hadamard1024_q8_0_with_subgroup(true, false, wave64),
            ),
            (
                b"mul_sigmoid_hadamard1024_q8_0_pinned_native",
                5,
                4,
                |_, wave64| spirv::mul_sigmoid_hadamard1024_q8_0_with_subgroup(true, true, wave64),
            ),
            (b"ffn_hadamard_batched_f32", 2, 4, |_, _| {
                spirv::ffn_hadamard_batched_f32()
            }),
            (b"f32_matvec", 3, 2, |_, wave64| {
                spirv::f32_matvec_with_subgroup(wave64)
            }),
            (b"f32_matvec_vec4", 3, 2, |_, wave64| {
                spirv::f32_matvec_vec4_with_subgroup(wave64)
            }),
            (b"f32_gemm_batched", 3, 3, |_, wave64| {
                spirv::f32_gemm_batched_with_subgroup(wave64)
            }),
            (b"f32_gemm_batched_vec4", 3, 3, |_, wave64| {
                spirv::f32_gemm_batched_vec4_with_subgroup(wave64)
            }),
            (b"f32_gemm_32tok_vec4", 3, 3, |_, wave64| {
                spirv::f32_gemm_32tok_vec4_with_subgroup(wave64)
            }),
            (b"f16_matvec", 3, 2, |_, wave64| {
                spirv::f16_matvec_with_subgroup(wave64)
            }),
            (b"f16_gemm_batched", 3, 3, |_, wave64| {
                spirv::f16_gemm_batched_with_subgroup(wave64)
            }),
            (b"lora_b_accum_f32", 3, 3, |_, _| spirv::lora_b_accum_f32()),
            (b"lora_b_accum_batched_f32", 3, 4, |_, _| {
                spirv::lora_b_accum_batched_f32()
            }),
            (b"lora_b_accum_f16", 3, 3, |_, _| spirv::lora_b_accum_f16()),
            (b"lora_b_accum_batched_f16", 3, 4, |_, _| {
                spirv::lora_b_accum_batched_f16()
            }),
            (b"mul_f32_elemwise", 3, 1, |_, _| spirv::mul_f32_elemwise()),
            (b"mul_f32_elemwise_batched", 3, 2, |_, _| {
                spirv::mul_f32_elemwise_batched()
            }),
            (b"permute_ssm_heads_f32", 2, 3, |_, _| {
                spirv::permute_ssm_heads_f32()
            }),
            (b"permute_ssm_heads_batched_f32", 2, 4, |_, _| {
                spirv::permute_ssm_heads_batched_f32()
            }),
            (b"copy_slice_f32", 2, 2, |_, _| spirv::copy_slice_f32()),
            (b"copy_slice_offset_f32", 2, 3, |_, _| {
                spirv::copy_slice_offset_f32()
            }),
            (b"vocab_argmax_stage1", 2, 1, |_, wave64| {
                spirv::vocab_argmax_stage1_with_subgroup(wave64)
            }),
            (b"vocab_argmax_stage2", 2, 1, |_, wave64| {
                spirv::vocab_argmax_stage2_with_subgroup(wave64)
            }),
            (b"residual_project_f32", 2, 6, |_, wave64| {
                spirv::residual_project_f32_with_subgroup(wave64)
            }),
            (b"residual_steer_v2_f32", 3, 13, |_, wave64| {
                spirv::residual_steer_v2_f32_with_subgroup(wave64)
            }),
            (b"attn_flash_gqa6_verify_splitk_f16kv", 4, 9, |_, wave64| {
                spirv::attn_flash_gqa6_verify_splitk_f16kv_with_subgroup(wave64)
            }),
            (b"attn_flash_verify_combine", 2, 3, |_, _| {
                spirv::attn_flash_verify_combine_f32()
            }),
            (
                b"gdn_scan_batched_4row_d128_vec4_replay_f32",
                6,
                7,
                |_, wave64| spirv::gdn_scan_batched_4row_d128_vec4_replay_f32_with_subgroup(wave64),
            ),
            (b"soft_max_short_f32", 2, 3, |_, wave64| {
                spirv::soft_max_short_f32(wave64)
            }),
            (b"sum_rows_short_f32", 2, 2, |_, wave64| {
                spirv::sum_rows_short_f32(wave64)
            }),
            (
                b"pq2_q8k_verify_mcr_gemv_4tok_pinned_lpr0",
                3,
                4,
                |sdot, _| spirv::pq2_q8k_verify_mcr_gemv(sdot, true, false, 0, 4),
            ),
            (
                b"pq2_q8k_verify_mcr_gemv_4tok_pinned_lpr1",
                3,
                4,
                |sdot, _| spirv::pq2_q8k_verify_mcr_gemv(sdot, true, false, 1, 4),
            ),
            (
                b"pq2_q8k_verify_mcr_gemv_4tok_pinned_lpr2",
                3,
                4,
                |sdot, _| spirv::pq2_q8k_verify_mcr_gemv(sdot, true, false, 2, 4),
            ),
            (
                b"pq2_q8k_verify_mcr_gemv_4tok_unpinned_lpr0",
                3,
                4,
                |sdot, _| spirv::pq2_q8k_verify_mcr_gemv(sdot, false, false, 0, 4),
            ),
            (
                b"pq2_q8k_verify_mcr_gemv_4tok_unpinned_lpr1",
                3,
                4,
                |sdot, _| spirv::pq2_q8k_verify_mcr_gemv(sdot, false, false, 1, 4),
            ),
            (
                b"pq2_q8k_verify_mcr_gemv_4tok_unpinned_lpr2",
                3,
                4,
                |sdot, _| spirv::pq2_q8k_verify_mcr_gemv(sdot, false, false, 2, 4),
            ),
            (b"pq2_q8k_verify_mcr_gemv_pinned_lpr0", 3, 4, |sdot, _| {
                spirv::pq2_q8k_verify_mcr_gemv(sdot, true, false, 0, 8)
            }),
            (b"pq2_q8k_verify_mcr_gemv_pinned_lpr1", 3, 4, |sdot, _| {
                spirv::pq2_q8k_verify_mcr_gemv(sdot, true, false, 1, 8)
            }),
            (b"pq2_q8k_verify_mcr_gemv_pinned_lpr2", 3, 4, |sdot, _| {
                spirv::pq2_q8k_verify_mcr_gemv(sdot, true, false, 2, 8)
            }),
            (b"pq2_q8k_verify_mcr_gemv_unpinned_lpr0", 3, 4, |sdot, _| {
                spirv::pq2_q8k_verify_mcr_gemv(sdot, false, false, 0, 8)
            }),
            (b"pq2_q8k_verify_mcr_gemv_unpinned_lpr1", 3, 4, |sdot, _| {
                spirv::pq2_q8k_verify_mcr_gemv(sdot, false, false, 1, 8)
            }),
            (b"pq2_q8k_verify_mcr_gemv_unpinned_lpr2", 3, 4, |sdot, _| {
                spirv::pq2_q8k_verify_mcr_gemv(sdot, false, false, 2, 8)
            }),
        ];

        let modules =
            prepare_shader_specs_parallel(&descriptors, use_sdot, use_wave64_shuffle, &mut hasher)?;
        let conv1d_gdn_gates = if experiments.fuse_gdn_gates {
            let [candidate] = prepare_shader_specs_parallel(
                &[(
                    b"conv1d_silu_l2_norm_gdn_gates_k4_d128_f32",
                    7,
                    4,
                    |_, wave64| spirv::conv1d_silu_l2_norm_gdn_gates_k4_d128_f32(wave64),
                )],
                use_sdot,
                use_wave64_shuffle,
                &mut hasher,
            )?;
            Some(candidate)
        } else {
            None
        };
        let vocab_top_k_tiles = if experiments.compact_sampled_top_k {
            let [candidate] = prepare_shader_specs_parallel(
                &[(b"vocab_top_k_tiles", 2, 4, |_, wave64| {
                    spirv::vocab_top_k_tiles_with_subgroup(wave64)
                })],
                use_sdot,
                use_wave64_shuffle,
                &mut hasher,
            )?;
            Some(candidate)
        } else {
            None
        };
        let gdn_wy_chunk_d128 = if experiments.use_chunkwise_gdn_prefill {
            let [candidate] = prepare_shader_specs_parallel(
                &[(b"gdn_wy_chunk_d128_f32", 5, 5, |_, wave64| {
                    spirv::gdn_wy_chunk_d128_f32_with_subgroup(wave64)
                })],
                use_sdot,
                use_wave64_shuffle,
                &mut hasher,
            )?;
            Some(candidate)
        } else {
            None
        };
        let digest_bytes = hasher
            .finish()
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        let shader_digests_sha256 = const_hex::encode(digest_bytes);

        Ok(PreparedLayerShaders {
            use_sdot,
            use_wave64: use_wave64_shuffle,
            proj,
            modules,
            conv1d_gdn_gates,
            vocab_top_k_tiles,
            gdn_wy_chunk_d128,
            shader_digests_sha256,
        })
    }

    fn compile_prepared(
        device: &mut AdrenoVulkanDevice,
        prepared: PreparedLayerShaders,
    ) -> Result<Self, Error> {
        Self::compile_prepared_filtered(device, prepared, PipelineCompileProfile::all())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Compiles the model-specialized subset of prepared projection, layer, LoRA, batched prefill, and attention SPIR-V pipelines."
    )]
    fn compile_prepared_filtered(
        device: &mut AdrenoVulkanDevice,
        prepared: PreparedLayerShaders,
        profile: PipelineCompileProfile,
    ) -> Result<Self, Error> {
        let proj = ProjectionPipelines::compile_prepared_filtered(device, &prepared.proj, profile)?;
        let digests: Vec<String> = prepared
            .modules
            .iter()
            .take(8)
            .map(|spec| spec.digest.clone())
            .collect();
        let (indices, batch_specs) = filter_prepared_specs(&prepared.modules, profile);
        let compiled_ids = device.create_compute_pipelines_batch(&batch_specs)?;
        let fallback = compiled_ids
            .first()
            .copied()
            .ok_or_else(|| Error::InvalidInput("no layer pipelines selected".to_owned()))?;
        let mut ids = vec![fallback; prepared.modules.len()];
        for (&orig_idx, &pipe_id) in indices.iter().zip(&compiled_ids) {
            ids[orig_idx] = pipe_id;
        }
        let conv1d_gdn_gates = prepared
            .conv1d_gdn_gates
            .as_ref()
            .map(|spec| {
                device.create_compute_pipeline(&spec.words, spec.num_buffers, spec.push_u32s)
            })
            .transpose()?;
        let vocab_top_k_tiles = prepared
            .vocab_top_k_tiles
            .as_ref()
            .map(|spec| {
                device.create_compute_pipeline(&spec.words, spec.num_buffers, spec.push_u32s)
            })
            .transpose()?;
        let gdn_wy_chunk_d128 = prepared
            .gdn_wy_chunk_d128
            .as_ref()
            .map(|spec| {
                device.create_compute_pipeline(&spec.words, spec.num_buffers, spec.push_u32s)
            })
            .transpose()?;
        let [
            attn_qk_digest,
            attn_qk_f16kv_digest,
            attn_softmax_digest,
            attn_pv_digest,
            attn_pv_f16kv_digest,
            attn_fused_digest,
            attn_fused_f16kv_digest,
            attn_fused_gqa_prefill_f16kv_digest,
        ]: [String; 8] = digests
            .try_into()
            .map_err(|_| Error::InvalidInput("attention digest count mismatch".to_owned()))?;
        let [
            attn_qk_scores,
            attn_qk_scores_f16kv,
            attn_softmax_f16,
            attn_pv_accum,
            attn_pv_accum_f16kv,
            attn_fused_f16prob,
            attn_fused_f16prob_f16kv,
            attn_fused_gqa_prefill_f16kv,
            attn_flash_gqa6_prefill_f16kv,
            attn_flash_gqa6_prefill_bq4_f16kv,
            attn_flash_gqa6_decode_splitk_f16kv,
            attn_flash_gqa6_decode_splitk_uvec4_f16kv,
            attn_flash_gqa6_decode_uvec4_f16kv,
            attn_flash_decode_combine,
            rms_norm,
            rms_norm_vec4,
            add_rms_norm,
            add_rms_norm_vec4,
            gated_rms_norm_pinned,
            gated_rms_norm_unpinned,
            rope,
            rope_batched,
            mul_sigmoid,
            conv1d_silu,
            conv1d_silu_offset,
            conv1d_silu_batched_inplace,
            conv1d_silu_batched_inplace_k4,
            conv1d_silu_l2_norm_batched_inplace_k4_d128,
            l2_norm,
            l2_norm_batched_strided,
            gdn_step,
            gdn_step_batched_token,
            gdn_scan_batched,
            gdn_step_2row_vec4,
            gdn_scan_batched_2row_vec4,
            gdn_step_4row_d128_vec4,
            gdn_scan_batched_4row_d128_vec4,
            gdn_gates,
            gdn_gates_batched,
            deinterleave_q_gate,
            deinterleave_q_gate_batched,
            deinterleave_q_gate_rms_norm_rope,
            round_f16,
            kv_append_f32,
            kv_append_batched_f32,
            kv_append_f16,
            kv_append_batched_f16,
            rms_norm_rope_kv_append_f16,
            quant_q8_0_source,
            quant_q8_0_source_batched,
            quant_q8_0_pinned,
            quant_q8_0_pinned_batched,
            quant_q8_0_pinned_native,
            quant_q8_0_pinned_native_batched,
            fused_hadamard1024_q8k_pinned,
            fused_hadamard1024_q8k_unpinned,
            swiglu_hadamard1024_q8k_pinned,
            swiglu_hadamard1024_q8k_unpinned,
            swiglu_hadamard1024_q8_0_source,
            swiglu_hadamard1024_q8_0_pinned,
            swiglu_hadamard1024_q8_0_pinned_native,
            pq2_q8k_gate_up_swiglu_gemv_unpinned,
            pq2_q8k_gate_up_swiglu_gemv_pinned,
            pq2_q8k_gate_up_swiglu_splitk_unpinned,
            pq2_q8k_gate_up_swiglu_splitk_pinned,
            pq2_q8k_gate_up_swiglu_4tok_unpinned,
            pq2_q8k_gate_up_swiglu_4tok_pinned,
            pq2_q8_0_gate_up_swiglu_gemv_source,
            pq2_q8_0_gate_up_swiglu_gemv_pinned,
            pq2_q8_0_gate_up_swiglu_splitk_source,
            pq2_q8_0_gate_up_swiglu_splitk_pinned,
            pq2_q8_0_gate_up_swiglu_4tok_source,
            pq2_q8_0_gate_up_swiglu_4tok_pinned,
            ptq1_q8_0_gate_up_swiglu_gemv_source,
            ptq1_q8_0_gate_up_swiglu_gemv_pinned,
            ptq1_q8_0_gate_up_swiglu_splitk_source,
            ptq1_q8_0_gate_up_swiglu_splitk_pinned,
            ptq1_q8_0_gate_up_swiglu_4tok_source,
            ptq1_q8_0_gate_up_swiglu_4tok_pinned,
            pq2_q8k_gate_up_swiglu_h1024_q8k_decode_unpinned,
            pq2_q8k_gate_up_swiglu_h1024_q8k_decode_pinned,
            ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode_source,
            ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode_pinned,
            fused_hadamard1024_q8_0_source,
            fused_hadamard1024_q8_0_pinned,
            fused_hadamard1024_q8_0_pinned_native,
            add_rms_norm_hadamard1024_q8k_pinned,
            add_rms_norm_hadamard1024_q8k_unpinned,
            add_rms_norm_hadamard1024_q8_0_source,
            add_rms_norm_hadamard1024_q8_0_pinned,
            add_rms_norm_hadamard1024_q8_0_pinned_native,
            add_rms_norm_hadamard1024_512_q8k_pinned,
            add_rms_norm_hadamard1024_512_q8k_unpinned,
            add_rms_norm_hadamard1024_512_q8_0_source,
            add_rms_norm_hadamard1024_512_q8_0_pinned,
            add_rms_norm_hadamard1024_512_q8_0_pinned_native,
            gated_rms_norm_hadamard1024_q8k_pinned,
            gated_rms_norm_hadamard1024_q8k_unpinned,
            gated_rms_norm_hadamard1024_q8_0_source,
            gated_rms_norm_hadamard1024_q8_0_pinned,
            gated_rms_norm_hadamard1024_q8_0_pinned_native,
            mul_sigmoid_hadamard1024_q8k_pinned,
            mul_sigmoid_hadamard1024_q8k_unpinned,
            mul_sigmoid_hadamard1024_q8_0_source,
            mul_sigmoid_hadamard1024_q8_0_pinned,
            mul_sigmoid_hadamard1024_q8_0_pinned_native,
            hadamard_batched,
            f32_matvec,
            f32_matvec_vec4,
            f32_gemm_batched,
            f32_gemm_batched_vec4,
            f32_gemm_32tok_vec4,
            f16_matvec,
            f16_gemm_batched,
            lora_b_accum,
            lora_b_accum_batched,
            lora_b_accum_f16,
            lora_b_accum_batched_f16,
            mul_f32_elemwise,
            mul_f32_elemwise_batched,
            permute_ssm_heads,
            permute_ssm_heads_batched,
            copy_slice,
            copy_slice_offset,
            vocab_argmax_stage1,
            vocab_argmax_stage2,
            residual_project,
            residual_steer_v2,
            attn_flash_gqa6_verify_splitk_f16kv,
            attn_flash_verify_combine,
            gdn_scan_batched_4row_d128_vec4_replay,
            soft_max_short_f32,
            sum_rows_short_f32,
            pin_mcr4_0,
            pin_mcr4_1,
            pin_mcr4_2,
            unpin_mcr4_0,
            unpin_mcr4_1,
            unpin_mcr4_2,
            pin_mcr0,
            pin_mcr1,
            pin_mcr2,
            unpin_mcr0,
            unpin_mcr1,
            unpin_mcr2,
        ]: [PipelineId; 145] = ids
            .try_into()
            .map_err(|_| Error::InvalidInput("layer pipeline count mismatch".to_owned()))?;

        let coopmat = if !profile.needs_coopmat {
            None
        } else if let Some(shape) = device
            .capabilities()
            .preferred_fp16_coopmat_shape()
            .cloned()
        {
            if device.capabilities().shader_float16 {
                let pack_words = spirv::pack_b_f16_coopmat();
                let acc_f32 = shape.c_type == "f32";
                let pq2_words = spirv::pq2_q8k_gemm_coopmat_f16(
                    shape.m_size,
                    shape.n_size,
                    shape.k_size,
                    acc_f32,
                );
                let ptq1_words = spirv::ptq1_q8_0_gemm_coopmat_f16(
                    shape.m_size,
                    shape.n_size,
                    shape.k_size,
                    acc_f32,
                );
                match device.create_compute_pipelines_batch(&[
                    (pack_words.as_slice(), 2, 4),
                    (pq2_words.as_slice(), 3, 5),
                    (ptq1_words.as_slice(), 3, 5),
                ]) {
                    Ok(cm_ids) => {
                        if let Ok([pack_b_f16, pq2_q8k_gemm, ptq1_q8_0_gemm]) =
                            <[PipelineId; 3]>::try_from(cm_ids)
                        {
                            Some(CoopMatPipelines {
                                pack_b_f16,
                                pq2_q8k_gemm,
                                ptq1_q8_0_gemm,
                                m_tile: shape.m_size,
                                n_tile: shape.n_size,
                                k_tile: shape.k_size,
                            })
                        } else {
                            None
                        }
                    }
                    Err(err @ (Error::DeviceFault(_) | Error::Cancelled)) => return Err(err),
                    Err(
                        Error::Unsupported
                        | Error::Vulkan(_)
                        | Error::InvalidInput(_)
                        | Error::ResourceLimit(_),
                    ) => None,
                }
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            proj,
            attn_qk_scores,
            attn_qk_scores_f16kv,
            attn_softmax_f16,
            attn_pv_accum,
            attn_pv_accum_f16kv,
            attn_fused_f16prob,
            attn_fused_f16prob_f16kv,
            attn_fused_gqa_prefill_f16kv,
            attn_flash_gqa6_prefill_f16kv,
            attn_flash_gqa6_prefill_bq4_f16kv,
            attn_flash_gqa6_decode_splitk_f16kv,
            attn_flash_gqa6_decode_splitk_uvec4_f16kv,
            attn_flash_gqa6_decode_uvec4_f16kv,
            attn_flash_decode_combine,
            attn_flash_gqa6_verify_splitk_f16kv,
            attn_flash_verify_combine,
            gdn_scan_batched_4row_d128_vec4_replay,
            gdn_wy_chunk_d128,
            soft_max_short_f32,
            sum_rows_short_f32,
            pq2_q8k_verify_mcr_gemv_4tok_pinned: [pin_mcr4_0, pin_mcr4_1, pin_mcr4_2],
            pq2_q8k_verify_mcr_gemv_4tok_unpinned: [unpin_mcr4_0, unpin_mcr4_1, unpin_mcr4_2],
            pq2_q8k_verify_mcr_gemv_pinned: [pin_mcr0, pin_mcr1, pin_mcr2],
            pq2_q8k_verify_mcr_gemv_unpinned: [unpin_mcr0, unpin_mcr1, unpin_mcr2],
            coopmat,
            rms_norm,
            rms_norm_vec4,
            add_rms_norm,
            add_rms_norm_vec4,
            gated_rms_norm_pinned,
            gated_rms_norm_unpinned,
            rope,
            rope_batched,
            mul_sigmoid,
            conv1d_silu,
            conv1d_silu_offset,
            conv1d_silu_batched_inplace,
            conv1d_silu_batched_inplace_k4,
            conv1d_silu_l2_norm_batched_inplace_k4_d128,
            conv1d_gdn_gates,
            l2_norm,
            l2_norm_batched_strided,
            gdn_step,
            gdn_step_batched_token,
            gdn_scan_batched,
            gdn_step_2row_vec4,
            gdn_scan_batched_2row_vec4,
            gdn_step_4row_d128_vec4,
            gdn_scan_batched_4row_d128_vec4,
            gdn_gates,
            gdn_gates_batched,
            deinterleave_q_gate,
            deinterleave_q_gate_batched,
            deinterleave_q_gate_rms_norm_rope,
            round_f16,
            kv_append_f32,
            kv_append_batched_f32,
            kv_append_f16,
            kv_append_batched_f16,
            rms_norm_rope_kv_append_f16,
            quant_q8_0_source,
            quant_q8_0_source_batched,
            quant_q8_0_pinned,
            quant_q8_0_pinned_batched,
            quant_q8_0_pinned_native,
            quant_q8_0_pinned_native_batched,
            fused_hadamard1024_q8k_pinned,
            fused_hadamard1024_q8k_unpinned,
            swiglu_hadamard1024_q8k_pinned,
            swiglu_hadamard1024_q8k_unpinned,
            swiglu_hadamard1024_q8_0_source,
            swiglu_hadamard1024_q8_0_pinned,
            swiglu_hadamard1024_q8_0_pinned_native,
            pq2_q8k_gate_up_swiglu_gemv_unpinned,
            pq2_q8k_gate_up_swiglu_gemv_pinned,
            pq2_q8k_gate_up_swiglu_splitk_unpinned,
            pq2_q8k_gate_up_swiglu_splitk_pinned,
            pq2_q8k_gate_up_swiglu_4tok_unpinned,
            pq2_q8k_gate_up_swiglu_4tok_pinned,
            pq2_q8_0_gate_up_swiglu_gemv_source,
            pq2_q8_0_gate_up_swiglu_gemv_pinned,
            pq2_q8_0_gate_up_swiglu_splitk_source,
            pq2_q8_0_gate_up_swiglu_splitk_pinned,
            pq2_q8_0_gate_up_swiglu_4tok_source,
            pq2_q8_0_gate_up_swiglu_4tok_pinned,
            ptq1_q8_0_gate_up_swiglu_gemv_source,
            ptq1_q8_0_gate_up_swiglu_gemv_pinned,
            ptq1_q8_0_gate_up_swiglu_splitk_source,
            ptq1_q8_0_gate_up_swiglu_splitk_pinned,
            ptq1_q8_0_gate_up_swiglu_4tok_source,
            ptq1_q8_0_gate_up_swiglu_4tok_pinned,
            pq2_q8k_gate_up_swiglu_h1024_q8k_decode_unpinned,
            pq2_q8k_gate_up_swiglu_h1024_q8k_decode_pinned,
            ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode_source,
            ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode_pinned,
            fused_hadamard1024_q8_0_source,
            fused_hadamard1024_q8_0_pinned,
            fused_hadamard1024_q8_0_pinned_native,
            add_rms_norm_hadamard1024_q8k_pinned,
            add_rms_norm_hadamard1024_q8k_unpinned,
            add_rms_norm_hadamard1024_q8_0_source,
            add_rms_norm_hadamard1024_q8_0_pinned,
            add_rms_norm_hadamard1024_q8_0_pinned_native,
            add_rms_norm_hadamard1024_512_q8k_pinned,
            add_rms_norm_hadamard1024_512_q8k_unpinned,
            add_rms_norm_hadamard1024_512_q8_0_source,
            add_rms_norm_hadamard1024_512_q8_0_pinned,
            add_rms_norm_hadamard1024_512_q8_0_pinned_native,
            gated_rms_norm_hadamard1024_q8k_pinned,
            gated_rms_norm_hadamard1024_q8k_unpinned,
            gated_rms_norm_hadamard1024_q8_0_source,
            gated_rms_norm_hadamard1024_q8_0_pinned,
            gated_rms_norm_hadamard1024_q8_0_pinned_native,
            mul_sigmoid_hadamard1024_q8k_pinned,
            mul_sigmoid_hadamard1024_q8k_unpinned,
            mul_sigmoid_hadamard1024_q8_0_source,
            mul_sigmoid_hadamard1024_q8_0_pinned,
            mul_sigmoid_hadamard1024_q8_0_pinned_native,
            hadamard_batched,
            f32_matvec,
            f32_matvec_vec4,
            f32_gemm_batched,
            f32_gemm_batched_vec4,
            f32_gemm_32tok_vec4,
            f16_matvec,
            f16_gemm_batched,
            lora_b_accum,
            lora_b_accum_batched,
            lora_b_accum_f16,
            lora_b_accum_batched_f16,
            mul_f32_elemwise,
            mul_f32_elemwise_batched,
            permute_ssm_heads,
            permute_ssm_heads_batched,
            copy_slice,
            copy_slice_offset,
            vocab_argmax_stage1,
            vocab_argmax_stage2,
            vocab_top_k_tiles,
            residual_project,
            residual_steer_v2,
            use_sdot: prepared.use_sdot,
            attn_qk_digest,
            attn_qk_f16kv_digest,
            attn_softmax_digest,
            attn_pv_digest,
            attn_pv_f16kv_digest,
            attn_fused_digest,
            attn_fused_f16kv_digest,
            attn_fused_gqa_prefill_f16kv_digest,
            shader_digests_sha256: prepared.shader_digests_sha256,
        })
    }

    /// Compiles every layer, projection, `LoRA`, and attention SPIR-V 1.6 pipeline on `device`.
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`], [`Error::Vulkan`], or [`Error::InvalidInput`] if pipeline
    /// creation or digest calculation fails.
    pub fn compile(device: &mut AdrenoVulkanDevice, use_sdot: bool) -> Result<Self, Error> {
        let use_wave64 = device.capabilities().wave64_subgroup_shuffle;
        let prepared = Self::prepare(use_sdot, use_wave64, ShaderExperiments::default())?;
        Self::compile_prepared(device, prepared)
    }

    /// Returns whether this compiled bundle uses hardware `VK_KHR_shader_integer_dot_product` (`OpSDot`).
    #[must_use]
    pub const fn uses_sdot(&self) -> bool {
        self.use_sdot
    }

    /// Returns the deterministic SHA-256 digest over all compiled SPIR-V shader modules.
    #[must_use]
    pub fn shader_digests_sha256(&self) -> &str {
        &self.shader_digests_sha256
    }
}

const KV_PREFIX_HISTORY_LIMIT: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
struct KvPrefixTracker {
    current_gen: u64,
    high_water: usize,
    valid_prefixes: Vec<(u64, usize)>,
}

impl KvPrefixTracker {
    const fn new() -> Self {
        Self {
            current_gen: 1,
            high_water: 0,
            valid_prefixes: Vec::new(),
        }
    }

    fn invalidate(&mut self) {
        self.current_gen = self.current_gen.wrapping_add(1).max(1);
        self.high_water = 0;
        self.valid_prefixes.clear();
    }

    fn on_reset(&mut self) {
        self.invalidate();
    }

    fn on_full_kv_restore(&mut self, restored_position: usize) {
        self.current_gen = self.current_gen.wrapping_add(1).max(1);
        self.high_water = restored_position;
        self.valid_prefixes.clear();
    }

    fn begin_write(&mut self, write_start: usize, token_count: usize) {
        let write_end = write_start.saturating_add(token_count);
        if write_start < self.high_water {
            for (_, intact_limit) in &mut self.valid_prefixes {
                *intact_limit = (*intact_limit).min(write_start);
            }
            self.valid_prefixes.retain(|&(_, limit)| limit > 0);
            if write_start > 0 {
                if self.valid_prefixes.len() >= KV_PREFIX_HISTORY_LIMIT {
                    self.valid_prefixes.remove(0);
                }
                self.valid_prefixes.push((self.current_gen, write_start));
            }
            self.current_gen = self.current_gen.wrapping_add(1).max(1);
            self.high_water = write_end;
        } else {
            self.high_water = self.high_water.max(write_end);
        }
    }

    fn intact_prefix_for(&self, target_gen: u64, watermark: usize) -> usize {
        if target_gen == 0 {
            return 0;
        }
        if target_gen == self.current_gen {
            return self.high_water.min(watermark);
        }
        self.valid_prefixes
            .iter()
            .rev()
            .find(|&&(entry_gen, _)| entry_gen == target_gen)
            .map_or(0, |&(_, limit)| limit.min(watermark))
    }

    fn can_skip_kv_restore(
        &self,
        state_consistent: bool,
        checkpoint_gen: u64,
        checkpoint_watermark: usize,
        checkpoint_position: usize,
    ) -> bool {
        if checkpoint_position == 0 {
            return state_consistent;
        }
        state_consistent
            && self.intact_prefix_for(checkpoint_gen, checkpoint_watermark) >= checkpoint_position
    }
}

/// Checkpoint snapshot of GPU-resident recurrent GDN/conv state and attention KV cache.
#[derive(Clone, Debug, PartialEq)]
pub struct VulkanBatchedCheckpoint {
    executor_identity_sha256: String,
    provenance_nonce: u64,
    position: usize,
    mrope_positions: [usize; 4],
    decode_step: Option<usize>,
    kv_generation: u64,
    kv_prefix_watermark: usize,
    layers: Vec<LayerStateCheckpoint>,
}

#[derive(Clone, Debug, PartialEq)]
enum LayerStateCheckpoint {
    Full {
        precision: VulkanKvPrecision,
        width: usize,
        keys_words: Vec<u32>,
        values_words: Vec<u32>,
    },
    Recurrent {
        convolution: Vec<f32>,
        matrix: Vec<f32>,
    },
}

impl VulkanBatchedCheckpoint {
    /// Returns the committed token position captured in this checkpoint.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// Returns the executor KV cache lineage generation active when this checkpoint was taken.
    #[must_use]
    pub const fn kv_generation(&self) -> u64 {
        self.kv_generation
    }

    /// Returns the contiguous intact KV prefix watermark (in tokens) recorded by this checkpoint.
    #[must_use]
    pub const fn kv_prefix_watermark(&self) -> usize {
        self.kv_prefix_watermark
    }

    /// Returns the number of transformer layers captured in this checkpoint.
    #[must_use]
    pub const fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Returns the provenance identity SHA-256 of the executor that produced this checkpoint.
    #[must_use]
    pub fn executor_identity_sha256(&self) -> &str {
        &self.executor_identity_sha256
    }

    /// Computes a deterministic SHA-256 fingerprint over this checkpoint's position and state.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if hashing or integer conversion fails.
    pub fn identity_sha256(&self) -> Result<String, Error> {
        let mut hasher = Hasher::new().map_err(|err| Error::InvalidInput(err.to_string()))?;
        hash_str(
            &mut hasher,
            b"vk-batched-checkpoint-v1:",
            &self.executor_identity_sha256,
        )?;
        hash_u64(&mut hasher, self.provenance_nonce)?;
        hash_usize(&mut hasher, self.position)?;
        for pos in self.mrope_positions {
            hash_usize(&mut hasher, pos)?;
        }
        hash_usize(&mut hasher, self.layers.len())?;
        for layer in &self.layers {
            match layer {
                LayerStateCheckpoint::Full {
                    precision,
                    width,
                    keys_words,
                    values_words,
                } => {
                    hash_str(&mut hasher, b"full:", precision.name())?;
                    hash_usize(&mut hasher, *width)?;
                    hash_usize(&mut hasher, keys_words.len())?;
                    for &w in keys_words {
                        hash_u32(&mut hasher, w)?;
                    }
                    hash_usize(&mut hasher, values_words.len())?;
                    for &w in values_words {
                        hash_u32(&mut hasher, w)?;
                    }
                }
                LayerStateCheckpoint::Recurrent {
                    convolution,
                    matrix,
                } => {
                    hash_bytes(&mut hasher, b"rec:")?;
                    hash_usize(&mut hasher, convolution.len())?;
                    for &v in convolution {
                        hash_u32(&mut hasher, v.to_bits())?;
                    }
                    hash_usize(&mut hasher, matrix.len())?;
                    for &v in matrix {
                        hash_u32(&mut hasher, v.to_bits())?;
                    }
                }
            }
        }
        let digest = hasher
            .finish()
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        Ok(const_hex::encode(digest))
    }
}

#[derive(Clone, Copy, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Tracks disjoint scratch buffer usage across sibling basis subgroups inside one projection group."
)]
struct ProjectionGroupSync {
    src_barrier_emitted: bool,
    used_q8k: bool,
    used_q8_0: bool,
    used_b_f16: bool,
    used_perm_tmp: bool,
    used_sign_tmp: bool,
    used_transformed: bool,
}

impl ProjectionGroupSync {
    const fn consume_prequantized_first_barrier(&mut self, basis: PreQuantizedBasis) -> bool {
        match basis {
            PreQuantizedBasis::Q8k => self.used_q8k = true,
            PreQuantizedBasis::Q8_0 => self.used_q8_0 = true,
        }
        let first_barrier = !self.src_barrier_emitted;
        self.src_barrier_emitted = true;
        first_barrier
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PreQuantizedBasis {
    Q8k,
    Q8_0,
}

const MAX_READ_PIPELINE_CACHE_FILE_BYTES: u64 = 64 * 1024 * 1024 + 4096;

fn read_pipeline_cache_file(path: &Path) -> Option<Vec<u8>> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_READ_PIPELINE_CACHE_FILE_BYTES {
        return None;
    }
    std::fs::read(path).ok()
}

fn write_pipeline_cache_file(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && std::fs::create_dir_all(parent).is_err()
    {
        return;
    }
    let tmp_path = path.with_extension(format!("tmp.{}", std::process::id()));
    if std::fs::write(&tmp_path, bytes).is_ok() {
        if std::fs::rename(&tmp_path, path).is_ok() {
            return;
        }
        let _ = std::fs::remove_file(&tmp_path);
    }
    let _ = std::fs::write(path, bytes);
}

#[derive(Clone, Copy, Debug)]
struct GraphGeometry {
    embedding: usize,
    feed_forward: usize,
    vocabulary: usize,
    heads: usize,
    kv_heads: usize,
    head: usize,
    rope: usize,
    rope_sections: [usize; 4],
    rope_base: f32,
    epsilon: f32,
    ssm_head: usize,
    ssm_keys: usize,
    ssm_values: usize,
    convolution: usize,
    context_limit: usize,
}

impl GraphGeometry {
    const fn key_width(&self) -> usize {
        self.ssm_head * self.ssm_keys
    }

    const fn value_width(&self) -> usize {
        self.ssm_head * self.ssm_values
    }

    const fn convolution_width(&self) -> usize {
        2 * self.key_width() + self.value_width()
    }

    const fn kv_width(&self) -> usize {
        self.kv_heads * self.head
    }

    const fn q_width(&self) -> usize {
        self.heads * self.head
    }
}

#[derive(Default)]
struct GraphTransforms {
    block: usize,
    weights: BTreeSet<String>,
    inverse_embedding: bool,
    grouped_values: bool,
    sign_buffers: BTreeMap<usize, BufferId>,
}

impl GraphTransforms {
    fn basis(&self, name: &str) -> (bool, bool) {
        let rotated = self.weights.contains(name);
        (
            rotated,
            rotated && self.grouped_values && name.ends_with(".ssm_out.weight"),
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WeightEncoding {
    Pq2Q8k,
    Pq2Q8_0,
    Ptq1Q8_0,
    Q8_0,
    F32,
}

#[derive(Clone, Copy, Debug)]
struct GpuLoraFactor {
    a_span: BufferSpan,
    b_span: BufferSpan,
    in_features: usize,
    out_features: usize,
    rank: usize,
    scaling: f32,
    is_f16: bool,
}

struct PreparedResidualV2Entry {
    layer_idx: usize,
    sites: ResidualProjectionSites,
    rank: u32,
    rectified_half_space: bool,
    has_cast_gate: bool,
    cast_threshold_bits: u32,
    alphas: [f32; 4],
    threshold_bits: [u32; 4],
    basis_words: Vec<u32>,
    cast_words: Option<Vec<u32>>,
}

struct PreparedResidualV2 {
    default_norm_preserving: bool,
    withdrawal_tokens: u32,
    dummy_cast_words: Vec<u32>,
    entries: Vec<PreparedResidualV2Entry>,
}

struct GpuResidualV2Entry {
    sites: ResidualProjectionSites,
    rank: u32,
    rectified_half_space: bool,
    has_cast_gate: bool,
    cast_threshold_bits: u32,
    alphas: [f32; 4],
    threshold_bits: [u32; 4],
    basis_span: BufferSpan,
    cast_span: Option<BufferSpan>,
}

struct GpuResidualV2Bundle {
    default_norm_preserving: bool,
    withdrawal_tokens: u32,
    dummy_cast_span: BufferSpan,
    entries_by_layer: Vec<Option<GpuResidualV2Entry>>,
}

#[derive(Default)]
struct UploadedAdapters {
    multi_rank_linear: BTreeMap<String, GpuLoraFactor>,
    max_rank: usize,
    content_sha256: String,
    multi_rank_scale: Option<f32>,
    residual_direction_span: Option<BufferSpan>,
    residual_direction_sha256: Option<String>,
    residual_d_norm_sq_bits: Option<u32>,
    residual_config: Option<ResidualProjectionConfig>,
    residual_v2: Option<GpuResidualV2Bundle>,
}

#[derive(Clone, Copy, Debug)]
struct GpuMatrixWeight {
    span: BufferSpan,
    encoding: WeightEncoding,
    cols: usize,
    rows: usize,
    rotated: bool,
    grouped_ssm: bool,
    multi_rank: Option<GpuLoraFactor>,
}

impl GpuMatrixWeight {
    const fn basis(&self) -> (bool, bool) {
        (self.rotated, self.grouped_ssm)
    }
}

enum GpuLayerAttention {
    Recurrent {
        qkv: GpuMatrixWeight,
        gate: GpuMatrixWeight,
        beta: GpuMatrixWeight,
        alpha: GpuMatrixWeight,
        convolution_w: BufferId,
        time_bias: BufferId,
        ssm_a: BufferId,
        norm_w: BufferId,
        output: GpuMatrixWeight,
        conv_state: BufferId,
        conv_state_elems: usize,
        matrix_state: BufferId,
        matrix_state_elems: usize,
    },
    Full {
        query: GpuMatrixWeight,
        key: GpuMatrixWeight,
        value: GpuMatrixWeight,
        output: GpuMatrixWeight,
        query_norm_w: BufferId,
        key_norm_w: BufferId,
        k_cache: BufferId,
        v_cache: BufferId,
    },
}

struct GpuLayer {
    attn_norm_w: BufferId,
    post_norm_w: BufferId,
    attention: GpuLayerAttention,
    ffn_gate: GpuMatrixWeight,
    ffn_up: GpuMatrixWeight,
    ffn_down: GpuMatrixWeight,
}

struct GpuGraphScratch {
    hidden: BufferId,
    hidden_staging: [BufferId; 2],
    norm: BufferId,
    delta: BufferId,
    transformed: BufferId,
    perm_tmp: BufferId,
    sign_tmp: BufferId,
    act_q8k: BufferId,
    act_q8_0: BufferId,
    b_f16_scratch: Option<BufferId>,
    proj_a: BufferId,
    proj_b: BufferId,
    proj_c: BufferId,
    proj_d: BufferId,
    proj_e: BufferId,
    gdn_k: BufferId,
    gdn_v: BufferId,
    rope_freqs: BufferId,
    rope_freqs_staging: [BufferId; 2],
    lora_ranks: BufferId,
    lora_ranks_staging: [BufferId; 3],
    attn_scores: BufferId,
    attn_probs: BufferId,
    flash_decode_partials: BufferId,
    attn_score_bytes: u64,
    allocated_tile_tokens: usize,
    logits: BufferId,
    checkpoint_readback: BufferId,
    dummy_state: BufferId,
    decode_params: BufferId,
    decode_params_staging: [BufferId; 2],
    argmax_partials: BufferId,
    argmax_out: BufferId,
    compact_vocab: Option<CompactVocabScratch>,
}

struct CompactVocabScratch {
    candidates: [BufferId; 2],
    output: BufferId,
}

struct CompactVocabLayout {
    candidates: u64,
    output: u64,
}

impl CompactVocabLayout {
    fn plan(vocabulary: usize, max_storage_range: u32) -> Result<Self, Error> {
        let pair_words = (MAX_COMPACT_TOP_K + 1) * 2;
        let candidate_words = vocabulary.div_ceil(256) * pair_words;
        let candidates = u32_slice_bytes(candidate_words)?.max(MIN_SCRATCH_BYTES);
        let output = u32_slice_bytes(pair_words)?.max(MIN_SCRATCH_BYTES);
        if candidates.max(output) > u64::from(max_storage_range) {
            return Err(Error::ResourceLimit(
                "compact vocabulary buffers exceed maxStorageBufferRange".to_owned(),
            ));
        }
        Ok(Self { candidates, output })
    }

    const fn bytes(&self) -> u64 {
        self.candidates * 2 + self.output
    }

    fn allocate(&self, guard: &mut BufferCleanupGuard<'_>) -> Result<CompactVocabScratch, Error> {
        Ok(CompactVocabScratch {
            candidates: [
                guard.alloc_storage(self.candidates)?,
                guard.alloc_storage(self.candidates)?,
            ],
            output: guard.alloc_readback_storage(self.output)?,
        })
    }
}

impl GpuGraphScratch {
    const fn all_buffer_ids(&self) -> [BufferId; 33] {
        [
            self.hidden,
            self.hidden_staging[0],
            self.hidden_staging[1],
            self.norm,
            self.delta,
            self.transformed,
            self.perm_tmp,
            self.sign_tmp,
            self.act_q8k,
            self.act_q8_0,
            self.proj_a,
            self.proj_b,
            self.proj_c,
            self.proj_d,
            self.proj_e,
            self.gdn_k,
            self.gdn_v,
            self.rope_freqs,
            self.rope_freqs_staging[0],
            self.rope_freqs_staging[1],
            self.lora_ranks,
            self.lora_ranks_staging[0],
            self.lora_ranks_staging[1],
            self.lora_ranks_staging[2],
            self.attn_scores,
            self.attn_probs,
            self.flash_decode_partials,
            self.logits,
            self.dummy_state,
            self.decode_params,
            self.decode_params_staging[0],
            self.decode_params_staging[1],
            self.argmax_partials,
        ]
    }

    const fn argmax_out_id(&self) -> BufferId {
        self.argmax_out
    }
}

fn validate_state_and_scratch_isolation(
    layers: &[GpuLayer],
    scratch: &GpuGraphScratch,
) -> Result<(), Error> {
    let mut scratch_ids = BTreeSet::new();
    for id in scratch.all_buffer_ids() {
        scratch_ids.insert(id.index());
    }
    scratch_ids.insert(scratch.argmax_out_id().index());
    if let Some(buf) = scratch.b_f16_scratch {
        scratch_ids.insert(buf.index());
    }
    if let Some(compact) = &scratch.compact_vocab {
        scratch_ids.extend(compact.candidates.iter().map(|id| id.index()));
        scratch_ids.insert(compact.output.index());
    }

    let mut seen_state = BTreeSet::new();
    for (layer_idx, layer) in layers.iter().enumerate() {
        match &layer.attention {
            GpuLayerAttention::Recurrent {
                conv_state,
                conv_state_elems,
                matrix_state,
                ..
            } => {
                if scratch_ids.contains(&matrix_state.index()) {
                    return Err(Error::InvalidInput(format!(
                        "layer {layer_idx} recurrent matrix_state aliases scratch buffer"
                    )));
                }
                if !seen_state.insert(matrix_state.index()) {
                    return Err(Error::InvalidInput(format!(
                        "layer {layer_idx} recurrent matrix_state aliases another persistent state buffer"
                    )));
                }
                if *conv_state_elems > 0 {
                    if scratch_ids.contains(&conv_state.index()) {
                        return Err(Error::InvalidInput(format!(
                            "layer {layer_idx} recurrent conv_state aliases scratch buffer"
                        )));
                    }
                    if !seen_state.insert(conv_state.index()) {
                        return Err(Error::InvalidInput(format!(
                            "layer {layer_idx} recurrent conv_state aliases another persistent state buffer"
                        )));
                    }
                }
            }
            GpuLayerAttention::Full {
                k_cache, v_cache, ..
            } => {
                for (label, buf) in [("k_cache", *k_cache), ("v_cache", *v_cache)] {
                    if scratch_ids.contains(&buf.index()) {
                        return Err(Error::InvalidInput(format!(
                            "layer {layer_idx} {label} aliases scratch buffer"
                        )));
                    }
                    if !seen_state.insert(buf.index()) {
                        return Err(Error::InvalidInput(format!(
                            "layer {layer_idx} {label} aliases another persistent state buffer"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum LogitOutputMode {
    None,
    Logits,
    AllLogits,
    Argmax,
    TopK(usize),
}

enum TileOutputTarget<'a> {
    None,
    Logits(&'a mut Vec<f32>),
    AllLogits(&'a mut [Vec<f32>]),
    Argmax(&'a mut (u32, f32)),
    TopK(&'a mut [(u32, f32)]),
}

impl TileOutputTarget<'_> {
    const fn mode(&self) -> LogitOutputMode {
        match self {
            Self::None => LogitOutputMode::None,
            Self::Logits(_) => LogitOutputMode::Logits,
            Self::AllLogits(_) => LogitOutputMode::AllLogits,
            Self::Argmax(_) => LogitOutputMode::Argmax,
            Self::TopK(out) => LogitOutputMode::TopK(out.len()),
        }
    }
}

const MAX_DECODE_CB_CACHE_TOKENS: usize = 9;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct DecodeCbCacheKey {
    has_active_lora: bool,
    has_active_residual: bool,
    attention: DecodeAttention,
    output_mode: LogitOutputMode,
    staged_bank: Option<usize>,
    tile_tokens: u8,
}

#[expect(
    clippy::fn_params_excessive_bools,
    clippy::too_many_arguments,
    reason = "Computes the decode command-buffer cache key from tile upload, adapter, token count, and taper state."
)]
const fn resolve_decode_cb_cache_key(
    attention: Option<DecodeAttention>,
    drain_at_tile_end: bool,
    staged_bank: Option<usize>,
    in_withdrawal_taper: bool,
    has_active_lora: bool,
    has_active_residual: bool,
    output_mode: LogitOutputMode,
    tile_tokens: usize,
) -> Option<DecodeCbCacheKey> {
    if !drain_at_tile_end || in_withdrawal_taper {
        return None;
    }
    let Some(attention) = attention else {
        return None;
    };
    let tile_tokens = match tile_tokens {
        1 => 1_u8,
        2 => 2_u8,
        3 => 3_u8,
        4 => 4_u8,
        5 => 5_u8,
        6 => 6_u8,
        7 => 7_u8,
        8 => 8_u8,
        9 => 9_u8,
        _ => return None,
    };
    Some(DecodeCbCacheKey {
        has_active_lora,
        has_active_residual,
        attention,
        output_mode,
        staged_bank,
        tile_tokens,
    })
}

// Command topology changes once at 64 positions. Within SplitK the indirect
// grid, partial kernel and combine kernel all read the same live split count.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum DecodeAttention {
    None,
    Direct,
    SplitK,
}

const fn flash_splits(total_seq: u32) -> u32 {
    if total_seq < 64 {
        1
    } else if total_seq <= 128 {
        2
    } else if total_seq >= 64 * spirv::ATTN_FLASH_GQA6_MAX_DECODE_SPLITS {
        spirv::ATTN_FLASH_GQA6_MAX_DECODE_SPLITS
    } else {
        total_seq.div_ceil(64)
    }
}

fn decode_parameters(
    position: usize,
    flash_geometry: Option<&GraphGeometry>,
    limits: &crate::VulkanComputeLimits,
) -> Result<[u32; 6], Error> {
    let pos = u32::try_from(position)
        .map_err(|_| Error::ResourceLimit("position exceeds u32".to_owned()))?;
    let total = pos
        .checked_add(1)
        .ok_or_else(|| Error::ResourceLimit("total_seq exceeds u32".to_owned()))?;
    let [splits, kv_heads, groups] = if let Some(geometry) = flash_geometry {
        let kv_heads = u32::try_from(geometry.kv_heads)
            .map_err(|_| Error::ResourceLimit("kv_heads exceeds u32".to_owned()))?;
        let groups = if geometry.head.is_multiple_of(8) {
            2
        } else {
            1
        };
        checked_grid_limits(limits, [flash_splits(total), kv_heads, groups])?
    } else {
        [1, 1, 1]
    };
    Ok([pos, total, pos, splits, kv_heads, groups])
}

struct CachedDecodeProgram {
    generation: u64,
    layer_chunks: Vec<Vec<CachedComputeChunk>>,
}

// The compact reduction's cutoff, grid and merge count are recorded commands.
// Keep only the most recent compact program across all cutoffs and split counts.
// Ordinary logits, argmax and ingest programs retain their existing lifetimes.
fn take_superseded_compact_program(
    programs: &mut HashMap<DecodeCbCacheKey, CachedDecodeProgram>,
    requested: DecodeCbCacheKey,
) -> Option<CachedDecodeProgram> {
    if !matches!(requested.output_mode, LogitOutputMode::TopK(_)) {
        return None;
    }
    let previous = programs
        .keys()
        .copied()
        .find(|key| matches!(key.output_mode, LogitOutputMode::TopK(_)) && *key != requested)?;
    programs.remove(&previous)
}

struct BufferCleanupGuard<'a> {
    device: &'a mut AdrenoVulkanDevice,
    arena: WeightArena,
    buffers: Vec<BufferId>,
    active: bool,
}

impl<'a> BufferCleanupGuard<'a> {
    fn new(device: &'a mut AdrenoVulkanDevice) -> Self {
        let arena = WeightArena::new(device);
        Self {
            device,
            arena,
            buffers: Vec::new(),
            active: true,
        }
    }

    fn alloc_storage(&mut self, bytes: u64) -> Result<BufferId, Error> {
        let id = self.device.create_storage_buffer(bytes)?;
        self.buffers.push(id);
        Ok(id)
    }

    fn alloc_readback_storage(&mut self, bytes: u64) -> Result<BufferId, Error> {
        let id = self.device.create_readback_storage_buffer(bytes)?;
        self.buffers.push(id);
        Ok(id)
    }

    fn alloc_decode_parameters(&mut self) -> Result<BufferId, Error> {
        let id = self.device.create_decode_parameters(MIN_SCRATCH_BYTES)?;
        self.buffers.push(id);
        Ok(id)
    }

    fn alloc_f32_buffer(&mut self, data: &[f32]) -> Result<BufferId, Error> {
        let byte_len = f32_slice_bytes(data.len())?.max(MIN_NORM_OR_BIAS_BYTES);
        let id = self.alloc_storage(byte_len)?;
        self.device.write_buffer_f32(id, data)?;
        Ok(id)
    }

    fn defuse(mut self) -> (WeightArena, Vec<BufferId>) {
        self.active = false;
        let arena = std::mem::take(&mut self.arena);
        let buffers = std::mem::take(&mut self.buffers);
        (arena, buffers)
    }
}

impl Drop for BufferCleanupGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            for &id in &self.buffers {
                self.device.free_buffer(id);
            }
            self.arena.free_all(self.device);
        }
    }
}

/// Whole-layer and multi-layer chunked GPU graph executor for hybrid `Qwen35` models on Adreno.
///
/// Weights, layer normalization vectors, `F32` recurrent GDN/conv state, `FP16`/`F32` KV caches,
/// and reusable layer activation scratch live persistently in GPU memory so multi-layer chunks
/// execute end-to-end without host activation round-trips between operators or layers.
pub struct VulkanBatchedGraphExecutor {
    device: AdrenoVulkanDevice,
    pipelines: VulkanLayerPipelines,
    kernel_path: ProjectionKernelPath,
    config: VulkanBatchedConfig,
    resolved_context_limit: usize,
    resolved_pinned_arithmetic: bool,
    geometry: GraphGeometry,
    transforms: GraphTransforms,
    embedding: Tensor,
    arena: WeightArena,
    owned_buffers: Vec<BufferId>,
    layers: Vec<GpuLayer>,
    output_norm_w: BufferId,
    output_weight: GpuMatrixWeight,
    scratch: GpuGraphScratch,
    batch_recorder: CommandBatchRecorder,
    decode_cb_cache: HashMap<DecodeCbCacheKey, CachedDecodeProgram>,
    current_tile_uses_decode_params: bool,
    current_decode_params: BufferId,
    host_embed_scratch: Vec<f32>,
    host_embed_tile_scratch: Vec<f32>,
    rope_frequency_plan: Option<RopeFrequencyPlan>,
    host_rope_freqs: Vec<f32>,
    staging_bank_in_flight: [bool; 2],
    next_staging_bank: usize,
    multi_rank_scale: Option<f32>,
    residual_direction_span: Option<BufferSpan>,
    residual_direction_sha256: Option<String>,
    residual_d_norm_sq_bits: Option<u32>,
    residual_config: Option<ResidualProjectionConfig>,
    residual_v2: Option<GpuResidualV2Bundle>,
    decode_step: Option<usize>,
    turn_prompt_tokens: Option<usize>,
    base_provenance_sha256: String,
    provenance_nonce: u64,
    kv_tracker: KvPrefixTracker,
    kv_fast_restores: u64,
    kv_full_restores: u64,
    position: usize,
    mrope_positions: [usize; 4],
    submits_completed: u64,
    state_consistent: bool,
    compact_logit_position: Option<usize>,
    identity_sha256: String,
}

impl Drop for VulkanBatchedGraphExecutor {
    fn drop(&mut self) {
        self.invalidate_decode_cb_cache();
        for &id in &self.owned_buffers {
            self.device.free_buffer(id);
        }
        self.arena.free_all(&mut self.device);
    }
}

impl VulkanBatchedGraphExecutor {
    /// Opens the native Adreno Vulkan device and uploads `model` onto the GPU with `config`.
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`], [`Error::InvalidInput`], [`Error::ResourceLimit`],
    /// [`Error::DeviceFault`], or [`Error::Vulkan`].
    pub fn open(model: &Model, config: VulkanBatchedConfig) -> Result<Self, Error> {
        Self::open_with_adapters(model, config, VulkanBatchedAdapters::default())
    }

    /// Opens the native Adreno Vulkan device and uploads `model` together with GPU-resident
    /// `MultiRankAdapter` weights.
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`], [`Error::InvalidInput`], [`Error::ResourceLimit`],
    /// [`Error::DeviceFault`], or [`Error::Vulkan`].
    pub fn open_with_adapters(
        model: &Model,
        config: VulkanBatchedConfig,
        adapters: VulkanBatchedAdapters<'_>,
    ) -> Result<Self, Error> {
        let Some(cache_path) = config.pipeline_cache_path.clone() else {
            let device = AdrenoVulkanDevice::open()?;
            return Self::from_device_with_adapters(device, model, config, adapters);
        };

        config.tdr_policy.validate()?;
        let cached_blob = read_pipeline_cache_file(&cache_path);
        // Bind the cache to the shaders this adapter will compile, including capability fallbacks.
        let (device, prepared, loaded_from_cache) =
            AdrenoVulkanDevice::open_with_selected_pipeline_cache(
                cached_blob.as_deref(),
                |caps| {
                    let prepared = VulkanLayerPipelines::prepare_for_capabilities(
                        config.kernel_path,
                        caps.supports_integer_dot_4x8(),
                        caps.wave64_subgroup_shuffle,
                        ShaderExperiments::for_config(&config),
                    )?;
                    Ok((prepared.shader_digests_sha256.clone(), prepared))
                },
            )?;

        let executor = Self::from_device_with_adapters_prepared(
            device,
            model,
            config,
            adapters,
            Some(prepared),
        )?;
        if !loaded_from_cache
            && let Ok(exported) = executor
                .device
                .export_pipeline_cache_data(executor.pipelines.shader_digests_sha256())
        {
            write_pipeline_cache_file(&cache_path, &exported);
        }
        Ok(executor)
    }

    /// Uploads `model` onto an already-opened [`AdrenoVulkanDevice`] with `config`.
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`], [`Error::InvalidInput`], [`Error::ResourceLimit`],
    /// [`Error::DeviceFault`], or [`Error::Vulkan`].
    pub fn from_device(
        device: AdrenoVulkanDevice,
        model: &Model,
        config: VulkanBatchedConfig,
    ) -> Result<Self, Error> {
        Self::from_device_with_adapters(device, model, config, VulkanBatchedAdapters::default())
    }

    /// Uploads `model` and GPU-resident `LoRA` adapters onto an already-opened [`AdrenoVulkanDevice`].
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`], [`Error::InvalidInput`], [`Error::ResourceLimit`],
    /// [`Error::DeviceFault`], or [`Error::Vulkan`].
    pub fn from_device_with_adapters(
        device: AdrenoVulkanDevice,
        model: &Model,
        config: VulkanBatchedConfig,
        adapters: VulkanBatchedAdapters<'_>,
    ) -> Result<Self, Error> {
        Self::from_device_with_adapters_prepared(device, model, config, adapters, None)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Coordinates single-pass model/adapter validation, GPU weight upload, state/scratch allocation, and deterministic identity hashing."
    )]
    fn from_device_with_adapters_prepared(
        mut device: AdrenoVulkanDevice,
        model: &Model,
        config: VulkanBatchedConfig,
        adapters: VulkanBatchedAdapters<'_>,
        prepared_shaders: Option<PreparedLayerShaders>,
    ) -> Result<Self, Error> {
        config.tdr_policy.validate()?;
        if config.prefill_tile_tokens == 0 || config.prefill_tile_tokens > MAX_PREFILL_BLOCK_TOKENS
        {
            return Err(Error::InvalidInput(format!(
                "prefill_tile_tokens must be in 1..={MAX_PREFILL_BLOCK_TOKENS}, got {}",
                config.prefill_tile_tokens
            )));
        }
        validate_verification_tile_tokens(config.verification_tile_tokens)?;
        let kernel_path = resolve_projection_kernel(
            config.kernel_path,
            device.capabilities().supports_integer_dot_4x8(),
        )?;
        let use_sdot = matches!(kernel_path, ProjectionKernelPath::IntegerDotPacked4x8);

        let (geometry, layer_count, recurrent_flags) = parse_model_geometry(model, &config)?;
        let rope_frequency_plan = if recurrent_flags.contains(&false) {
            Some(RopeFrequencyPlan::new(
                geometry.rope,
                geometry.rope_sections,
                geometry.rope_base,
            )?)
        } else {
            None
        };
        let resolved_context_limit = geometry.context_limit;
        let resolved_pinned_arithmetic = config.pinned_arithmetic.unwrap_or(matches!(
            model.identity.as_str(),
            BONSAI_2_5_PQ2_SHA256 | BONSAI_2_5_PTQ1_SHA256
        ));

        let embedding = lookup_tensor(model, "token_embd.weight", &[geometry.embedding, 0])?;
        if embedding.dimensions.get(1).copied() != Some(geometry.vocabulary) {
            return Err(Error::InvalidInput(
                "token_embd.weight vocabulary extent mismatch".to_owned(),
            ));
        }
        validate_model_tensors_subset(model, &geometry, layer_count, &recurrent_flags)?;

        let has_separate_output = model.tensors.contains_key("output.weight");
        let compile_profile = infer_model_compile_profile(
            model,
            &config,
            resolved_pinned_arithmetic,
            has_separate_output,
        );
        let use_wave64 = device.capabilities().wave64_subgroup_shuffle;
        let pipelines = match prepared_shaders {
            Some(prepared)
                if prepared.use_sdot == use_sdot
                    && prepared.use_wave64 == use_wave64
                    && prepared.conv1d_gdn_gates.is_some() == config.fuse_gdn_gates
                    && prepared.vocab_top_k_tiles.is_some() == config.compact_sampled_top_k
                    && prepared.gdn_wy_chunk_d128.is_some() == config.use_chunkwise_gdn_prefill =>
            {
                VulkanLayerPipelines::compile_prepared_filtered(
                    &mut device,
                    prepared,
                    compile_profile,
                )?
            }
            _ => {
                let prepared = VulkanLayerPipelines::prepare(
                    use_sdot,
                    use_wave64,
                    ShaderExperiments::for_config(&config),
                )?;
                VulkanLayerPipelines::compile_prepared_filtered(
                    &mut device,
                    prepared,
                    compile_profile,
                )?
            }
        };
        let min_align =
            usize::try_from(device.min_storage_buffer_offset_alignment().max(1)).unwrap_or(256);
        let max_storage_range = device
            .capabilities()
            .compute_limits
            .max_storage_buffer_range;
        let max_wg = device
            .capabilities()
            .compute_limits
            .max_compute_work_group_count;
        let max_shared_mem = device
            .capabilities()
            .compute_limits
            .max_compute_shared_memory_size;

        let mut guard = BufferCleanupGuard::new(&mut device);
        let transforms = parse_and_upload_transforms(model, &geometry, &mut guard)?;
        let uploaded_adapters = parse_and_upload_adapters(
            model,
            &geometry,
            &recurrent_flags,
            has_separate_output,
            adapters,
            &mut guard,
        )?;

        let mut repack_scratch = Vec::<u32>::new();
        let mut row_scratch = Vec::<f32>::new();
        let mut layers = Vec::with_capacity(layer_count);

        for (layer_idx, &is_recurrent) in recurrent_flags.iter().enumerate() {
            let prefix = format!("blk.{layer_idx}.");
            let attn_norm_w = load_and_upload_vector(
                model,
                &format!("{prefix}attn_norm.weight"),
                geometry.embedding,
                &mut row_scratch,
                &mut guard,
            )?;
            let post_norm_w = load_and_upload_vector(
                model,
                &format!("{prefix}post_attention_norm.weight"),
                geometry.embedding,
                &mut row_scratch,
                &mut guard,
            )?;

            let attention = if is_recurrent {
                upload_recurrent_attention(
                    model,
                    &prefix,
                    &geometry,
                    &transforms,
                    &uploaded_adapters,
                    &mut repack_scratch,
                    &mut row_scratch,
                    &mut guard,
                )?
            } else {
                upload_full_attention(
                    model,
                    &prefix,
                    &geometry,
                    config.kv_precision,
                    &transforms,
                    &uploaded_adapters,
                    &mut repack_scratch,
                    &mut row_scratch,
                    &mut guard,
                )?
            };

            let ffn_gate = upload_matrix_by_name(
                model,
                &format!("{prefix}ffn_gate.weight"),
                geometry.embedding,
                geometry.feed_forward,
                &transforms,
                &uploaded_adapters,
                &mut repack_scratch,
                &mut row_scratch,
                &mut guard,
            )?;
            let ffn_up = upload_matrix_by_name(
                model,
                &format!("{prefix}ffn_up.weight"),
                geometry.embedding,
                geometry.feed_forward,
                &transforms,
                &uploaded_adapters,
                &mut repack_scratch,
                &mut row_scratch,
                &mut guard,
            )?;
            let ffn_down = upload_matrix_by_name(
                model,
                &format!("{prefix}ffn_down.weight"),
                geometry.feed_forward,
                geometry.embedding,
                &transforms,
                &uploaded_adapters,
                &mut repack_scratch,
                &mut row_scratch,
                &mut guard,
            )?;

            layers.push(GpuLayer {
                attn_norm_w,
                post_norm_w,
                attention,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let output_norm_w = load_and_upload_vector(
            model,
            "output_norm.weight",
            geometry.embedding,
            &mut row_scratch,
            &mut guard,
        )?;
        let output_tensor = if has_separate_output {
            lookup_tensor(
                model,
                "output.weight",
                &[geometry.embedding, geometry.vocabulary],
            )?
        } else {
            embedding.clone()
        };
        let output_weight = upload_matrix_tensor(
            &output_tensor,
            &transforms,
            &uploaded_adapters,
            &mut repack_scratch,
            &mut row_scratch,
            &mut guard,
        )?;

        let scratch = allocate_scratch(
            &geometry,
            uploaded_adapters.max_rank,
            &config,
            max_storage_range,
            max_wg,
            can_use_flash_gqa6_for(
                &geometry,
                config.kv_precision,
                config.attention_strategy,
                max_shared_mem,
            ),
            pipelines.coopmat.filter(|_| config.use_coopmat_prefill),
            &mut guard,
        )?;

        let (arena, owned_buffers) = guard.defuse();
        let base_provenance_sha256 = compute_base_provenance(
            &device,
            model,
            &config,
            resolved_context_limit,
            resolved_pinned_arithmetic,
            kernel_path,
            layer_count,
            &pipelines,
            &uploaded_adapters.content_sha256,
        )?;
        let identity_sha256 = compute_executor_identity(
            &base_provenance_sha256,
            uploaded_adapters.multi_rank_scale,
            uploaded_adapters.residual_config,
        )?;

        let _ = min_align;
        validate_state_and_scratch_isolation(&layers, &scratch)?;
        let alloc_tile = scratch.allocated_tile_tokens;
        let host_rope_freqs = rope_frequency_plan
            .as_ref()
            .map_or_else(Vec::new, |_| vec![0.0_f32; alloc_tile * geometry.rope]);
        let host_embed_tile_scratch = Vec::with_capacity(alloc_tile * geometry.embedding);
        let decode_params = scratch.decode_params;
        Ok(Self {
            device,
            pipelines,
            kernel_path,
            config,
            resolved_context_limit,
            resolved_pinned_arithmetic,
            geometry,
            transforms,
            embedding,
            arena,
            owned_buffers,
            layers,
            output_norm_w,
            output_weight,
            scratch,
            batch_recorder: CommandBatchRecorder::with_capacity(256),
            decode_cb_cache: HashMap::new(),
            current_tile_uses_decode_params: false,
            current_decode_params: decode_params,
            host_embed_scratch: Vec::with_capacity(geometry.embedding),
            host_embed_tile_scratch,
            rope_frequency_plan,
            host_rope_freqs,
            staging_bank_in_flight: [false; 2],
            next_staging_bank: 0,
            multi_rank_scale: uploaded_adapters.multi_rank_scale,
            residual_direction_span: uploaded_adapters.residual_direction_span,
            residual_direction_sha256: uploaded_adapters.residual_direction_sha256,
            residual_d_norm_sq_bits: uploaded_adapters.residual_d_norm_sq_bits,
            residual_config: uploaded_adapters.residual_config,
            residual_v2: uploaded_adapters.residual_v2,
            decode_step: None,
            turn_prompt_tokens: None,
            base_provenance_sha256,
            provenance_nonce: 0,
            kv_tracker: KvPrefixTracker::new(),
            kv_fast_restores: 0,
            kv_full_restores: 0,
            position: 0,
            mrope_positions: [0; 4],
            submits_completed: 0,
            state_consistent: true,
            compact_logit_position: None,
            identity_sha256,
        })
    }

    /// Evaluates one token forward pass on GPU and returns `[vocabulary]` output logits.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`], [`Error::ResourceLimit`], [`Error::DeviceFault`],
    /// [`Error::Unsupported`], or [`Error::Vulkan`].
    pub fn evaluate_token(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        let mut logits = Vec::new();
        self.evaluate_token_into(token, &mut logits)?;
        Ok(logits)
    }

    /// Evaluates one token forward pass on GPU, writing `[vocabulary]` logits into `logits`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`], [`Error::ResourceLimit`], [`Error::DeviceFault`],
    /// [`Error::Unsupported`], or [`Error::Vulkan`].
    pub fn evaluate_token_into(&mut self, token: u32, logits: &mut Vec<f32>) -> Result<(), Error> {
        logits.clear();
        let res = self.step_token_impl(token, Some(logits));
        if res.is_err() {
            logits.clear();
        }
        res
    }

    /// Evaluates one decode step on GPU and returns the greedy `argmax` token ID via a 2-stage
    /// wave64 subgroup reduction with full-vocabulary IEEE-754 non-finite verification, reading
    /// back only 12 bytes instead of the full logits vector.
    ///
    /// # Errors
    /// Returns an error description if validation fails, GPU execution fails, or any output logit
    /// is non-finite (`NaN` or `+/-inf`).
    pub fn evaluate_argmax(&mut self, token: u32) -> Result<u32, String> {
        self.ingest_block_and_evaluate_last_argmax_with_check(&[token], &mut || Ok(()))
            .map_err(|err| err.to_string())
    }

    /// Advances across a causal prompt block and reads only the final token's greedy result.
    ///
    /// Uses the ordinary prefill tiling and device state transition. The reduction validates
    /// every vocabulary logit and selects the lowest token ID among equal maxima.
    ///
    /// # Errors
    /// Rejects empty or invalid blocks, non-finite logits, cancellation and GPU errors.
    /// An error after partial progress requires the caller to restore or reset the state.
    pub fn ingest_block_and_evaluate_last_argmax_with_check(
        &mut self,
        tokens: &[u32],
        check: &mut (impl FnMut() -> Result<(), Error> + ?Sized),
    ) -> Result<u32, Error> {
        self.ingest_block_and_evaluate_top_logit(tokens, check)
            .map(|(id, _)| id)
    }

    fn ingest_block_and_evaluate_top_logit(
        &mut self,
        tokens: &[u32],
        check: &mut (impl FnMut() -> Result<(), Error> + ?Sized),
    ) -> Result<(u32, f32), Error> {
        if self.geometry.vocabulary == 0 || self.geometry.vocabulary > MAX_GRAPH_WIDTH {
            return Err(Error::InvalidInput(
                "GPU returned invalid logit vocabulary extent".to_owned(),
            ));
        }

        let check_cell = std::cell::RefCell::new(check);
        let check = || (check_cell.borrow_mut())();
        let mut candidate = (0, 0.0);
        self.ingest_tokens_with_output(tokens, TileOutputTarget::Argmax(&mut candidate), &check)?;
        self.compact_logit_position = Some(self.position);
        Ok(candidate)
    }

    /// Advances model recurrent/KV state on GPU by ingesting one prompt token without reading logits.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`], [`Error::ResourceLimit`], [`Error::DeviceFault`],
    /// [`Error::Unsupported`], or [`Error::Vulkan`].
    pub fn ingest_token(&mut self, token: u32) -> Result<(), Error> {
        self.step_token_impl(token, None)
    }

    /// Advances model recurrent/KV state on GPU across `tokens` in batched GPU tiles without
    /// reading logits.
    ///
    /// Tiles up to [`VulkanBatchedConfig::prefill_tile_tokens`] (bounded by scratch budget and
    /// device limits) evaluate together in a single GPU sweep over layer weights, using 16-token /
    /// 4-token coalesced GEMM kernels for quantized/F32 projections and `#40` multi-query causal
    /// attention, overlapping double-buffered host staging across consecutive mid-prefill tiles.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if `tokens` is empty, contains an out-of-vocabulary token,
    /// or exceeds `context_limit`, or [`Error::ResourceLimit`]/[`Error::DeviceFault`]/[`Error::Vulkan`]
    /// on GPU failure.
    pub fn ingest_tokens_batched(&mut self, tokens: &[u32]) -> Result<(), Error> {
        self.ingest_tokens_batched_with_check(tokens, &|| Ok(()))
    }

    /// Advances model recurrent/KV state on GPU across `tokens` in batched GPU tiles and writes
    /// `[vocabulary]` logits for the final token `tokens[tokens.len() - 1]` into `logits`.
    ///
    /// Mid-prefill tiles evaluate without reading logits and overlap host-upload staging without
    /// draining between tiles. On the final tile, layers `0..last_layer` run batched across all
    /// `t_len` tokens while `last_layer` updates recurrent/KV state for `0..t_len` and computes
    /// attention output, FFN, `output_norm`, and `lm_head` only for slice `t_len - 1`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if `tokens` is empty, contains an out-of-vocabulary token,
    /// or exceeds `context_limit`, or [`Error::ResourceLimit`]/[`Error::DeviceFault`]/[`Error::Vulkan`]
    /// on GPU failure. Clears `logits` on error.
    pub fn ingest_block_and_evaluate_last_into(
        &mut self,
        tokens: &[u32],
        logits: &mut Vec<f32>,
    ) -> Result<(), Error> {
        self.ingest_block_and_evaluate_last_with_check_into(tokens, logits, &mut || Ok(()))
    }

    /// Advances model recurrent/KV state on GPU across `tokens` in batched GPU tiles with
    /// cooperative cancellation/deadline checks between tiles and TDR chunks, writing
    /// `[vocabulary]` logits for the final token into `logits`.
    ///
    /// # Errors
    /// Returns [`Error::Cancelled`] when `check` rejects, [`Error::InvalidInput`] if `tokens` is
    /// empty, contains an out-of-vocabulary token, or exceeds `context_limit`, or
    /// [`Error::ResourceLimit`]/[`Error::DeviceFault`]/[`Error::Vulkan`] on GPU failure. Clears
    /// `logits` on error.
    pub fn ingest_block_and_evaluate_last_with_check_into(
        &mut self,
        tokens: &[u32],
        logits: &mut Vec<f32>,
        check: &mut (impl FnMut() -> Result<(), Error> + ?Sized),
    ) -> Result<(), Error> {
        logits.clear();
        let check_cell = std::cell::RefCell::new(check);
        let erased = || (check_cell.borrow_mut())();
        let check: &dyn Fn() -> Result<(), Error> = &erased;
        let res = self.ingest_tokens_with_output(tokens, TileOutputTarget::Logits(logits), check);
        if res.is_err() {
            logits.clear();
        }
        res
    }

    /// Resets all GPU recurrent GDN/conv state and position counters cleanly back to position `0`.
    ///
    /// # Errors
    /// Returns [`Error::DeviceFault`] or [`Error::Vulkan`] if GPU buffer zeroing fails.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.compact_logit_position = None;
        if self.device.is_faulted() {
            return Err(Error::DeviceFault(
                "Vulkan batched executor faulted and cannot reset".to_owned(),
            ));
        }
        self.device.ensure_pipelined_idle()?;
        self.staging_bank_in_flight = [false; 2];
        self.next_staging_bank = 0;
        for layer in &self.layers {
            match &layer.attention {
                GpuLayerAttention::Recurrent {
                    conv_state,
                    conv_state_elems,
                    matrix_state,
                    matrix_state_elems,
                    ..
                } => {
                    if *conv_state_elems > 0 {
                        let bytes = self.device.buffer_size_bytes(*conv_state)?;
                        self.device.fill_buffer_zero(*conv_state, 0, bytes)?;
                    }
                    if *matrix_state_elems > 0 {
                        let bytes = self.device.buffer_size_bytes(*matrix_state)?;
                        self.device.fill_buffer_zero(*matrix_state, 0, bytes)?;
                    }
                }
                GpuLayerAttention::Full {
                    k_cache, v_cache, ..
                } => {
                    let k_bytes = self.device.buffer_size_bytes(*k_cache)?;
                    let v_bytes = self.device.buffer_size_bytes(*v_cache)?;
                    self.device.fill_buffer_zero(*k_cache, 0, k_bytes)?;
                    self.device.fill_buffer_zero(*v_cache, 0, v_bytes)?;
                }
            }
        }
        self.position = 0;
        self.mrope_positions = [0; 4];
        self.decode_step = None;
        self.turn_prompt_tokens = None;
        self.kv_tracker.on_reset();
        self.state_consistent = true;
        Ok(())
    }

    fn invalidate_decode_cb_cache(&mut self) {
        for (_, prog) in self.decode_cb_cache.drain() {
            for chunks in prog.layer_chunks {
                self.device.free_cached_chunks(chunks);
            }
        }
    }

    /// Returns the active multi-rank `LoRA` adapter scale, or `None` when none is loaded.
    #[must_use]
    pub const fn multi_rank_scale(&self) -> Option<f32> {
        self.multi_rank_scale
    }

    /// Dynamically updates the multi-rank `LoRA` scale (`0.0..=2.0`) and invalidates executor
    /// identity and prior checkpoints without freeing or re-uploading GPU weights.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if no multi-rank adapter is loaded, `scale` is outside
    /// finite `0.0..=2.0`, or identity hashing fails.
    pub fn set_multi_rank_scale(&mut self, scale: f32) -> Result<(), Error> {
        if self.multi_rank_scale.is_none() {
            return Err(Error::InvalidInput(
                "multi-rank adapter scale update requires a loaded multi-rank adapter".to_owned(),
            ));
        }
        self.set_adapter_scales(Some(scale))
    }

    /// Returns the active residual-projection configuration when a direction vector is loaded.
    #[must_use]
    pub const fn residual_projection_config(&self) -> Option<ResidualProjectionConfig> {
        self.residual_config
    }

    /// Returns the SHA-256 hex digest of the loaded residual projection vector, if any.
    #[must_use]
    pub fn residual_projection_sha256(&self) -> Option<&str> {
        self.residual_direction_sha256.as_deref()
    }

    /// Returns `true` when the attached residual projection is a v2 `SB2STR02` bundle.
    #[must_use]
    pub const fn residual_projection_is_v2(&self) -> bool {
        self.residual_v2.is_some()
    }

    /// Returns `true` when the attached v2 `SB2STR02` bundle sets `default_norm_preserving`.
    #[must_use]
    pub const fn residual_projection_default_norm_preserving(&self) -> bool {
        match &self.residual_v2 {
            Some(v2) => v2.default_norm_preserving,
            None => false,
        }
    }

    /// Returns the active per-turn autoregressive decode step (`None` during prefill).
    #[must_use]
    pub const fn decode_step(&self) -> Option<usize> {
        self.active_decode_step()
    }

    /// Sets or clears the explicit per-turn autoregressive decode step (`None` for prefill).
    ///
    /// Clears any automatic turn prompt-length boundary so callers driving the executor
    /// directly control when decode begins, and invalidates cached decode command buffers
    /// when adaptive withdrawal status or taper-window stepping changes.
    pub fn set_decode_step(&mut self, decode_step: Option<usize>) {
        let prev_step = self.active_decode_step();
        let prev_active = self.is_residual_steering_active_for_step(prev_step);
        self.decode_step = decode_step;
        self.turn_prompt_tokens = None;
        let next_step = self.active_decode_step();
        if prev_active != self.is_residual_steering_active_for_step(next_step)
            || self.is_in_withdrawal_taper_window(next_step)
        {
            self.invalidate_decode_cb_cache();
        }
    }

    const fn active_decode_step(&self) -> Option<usize> {
        match self.turn_prompt_tokens {
            Some(prompt_len) => self.position.checked_sub(prompt_len),
            None => self.decode_step,
        }
    }

    const fn sync_decode_step_after_advance(&mut self, advance: usize) {
        if let Some(prompt_len) = self.turn_prompt_tokens {
            self.decode_step = self.position.checked_sub(prompt_len);
        } else if let Some(step) = &mut self.decode_step {
            *step = step.saturating_add(advance);
        }
    }

    /// Captures `(decode_step, turn_prompt_tokens)` for transactional turn rollback.
    #[must_use]
    pub const fn decode_turn_state(&self) -> (Option<usize>, Option<usize>) {
        (self.decode_step, self.turn_prompt_tokens)
    }

    /// Starts an autoregressive decode turn where `position >= prompt_tokens` enters `decode_step`.
    pub fn begin_decode_turn(&mut self, prompt_tokens: usize) {
        let prev_active = self.is_residual_steering_active_for_step(self.active_decode_step());
        self.turn_prompt_tokens = Some(prompt_tokens);
        self.decode_step = self.position.checked_sub(prompt_tokens);
        let next_step = self.active_decode_step();
        if prev_active != self.is_residual_steering_active_for_step(next_step)
            || self.is_in_withdrawal_taper_window(next_step)
        {
            self.invalidate_decode_cb_cache();
        }
    }

    /// Freezes `decode_step` at the end of a turn and clears the turn prompt-length boundary.
    pub const fn finish_decode_turn(&mut self) {
        self.decode_step = self.active_decode_step();
        self.turn_prompt_tokens = None;
    }

    /// Restores `(decode_step, turn_prompt_tokens)` saved prior to a failed/cancelled turn.
    pub fn restore_decode_turn_state(&mut self, saved: (Option<usize>, Option<usize>)) {
        let prev_active = self.is_residual_steering_active_for_step(self.active_decode_step());
        self.decode_step = saved.0;
        self.turn_prompt_tokens = saved.1;
        let next_step = self.active_decode_step();
        if prev_active != self.is_residual_steering_active_for_step(next_step)
            || self.is_in_withdrawal_taper_window(next_step)
        {
            self.invalidate_decode_cb_cache();
        }
    }

    fn is_residual_steering_active_for_step(&self, step: Option<usize>) -> bool {
        let Some(config) = self.residual_config else {
            return false;
        };
        if !config.is_active() {
            return false;
        }
        if let Some(v2) = &self.residual_v2
            && v2.withdrawal_tokens > 0
            && let Ok(limit) = usize::try_from(v2.withdrawal_tokens)
            && step.is_some_and(|s| s >= limit)
        {
            return false;
        }
        true
    }

    fn is_in_withdrawal_taper_window(&self, step: Option<usize>) -> bool {
        let Some(config) = self.residual_config else {
            return false;
        };
        if !config.is_active() {
            return false;
        }
        let Some(v2) = &self.residual_v2 else {
            return false;
        };
        if v2.withdrawal_tokens == 0 {
            return false;
        }
        let Ok(limit) = usize::try_from(v2.withdrawal_tokens) else {
            return true;
        };
        step.is_some_and(|s| s <= limit)
    }

    /// Updates the loaded residual-projection configuration and invalidates prior checkpoints.
    ///
    /// # Errors
    /// Rejects updates when no residual direction vector is loaded, when `config` fails layer
    /// validation, or if identity hashing fails.
    pub fn set_residual_projection_config(
        &mut self,
        config: ResidualProjectionConfig,
    ) -> Result<(), Error> {
        let resolved_rp = self.validate_residual_config_update(Some(config))?;
        let new_identity = compute_executor_identity(
            &self.base_provenance_sha256,
            self.multi_rank_scale,
            resolved_rp,
        )?;
        if self.residual_config != resolved_rp {
            self.invalidate_decode_cb_cache();
        }
        self.residual_config = resolved_rp;
        self.identity_sha256 = new_identity;
        self.provenance_nonce = self.provenance_nonce.wrapping_add(1);
        Ok(())
    }

    /// Updates the loaded multi-rank `LoRA` scale and invalidates identity and prior checkpoints.
    ///
    /// # Errors
    /// Rejects scale mismatches against the loaded adapter, scales outside finite `0.0..=2.0`,
    /// or identity hashing failures without mutating existing scales.
    pub fn set_adapter_scales(&mut self, multi_rank_scale: Option<f32>) -> Result<(), Error> {
        let resolved_mr = self.validate_adapter_scale_update(multi_rank_scale)?;
        let new_identity = compute_executor_identity(
            &self.base_provenance_sha256,
            resolved_mr,
            self.residual_config,
        )?;
        if self.multi_rank_scale != resolved_mr {
            self.invalidate_decode_cb_cache();
        }
        self.multi_rank_scale = resolved_mr;
        self.identity_sha256 = new_identity;
        self.provenance_nonce = self.provenance_nonce.wrapping_add(1);
        Ok(())
    }

    /// Resets all GPU recurrent/KV state to position `0` and updates the multi-rank `LoRA` scale.
    ///
    /// # Errors
    /// Rejects missing adapters, invalid scales, or Vulkan reset failures.
    pub fn reset_with_multi_rank_scale(&mut self, scale: f32) -> Result<(), Error> {
        if self.multi_rank_scale.is_none() {
            return Err(Error::InvalidInput(
                "multi-rank adapter scale update requires a loaded multi-rank adapter".to_owned(),
            ));
        }
        self.reset_with_adapter_scales(Some(scale))
    }

    /// Atomically resets all GPU recurrent/KV state to position `0`, updates the loaded adapter
    /// scale, and invalidates prior checkpoints.
    ///
    /// # Errors
    /// Rejects scale mismatches against loaded adapters, scales outside finite `0.0..=2.0`,
    /// identity hashing failures, or Vulkan reset errors.
    pub fn reset_with_adapter_scales(
        &mut self,
        multi_rank_scale: Option<f32>,
    ) -> Result<(), Error> {
        let resolved_mr = self.validate_adapter_scale_update(multi_rank_scale)?;
        let new_identity = compute_executor_identity(
            &self.base_provenance_sha256,
            resolved_mr,
            self.residual_config,
        )?;
        self.reset()?;
        if self.multi_rank_scale != resolved_mr {
            self.invalidate_decode_cb_cache();
        }
        self.multi_rank_scale = resolved_mr;
        self.identity_sha256 = new_identity;
        self.provenance_nonce = self.provenance_nonce.wrapping_add(1);
        Ok(())
    }

    /// Atomically resets all GPU recurrent/KV state to position `0`, updates loaded multi-rank and
    /// residual-projection settings, and invalidates prior checkpoints.
    ///
    /// # Errors
    /// Rejects updates that do not match the loaded adapters, invalid scales/layer bounds,
    /// identity hashing failures, or Vulkan reset errors.
    pub fn reset_with_adapters(
        &mut self,
        multi_rank_scale: Option<f32>,
        residual_config: Option<ResidualProjectionConfig>,
    ) -> Result<(), Error> {
        let resolved_mr = self.validate_optional_mr_scale_update(multi_rank_scale)?;
        let resolved_rp = self.validate_residual_config_update(residual_config)?;
        let new_identity =
            compute_executor_identity(&self.base_provenance_sha256, resolved_mr, resolved_rp)?;
        self.reset()?;
        if self.multi_rank_scale != resolved_mr || self.residual_config != resolved_rp {
            self.invalidate_decode_cb_cache();
        }
        self.multi_rank_scale = resolved_mr;
        self.residual_config = resolved_rp;
        self.identity_sha256 = new_identity;
        self.provenance_nonce = self.provenance_nonce.wrapping_add(1);
        Ok(())
    }

    fn validate_adapter_scale_update(
        &self,
        multi_rank_scale: Option<f32>,
    ) -> Result<Option<f32>, Error> {
        if self.multi_rank_scale.is_none() {
            return Err(Error::InvalidInput(
                "adapter scale update requires a loaded multi-rank LoRA adapter".to_owned(),
            ));
        }
        self.validate_optional_mr_scale_update(multi_rank_scale)
    }

    fn validate_optional_mr_scale_update(
        &self,
        multi_rank_scale: Option<f32>,
    ) -> Result<Option<f32>, Error> {
        match (self.multi_rank_scale, multi_rank_scale) {
            (Some(_), Some(scale)) => {
                MultiRankAdapter::validate_scale(scale)
                    .map_err(|err| Error::InvalidInput(err.to_string()))?;
                Ok(Some(MultiRankAdapter::normalize_scale(scale)))
            }
            (Some(_), None) => Err(Error::InvalidInput(
                "multi-rank adapter requires a multi-rank scale".to_owned(),
            )),
            (None, None) => Ok(None),
            (None, Some(_)) => Err(Error::InvalidInput(
                "multi-rank scale provided without a loaded multi-rank adapter".to_owned(),
            )),
        }
    }

    fn validate_residual_config_update(
        &self,
        residual_config: Option<ResidualProjectionConfig>,
    ) -> Result<Option<ResidualProjectionConfig>, Error> {
        let has_residual = self.residual_direction_span.is_some() || self.residual_v2.is_some();
        match (has_residual, residual_config) {
            (true, Some(cfg)) => {
                let validated = cfg
                    .validate(self.layers.len())
                    .map_err(|err| Error::InvalidInput(err.to_string()))?;
                if self.residual_v2.is_some() && validated.threshold.is_some() {
                    return Err(Error::InvalidInput(
                        "v2 residual steering bundle does not accept global threshold".to_owned(),
                    ));
                }
                Ok(Some(validated))
            }
            (true, None) => Err(Error::InvalidInput(
                "residual projection config update requires an explicit configuration when loaded"
                    .to_owned(),
            )),
            (false, None) => Ok(None),
            (false, Some(_)) => Err(Error::InvalidInput(
                "residual projection config provided without a loaded direction vector".to_owned(),
            )),
        }
    }

    /// Captures a host-side snapshot of all mutable GPU recurrent and KV-cache state.
    ///
    /// # Errors
    /// Returns [`Error::DeviceFault`], [`Error::InvalidInput`], or [`Error::Vulkan`].
    pub fn checkpoint(&self) -> Result<VulkanBatchedCheckpoint, Error> {
        let mut snapshot = VulkanBatchedCheckpoint {
            executor_identity_sha256: String::new(),
            provenance_nonce: 0,
            position: 0,
            mrope_positions: [0; 4],
            decode_step: None,
            kv_generation: 0,
            kv_prefix_watermark: 0,
            layers: Vec::new(),
        };
        self.checkpoint_into(&mut snapshot)?;
        Ok(snapshot)
    }

    /// Captures a host-side snapshot of all mutable GPU state into `target`, reusing compatible
    /// host allocations when possible.
    ///
    /// # Errors
    /// Returns [`Error::DeviceFault`], [`Error::InvalidInput`], or [`Error::Vulkan`].
    #[expect(
        clippy::too_many_lines,
        reason = "Reads and validates recurrent conv_state/matrix_state and KV cache spans into reusable checkpoint storage."
    )]
    pub fn checkpoint_into(&self, target: &mut VulkanBatchedCheckpoint) -> Result<(), Error> {
        if self.device.is_faulted() || !self.state_consistent {
            return Err(Error::DeviceFault(
                "cannot checkpoint faulted or inconsistent Vulkan graph executor".to_owned(),
            ));
        }
        self.device.ensure_pipelined_idle()?;
        let kv_width = self.geometry.kv_width();
        let reuse = target.layers.len() == self.layers.len();
        let same_lineage = reuse
            && target.executor_identity_sha256 == self.identity_sha256
            && target.provenance_nonce == self.provenance_nonce;
        let reusable_tokens = if same_lineage {
            self.kv_tracker
                .intact_prefix_for(target.kv_generation, target.kv_prefix_watermark)
                .min(target.position)
                .min(self.position)
        } else {
            0
        };
        // A failed transfer can leave some layers updated. Publish provenance only
        // after every layer has been captured so the old position cannot restore them.
        target.executor_identity_sha256.clear();
        if !reuse {
            target.layers.clear();
            target.layers.reserve(self.layers.len());
        }

        let conv_hist = self.geometry.convolution.saturating_sub(1);
        let mut conv_tap_scratch = Vec::new();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            match &layer.attention {
                GpuLayerAttention::Recurrent {
                    conv_state,
                    conv_state_elems,
                    matrix_state,
                    matrix_state_elems,
                    ..
                } => {
                    if reuse
                        && let Some(LayerStateCheckpoint::Recurrent {
                            convolution,
                            matrix,
                        }) = target.layers.get_mut(layer_idx)
                    {
                        convolution.resize(*conv_state_elems, 0.0_f32);
                        if *conv_state_elems > 0 {
                            conv_tap_scratch.resize(*conv_state_elems, 0.0_f32);
                            self.device.read_buffer_f32_staged(
                                *conv_state,
                                self.scratch.checkpoint_readback,
                                &mut conv_tap_scratch,
                            )?;
                            transpose_f32_matrix(
                                &conv_tap_scratch,
                                conv_hist,
                                *conv_state_elems / conv_hist.max(1),
                                convolution,
                            );
                        }
                        if *matrix_state_elems == 0 {
                            matrix.clear();
                        } else {
                            self.device.read_buffer_f32_into_staged(
                                *matrix_state,
                                self.scratch.checkpoint_readback,
                                *matrix_state_elems,
                                matrix,
                            )?;
                        }
                    } else {
                        let convolution = if *conv_state_elems > 0 {
                            conv_tap_scratch.resize(*conv_state_elems, 0.0_f32);
                            self.device.read_buffer_f32_staged(
                                *conv_state,
                                self.scratch.checkpoint_readback,
                                &mut conv_tap_scratch,
                            )?;
                            let mut buf = vec![0.0_f32; *conv_state_elems];
                            transpose_f32_matrix(
                                &conv_tap_scratch,
                                conv_hist,
                                *conv_state_elems / conv_hist.max(1),
                                &mut buf,
                            );
                            buf
                        } else {
                            Vec::new()
                        };
                        let mut matrix = Vec::new();
                        if *matrix_state_elems > 0 {
                            self.device.read_buffer_f32_into_staged(
                                *matrix_state,
                                self.scratch.checkpoint_readback,
                                *matrix_state_elems,
                                &mut matrix,
                            )?;
                        }
                        let snap = LayerStateCheckpoint::Recurrent {
                            convolution,
                            matrix,
                        };
                        if reuse {
                            target.layers[layer_idx] = snap;
                        } else {
                            target.layers.push(snap);
                        }
                    }
                }
                GpuLayerAttention::Full {
                    k_cache, v_cache, ..
                } => {
                    self.read_full_kv_checkpoint_layer(
                        *k_cache,
                        *v_cache,
                        layer_idx,
                        kv_width,
                        reusable_tokens,
                        reuse,
                        target,
                    )?;
                }
            }
        }

        target
            .executor_identity_sha256
            .push_str(&self.identity_sha256);
        target.provenance_nonce = self.provenance_nonce;
        target.position = self.position;
        target.mrope_positions = self.mrope_positions;
        target.decode_step = self.active_decode_step();
        target.kv_generation = self.kv_tracker.current_gen;
        target.kv_prefix_watermark = self.position;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Incrementally downloads only uncaptured `[reusable_tokens..position)` KV cache slices when lineage is intact."
    )]
    fn read_full_kv_checkpoint_layer(
        &self,
        k_cache: BufferId,
        v_cache: BufferId,
        layer_idx: usize,
        kv_width: usize,
        reusable_tokens: usize,
        reuse: bool,
        target: &mut VulkanBatchedCheckpoint,
    ) -> Result<(), Error> {
        let words_per_tok = match self.config.kv_precision {
            VulkanKvPrecision::Fp16 => kv_width / 2,
            VulkanKvPrecision::Fp32 => kv_width,
        };
        let total_words = self.position.saturating_mul(words_per_tok);
        let expected_prev_words = target.position.saturating_mul(words_per_tok);
        let reuse_layer = reuse
            && matches!(
                target.layers.get(layer_idx),
                Some(LayerStateCheckpoint::Full {
                    precision,
                    width,
                    keys_words,
                    values_words,
                }) if *precision == self.config.kv_precision
                    && *width == kv_width
                    && keys_words.len() == expected_prev_words
                    && values_words.len() == expected_prev_words
            );
        let start_tokens = if reuse_layer {
            reusable_tokens.min(self.position)
        } else {
            0
        };
        let start_words = start_tokens.saturating_mul(words_per_tok);
        let delta_words = total_words.saturating_sub(start_words);
        let start_bytes = u32_slice_bytes(start_words)?;
        if reuse
            && let Some(LayerStateCheckpoint::Full {
                precision,
                width,
                keys_words,
                values_words,
            }) = target.layers.get_mut(layer_idx)
        {
            *precision = self.config.kv_precision;
            *width = kv_width;
            keys_words.truncate(start_words);
            values_words.truncate(start_words);
            self.device.append_buffer_words_staged(
                k_cache,
                self.scratch.checkpoint_readback,
                start_bytes,
                delta_words,
                keys_words,
            )?;
            self.device.append_buffer_words_staged(
                v_cache,
                self.scratch.checkpoint_readback,
                start_bytes,
                delta_words,
                values_words,
            )?;
        } else {
            let mut keys_words = Vec::new();
            let mut values_words = Vec::new();
            self.device.append_buffer_words_staged(
                k_cache,
                self.scratch.checkpoint_readback,
                0,
                total_words,
                &mut keys_words,
            )?;
            self.device.append_buffer_words_staged(
                v_cache,
                self.scratch.checkpoint_readback,
                0,
                total_words,
                &mut values_words,
            )?;
            let snap = LayerStateCheckpoint::Full {
                precision: self.config.kv_precision,
                width: kv_width,
                keys_words,
                values_words,
            };
            if reuse {
                target.layers[layer_idx] = snap;
            } else {
                target.layers.push(snap);
            }
        }
        Ok(())
    }

    fn validate_checkpoint_for_restore(
        &self,
        checkpoint: &VulkanBatchedCheckpoint,
    ) -> Result<(), Error> {
        #[expect(
            clippy::suspicious_operation_groupings,
            reason = "Checkpoint stores the target executor digest in `executor_identity_sha256` while executor holds `identity_sha256`."
        )]
        let provenance_matches = checkpoint.executor_identity_sha256 == self.identity_sha256
            && checkpoint.provenance_nonce == self.provenance_nonce;
        if !provenance_matches {
            return Err(Error::InvalidInput(
                "checkpoint executor identity does not match this VulkanBatchedGraphExecutor"
                    .to_owned(),
            ));
        }
        if checkpoint.position > self.resolved_context_limit {
            return Err(Error::InvalidInput(format!(
                "checkpoint position {} exceeds context limit {}",
                checkpoint.position, self.resolved_context_limit
            )));
        }
        if checkpoint.layers.len() != self.layers.len() {
            return Err(Error::InvalidInput(
                "checkpoint layer count mismatch".to_owned(),
            ));
        }
        let kv_width = self.geometry.kv_width();
        for (layer, snap) in self.layers.iter().zip(&checkpoint.layers) {
            match (&layer.attention, snap) {
                (
                    GpuLayerAttention::Recurrent {
                        conv_state_elems,
                        matrix_state_elems,
                        ..
                    },
                    LayerStateCheckpoint::Recurrent {
                        convolution,
                        matrix,
                    },
                ) => {
                    if convolution.len() != *conv_state_elems || matrix.len() != *matrix_state_elems
                    {
                        return Err(Error::InvalidInput(
                            "checkpoint recurrent state size mismatch".to_owned(),
                        ));
                    }
                    ensure_finite_f32(
                        convolution,
                        "checkpoint conv state contains non-finite value",
                    )?;
                    ensure_finite_f32(matrix, "checkpoint matrix state contains non-finite value")?;
                }
                (
                    GpuLayerAttention::Full { .. },
                    LayerStateCheckpoint::Full {
                        precision,
                        width,
                        keys_words,
                        values_words,
                    },
                ) => {
                    if *precision != self.config.kv_precision || *width != kv_width {
                        return Err(Error::InvalidInput(
                            "checkpoint KV precision or width mismatch".to_owned(),
                        ));
                    }
                    let words_per_tok = match precision {
                        VulkanKvPrecision::Fp16 => kv_width / 2,
                        VulkanKvPrecision::Fp32 => kv_width,
                    };
                    let expected_words = checkpoint.position.saturating_mul(words_per_tok);
                    if keys_words.len() != expected_words || values_words.len() != expected_words {
                        return Err(Error::InvalidInput(
                            "checkpoint KV word count mismatch for position".to_owned(),
                        ));
                    }
                }
                _ => {
                    return Err(Error::InvalidInput(
                        "checkpoint layer kind mismatch".to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Restores GPU state from a checkpoint produced by this executor.
    ///
    /// When the executor's live device KV cache prefix up to `checkpoint.position` has not been
    /// overwritten since the checkpoint's KV lineage generation, this performs an append-only
    /// cursor rollback that uploads only recurrent GDN/conv states and preserves GPU KV caches
    /// without host->GPU KV copying. Whenever earlier KV positions have been overwritten by a
    /// diverging branch (or the state is inconsistent), it falls back to full KV cache restoration.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`], [`Error::DeviceFault`], or [`Error::Vulkan`] if the
    /// checkpoint belongs to a different model/executor configuration or fails validation.
    pub fn restore(&mut self, checkpoint: &VulkanBatchedCheckpoint) -> Result<(), Error> {
        self.compact_logit_position = None;
        if self.device.is_faulted() {
            return Err(Error::DeviceFault(
                "Vulkan batched executor faulted and cannot restore".to_owned(),
            ));
        }
        self.device.ensure_pipelined_idle()?;
        self.staging_bank_in_flight = [false; 2];
        self.next_staging_bank = 0;
        self.validate_checkpoint_for_restore(checkpoint)?;

        let can_skip_kv = self.kv_tracker.can_skip_kv_restore(
            self.state_consistent,
            checkpoint.kv_generation,
            checkpoint.kv_prefix_watermark,
            checkpoint.position,
        );

        self.state_consistent = false;
        let conv_hist = self.geometry.convolution.saturating_sub(1);
        let mut conv_tap_scratch = Vec::new();
        for (layer, snap) in self.layers.iter().zip(&checkpoint.layers) {
            match (&layer.attention, snap) {
                (
                    GpuLayerAttention::Recurrent {
                        conv_state,
                        conv_state_elems,
                        matrix_state,
                        matrix_state_elems,
                        ..
                    },
                    LayerStateCheckpoint::Recurrent {
                        convolution,
                        matrix,
                    },
                ) => {
                    if *conv_state_elems > 0 {
                        conv_tap_scratch.resize(*conv_state_elems, 0.0_f32);
                        transpose_f32_matrix(
                            convolution,
                            *conv_state_elems / conv_hist.max(1),
                            conv_hist,
                            &mut conv_tap_scratch,
                        );
                        self.device
                            .write_buffer_f32(*conv_state, &conv_tap_scratch)?;
                    }
                    if *matrix_state_elems > 0 {
                        self.device.write_buffer_f32(*matrix_state, matrix)?;
                    }
                }
                (
                    GpuLayerAttention::Full {
                        k_cache, v_cache, ..
                    },
                    LayerStateCheckpoint::Full {
                        keys_words,
                        values_words,
                        ..
                    },
                ) if !can_skip_kv => {
                    let k_bytes = self.device.buffer_size_bytes(*k_cache)?;
                    let v_bytes = self.device.buffer_size_bytes(*v_cache)?;
                    self.device.fill_buffer_zero(*k_cache, 0, k_bytes)?;
                    self.device.fill_buffer_zero(*v_cache, 0, v_bytes)?;
                    if !keys_words.is_empty() {
                        self.device.write_buffer_u32_at(*k_cache, 0, keys_words)?;
                        self.device.write_buffer_u32_at(*v_cache, 0, values_words)?;
                    }
                }
                _ => {}
            }
        }
        if can_skip_kv {
            // Live `[0..checkpoint.position)` KV slots remain intact on GPU; keep `high_water`
            // intact so any later write below `high_water` narrows `valid_prefixes` accurately.
            self.kv_fast_restores = self.kv_fast_restores.saturating_add(1);
        } else {
            self.kv_tracker.on_full_kv_restore(checkpoint.position);
            self.kv_full_restores = self.kv_full_restores.saturating_add(1);
        }
        let prev_active = self.is_residual_steering_active_for_step(self.active_decode_step());
        self.position = checkpoint.position;
        self.mrope_positions = checkpoint.mrope_positions;
        self.decode_step = checkpoint.decode_step;
        self.state_consistent = true;
        let next_step = self.active_decode_step();
        if prev_active != self.is_residual_steering_active_for_step(next_step)
            || self.is_in_withdrawal_taper_window(next_step)
        {
            self.invalidate_decode_cb_cache();
        }
        Ok(())
    }

    /// Returns the active GPU KV cache lineage generation counter.
    #[must_use]
    pub const fn kv_generation(&self) -> u64 {
        self.kv_tracker.current_gen
    }

    /// Returns the contiguous intact token watermark recorded for the current GPU KV lineage.
    #[must_use]
    pub const fn kv_prefix_watermark(&self) -> usize {
        self.kv_tracker.high_water
    }

    /// Returns how many `restore` calls reused the live GPU KV prefix without copying KV buffers.
    #[must_use]
    pub const fn kv_fast_restores(&self) -> u64 {
        self.kv_fast_restores
    }

    /// Returns how many `restore` calls fell back to full GPU KV buffer upload.
    #[must_use]
    pub const fn kv_full_restores(&self) -> u64 {
        self.kv_full_restores
    }

    /// Returns the total number of Vulkan queue submissions executed across this executor's life.
    #[must_use]
    pub const fn submits_completed(&self) -> u64 {
        self.submits_completed
    }

    /// Start collecting host timings for the current generation on this executor.
    pub fn start_execution_timing(&mut self) {
        self.device.start_execution_timing();
    }

    /// Finish the measurement and return the accumulated timings, if collection was active.
    pub const fn finish_execution_timing(&mut self) -> Option<VulkanExecutionTimings> {
        self.device.finish_execution_timing()
    }

    /// Returns the active TDR chunking policy.
    #[must_use]
    pub const fn tdr_policy(&self) -> TdrChunkPolicy {
        self.config.tdr_policy
    }

    /// Returns the active integer projection kernel path (`IntegerDotPacked4x8` or `PortableIntegerFallback`).
    #[must_use]
    pub const fn kernel_path(&self) -> ProjectionKernelPath {
        self.kernel_path
    }

    /// Returns the current committed token sequence position.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// Returns the model output vocabulary extent.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.geometry.vocabulary
    }

    /// Returns the resolved context limit in tokens.
    #[must_use]
    pub const fn context_limit(&self) -> usize {
        self.resolved_context_limit
    }

    /// Returns the number of active transformer layers loaded onto GPU.
    #[must_use]
    pub const fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Returns whether this executor uses `PinnedSwift` rounding/FMA arithmetic.
    #[must_use]
    pub const fn uses_pinned_arithmetic(&self) -> bool {
        self.resolved_pinned_arithmetic
    }

    /// Returns the deterministic SHA-256 identity binding model, TDR policy, shaders, adapters, and GPU.
    #[must_use]
    pub fn identity_sha256(&self) -> &str {
        &self.identity_sha256
    }

    /// Returns a reference to the compiled GPU layer pipelines.
    #[must_use]
    pub const fn pipelines(&self) -> &VulkanLayerPipelines {
        &self.pipelines
    }

    /// Returns `true` when the underlying Adreno Vulkan device has latched a terminal fault.
    #[must_use]
    pub const fn is_faulted(&self) -> bool {
        self.device.is_faulted()
    }

    fn step_token_impl(
        &mut self,
        token: u32,
        logits_out: Option<&mut Vec<f32>>,
    ) -> Result<(), Error> {
        self.validate_execution_ready(&[token])?;
        let target = logits_out.map_or(TileOutputTarget::None, TileOutputTarget::Logits);
        self.step_tile_pipelined_impl(&[token], target, true, &|| Ok(()))
    }

    fn validate_execution_ready(&self, tokens: &[u32]) -> Result<(), Error> {
        if self.device.is_faulted() {
            return Err(Error::DeviceFault(
                "Vulkan batched executor faulted and requires terminal teardown".to_owned(),
            ));
        }
        if !self.state_consistent {
            return Err(Error::InvalidInput(
                "executor state is inconsistent after failed evaluation and requires reset or restore"
                    .to_owned(),
            ));
        }
        if tokens.is_empty() {
            return Err(Error::InvalidInput(
                "at least one token is required".to_owned(),
            ));
        }
        for &token in tokens {
            let token_idx = usize::try_from(token)
                .map_err(|_| Error::InvalidInput("token index overflow".to_owned()))?;
            if token_idx >= self.geometry.vocabulary {
                return Err(Error::InvalidInput(format!(
                    "token {token} out of vocabulary bounds {}",
                    self.geometry.vocabulary
                )));
            }
        }
        if self
            .position
            .checked_add(tokens.len())
            .is_none_or(|end| end > self.resolved_context_limit)
        {
            return Err(Error::InvalidInput(format!(
                "context limit {} exhausted for {} tokens at position {}",
                self.resolved_context_limit,
                tokens.len(),
                self.position
            )));
        }
        Ok(())
    }

    fn drain_pipelined_session(&mut self) -> Result<(), Error> {
        if !self.device.has_pending_submissions() {
            self.staging_bank_in_flight = [false; 2];
            return Ok(());
        }
        let res = self.device.finish_pipelined_session();
        self.staging_bank_in_flight = [false; 2];
        if res.is_err() {
            self.device.abort_pipelined_session();
            self.state_consistent = false;
            self.kv_tracker.invalidate();
        }
        res
    }

    fn ingest_tokens_batched_with_check(
        &mut self,
        tokens: &[u32],
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.ingest_tokens_with_output(tokens, TileOutputTarget::None, check)
    }

    fn ingest_tokens_with_output(
        &mut self,
        tokens: &[u32],
        mut target: TileOutputTarget<'_>,
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.validate_execution_ready(tokens)?;
        let tile_cap = self.scratch.allocated_tile_tokens.max(1);
        let total_tiles = tokens.len().div_ceil(tile_cap);
        for (tile_idx, tile) in tokens.chunks(tile_cap).enumerate() {
            if let Err(err) = check() {
                self.drain_pipelined_session()?;
                return Err(err);
            }
            let is_last_tile = tile_idx + 1 == total_tiles;
            let tile_target = if is_last_tile {
                std::mem::replace(&mut target, TileOutputTarget::None)
            } else {
                TileOutputTarget::None
            };
            self.step_tile_pipelined_impl(tile, tile_target, is_last_tile, check)?;
            if let Err(err) = check() {
                self.drain_pipelined_session()?;
                return Err(err);
            }
        }
        self.drain_pipelined_session()
    }

    fn prepare_tile_embeddings(&mut self, tokens: &[u32]) -> Result<(), Error> {
        if tokens.len() == 1 {
            let token_idx = usize::try_from(tokens[0])
                .map_err(|_| Error::InvalidInput("token index overflow".to_owned()))?;
            row_into(&self.embedding, token_idx, &mut self.host_embed_scratch)
                .map_err(|err| Error::InvalidInput(err.to_string()))?;
            ensure_finite_f32(
                &self.host_embed_scratch,
                "token embedding contains non-finite value",
            )?;
        } else {
            self.host_embed_tile_scratch.clear();
            for &token in tokens {
                let token_idx = usize::try_from(token)
                    .map_err(|_| Error::InvalidInput("token index overflow".to_owned()))?;
                row_into(&self.embedding, token_idx, &mut self.host_embed_scratch)
                    .map_err(|err| Error::InvalidInput(err.to_string()))?;
                ensure_finite_f32(
                    &self.host_embed_scratch,
                    "token embedding contains non-finite value",
                )?;
                self.host_embed_tile_scratch
                    .extend_from_slice(&self.host_embed_scratch);
            }
        }
        Ok(())
    }

    fn prepare_tile_host_inputs(&mut self, tokens: &[u32]) -> Result<PreparedTileUpload, Error> {
        if !self.device.has_pending_submissions() {
            self.staging_bank_in_flight = [false; 2];
        }
        let staged_bank = if self.device.has_pending_submissions() {
            let bank = self.next_staging_bank;
            self.next_staging_bank ^= 1;
            if self.staging_bank_in_flight[bank] {
                self.drain_pipelined_session()?;
                None
            } else {
                Some(bank)
            }
        } else {
            None
        };

        let (hidden_dst, rope_dst) = if let Some(bank) = staged_bank {
            // Only these separate allocations can be mapped while other work
            // is pending. The bank was released above or has never been used.
            (
                TileHostBuffer::Staging(IdleStagingBuffer(self.scratch.hidden_staging[bank])),
                TileHostBuffer::Staging(IdleStagingBuffer(self.scratch.rope_freqs_staging[bank])),
            )
        } else {
            (
                TileHostBuffer::QueueIdle(self.scratch.hidden),
                TileHostBuffer::QueueIdle(self.scratch.rope_freqs),
            )
        };

        self.prepare_tile_embeddings(tokens)?;
        let device = &self.device;
        let upload = |dst, values: &[f32]| match dst {
            TileHostBuffer::Staging(staging) => device.write_disjoint_staging_f32(staging, values),
            TileHostBuffer::QueueIdle(id) => device.write_buffer_f32(id, values),
        };
        let embeddings = if tokens.len() == 1 {
            &self.host_embed_scratch
        } else {
            &self.host_embed_tile_scratch
        };
        upload(hidden_dst, embeddings)?;

        if let Some(plan) = &self.rope_frequency_plan {
            let rope = self.geometry.rope;
            let rope_end = tokens.len() * rope;
            for (t, dst_slice) in self.host_rope_freqs[..rope_end]
                .chunks_exact_mut(rope)
                .enumerate()
            {
                let tok_mrope = [
                    self.mrope_positions[0] + t,
                    self.mrope_positions[1] + t,
                    self.mrope_positions[2] + t,
                    self.mrope_positions[3],
                ];
                plan.fill(tok_mrope, dst_slice)?;
            }
            upload(rope_dst, &self.host_rope_freqs[..rope_end])?;
        }

        let attention = self.prepare_tile_decode_params(tokens.len(), staged_bank)?;

        Ok(PreparedTileUpload {
            staged_bank,
            has_full_layers: self.rope_frequency_plan.is_some(),
            attention,
        })
    }

    fn prepare_tile_decode_params(
        &mut self,
        tokens_len: usize,
        staged_bank: Option<usize>,
    ) -> Result<Option<DecodeAttention>, Error> {
        self.current_tile_uses_decode_params = tokens_len == 1;
        if !self.current_tile_uses_decode_params {
            self.current_decode_params = self.scratch.decode_params;
            // Pure recurrent models carry no position-dependent push constants, so multi-token
            // speculative/MTP verification tiles (t_len = 2..=9) can safely replay cached CBs.
            // Full-attention verify kernels bake past_len/total_seq into push constants and stay uncached.
            return Ok((self.rope_frequency_plan.is_none()
                && (1..=MAX_DECODE_CB_CACHE_TOKENS).contains(&tokens_len))
            .then_some(DecodeAttention::None));
        }
        let can_flash = self.can_use_flash_gqa6();
        let params = decode_parameters(
            self.position,
            can_flash.then_some(&self.geometry),
            &self.device.capabilities().compute_limits,
        )?;
        if let Some(bank) = staged_bank {
            let buf = self.scratch.decode_params_staging[bank];
            self.device
                .write_disjoint_staging_u32(IdleStagingBuffer(buf), &params)?;
            self.current_decode_params = buf;
        } else {
            self.device
                .write_buffer_u32(self.scratch.decode_params, &params)?;
            self.current_decode_params = self.scratch.decode_params;
        }
        Ok(if self.rope_frequency_plan.is_none() {
            Some(DecodeAttention::None)
        } else if can_flash {
            Some(if params[3] == 1 {
                DecodeAttention::Direct
            } else {
                DecodeAttention::SplitK
            })
        } else {
            None
        })
    }

    fn decode_cb_cache_key(
        &self,
        prepared: &PreparedTileUpload,
        drain_at_tile_end: bool,
        output_mode: LogitOutputMode,
        tile_tokens: usize,
    ) -> Option<DecodeCbCacheKey> {
        let step = self.active_decode_step();
        let in_taper = step.map_or_else(
            || self.is_in_withdrawal_taper_window(None),
            |base| {
                (0..tile_tokens)
                    .any(|dt| self.is_in_withdrawal_taper_window(Some(base.saturating_add(dt))))
            },
        );
        resolve_decode_cb_cache_key(
            prepared.attention,
            drain_at_tile_end,
            prepared.staged_bank,
            in_taper,
            self.multi_rank_scale.is_some_and(|s| s != 0.0),
            self.is_residual_steering_active_for_step(step),
            output_mode,
            tile_tokens,
        )
    }

    fn record_chunk_layers(
        &mut self,
        range: Range<usize>,
        t_len: usize,
        total_layers: usize,
        output_mode: LogitOutputMode,
        is_final_chunk: bool,
        min_align: usize,
    ) -> Result<(), Error> {
        let need_logits = output_mode != LogitOutputMode::None;
        for layer_idx in range {
            let mode = if layer_idx + 1 == total_layers {
                if !need_logits {
                    FinalLayerMode::IngestOnly
                } else if t_len > 1 && output_mode != LogitOutputMode::AllLogits {
                    FinalLayerMode::LastTokenLogits
                } else {
                    FinalLayerMode::FullAllTokens
                }
            } else {
                FinalLayerMode::FullAllTokens
            };
            self.record_layer_tokens(layer_idx, t_len, mode, min_align)?;
        }
        if is_final_chunk && need_logits {
            self.record_final_logits(t_len, output_mode)?;
        }
        Ok(())
    }

    fn step_tile_pipelined_impl(
        &mut self,
        tokens: &[u32],
        target: TileOutputTarget<'_>,
        drain_at_tile_end: bool,
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<(), Error> {
        let t_len = tokens.len();
        if let TileOutputTarget::Logits(dst) = target {
            self.run_tile_gpu_target_into(
                tokens,
                TileOutputTarget::Logits(dst),
                drain_at_tile_end,
                check,
            )?;
            if let Err(err) = ensure_finite_f32(dst, "GPU batched graph produced non-finite logits")
            {
                dst.clear();
                self.state_consistent = false;
                self.kv_tracker.invalidate();
                return Err(err);
            }
        } else {
            self.run_tile_gpu_target_into(tokens, target, drain_at_tile_end, check)?;
        }
        self.commit_tile_position(t_len);
        Ok(())
    }

    fn commit_tile_position(&mut self, t_len: usize) {
        self.position += t_len;
        for slot in &mut self.mrope_positions[..3] {
            *slot += t_len;
        }
        self.sync_decode_step_after_advance(t_len);
    }

    fn run_tile_gpu_into(
        &mut self,
        tokens: &[u32],
        logits_out: Option<&mut Vec<f32>>,
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<(), Error> {
        let target = logits_out.map_or(TileOutputTarget::None, TileOutputTarget::Logits);
        self.run_tile_gpu_target_into(tokens, target, true, check)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Coordinates host-staged tile upload, layered TDR command chunks, fused final-token logits or GPU argmax, and optional queue drain."
    )]
    fn run_tile_gpu_target_into(
        &mut self,
        tokens: &[u32],
        target: TileOutputTarget<'_>,
        drain_at_tile_end: bool,
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.compact_logit_position = None;
        let t_len = tokens.len();
        let output_mode = target.mode();
        let need_logits = output_mode != LogitOutputMode::None;
        let total_layers = self.layers.len();
        let min_align = usize::try_from(self.device.min_storage_buffer_offset_alignment().max(1))
            .unwrap_or(256);

        let had_pending_submissions = self.device.has_pending_submissions();
        let mut mutated_gpu = false;
        let run_result = (|| -> Result<(), Error> {
            let prepared = self.prepare_tile_host_inputs(tokens)?;
            let chunks = self
                .config
                .tdr_policy
                .layer_chunk_ranges_for_tokens(total_layers, t_len)?;
            let chunk_count = chunks.len();
            let record_tile_prologue = |this: &mut Self| -> Result<(), Error> {
                if let Some(bank) = prepared.staged_bank {
                    let total_embed_u32 =
                        u32::try_from(t_len * this.geometry.embedding).map_err(|_| {
                            Error::ResourceLimit("staged embedding exceeds u32".to_owned())
                        })?;
                    this.record_copy_slice(
                        this.scratch.hidden_staging[bank],
                        0,
                        this.scratch.hidden,
                        total_embed_u32,
                        true,
                    )?;
                    if prepared.has_full_layers {
                        let total_rope_u32 =
                            u32::try_from(t_len * this.geometry.rope).map_err(|_| {
                                Error::ResourceLimit("staged rope exceeds u32".to_owned())
                            })?;
                        this.record_copy_slice(
                            this.scratch.rope_freqs_staging[bank],
                            0,
                            this.scratch.rope_freqs,
                            total_rope_u32,
                            false,
                        )?;
                    }
                    this.staging_bank_in_flight[bank] = true;
                }
                if this.transforms.inverse_embedding {
                    this.record_inverse_embedding_transform_tokens(t_len)?;
                }
                this.record_residual_projection_tokens(
                    this.scratch.hidden,
                    t_len,
                    0,
                    ResidualProjectionSite::TokenEmbd,
                )?;
                Ok(())
            };

            if t_len <= MAX_DECODE_CB_CACHE_TOKENS
                && self.is_in_withdrawal_taper_window(self.active_decode_step())
            {
                self.invalidate_decode_cb_cache();
            }
            if chunk_count == 0 {
                if need_logits || prepared.staged_bank.is_some() {
                    self.batch_recorder.clear();
                    record_tile_prologue(self)?;
                    if need_logits {
                        self.record_final_logits(t_len, output_mode)?;
                    }
                    if !self.batch_recorder.is_empty() {
                        mutated_gpu = true;
                        let submits = self.device.submit_pipelined_batches_with_max_stages(
                            &self.batch_recorder,
                            self.config.tdr_policy.max_stages_per_submit,
                            drain_at_tile_end,
                        )?;
                        self.submits_completed = self.submits_completed.saturating_add(submits);
                        if !self.device.has_pending_submissions() {
                            self.staging_bank_in_flight = [false; 2];
                        }
                    }
                }
            } else if let Some(cache_key) =
                self.decode_cb_cache_key(&prepared, drain_at_tile_end, output_mode, t_len)
            {
                let current_gen = self.device.buffer_free_generation();
                let mut cache_hit = false;
                if let Some(cached) = self.decode_cb_cache.get(&cache_key) {
                    if cached.generation == current_gen {
                        cache_hit = true;
                        if let Some(bank) = prepared.staged_bank {
                            self.staging_bank_in_flight[bank] = true;
                        }
                        for (chunk_idx, cb_chunks) in cached.layer_chunks.iter().enumerate() {
                            if chunk_idx > 0 {
                                check()?;
                            }
                            if !cb_chunks.is_empty() && !mutated_gpu {
                                self.kv_tracker.begin_write(self.position, t_len);
                                mutated_gpu = true;
                            }
                            for (cb_idx, cb_chunk) in cb_chunks.iter().enumerate() {
                                if cb_idx > 0 {
                                    check()?;
                                }
                                self.device.submit_cached_chunk(cb_chunk)?;
                                self.submits_completed = self.submits_completed.saturating_add(1);
                            }
                        }
                        if !self.device.has_pending_submissions() {
                            self.staging_bank_in_flight = [false; 2];
                        }
                    } else {
                        self.invalidate_decode_cb_cache();
                    }
                }
                if !cache_hit {
                    // An unstaged decode has drained earlier work. Release the
                    // old program before allocating any replacement commands.
                    if let Some(old) =
                        take_superseded_compact_program(&mut self.decode_cb_cache, cache_key)
                    {
                        for chunks in old.layer_chunks {
                            self.device.free_cached_chunks(chunks);
                        }
                    }
                    let mut recorded_layers: Vec<Vec<CachedComputeChunk>> =
                        Vec::with_capacity(chunk_count);
                    let mut all_cacheable = true;
                    let miss_res = (|| -> Result<(), Error> {
                        for (chunk_idx, range) in chunks.enumerate() {
                            if chunk_idx > 0 {
                                check()?;
                            }
                            self.batch_recorder.clear();
                            if chunk_idx == 0 {
                                record_tile_prologue(self)?;
                            }
                            let is_final_chunk = chunk_idx + 1 == chunk_count;
                            self.record_chunk_layers(
                                range,
                                t_len,
                                total_layers,
                                output_mode,
                                is_final_chunk,
                                min_align,
                            )?;
                            if !self.batch_recorder.is_empty() {
                                if !mutated_gpu {
                                    self.kv_tracker.begin_write(self.position, t_len);
                                    mutated_gpu = true;
                                }
                                if all_cacheable
                                    && let Some(cb_chunks) =
                                        self.device.submit_and_record_cached_batches(
                                            &self.batch_recorder,
                                            self.config.tdr_policy.max_stages_per_submit,
                                            is_final_chunk,
                                            check,
                                        )?
                                {
                                    let added = cb_chunks.len();
                                    recorded_layers.push(cb_chunks);
                                    self.submits_completed = self
                                        .submits_completed
                                        .saturating_add(u64::try_from(added).unwrap_or(u64::MAX));
                                    if !self.device.has_pending_submissions() {
                                        self.staging_bank_in_flight = [false; 2];
                                    }
                                    continue;
                                }
                                if all_cacheable {
                                    all_cacheable = false;
                                    for stale_chunks in std::mem::take(&mut recorded_layers) {
                                        self.device.free_cached_chunks(stale_chunks);
                                    }
                                }
                                let fence_this_chunk = drain_at_tile_end && is_final_chunk;
                                let submits =
                                    self.device.submit_pipelined_batches_with_max_stages(
                                        &self.batch_recorder,
                                        self.config.tdr_policy.max_stages_per_submit,
                                        fence_this_chunk,
                                    )?;
                                self.submits_completed =
                                    self.submits_completed.saturating_add(submits);
                                if !self.device.has_pending_submissions() {
                                    self.staging_bank_in_flight = [false; 2];
                                }
                            } else if all_cacheable {
                                recorded_layers.push(Vec::new());
                            }
                        }
                        Ok(())
                    })();
                    if let Err(err) = miss_res {
                        for stale_chunks in recorded_layers {
                            self.device.free_cached_chunks(stale_chunks);
                        }
                        return Err(err);
                    }
                    if all_cacheable {
                        self.decode_cb_cache.insert(
                            cache_key,
                            CachedDecodeProgram {
                                generation: self.device.buffer_free_generation(),
                                layer_chunks: recorded_layers,
                            },
                        );
                    }
                }
            } else {
                for (chunk_idx, range) in chunks.enumerate() {
                    if chunk_idx > 0 {
                        check()?;
                    }
                    self.batch_recorder.clear();
                    if chunk_idx == 0 {
                        record_tile_prologue(self)?;
                    }
                    let is_final_chunk = chunk_idx + 1 == chunk_count;
                    self.record_chunk_layers(
                        range,
                        t_len,
                        total_layers,
                        output_mode,
                        is_final_chunk,
                        min_align,
                    )?;
                    if !self.batch_recorder.is_empty() {
                        if !mutated_gpu {
                            self.kv_tracker.begin_write(self.position, t_len);
                            mutated_gpu = true;
                        }
                        let fence_this_chunk = drain_at_tile_end && is_final_chunk;
                        let submits = self.device.submit_pipelined_batches_with_max_stages(
                            &self.batch_recorder,
                            self.config.tdr_policy.max_stages_per_submit,
                            fence_this_chunk,
                        )?;
                        self.submits_completed = self.submits_completed.saturating_add(submits);
                        if !self.device.has_pending_submissions() {
                            self.staging_bank_in_flight = [false; 2];
                        }
                    }
                }
            }
            if drain_at_tile_end || need_logits {
                self.device.finish_pipelined_session()?;
                self.staging_bank_in_flight = [false; 2];
            }

            match target {
                TileOutputTarget::None => {}
                TileOutputTarget::Logits(dst) => {
                    self.device.read_buffer_f32_into(
                        self.scratch.logits,
                        self.geometry.vocabulary,
                        dst,
                    )?;
                }
                TileOutputTarget::AllLogits(rows) => {
                    self.device.read_buffer_f32_rows_into(
                        self.scratch.logits,
                        self.geometry.vocabulary,
                        rows,
                    )?;
                    for row in rows {
                        ensure_finite_f32(row, "GPU verifier produced non-finite logits")?;
                    }
                    check()?;
                }
                TileOutputTarget::Argmax(out_tok) => {
                    let mut raw = [0_u8; 12];
                    self.device
                        .read_buffer_bytes(self.scratch.argmax_out, &mut raw)?;
                    let max_bits = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                    let best_idx = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
                    let non_finite_flag = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
                    if non_finite_flag != 0
                        || !f32::from_bits(max_bits).is_finite()
                        || !usize::try_from(best_idx)
                            .is_ok_and(|idx| idx < self.geometry.vocabulary)
                    {
                        return Err(Error::InvalidInput(
                            "GPU batched graph produced non-finite logits".to_owned(),
                        ));
                    }
                    *out_tok = (best_idx, f32::from_bits(max_bits));
                }
                TileOutputTarget::TopK(out) => {
                    self.read_compact_vocab(out)?;
                    check()?;
                }
            }
            Ok(())
        })();

        if run_result.is_err() {
            self.device.abort_pipelined_session();
            self.staging_bank_in_flight = [false; 2];
            if pipelined_error_requires_invalidation(mutated_gpu, had_pending_submissions) {
                self.state_consistent = false;
                self.kv_tracker.invalidate();
            }
            return run_result;
        }

        Ok(())
    }

    fn record_residual_projection_tokens(
        &mut self,
        buffer: BufferId,
        tokens: usize,
        layer_idx: usize,
        site: ResidualProjectionSite,
    ) -> Result<(), Error> {
        self.record_residual_projection_tokens_with_step_offset(buffer, tokens, 0, layer_idx, site)
    }

    fn record_residual_projection_tokens_with_step_offset(
        &mut self,
        buffer: BufferId,
        tokens: usize,
        row_step_offset: usize,
        layer_idx: usize,
        site: ResidualProjectionSite,
    ) -> Result<(), Error> {
        if tokens == 0 {
            return Ok(());
        }
        let Some(config) = self.residual_config else {
            return Ok(());
        };
        let active = match site {
            ResidualProjectionSite::TokenEmbd => config.applies_to_embedding(),
            ResidualProjectionSite::AttnOutput
            | ResidualProjectionSite::SsmOut
            | ResidualProjectionSite::FfnDown => config.applies_to_layer(layer_idx, site),
        };
        if !active {
            return Ok(());
        }
        let dim_u32 = u32::try_from(self.geometry.embedding)
            .map_err(|_| Error::ResourceLimit("embedding exceeds u32".to_owned()))?;
        if let Some(v2) = &self.residual_v2 {
            let Some(entry) = v2.entries_by_layer.get(layer_idx).and_then(Option::as_ref) else {
                return Ok(());
            };
            if !entry.sites.includes(site) {
                return Ok(());
            }
            let base_step = self.active_decode_step().map(|s| s + row_step_offset);
            let active_rows = if v2.withdrawal_tokens > 0 {
                base_step.map_or(tokens, |step| {
                    let limit = usize::try_from(v2.withdrawal_tokens).unwrap_or(usize::MAX);
                    if step >= limit {
                        0
                    } else {
                        (limit - step).min(tokens)
                    }
                })
            } else {
                tokens
            };
            if active_rows == 0 {
                return Ok(());
            }
            let withdrawal_factor = 1.0_f32;
            let effective_alpha = config.alpha * withdrawal_factor;
            if effective_alpha == 0.0 {
                return Ok(());
            }
            let active_rows_u32 = u32::try_from(active_rows).map_err(|_| {
                Error::ResourceLimit("residual projection token count exceeds u32".to_owned())
            })?;
            let flags = u32::from(entry.rectified_half_space)
                | (u32::from(config.norm_preserving) << 1)
                | (u32::from(entry.has_cast_gate) << 2);
            let cast_span = entry.cast_span.unwrap_or(v2.dummy_cast_span);
            self.batch_recorder.push_barrier(
                self.pipelines.residual_steer_v2,
                &[BufferSpan::whole(buffer), entry.basis_span, cast_span],
                &[
                    dim_u32,
                    entry.rank,
                    flags,
                    entry.cast_threshold_bits,
                    effective_alpha.to_bits(),
                    entry.alphas[0].to_bits(),
                    entry.alphas[1].to_bits(),
                    entry.alphas[2].to_bits(),
                    entry.alphas[3].to_bits(),
                    entry.threshold_bits[0],
                    entry.threshold_bits[1],
                    entry.threshold_bits[2],
                    entry.threshold_bits[3],
                ],
                checked_grid(&self.device, [1, active_rows_u32, 1])?,
            );
            return Ok(());
        }

        let (Some(dir_span), Some(d_norm_sq_bits)) =
            (self.residual_direction_span, self.residual_d_norm_sq_bits)
        else {
            return Err(Error::InvalidInput(
                "residual projection configured without an uploaded direction vector".to_owned(),
            ));
        };
        let tokens_u32 = u32::try_from(tokens).map_err(|_| {
            Error::ResourceLimit("residual projection token count exceeds u32".to_owned())
        })?;
        let threshold_enabled = u32::from(config.threshold.is_some());
        let threshold_bits = config.threshold.unwrap_or(0.0_f32).to_bits();
        self.batch_recorder.push_barrier(
            self.pipelines.residual_project,
            &[BufferSpan::whole(buffer), dir_span],
            &[
                dim_u32,
                config.alpha.to_bits(),
                u32::from(config.norm_preserving),
                d_norm_sq_bits,
                threshold_bits,
                threshold_enabled,
            ],
            checked_grid(&self.device, [1, tokens_u32, 1])?,
        );
        Ok(())
    }

    fn record_inverse_embedding_transform_tokens(&mut self, tokens: usize) -> Result<(), Error> {
        let len = self.geometry.embedding;
        let len_u32 = u32::try_from(len)
            .map_err(|_| Error::ResourceLimit("embedding length exceeds u32".to_owned()))?;
        let tokens_u32 = u32::try_from(tokens)
            .map_err(|_| Error::ResourceLimit("token count exceeds u32".to_owned()))?;
        let total_len_u32 = u32::try_from(tokens * len)
            .map_err(|_| Error::ResourceLimit("batched embedding length exceeds u32".to_owned()))?;

        if self.transforms.block >= 2 && len.is_multiple_of(self.transforms.block) {
            let block_u32 = u32::try_from(self.transforms.block)
                .map_err(|_| Error::InvalidInput("Hadamard block exceeds u32".to_owned()))?;
            let blk_cnt = u32::try_from(len / self.transforms.block)
                .map_err(|_| Error::ResourceLimit("Hadamard grid exceeds u32".to_owned()))?;
            let norm_bits = hadamard_norm_bits(block_u32);
            if tokens == 1 {
                self.batch_recorder.push_barrier(
                    self.pipelines.proj.hadamard,
                    &[
                        BufferSpan::whole(self.scratch.hidden),
                        BufferSpan::whole(self.scratch.transformed),
                    ],
                    &[block_u32, norm_bits],
                    checked_grid(&self.device, [blk_cnt, 1, 1])?,
                );
            } else {
                self.batch_recorder.push_barrier(
                    self.pipelines.hadamard_batched,
                    &[
                        BufferSpan::whole(self.scratch.hidden),
                        BufferSpan::whole(self.scratch.transformed),
                    ],
                    &[block_u32, norm_bits, blk_cnt, tokens_u32],
                    checked_grid(&self.device, [blk_cnt, tokens_u32, 1])?,
                );
            }
            if let Some(&sign_buf) = self.transforms.sign_buffers.get(&len) {
                self.record_mul_sign_tokens(
                    self.scratch.transformed,
                    sign_buf,
                    self.scratch.hidden,
                    len_u32,
                    tokens_u32,
                )?;
            } else {
                let copy_grid =
                    checked_grid(&self.device, [total_len_u32.div_ceil(WORKGROUP_X), 1, 1])?;
                self.batch_recorder.push_barrier(
                    self.pipelines.copy_slice,
                    &[
                        BufferSpan::whole(self.scratch.transformed),
                        BufferSpan::whole(self.scratch.hidden),
                    ],
                    &[0, total_len_u32],
                    copy_grid,
                );
            }
        } else if let Some(&sign_buf) = self.transforms.sign_buffers.get(&len) {
            self.record_mul_sign_tokens(
                self.scratch.hidden,
                sign_buf,
                self.scratch.transformed,
                len_u32,
                tokens_u32,
            )?;
            let copy_grid =
                checked_grid(&self.device, [total_len_u32.div_ceil(WORKGROUP_X), 1, 1])?;
            self.batch_recorder.push_barrier(
                self.pipelines.copy_slice,
                &[
                    BufferSpan::whole(self.scratch.transformed),
                    BufferSpan::whole(self.scratch.hidden),
                ],
                &[0, total_len_u32],
                copy_grid,
            );
        }
        Ok(())
    }

    fn record_mul_sign_tokens(
        &mut self,
        in_buf: BufferId,
        sign_buf: BufferId,
        out_buf: BufferId,
        len_u32: u32,
        tokens_u32: u32,
    ) -> Result<(), Error> {
        self.record_mul_sign_tokens_with_barrier(
            in_buf, sign_buf, out_buf, len_u32, tokens_u32, true,
        )
    }

    fn record_mul_sign_tokens_with_barrier(
        &mut self,
        in_buf: BufferId,
        sign_buf: BufferId,
        out_buf: BufferId,
        len_u32: u32,
        tokens_u32: u32,
        barrier: bool,
    ) -> Result<(), Error> {
        if tokens_u32 == 1 {
            let elem_grid = checked_grid(&self.device, [len_u32.div_ceil(WORKGROUP_X), 1, 1])?;
            self.batch_recorder.push(
                self.pipelines.mul_f32_elemwise,
                &[
                    BufferSpan::whole(in_buf),
                    BufferSpan::whole(sign_buf),
                    BufferSpan::whole(out_buf),
                ],
                &[len_u32],
                elem_grid,
                barrier,
            );
        } else {
            let elem_grid =
                checked_grid(&self.device, [len_u32.div_ceil(WORKGROUP_X), tokens_u32, 1])?;
            self.batch_recorder.push(
                self.pipelines.mul_f32_elemwise_batched,
                &[
                    BufferSpan::whole(in_buf),
                    BufferSpan::whole(sign_buf),
                    BufferSpan::whole(out_buf),
                ],
                &[len_u32, tokens_u32],
                elem_grid,
                barrier,
            );
        }
        Ok(())
    }

    fn record_copy_slice(
        &mut self,
        src: BufferId,
        src_offset: u32,
        dst: BufferId,
        len: u32,
        barrier: bool,
    ) -> Result<(), Error> {
        if src == dst || len == 0 {
            return Err(Error::InvalidInput(
                "graph copy requires distinct buffers and a nonempty range".to_owned(),
            ));
        }
        let src_end = src_offset
            .checked_add(len)
            .ok_or_else(|| Error::InvalidInput("graph copy source index exceeds u32".to_owned()))?;
        // Bind from offset zero for Vulkan alignment. The shader advances to
        // `src_offset`, so both bindings end at the last word that it can access.
        let src_span = BufferSpan::whole(src).subspan(0, u64::from(src_end) * 4)?;
        let dst_span = BufferSpan::whole(dst).subspan(0, u64::from(len) * 4)?;
        let grid = checked_grid(&self.device, [len.div_ceil(WORKGROUP_X), 1, 1])?;
        self.batch_recorder.push(
            self.pipelines.copy_slice,
            &[src_span, dst_span],
            &[src_offset, len],
            grid,
            barrier,
        );
        Ok(())
    }

    fn record_last_token_recurrent_slice(
        &mut self,
        tokens: usize,
        gdn_out_buf: BufferId,
        val_width: usize,
    ) -> Result<(), Error> {
        let embed = self.geometry.embedding;
        let last = tokens - 1;
        let last_embed_off = u32::try_from(last * embed).map_err(|_| {
            Error::ResourceLimit("last token embedding offset exceeds u32".to_owned())
        })?;
        let embed_u32 = u32::try_from(embed)
            .map_err(|_| Error::ResourceLimit("embedding exceeds u32".to_owned()))?;
        let last_val_off = u32::try_from(last * val_width)
            .map_err(|_| Error::ResourceLimit("last token value offset exceeds u32".to_owned()))?;
        let val_u32 = u32::try_from(val_width)
            .map_err(|_| Error::ResourceLimit("val_width exceeds u32".to_owned()))?;

        // `proj_a`, `proj_c`, `proj_d` are unused after GDN scan and disjoint from `gdn_out_buf` (`proj_e`).
        self.record_copy_slice(
            self.scratch.norm,
            last_embed_off,
            self.scratch.proj_a,
            embed_u32,
            true,
        )?;
        self.record_copy_slice(
            self.scratch.hidden,
            last_embed_off,
            self.scratch.proj_c,
            embed_u32,
            false,
        )?;
        self.record_copy_slice(
            gdn_out_buf,
            last_val_off,
            self.scratch.proj_d,
            val_u32,
            false,
        )?;

        self.record_copy_slice(self.scratch.proj_a, 0, self.scratch.norm, embed_u32, true)?;
        self.record_copy_slice(
            self.scratch.proj_c,
            0,
            self.scratch.hidden,
            embed_u32,
            false,
        )?;
        self.record_copy_slice(self.scratch.proj_d, 0, gdn_out_buf, val_u32, false)
    }

    fn record_last_token_full_slice(&mut self, tokens: usize) -> Result<(), Error> {
        let embed = self.geometry.embedding;
        let rope = self.geometry.rope;
        let last = tokens - 1;
        let last_embed_off = u32::try_from(last * embed).map_err(|_| {
            Error::ResourceLimit("last token embedding offset exceeds u32".to_owned())
        })?;
        let embed_u32 = u32::try_from(embed)
            .map_err(|_| Error::ResourceLimit("embedding exceeds u32".to_owned()))?;
        let last_rope_off = u32::try_from(last * rope)
            .map_err(|_| Error::ResourceLimit("last token rope offset exceeds u32".to_owned()))?;
        let rope_u32 =
            u32::try_from(rope).map_err(|_| Error::ResourceLimit("rope exceeds u32".to_owned()))?;

        // `proj_b`, `proj_c`, `proj_e` are dead after K/V append and before Q-only evaluation.
        self.record_copy_slice(
            self.scratch.norm,
            last_embed_off,
            self.scratch.proj_b,
            embed_u32,
            true,
        )?;
        self.record_copy_slice(
            self.scratch.hidden,
            last_embed_off,
            self.scratch.proj_c,
            embed_u32,
            false,
        )?;
        self.record_copy_slice(
            self.scratch.rope_freqs,
            last_rope_off,
            self.scratch.proj_e,
            rope_u32,
            false,
        )?;

        self.record_copy_slice(self.scratch.proj_b, 0, self.scratch.norm, embed_u32, true)?;
        self.record_copy_slice(
            self.scratch.proj_c,
            0,
            self.scratch.hidden,
            embed_u32,
            false,
        )?;
        self.record_copy_slice(
            self.scratch.proj_e,
            0,
            self.scratch.rope_freqs,
            rope_u32,
            false,
        )
    }

    fn prepare_layer_attention_norm(
        &mut self,
        layer_idx: usize,
        attn_norm_w: BufferId,
        tokens: usize,
        mode: FinalLayerMode,
        eps_bits: u32,
    ) -> Result<Option<PreQuantizedBasis>, Error> {
        let tokens_u32 = u32::try_from(tokens)
            .map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
        if layer_idx == 0 {
            self.push_rms_norm_barrier(
                BufferSpan::whole(self.scratch.hidden),
                BufferSpan::whole(attn_norm_w),
                BufferSpan::whole(self.scratch.norm),
                self.geometry.embedding,
                tokens_u32,
                eps_bits,
            )?;
            return Ok(None);
        }
        let prequantized = match &self.layers[layer_idx].attention {
            GpuLayerAttention::Recurrent {
                qkv,
                gate,
                beta,
                alpha,
                ..
            } => {
                let targets_all = [
                    (*qkv, self.scratch.proj_a),
                    (*gate, self.scratch.proj_b),
                    (*beta, self.scratch.proj_c),
                    (*alpha, self.scratch.proj_d),
                ];
                let targets_slice = if mode == FinalLayerMode::FullAllTokens {
                    &targets_all[..]
                } else {
                    &[targets_all[0], targets_all[2], targets_all[3]][..]
                };
                self.try_push_fused_add_rms_norm_hadamard1024(
                    attn_norm_w,
                    targets_slice,
                    true,
                    tokens,
                    eps_bits,
                    true,
                )?
            }
            GpuLayerAttention::Full {
                query, key, value, ..
            } => {
                let targets_all = [
                    (*query, self.scratch.proj_a),
                    (*key, self.scratch.proj_b),
                    (*value, self.scratch.proj_c),
                ];
                let allow_skip = mode == FinalLayerMode::FullAllTokens;
                let targets_slice = if allow_skip {
                    &targets_all[..]
                } else {
                    &targets_all[1..]
                };
                self.try_push_fused_add_rms_norm_hadamard1024(
                    attn_norm_w,
                    targets_slice,
                    allow_skip,
                    tokens,
                    eps_bits,
                    true,
                )?
            }
        };
        if prequantized.is_none() {
            self.push_add_rms_norm_barrier(
                BufferSpan::whole(self.scratch.hidden),
                BufferSpan::whole(self.scratch.delta),
                BufferSpan::whole(attn_norm_w),
                BufferSpan::whole(self.scratch.norm),
                self.geometry.embedding,
                tokens_u32,
                eps_bits,
            )?;
        }
        Ok(prequantized)
    }

    fn record_layer_tokens(
        &mut self,
        layer_idx: usize,
        tokens: usize,
        mode: FinalLayerMode,
        min_align: usize,
    ) -> Result<(), Error> {
        let eps_bits = self.geometry.epsilon.to_bits();
        let attn_norm_w = self.layers[layer_idx].attn_norm_w;
        let post_norm_w = self.layers[layer_idx].post_norm_w;

        let is_recurrent = matches!(
            self.layers[layer_idx].attention,
            GpuLayerAttention::Recurrent { .. }
        );
        let attn_prequantized =
            self.prepare_layer_attention_norm(layer_idx, attn_norm_w, tokens, mode, eps_bits)?;

        if is_recurrent {
            self.record_recurrent_attention_tokens(
                layer_idx,
                tokens,
                mode,
                min_align,
                attn_prequantized,
            )?;
        } else {
            self.record_full_attention_tokens(
                layer_idx,
                tokens,
                mode,
                min_align,
                attn_prequantized,
            )?;
        }

        if mode == FinalLayerMode::IngestOnly {
            return Ok(());
        }

        let (post_tokens, row_step_offset) = if mode == FinalLayerMode::LastTokenLogits {
            (1, tokens.saturating_sub(1))
        } else {
            (tokens, 0)
        };
        let attn_site = if is_recurrent {
            ResidualProjectionSite::SsmOut
        } else {
            ResidualProjectionSite::AttnOutput
        };
        self.record_residual_projection_tokens_with_step_offset(
            self.scratch.delta,
            post_tokens,
            row_step_offset,
            layer_idx,
            attn_site,
        )?;
        let post_tokens_u32 = u32::try_from(post_tokens)
            .map_err(|_| Error::ResourceLimit("post_tokens exceed u32".to_owned()))?;
        let ffn_targets = [
            (self.layers[layer_idx].ffn_gate, self.scratch.proj_a),
            (self.layers[layer_idx].ffn_up, self.scratch.proj_b),
        ];
        let ffn_uses_fused = self.can_use_fused_ffn_for(
            self.layers[layer_idx].ffn_gate,
            self.layers[layer_idx].ffn_up,
            post_tokens,
        );
        let ffn_prequantized = self.try_push_fused_add_rms_norm_hadamard1024(
            post_norm_w,
            &ffn_targets,
            true,
            post_tokens,
            eps_bits,
            !ffn_uses_fused,
        )?;
        if ffn_prequantized.is_none() {
            self.push_add_rms_norm_barrier(
                BufferSpan::whole(self.scratch.hidden),
                BufferSpan::whole(self.scratch.delta),
                BufferSpan::whole(post_norm_w),
                BufferSpan::whole(self.scratch.norm),
                self.geometry.embedding,
                post_tokens_u32,
                eps_bits,
            )?;
        }

        self.record_ffn_tokens_with_step_offset(
            layer_idx,
            post_tokens,
            row_step_offset,
            ffn_prequantized,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Encodes GPU-resident GDN recurrent layer stages preserving exact Qwen35 conv1d+SiLU, ClampedL2, decay/beta, delta-rule, and gated norm sequence for single, batched, and final-token-logits tiles."
    )]
    fn record_recurrent_attention_tokens(
        &mut self,
        layer_idx: usize,
        tokens: usize,
        mode: FinalLayerMode,
        min_align: usize,
        prequantized: Option<PreQuantizedBasis>,
    ) -> Result<(), Error> {
        let (
            qkv,
            gate,
            beta,
            alpha,
            convolution_w,
            time_bias,
            ssm_a,
            norm_w,
            output_w,
            conv_state,
            conv_state_elems,
            matrix_state,
        ) = match &self.layers[layer_idx].attention {
            GpuLayerAttention::Recurrent {
                qkv,
                gate,
                beta,
                alpha,
                convolution_w,
                time_bias,
                ssm_a,
                norm_w,
                output,
                conv_state,
                conv_state_elems,
                matrix_state,
                ..
            } => (
                *qkv,
                *gate,
                *beta,
                *alpha,
                *convolution_w,
                *time_bias,
                *ssm_a,
                *norm_w,
                *output,
                *conv_state,
                *conv_state_elems,
                *matrix_state,
            ),
            GpuLayerAttention::Full { .. } => {
                return Err(Error::InvalidInput("expected recurrent layer".to_owned()));
            }
        };

        let proj_qkv_buf = self.scratch.proj_a;
        let proj_gate_buf = self.scratch.proj_b;
        let proj_beta_buf = self.scratch.proj_c;
        let proj_alpha_buf = self.scratch.proj_d;

        if mode == FinalLayerMode::FullAllTokens {
            self.record_projection_group_tokens_with_prequantized(
                self.scratch.norm,
                &[
                    (qkv, proj_qkv_buf),
                    (gate, proj_gate_buf),
                    (beta, proj_beta_buf),
                    (alpha, proj_alpha_buf),
                ],
                tokens,
                prequantized,
            )?;
        } else {
            self.record_projection_group_tokens_with_prequantized(
                self.scratch.norm,
                &[
                    (qkv, proj_qkv_buf),
                    (beta, proj_beta_buf),
                    (alpha, proj_alpha_buf),
                ],
                tokens,
                prequantized,
            )?;
        }

        let channels = self.geometry.convolution_width();
        let channels_u32 = u32::try_from(channels)
            .map_err(|_| Error::ResourceLimit("conv channels exceed u32".to_owned()))?;
        let kernel_u32 = u32::try_from(self.geometry.convolution)
            .map_err(|_| Error::ResourceLimit("conv kernel exceeds u32".to_owned()))?;
        let key_width = self.geometry.key_width();
        let val_width = self.geometry.value_width();
        let v_heads_u32 = u32::try_from(self.geometry.ssm_values)
            .map_err(|_| Error::ResourceLimit("ssm_values exceeds u32".to_owned()))?;
        let k_heads_u32 = u32::try_from(self.geometry.ssm_keys)
            .map_err(|_| Error::ResourceLimit("ssm_keys exceeds u32".to_owned()))?;
        let ssm_head_u32 = u32::try_from(self.geometry.ssm_head)
            .map_err(|_| Error::ResourceLimit("ssm_head exceeds u32".to_owned()))?;
        let qk_heads_u32 = u32::try_from((2 * key_width) / self.geometry.ssm_head)
            .map_err(|_| Error::ResourceLimit("qk_heads exceeds u32".to_owned()))?;
        let tokens_u32 = u32::try_from(tokens)
            .map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
        let dim_f32 = u16::try_from(self.geometry.ssm_head).map_or(1.0_f32, f32::from);
        let gdn_scale_bits = (1.0_f32 / dim_f32.sqrt()).to_bits();

        let active_conv_state = if conv_state_elems > 0 {
            conv_state
        } else {
            self.scratch.dummy_state
        };

        let gdn_out_buf = if self.geometry.convolution <= 8 && self.geometry.ssm_head <= 256 {
            let batched_out_buf = self.scratch.proj_e;
            let fuse_conv_l2 = can_fuse_conv1d_silu_l2_norm_k4_d128(&self.geometry);
            let fused_gates = self.pipelines.conv1d_gdn_gates.filter(|_| fuse_conv_l2);
            let gate_bindings = [
                BufferSpan::whole(proj_alpha_buf),
                BufferSpan::whole(proj_beta_buf),
                BufferSpan::whole(time_bias),
                BufferSpan::whole(ssm_a),
            ];

            if fuse_conv_l2 {
                let fused_conv_grid = checked_grid(&self.device, [channels_u32 / 128, 1, 1])?;
                let [alpha, beta, time_bias, ssm_a] = gate_bindings;
                let bindings = [
                    BufferSpan::whole(proj_qkv_buf),
                    BufferSpan::whole(active_conv_state),
                    BufferSpan::whole(convolution_w),
                    alpha,
                    beta,
                    time_bias,
                    ssm_a,
                ];
                let (pipeline, bindings) = if let Some(pipeline) = fused_gates {
                    (pipeline, bindings.as_slice())
                } else {
                    (
                        self.pipelines.conv1d_silu_l2_norm_batched_inplace_k4_d128,
                        &bindings[..3],
                    )
                };
                self.batch_recorder.push_barrier(
                    pipeline,
                    bindings,
                    &[
                        channels_u32,
                        tokens_u32,
                        qk_heads_u32,
                        self.geometry.epsilon.to_bits(),
                    ],
                    fused_conv_grid,
                );
            } else {
                let conv_grid =
                    checked_grid(&self.device, [channels_u32.div_ceil(WORKGROUP_X), 1, 1])?;
                if self.geometry.convolution == 4 {
                    self.batch_recorder.push_barrier(
                        self.pipelines.conv1d_silu_batched_inplace_k4,
                        &[
                            BufferSpan::whole(proj_qkv_buf),
                            BufferSpan::whole(active_conv_state),
                            BufferSpan::whole(convolution_w),
                        ],
                        &[channels_u32, tokens_u32],
                        conv_grid,
                    );
                } else {
                    self.batch_recorder.push_barrier(
                        self.pipelines.conv1d_silu_batched_inplace,
                        &[
                            BufferSpan::whole(proj_qkv_buf),
                            BufferSpan::whole(active_conv_state),
                            BufferSpan::whole(convolution_w),
                        ],
                        &[channels_u32, kernel_u32, tokens_u32],
                        conv_grid,
                    );
                }
            }
            if fused_gates.is_none() {
                let gates_grid = checked_grid(
                    &self.device,
                    [v_heads_u32.div_ceil(WORKGROUP_X), tokens_u32, 1],
                )?;
                self.batch_recorder.push_concurrent(
                    self.pipelines.gdn_gates_batched,
                    &gate_bindings,
                    &[v_heads_u32, tokens_u32],
                    gates_grid,
                );
            }
            if !fuse_conv_l2 {
                let l2_grid = checked_grid(&self.device, [1, qk_heads_u32, tokens_u32])?;
                self.batch_recorder.push_barrier(
                    self.pipelines.l2_norm_batched_strided,
                    &[BufferSpan::whole(proj_qkv_buf)],
                    &[
                        qk_heads_u32,
                        ssm_head_u32,
                        self.geometry.epsilon.to_bits(),
                        channels_u32,
                        tokens_u32,
                    ],
                    l2_grid,
                );
            }
            if self.geometry.ssm_head >= 128 && self.geometry.ssm_head.is_multiple_of(4) {
                let (gdn_grid, gdn_step_pipe, gdn_scan_pipe) = if self.geometry.ssm_head == 128 {
                    (
                        checked_grid(&self.device, [ssm_head_u32 / 4, v_heads_u32, 1])?,
                        self.pipelines.gdn_step_4row_d128_vec4,
                        self.pipelines.gdn_scan_batched_4row_d128_vec4,
                    )
                } else {
                    (
                        checked_grid(&self.device, [ssm_head_u32.div_ceil(2), v_heads_u32, 1])?,
                        self.pipelines.gdn_step_2row_vec4,
                        self.pipelines.gdn_scan_batched_2row_vec4,
                    )
                };
                if tokens == 1 {
                    self.batch_recorder.push_barrier(
                        gdn_step_pipe,
                        &[
                            BufferSpan::whole(matrix_state),
                            BufferSpan::whole(proj_qkv_buf),
                            BufferSpan::whole(proj_alpha_buf),
                            BufferSpan::whole(proj_beta_buf),
                            BufferSpan::whole(batched_out_buf),
                        ],
                        &[v_heads_u32, k_heads_u32, ssm_head_u32, gdn_scale_bits],
                        gdn_grid,
                    );
                } else {
                    let scan_pipe = if self.config.use_chunkwise_gdn_prefill
                        && self.geometry.ssm_head == 128
                        && let Some(wy_pipe) = self.pipelines.gdn_wy_chunk_d128
                    {
                        wy_pipe
                    } else {
                        gdn_scan_pipe
                    };
                    self.batch_recorder.push_barrier(
                        scan_pipe,
                        &[
                            BufferSpan::whole(matrix_state),
                            BufferSpan::whole(proj_qkv_buf),
                            BufferSpan::whole(proj_alpha_buf),
                            BufferSpan::whole(proj_beta_buf),
                            BufferSpan::whole(batched_out_buf),
                        ],
                        &[
                            v_heads_u32,
                            k_heads_u32,
                            ssm_head_u32,
                            gdn_scale_bits,
                            tokens_u32,
                        ],
                        gdn_grid,
                    );
                }
            } else {
                let gdn_grid = checked_grid(&self.device, [ssm_head_u32, v_heads_u32, 1])?;
                self.batch_recorder.push_barrier(
                    self.pipelines.gdn_scan_batched,
                    &[
                        BufferSpan::whole(matrix_state),
                        BufferSpan::whole(proj_qkv_buf),
                        BufferSpan::whole(proj_alpha_buf),
                        BufferSpan::whole(proj_beta_buf),
                        BufferSpan::whole(batched_out_buf),
                    ],
                    &[
                        v_heads_u32,
                        k_heads_u32,
                        ssm_head_u32,
                        gdn_scale_bits,
                        tokens_u32,
                    ],
                    gdn_grid,
                );
            }
            batched_out_buf
        } else if tokens == 1 {
            let conv_out_buf = self.scratch.proj_e;
            self.batch_recorder.push_barrier(
                self.pipelines.conv1d_silu,
                &[
                    BufferSpan::whole(proj_qkv_buf),
                    BufferSpan::whole(active_conv_state),
                    BufferSpan::whole(convolution_w),
                    BufferSpan::whole(conv_out_buf),
                ],
                &[channels_u32, kernel_u32],
                checked_grid(&self.device, [channels_u32.div_ceil(WORKGROUP_X), 1, 1])?,
            );
            self.batch_recorder.push_concurrent(
                self.pipelines.gdn_gates,
                &[
                    BufferSpan::whole(proj_alpha_buf),
                    BufferSpan::whole(proj_beta_buf),
                    BufferSpan::whole(time_bias),
                    BufferSpan::whole(ssm_a),
                ],
                &[v_heads_u32],
                checked_grid(&self.device, [v_heads_u32.div_ceil(WORKGROUP_X), 1, 1])?,
            );
            self.batch_recorder.push_barrier(
                self.pipelines.l2_norm,
                &[BufferSpan::whole(conv_out_buf)],
                &[qk_heads_u32, ssm_head_u32, self.geometry.epsilon.to_bits()],
                checked_grid(&self.device, [1, qk_heads_u32, 1])?,
            );

            let (q_span, k_span, v_span) =
                self.resolve_gdn_qkv_spans(conv_out_buf, key_width, val_width, min_align)?;
            let out_buf = proj_qkv_buf;
            self.batch_recorder.push_barrier(
                self.pipelines.gdn_step,
                &[
                    BufferSpan::whole(matrix_state),
                    q_span,
                    k_span,
                    v_span,
                    BufferSpan::whole(proj_alpha_buf),
                    BufferSpan::whole(proj_beta_buf),
                    BufferSpan::whole(out_buf),
                ],
                &[v_heads_u32, k_heads_u32, ssm_head_u32, gdn_scale_bits],
                checked_grid(&self.device, [ssm_head_u32, v_heads_u32, 1])?,
            );
            out_buf
        } else {
            // `perm_tmp` holds single-token [q, k, v] during the serial recurrence while `proj_e` accumulates `[T, val_width]`.
            let conv_tmp_buf = self.scratch.perm_tmp;
            let batched_out_buf = self.scratch.proj_e;
            let conv_grid = checked_grid(&self.device, [channels_u32.div_ceil(WORKGROUP_X), 1, 1])?;
            let l2_grid = checked_grid(&self.device, [1, qk_heads_u32, 1])?;
            let gdn_grid = checked_grid(&self.device, [ssm_head_u32, v_heads_u32, 1])?;

            for t in 0..tokens {
                let qkv_off = u32::try_from(t * channels)
                    .map_err(|_| Error::ResourceLimit("GDN qkv offset exceeds u32".to_owned()))?;
                let tok_u32 = u32::try_from(t)
                    .map_err(|_| Error::ResourceLimit("GDN token index exceeds u32".to_owned()))?;
                self.batch_recorder.push_barrier(
                    self.pipelines.conv1d_silu_offset,
                    &[
                        BufferSpan::whole(proj_qkv_buf),
                        BufferSpan::whole(active_conv_state),
                        BufferSpan::whole(convolution_w),
                        BufferSpan::whole(conv_tmp_buf),
                    ],
                    &[channels_u32, kernel_u32, qkv_off],
                    conv_grid,
                );
                if t == 0 {
                    self.batch_recorder.push_concurrent(
                        self.pipelines.gdn_gates_batched,
                        &[
                            BufferSpan::whole(proj_alpha_buf),
                            BufferSpan::whole(proj_beta_buf),
                            BufferSpan::whole(time_bias),
                            BufferSpan::whole(ssm_a),
                        ],
                        &[v_heads_u32, tokens_u32],
                        checked_grid(
                            &self.device,
                            [v_heads_u32.div_ceil(WORKGROUP_X), tokens_u32, 1],
                        )?,
                    );
                }
                self.batch_recorder.push_barrier(
                    self.pipelines.l2_norm,
                    &[BufferSpan::whole(conv_tmp_buf)],
                    &[qk_heads_u32, ssm_head_u32, self.geometry.epsilon.to_bits()],
                    l2_grid,
                );
                self.batch_recorder.push_barrier(
                    self.pipelines.gdn_step_batched_token,
                    &[
                        BufferSpan::whole(matrix_state),
                        BufferSpan::whole(conv_tmp_buf),
                        BufferSpan::whole(proj_alpha_buf),
                        BufferSpan::whole(proj_beta_buf),
                        BufferSpan::whole(batched_out_buf),
                    ],
                    &[
                        v_heads_u32,
                        k_heads_u32,
                        ssm_head_u32,
                        gdn_scale_bits,
                        tok_u32,
                    ],
                    gdn_grid,
                );
            }
            batched_out_buf
        };

        if mode == FinalLayerMode::IngestOnly {
            return Ok(());
        }

        let out_tokens = if mode == FinalLayerMode::LastTokenLogits && tokens > 1 {
            self.record_last_token_recurrent_slice(tokens, gdn_out_buf, val_width)?;
            self.record_projection_group_tokens(self.scratch.norm, &[(gate, proj_gate_buf)], 1)?;
            1
        } else {
            tokens
        };

        let has_active_lora =
            output_w.multi_rank.is_some() && self.multi_rank_scale.is_some_and(|s| s != 0.0);
        if self.can_fuse_gated_rms_norm_h1024(output_w, val_width, has_active_lora) {
            let out_tokens_u32 = u32::try_from(out_tokens)
                .map_err(|_| Error::ResourceLimit("GDN out_tokens exceed u32".to_owned()))?;
            let blocks1024 = u32::try_from(val_width / 1024)
                .map_err(|_| Error::ResourceLimit("Hadamard1024 grid exceeds u32".to_owned()))?;
            let (sign_buf, basis_push) =
                self.fused_hadamard1024_push(val_width, output_w.grouped_ssm)?;
            let [cols_u32, norm_bits, has_signs, use_permute, kh, rep, _] = basis_push;
            let (pipe, act_buf) = self.select_gated_rms_norm_h1024_pipe(output_w.encoding);
            self.batch_recorder.push_barrier(
                pipe,
                &[
                    BufferSpan::whole(gdn_out_buf),
                    BufferSpan::whole(norm_w),
                    BufferSpan::whole(proj_gate_buf),
                    BufferSpan::whole(sign_buf),
                    BufferSpan::whole(act_buf),
                ],
                &[
                    cols_u32,
                    self.geometry.epsilon.to_bits(),
                    norm_bits,
                    has_signs,
                    use_permute,
                    kh,
                    rep,
                    ssm_head_u32,
                ],
                checked_grid(&self.device, [blocks1024, out_tokens_u32, 1])?,
            );
            return self.dispatch_projection_weights(
                gdn_out_buf,
                val_width,
                &[(output_w, self.scratch.delta)],
                out_tokens,
            );
        }

        let norm_rows = u32::try_from(out_tokens * self.geometry.ssm_values)
            .map_err(|_| Error::ResourceLimit("GDN norm rows exceed u32".to_owned()))?;
        let gated_buf = self.scratch.proj_c;
        let gated_norm_pipe = if self.resolved_pinned_arithmetic {
            self.pipelines.gated_rms_norm_pinned
        } else {
            self.pipelines.gated_rms_norm_unpinned
        };
        self.batch_recorder.push_barrier(
            gated_norm_pipe,
            &[
                BufferSpan::whole(gdn_out_buf),
                BufferSpan::whole(norm_w),
                BufferSpan::whole(proj_gate_buf),
                BufferSpan::whole(gated_buf),
            ],
            &[ssm_head_u32, self.geometry.epsilon.to_bits()],
            checked_grid(&self.device, [1, norm_rows, 1])?,
        );

        self.record_projection_group_tokens(
            gated_buf,
            &[(output_w, self.scratch.delta)],
            out_tokens,
        )
    }

    fn resolve_gdn_qkv_spans(
        &mut self,
        conv_out_buf: BufferId,
        key_width: usize,
        val_width: usize,
        min_align: usize,
    ) -> Result<(BufferSpan, BufferSpan, BufferSpan), Error> {
        let q_bytes = f32_slice_bytes(key_width)?;
        let v_bytes = f32_slice_bytes(val_width)?;
        let conv_whole = BufferSpan::whole(conv_out_buf);
        let q_span = BufferSpan::subspan(conv_whole, 0, q_bytes)?;
        let k_byte_off = q_bytes;
        let v_byte_off = k_byte_off
            .checked_add(q_bytes)
            .ok_or_else(|| Error::ResourceLimit("GDN qkv byte offset overflow".to_owned()))?;
        let k_usize_off = usize::try_from(k_byte_off)
            .map_err(|_| Error::ResourceLimit("k offset overflow".to_owned()))?;
        let v_usize_off = usize::try_from(v_byte_off)
            .map_err(|_| Error::ResourceLimit("v offset overflow".to_owned()))?;

        let (k_span, v_span) =
            if k_usize_off.is_multiple_of(min_align) && v_usize_off.is_multiple_of(min_align) {
                (
                    BufferSpan::subspan(conv_whole, k_byte_off, q_bytes)?,
                    BufferSpan::subspan(conv_whole, v_byte_off, v_bytes)?,
                )
            } else {
                let key_u32 = u32::try_from(key_width)
                    .map_err(|_| Error::ResourceLimit("key_width exceeds u32".to_owned()))?;
                let val_u32 = u32::try_from(val_width)
                    .map_err(|_| Error::ResourceLimit("value_width exceeds u32".to_owned()))?;
                let two_key_u32 = u32::try_from(2 * key_width)
                    .map_err(|_| Error::ResourceLimit("2*key_width exceeds u32".to_owned()))?;
                self.batch_recorder.push_barrier(
                    self.pipelines.copy_slice,
                    &[
                        BufferSpan::whole(conv_out_buf),
                        BufferSpan::whole(self.scratch.gdn_k),
                    ],
                    &[key_u32, key_u32],
                    checked_grid(&self.device, [key_u32.div_ceil(WORKGROUP_X), 1, 1])?,
                );
                self.batch_recorder.push_concurrent(
                    self.pipelines.copy_slice,
                    &[
                        BufferSpan::whole(conv_out_buf),
                        BufferSpan::whole(self.scratch.gdn_v),
                    ],
                    &[two_key_u32, val_u32],
                    checked_grid(&self.device, [val_u32.div_ceil(WORKGROUP_X), 1, 1])?,
                );
                (
                    BufferSpan::whole(self.scratch.gdn_k),
                    BufferSpan::whole(self.scratch.gdn_v),
                )
            };
        Ok((q_span, k_span, v_span))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Encodes GPU-resident full-attention layer preserving exact Q/Gate deinterleave, Q/K RMSNorm+RoPE(f16), V(f16), KV append, #40 causal attention (with budget sub-tiling), sigmoid gate, and output projection."
    )]
    fn record_full_attention_tokens(
        &mut self,
        layer_idx: usize,
        tokens: usize,
        mode: FinalLayerMode,
        min_align: usize,
        prequantized: Option<PreQuantizedBasis>,
    ) -> Result<(), Error> {
        let (query_w, key_w, value_w, output_w, query_norm_w, key_norm_w, k_cache, v_cache) =
            match &self.layers[layer_idx].attention {
                GpuLayerAttention::Full {
                    query,
                    key,
                    value,
                    output,
                    query_norm_w,
                    key_norm_w,
                    k_cache,
                    v_cache,
                } => (
                    *query,
                    *key,
                    *value,
                    *output,
                    *query_norm_w,
                    *key_norm_w,
                    *k_cache,
                    *v_cache,
                ),
                GpuLayerAttention::Recurrent { .. } => {
                    return Err(Error::InvalidInput(
                        "expected full attention layer".to_owned(),
                    ));
                }
            };

        let q_gate_buf = self.scratch.proj_a;
        let key_buf = self.scratch.proj_b;
        let val_buf = self.scratch.proj_c;
        let query_buf = self.scratch.proj_d;
        let gate_buf = self.scratch.proj_e;

        let num_heads_u32 = u32::try_from(self.geometry.heads)
            .map_err(|_| Error::ResourceLimit("heads exceeds u32".to_owned()))?;
        let head_dim_u32 = u32::try_from(self.geometry.head)
            .map_err(|_| Error::ResourceLimit("head exceeds u32".to_owned()))?;
        let rope_u32 = u32::try_from(self.geometry.rope)
            .map_err(|_| Error::ResourceLimit("rope exceeds u32".to_owned()))?;
        let eps_bits = self.geometry.epsilon.to_bits();
        let q_width = self.geometry.q_width();
        let q_width_u32 = u32::try_from(q_width)
            .map_err(|_| Error::ResourceLimit("q_width exceeds u32".to_owned()))?;

        let (q_tokens, q_past_offset) = if mode == FinalLayerMode::FullAllTokens {
            self.record_projection_group_tokens_with_prequantized(
                self.scratch.norm,
                &[(query_w, q_gate_buf), (key_w, key_buf), (value_w, val_buf)],
                tokens,
                prequantized,
            )?;
            self.record_full_attention_kv_tokens(
                key_buf, val_buf, key_norm_w, k_cache, v_cache, tokens,
            )?;
            (tokens, 0)
        } else {
            self.record_projection_group_tokens_with_prequantized(
                self.scratch.norm,
                &[(key_w, key_buf), (value_w, val_buf)],
                tokens,
                prequantized,
            )?;
            self.record_full_attention_kv_tokens(
                key_buf, val_buf, key_norm_w, k_cache, v_cache, tokens,
            )?;
            if mode == FinalLayerMode::IngestOnly {
                return Ok(());
            }
            self.record_last_token_full_slice(tokens)?;
            self.record_projection_group_tokens(self.scratch.norm, &[(query_w, q_gate_buf)], 1)?;
            (1, tokens - 1)
        };

        let q_tokens_u32 = u32::try_from(q_tokens)
            .map_err(|_| Error::ResourceLimit("q_tokens exceed u32".to_owned()))?;
        if self.geometry.head <= spirv::FUSED_HEAD_NORM_ROPE_MAX_DIM {
            self.batch_recorder.push(
                self.pipelines.deinterleave_q_gate_rms_norm_rope,
                &[
                    BufferSpan::whole(q_gate_buf),
                    BufferSpan::whole(query_norm_w),
                    BufferSpan::whole(self.scratch.rope_freqs),
                    BufferSpan::whole(query_buf),
                    BufferSpan::whole(gate_buf),
                ],
                &[
                    num_heads_u32,
                    head_dim_u32,
                    rope_u32,
                    eps_bits,
                    1,
                    q_tokens_u32,
                ],
                checked_grid(&self.device, [1, num_heads_u32, q_tokens_u32])?,
                mode != FinalLayerMode::FullAllTokens,
            );
        } else {
            if q_tokens == 1 {
                self.batch_recorder.push_barrier(
                    self.pipelines.deinterleave_q_gate,
                    &[
                        BufferSpan::whole(q_gate_buf),
                        BufferSpan::whole(query_buf),
                        BufferSpan::whole(gate_buf),
                    ],
                    &[num_heads_u32, head_dim_u32],
                    checked_grid(&self.device, [q_width_u32.div_ceil(WORKGROUP_X), 1, 1])?,
                );
            } else {
                self.batch_recorder.push_barrier(
                    self.pipelines.deinterleave_q_gate_batched,
                    &[
                        BufferSpan::whole(q_gate_buf),
                        BufferSpan::whole(query_buf),
                        BufferSpan::whole(gate_buf),
                    ],
                    &[num_heads_u32, head_dim_u32, q_tokens_u32],
                    checked_grid(
                        &self.device,
                        [q_width_u32.div_ceil(WORKGROUP_X), q_tokens_u32, 1],
                    )?,
                );
            }

            let head_dim = usize::try_from(head_dim_u32)
                .map_err(|_| Error::ResourceLimit("head_dim exceeds usize".to_owned()))?;
            self.push_rms_norm_barrier(
                BufferSpan::whole(query_buf),
                BufferSpan::whole(query_norm_w),
                BufferSpan::whole(query_buf),
                head_dim,
                q_tokens_u32 * num_heads_u32,
                eps_bits,
            )?;

            self.record_rope_tokens(
                query_buf,
                num_heads_u32,
                head_dim_u32,
                rope_u32,
                q_tokens_u32,
                true,
            )?;
        }

        let attended_buf = q_gate_buf;
        self.record_full_attention_causal(
            query_buf,
            k_cache,
            v_cache,
            attended_buf,
            q_tokens,
            q_past_offset,
            q_width,
            min_align,
        )?;

        if self.can_fuse_mul_sigmoid_h1024(output_w, q_width) {
            let blocks1024 = u32::try_from(q_width / 1024)
                .map_err(|_| Error::ResourceLimit("Hadamard1024 grid exceeds u32".to_owned()))?;
            let (sign_buf, has_signs) =
                if let Some(&sb) = self.transforms.sign_buffers.get(&q_width) {
                    (sb, 1_u32)
                } else {
                    (self.scratch.dummy_state, 0_u32)
                };
            let has_active_lora =
                output_w.multi_rank.is_some() && self.multi_rank_scale.is_some_and(|s| s != 0.0);
            let write_mid = u32::from(has_active_lora);
            let mid_buf = self.scratch.proj_c;
            let (pipe, act_buf) = self.select_mul_sigmoid_h1024_pipe(output_w.encoding);
            self.batch_recorder.push_barrier(
                pipe,
                &[
                    BufferSpan::whole(attended_buf),
                    BufferSpan::whole(gate_buf),
                    BufferSpan::whole(sign_buf),
                    BufferSpan::whole(act_buf),
                    BufferSpan::whole(mid_buf),
                ],
                &[q_width_u32, hadamard_norm_bits(1024), has_signs, write_mid],
                checked_grid(&self.device, [blocks1024, q_tokens_u32, 1])?,
            );
            self.dispatch_projection_weights(
                mid_buf,
                q_width,
                &[(output_w, self.scratch.delta)],
                q_tokens,
            )?;
            if has_active_lora {
                self.record_projection_group_adapters_tokens(
                    mid_buf,
                    &[(output_w, self.scratch.delta)],
                    q_tokens,
                )?;
            }
            return Ok(());
        }

        let total_q_u32 = u32::try_from(q_tokens * q_width)
            .map_err(|_| Error::ResourceLimit("batched q_width exceeds u32".to_owned()))?;
        self.batch_recorder.push_barrier(
            self.pipelines.mul_sigmoid,
            &[BufferSpan::whole(attended_buf), BufferSpan::whole(gate_buf)],
            &[total_q_u32],
            checked_grid(&self.device, [total_q_u32.div_ceil(WORKGROUP_X), 1, 1])?,
        );

        self.record_projection_group_tokens(
            attended_buf,
            &[(output_w, self.scratch.delta)],
            q_tokens,
        )
    }

    fn record_full_attention_kv_tokens(
        &mut self,
        key_buf: BufferId,
        val_buf: BufferId,
        key_norm_w: BufferId,
        k_cache: BufferId,
        v_cache: BufferId,
        tokens: usize,
    ) -> Result<(), Error> {
        let kv_heads_u32 = u32::try_from(self.geometry.kv_heads)
            .map_err(|_| Error::ResourceLimit("kv_heads exceeds u32".to_owned()))?;
        let head_dim_u32 = u32::try_from(self.geometry.head)
            .map_err(|_| Error::ResourceLimit("head exceeds u32".to_owned()))?;
        let rope_u32 = u32::try_from(self.geometry.rope)
            .map_err(|_| Error::ResourceLimit("rope exceeds u32".to_owned()))?;
        let kv_width = self.geometry.kv_width();
        let kv_width_u32 = u32::try_from(kv_width)
            .map_err(|_| Error::ResourceLimit("kv_width exceeds u32".to_owned()))?;
        let tokens_u32 = u32::try_from(tokens)
            .map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
        let pos_u32 = u32::try_from(self.position)
            .map_err(|_| Error::ResourceLimit("position exceeds u32".to_owned()))?;
        let eps_bits = self.geometry.epsilon.to_bits();

        if self.config.kv_precision == VulkanKvPrecision::Fp16
            && self.geometry.head <= spirv::FUSED_HEAD_NORM_ROPE_MAX_DIM
            && self.geometry.head.is_multiple_of(2)
        {
            let use_dp = u32::from(self.current_tile_uses_decode_params);
            self.batch_recorder.push_barrier(
                self.pipelines.rms_norm_rope_kv_append_f16,
                &[
                    BufferSpan::whole(key_buf),
                    BufferSpan::whole(key_norm_w),
                    BufferSpan::whole(self.scratch.rope_freqs),
                    BufferSpan::whole(k_cache),
                    BufferSpan::whole(self.current_decode_params),
                ],
                &[
                    kv_heads_u32,
                    head_dim_u32,
                    rope_u32,
                    eps_bits,
                    pos_u32,
                    tokens_u32,
                    use_dp,
                ],
                checked_grid(&self.device, [1, kv_heads_u32, tokens_u32])?,
            );
            return self.record_single_kv_append_f16(
                val_buf,
                v_cache,
                kv_width_u32,
                pos_u32,
                tokens_u32,
                false,
            );
        }

        let total_kv_u32 = u32::try_from(tokens * kv_width)
            .map_err(|_| Error::ResourceLimit("batched kv_width exceeds u32".to_owned()))?;
        let head_dim = usize::try_from(head_dim_u32)
            .map_err(|_| Error::ResourceLimit("head_dim exceeds usize".to_owned()))?;
        self.push_rms_norm_barrier(
            BufferSpan::whole(key_buf),
            BufferSpan::whole(key_norm_w),
            BufferSpan::whole(key_buf),
            head_dim,
            tokens_u32 * kv_heads_u32,
            eps_bits,
        )?;
        if self.config.kv_precision == VulkanKvPrecision::Fp32 {
            self.batch_recorder.push_concurrent(
                self.pipelines.round_f16,
                &[BufferSpan::whole(val_buf)],
                &[total_kv_u32],
                checked_grid(&self.device, [total_kv_u32.div_ceil(WORKGROUP_X), 1, 1])?,
            );
        }
        self.record_rope_tokens(
            key_buf,
            kv_heads_u32,
            head_dim_u32,
            rope_u32,
            tokens_u32,
            true,
        )?;
        self.record_kv_append_tokens(
            key_buf,
            val_buf,
            k_cache,
            v_cache,
            kv_width_u32,
            pos_u32,
            tokens_u32,
        )
    }

    fn record_rope_tokens(
        &mut self,
        vec_buf: BufferId,
        heads_u32: u32,
        head_dim_u32: u32,
        rope_u32: u32,
        tokens_u32: u32,
        barrier: bool,
    ) -> Result<(), Error> {
        let bufs = [
            BufferSpan::whole(vec_buf),
            BufferSpan::whole(self.scratch.rope_freqs),
        ];
        if tokens_u32 == 1 {
            let grid = checked_grid(
                &self.device,
                [head_dim_u32.div_ceil(WORKGROUP_X), heads_u32, 1],
            )?;
            self.batch_recorder.push(
                self.pipelines.rope,
                &bufs,
                &[heads_u32, head_dim_u32, rope_u32, 1],
                grid,
                barrier,
            );
        } else {
            let grid = checked_grid(
                &self.device,
                [head_dim_u32.div_ceil(WORKGROUP_X), heads_u32, tokens_u32],
            )?;
            self.batch_recorder.push(
                self.pipelines.rope_batched,
                &bufs,
                &[heads_u32, head_dim_u32, rope_u32, 1, tokens_u32],
                grid,
                barrier,
            );
        }
        Ok(())
    }

    const fn can_use_flash_gqa6(&self) -> bool {
        can_use_flash_gqa6_for(
            &self.geometry,
            self.config.kv_precision,
            self.config.attention_strategy,
            self.device
                .capabilities()
                .compute_limits
                .max_compute_shared_memory_size,
        )
    }

    /// Returns whether optional `VK_KHR_cooperative_matrix` `PQ2` GEMM pipelines compiled for this device.
    #[must_use]
    pub const fn supports_coopmat_gemm(&self) -> bool {
        self.pipelines.coopmat.is_some()
    }

    /// Records a single-subgroup short-row `f32` softmax dispatch (`1 <= cols <= 64`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on invalid `cols`/`rows` or [`Error::ResourceLimit`] on grid limits.
    pub fn record_softmax_short_f32(
        &mut self,
        src_buf: BufferId,
        dst_buf: BufferId,
        rows: u32,
        cols: u32,
        scale_bits: u32,
    ) -> Result<(), Error> {
        if rows == 0 || cols == 0 || cols > 64 {
            return Err(Error::InvalidInput(format!(
                "short softmax requires rows >= 1 and 1 <= cols <= 64, got rows={rows}, cols={cols}"
            )));
        }
        self.batch_recorder.push_barrier(
            self.pipelines.soft_max_short_f32,
            &[BufferSpan::whole(src_buf), BufferSpan::whole(dst_buf)],
            &[rows, cols, scale_bits],
            checked_grid(&self.device, [rows, 1, 1])?,
        );
        Ok(())
    }

    /// Records a single-subgroup short-row `f32` sum reduction (`cols >= 1`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on zero extents or [`Error::ResourceLimit`] on grid limits.
    pub fn record_sum_rows_short_f32(
        &mut self,
        src_buf: BufferId,
        dst_buf: BufferId,
        rows: u32,
        cols: u32,
    ) -> Result<(), Error> {
        if rows == 0 || cols == 0 {
            return Err(Error::InvalidInput(format!(
                "short sum_rows requires rows >= 1 and cols >= 1, got rows={rows}, cols={cols}"
            )));
        }
        self.batch_recorder.push_barrier(
            self.pipelines.sum_rows_short_f32,
            &[BufferSpan::whole(src_buf), BufferSpan::whole(dst_buf)],
            &[rows, cols],
            checked_grid(&self.device, [rows, 1, 1])?,
        );
        Ok(())
    }

    /// Records a batched `d = 128` 4-row `vec4` GDN scan with checkpoint snapshot or replay.
    ///
    /// When `restore_from_replay` is `false`, initializes from `matrix_state` and snapshots state
    /// after processing token `snapshot_step` into `replay_state_buf`. When `true`, restores
    /// initial state from `replay_state_buf` before running `0..tokens`.
    ///
    /// # Errors
    /// Returns an error for unsupported geometry, invalid buffer ranges or device limits.
    #[expect(
        clippy::too_many_arguments,
        reason = "Encapsulates GDN replay buffer bindings and checkpoint step metadata explicitly."
    )]
    pub fn record_gdn_checkpoint_replay(
        &mut self,
        matrix_state: BufferId,
        replay_state_buf: BufferId,
        proj_qkv_buf: BufferId,
        proj_alpha_buf: BufferId,
        proj_beta_buf: BufferId,
        batched_out_buf: BufferId,
        tokens: usize,
        snapshot_step: u32,
        restore_from_replay: bool,
    ) -> Result<(), Error> {
        self.record_indexed_gdn_checkpoint_replay(
            [
                BufferSpan::whole(matrix_state),
                BufferSpan::whole(proj_qkv_buf),
                BufferSpan::whole(proj_alpha_buf),
                BufferSpan::whole(proj_beta_buf),
                BufferSpan::whole(batched_out_buf),
                BufferSpan::whole(replay_state_buf),
            ],
            tokens,
            snapshot_step,
            restore_from_replay,
        )
    }

    /// Records the same FP32 verifier replay scan using independent indexed arena ranges.
    ///
    /// Bindings are matrix state, QKV, alpha, beta, output and replay matrix, in that order.
    /// All descriptors are narrowed to the exact shader-accessed ranges before recording;
    /// disjoint slots may use one backing buffer. The caller retains each slot and its
    /// generation until submission completes. This experimental recording path does not
    /// change graph serving placement or imply full-state rollback (including convolution).
    ///
    /// # Errors
    /// Rejects unsupported geometry, overlapping or undersized ranges, invalid physical
    /// buffer handles or alignment, and workgroups above device limits before recording.
    pub fn record_indexed_gdn_checkpoint_replay(
        &mut self,
        spans: [BufferSpan; 6],
        tokens: usize,
        snapshot_step: u32,
        restore_from_replay: bool,
    ) -> Result<(), Error> {
        if self.geometry.ssm_head != 128 {
            return Err(Error::InvalidInput(format!(
                "gdn checkpoint replay requires ssm_head == 128, got {}",
                self.geometry.ssm_head
            )));
        }
        let plan = gdn_replay::GdnReplayPlan::new(
            spans,
            self.geometry.ssm_values,
            self.geometry.ssm_keys,
            tokens,
            snapshot_step,
            restore_from_replay,
        )?;
        self.device.validate_buffer_spans(&plan.spans)?;
        let grid = checked_grid(&self.device, plan.grid)?;
        self.batch_recorder.push_barrier(
            self.pipelines.gdn_scan_batched_4row_d128_vec4_replay,
            &plan.spans,
            &plan.push,
            grid,
        );
        Ok(())
    }

    fn push_pack_b_f16_coopmat(
        &mut self,
        cm: CoopMatPipelines,
        src_f32_buf: BufferId,
        b_f16_scratch: BufferId,
        cols: usize,
        tokens: usize,
        barrier_before: bool,
    ) -> Result<(u32, u32), Error> {
        push_pack_b_f16_coopmat_to_batch(
            &mut self.batch_recorder,
            &self.device.capabilities().compute_limits,
            cm,
            src_f32_buf,
            b_f16_scratch,
            cols,
            tokens,
            barrier_before,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "CoopMat GEMM dispatch binds weight span, packed B scratch, output buffer, and tile padding."
    )]
    fn push_pq2_coopmat_gemm(
        &mut self,
        cm: CoopMatPipelines,
        weight_span: BufferSpan,
        rows: usize,
        cols: usize,
        b_f16_scratch: BufferId,
        out_buf: BufferId,
        tokens: usize,
        k_padded: u32,
        n_padded: u32,
        barrier_before: bool,
    ) -> Result<(), Error> {
        push_pq2_coopmat_gemm_to_batch(
            &mut self.batch_recorder,
            &self.device.capabilities().compute_limits,
            cm,
            weight_span,
            rows,
            cols,
            b_f16_scratch,
            out_buf,
            tokens,
            k_padded,
            n_padded,
            barrier_before,
        )
    }

    /// Dispatches `VK_KHR_cooperative_matrix` `PQ2_0` × `f16` GEMM when compiled and eligible.
    ///
    /// Returns `Ok(true)` if `CoopMat` stages were enqueued, or `Ok(false)` when ineligible.
    ///
    /// # Errors
    /// Returns [`Error::ResourceLimit`] if dimensions overflow `u32` or exceed grid limits.
    #[expect(
        clippy::too_many_arguments,
        reason = "CoopMat dispatch needs explicit weight span/shape alongside three device buffers."
    )]
    pub fn record_pq2_coopmat_gemm(
        &mut self,
        weight_span: BufferSpan,
        rows: usize,
        cols: usize,
        src_f32_buf: BufferId,
        b_f16_scratch: BufferId,
        out_buf: BufferId,
        tokens: usize,
    ) -> Result<bool, Error> {
        let Some(cm) = self.pipelines.coopmat else {
            return Ok(false);
        };
        if can_use_coopmat_prefill(self.device.capabilities(), tokens, rows, cols).is_none() {
            return Ok(false);
        }
        let (k_padded, n_padded) =
            self.push_pack_b_f16_coopmat(cm, src_f32_buf, b_f16_scratch, cols, tokens, true)?;
        self.push_pq2_coopmat_gemm(
            cm,
            weight_span,
            rows,
            cols,
            b_f16_scratch,
            out_buf,
            tokens,
            k_padded,
            n_padded,
            true,
        )?;
        Ok(true)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Dispatches GQA-6 FlashAttention/FlashDecoding or #40 sub-tiled causal attention within scratch and TDR limits."
    )]
    fn record_full_attention_causal(
        &mut self,
        query_buf: BufferId,
        k_cache: BufferId,
        v_cache: BufferId,
        attended_buf: BufferId,
        tokens: usize,
        past_token_offset: usize,
        q_width: usize,
        min_align: usize,
    ) -> Result<(), Error> {
        let can_use_flash_gqa6 = self.can_use_flash_gqa6();
        if can_use_flash_gqa6 {
            let past_len = self.position + past_token_offset;
            let total_seq = past_len + tokens;
            let query_len_u32 = u32::try_from(tokens)
                .map_err(|_| Error::ResourceLimit("query_len exceeds u32".to_owned()))?;
            let past_len_u32 = u32::try_from(past_len)
                .map_err(|_| Error::ResourceLimit("past_len exceeds u32".to_owned()))?;
            let total_seq_u32 = u32::try_from(total_seq)
                .map_err(|_| Error::ResourceLimit("total_seq exceeds u32".to_owned()))?;
            let num_heads_u32 = u32::try_from(self.geometry.heads)
                .map_err(|_| Error::ResourceLimit("heads exceeds u32".to_owned()))?;
            let kv_heads_u32 = u32::try_from(self.geometry.kv_heads)
                .map_err(|_| Error::ResourceLimit("kv_heads exceeds u32".to_owned()))?;
            let head_dim_u32 = u32::try_from(self.geometry.head)
                .map_err(|_| Error::ResourceLimit("head exceeds u32".to_owned()))?;
            let head_f32 = u16::try_from(self.geometry.head).map_or(1.0_f32, f32::from);
            let scale_bits = (1.0_f32 / head_f32.sqrt()).to_bits();
            let use_dp = u32::from(self.current_tile_uses_decode_params);

            if tokens == 1 && total_seq >= 64 {
                let num_splits_u32 = flash_splits(total_seq_u32);
                let (decode_pipeline, z_groups) = if self.geometry.head.is_multiple_of(8) {
                    (
                        self.pipelines.attn_flash_gqa6_decode_splitk_uvec4_f16kv,
                        2_u32,
                    )
                } else {
                    (self.pipelines.attn_flash_gqa6_decode_splitk_f16kv, 1_u32)
                };
                self.batch_recorder.push_splitk_decode(
                    decode_pipeline,
                    &[
                        BufferSpan::whole(query_buf),
                        BufferSpan::whole(k_cache),
                        BufferSpan::whole(v_cache),
                        BufferSpan::whole(self.scratch.flash_decode_partials),
                        BufferSpan::whole(self.current_decode_params),
                    ],
                    &[
                        query_len_u32,
                        total_seq_u32,
                        past_len_u32,
                        num_heads_u32,
                        kv_heads_u32,
                        head_dim_u32,
                        scale_bits,
                        1,
                        num_splits_u32,
                        use_dp,
                    ],
                    checked_grid(&self.device, [num_splits_u32, kv_heads_u32, z_groups])?,
                );
                self.batch_recorder.push_barrier(
                    self.pipelines.attn_flash_decode_combine,
                    &[
                        BufferSpan::whole(self.scratch.flash_decode_partials),
                        BufferSpan::whole(attended_buf),
                        BufferSpan::whole(self.current_decode_params),
                    ],
                    &[
                        num_heads_u32,
                        head_dim_u32,
                        if use_dp == 0 { num_splits_u32 } else { 0 },
                    ],
                    checked_grid(&self.device, [num_heads_u32, 1, 1])?,
                );
            } else if tokens == 1 && self.geometry.head.is_multiple_of(8) {
                self.batch_recorder.push_barrier(
                    self.pipelines.attn_flash_gqa6_decode_uvec4_f16kv,
                    &[
                        BufferSpan::whole(query_buf),
                        BufferSpan::whole(k_cache),
                        BufferSpan::whole(v_cache),
                        BufferSpan::whole(attended_buf),
                        BufferSpan::whole(self.current_decode_params),
                    ],
                    &[
                        query_len_u32,
                        total_seq_u32,
                        past_len_u32,
                        num_heads_u32,
                        kv_heads_u32,
                        head_dim_u32,
                        scale_bits,
                        1,
                        1,
                        use_dp,
                    ],
                    checked_grid(&self.device, [1, kv_heads_u32, 2])?,
                );
            } else if (2..=usize::try_from(spirv::ATTN_FLASH_GQA6_MAX_VERIFY_TOKENS).unwrap_or(8))
                .contains(&tokens)
                && total_seq >= 64
            {
                let num_splits_u32 = flash_splits(total_seq_u32);
                self.batch_recorder.push_barrier(
                    self.pipelines.attn_flash_gqa6_verify_splitk_f16kv,
                    &[
                        BufferSpan::whole(query_buf),
                        BufferSpan::whole(k_cache),
                        BufferSpan::whole(v_cache),
                        BufferSpan::whole(self.scratch.flash_decode_partials),
                    ],
                    &[
                        query_len_u32,
                        total_seq_u32,
                        past_len_u32,
                        num_heads_u32,
                        kv_heads_u32,
                        head_dim_u32,
                        scale_bits,
                        1,
                        num_splits_u32,
                    ],
                    checked_grid(&self.device, [num_splits_u32, kv_heads_u32, query_len_u32])?,
                );
                self.batch_recorder.push_barrier(
                    self.pipelines.attn_flash_verify_combine,
                    &[
                        BufferSpan::whole(self.scratch.flash_decode_partials),
                        BufferSpan::whole(attended_buf),
                    ],
                    &[num_heads_u32, head_dim_u32, num_splits_u32],
                    checked_grid(&self.device, [num_heads_u32, query_len_u32, 1])?,
                );
            } else {
                let caps = self.device.capabilities();
                let use_bq4 = tokens > 1
                    && self.geometry.head.is_multiple_of(8)
                    && caps.compute_limits.max_compute_shared_memory_size
                        >= spirv::attn_flash_gqa6_bq4_shared_memory_bytes(
                            caps.wave64_subgroup_shuffle,
                        );
                let (prefill_pipeline, x_groups, z_groups) = if use_bq4 {
                    (
                        self.pipelines.attn_flash_gqa6_prefill_bq4_f16kv,
                        spirv::ATTN_FLASH_GQA6_BQ4_HEAD_SPLITS,
                        query_len_u32.div_ceil(spirv::ATTN_FLASH_GQA6_BQ4_Q_TILE),
                    )
                } else {
                    (
                        self.pipelines.attn_flash_gqa6_prefill_f16kv,
                        1,
                        query_len_u32,
                    )
                };
                self.batch_recorder.push_barrier(
                    prefill_pipeline,
                    &[
                        BufferSpan::whole(query_buf),
                        BufferSpan::whole(k_cache),
                        BufferSpan::whole(v_cache),
                        BufferSpan::whole(attended_buf),
                        BufferSpan::whole(self.current_decode_params),
                    ],
                    &[
                        query_len_u32,
                        total_seq_u32,
                        past_len_u32,
                        num_heads_u32,
                        kv_heads_u32,
                        head_dim_u32,
                        scale_bits,
                        1,
                        use_dp,
                    ],
                    checked_grid(&self.device, [x_groups, kv_heads_u32, z_groups])?,
                );
            }
            return Ok(());
        }

        let mut q_start = 0_usize;
        while q_start < tokens {
            let (chosen_sub_q, desc, plan) =
                self.select_attention_sub_chunk(past_token_offset + q_start, tokens - q_start)?;
            self.dispatch_attention_sub_chunk(
                query_buf,
                k_cache,
                v_cache,
                attended_buf,
                q_start,
                chosen_sub_q,
                tokens,
                q_width,
                min_align,
                &desc,
                plan.path,
            )?;
            q_start += chosen_sub_q;
        }
        Ok(())
    }

    fn select_attention_sub_chunk(
        &self,
        q_start: usize,
        max_sub_q: usize,
    ) -> Result<(usize, AttentionDescriptor, crate::AttentionTilePlan), Error> {
        let num_heads_u32 = u32::try_from(self.geometry.heads)
            .map_err(|_| Error::ResourceLimit("heads exceeds u32".to_owned()))?;
        let kv_heads_u32 = u32::try_from(self.geometry.kv_heads)
            .map_err(|_| Error::ResourceLimit("kv_heads exceeds u32".to_owned()))?;
        let head_dim_u32 = u32::try_from(self.geometry.head)
            .map_err(|_| Error::ResourceLimit("head exceeds u32".to_owned()))?;
        let head_f32 = u16::try_from(self.geometry.head).map_or(1.0_f32, f32::from);
        let scale = 1.0_f32 / head_f32.sqrt();
        let effective_score_budget = self
            .config
            .scratch_budget_bytes
            .min(self.scratch.attn_score_bytes.saturating_mul(2));

        let mut sub_q = max_sub_q;
        loop {
            let sub_q_u32 = u32::try_from(sub_q)
                .map_err(|_| Error::ResourceLimit("sub_q exceeds u32".to_owned()))?;
            let sub_past = self.position + q_start;
            let sub_past_u32 = u32::try_from(sub_past)
                .map_err(|_| Error::ResourceLimit("past_len exceeds u32".to_owned()))?;
            let sub_total_u32 = u32::try_from(sub_past + sub_q)
                .map_err(|_| Error::ResourceLimit("total_seq exceeds u32".to_owned()))?;
            let desc = AttentionDescriptor {
                query_len: sub_q_u32,
                total_seq: sub_total_u32,
                past_len: sub_past_u32,
                num_heads: num_heads_u32,
                num_kv_heads: kv_heads_u32,
                head_dim: head_dim_u32,
                scale,
                causal: true,
            };
            match select_attention_plan(
                &desc,
                self.device.capabilities(),
                self.config.attention_strategy,
                effective_score_budget,
            ) {
                Ok(plan) => return Ok((sub_q, desc, plan)),
                Err(_) if sub_q > 1 => {
                    sub_q /= 2;
                }
                Err(err) => return Err(err),
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Resolves direct, aligned-subspan, or GPU-copied Q/output spans for one causal attention sub-chunk."
    )]
    fn prepare_attention_chunk_spans(
        &mut self,
        query_buf: BufferId,
        attended_buf: BufferId,
        q_start: usize,
        chosen_sub_q: usize,
        tokens: usize,
        q_width: usize,
        min_align: usize,
    ) -> Result<AttentionChunkSpans, Error> {
        if q_start == 0 && chosen_sub_q == tokens {
            return Ok(AttentionChunkSpans {
                q_in: BufferSpan::whole(query_buf),
                o_out: BufferSpan::whole(attended_buf),
                copy_back: None,
            });
        }
        let byte_off = f32_slice_bytes(q_start * q_width)?;
        let slice_bytes = f32_slice_bytes(chosen_sub_q * q_width)?;
        let aligned = usize::try_from(byte_off).is_ok_and(|off| off.is_multiple_of(min_align));
        if aligned {
            return Ok(AttentionChunkSpans {
                q_in: BufferSpan::subspan(BufferSpan::whole(query_buf), byte_off, slice_bytes)?,
                o_out: BufferSpan::subspan(BufferSpan::whole(attended_buf), byte_off, slice_bytes)?,
                copy_back: None,
            });
        }
        let elem_off = u32::try_from(q_start * q_width)
            .map_err(|_| Error::ResourceLimit("attention slice offset exceeds u32".to_owned()))?;
        let slice_len = u32::try_from(chosen_sub_q * q_width)
            .map_err(|_| Error::ResourceLimit("attention slice length exceeds u32".to_owned()))?;
        self.batch_recorder.push_barrier(
            self.pipelines.copy_slice_offset,
            &[
                BufferSpan::whole(query_buf),
                BufferSpan::whole(self.scratch.transformed),
            ],
            &[elem_off, 0, slice_len],
            checked_grid(&self.device, [slice_len.div_ceil(WORKGROUP_X), 1, 1])?,
        );
        Ok(AttentionChunkSpans {
            q_in: BufferSpan::whole(self.scratch.transformed),
            o_out: BufferSpan::whole(self.scratch.sign_tmp),
            copy_back: Some((elem_off, slice_len)),
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Dispatches #40 fused or 3-stage causal attention and optional slice copy-back for one query sub-chunk."
    )]
    fn dispatch_attention_sub_chunk(
        &mut self,
        query_buf: BufferId,
        k_cache: BufferId,
        v_cache: BufferId,
        attended_buf: BufferId,
        q_start: usize,
        chosen_sub_q: usize,
        tokens: usize,
        q_width: usize,
        min_align: usize,
        desc: &AttentionDescriptor,
        path: AdrenoAttentionPath,
    ) -> Result<(), Error> {
        let k_attn_span = BufferSpan::whole(k_cache);
        let v_attn_span = BufferSpan::whole(v_cache);
        let (fused_pipe, qk_pipe, pv_pipe) = match self.config.kv_precision {
            VulkanKvPrecision::Fp16 => (
                self.pipelines.attn_fused_f16prob_f16kv,
                self.pipelines.attn_qk_scores_f16kv,
                self.pipelines.attn_pv_accum_f16kv,
            ),
            VulkanKvPrecision::Fp32 => (
                self.pipelines.attn_fused_f16prob,
                self.pipelines.attn_qk_scores,
                self.pipelines.attn_pv_accum,
            ),
        };

        let spans = self.prepare_attention_chunk_spans(
            query_buf,
            attended_buf,
            q_start,
            chosen_sub_q,
            tokens,
            q_width,
            min_align,
        )?;
        let q_in = spans.q_in;
        let o_out = spans.o_out;
        let copy_back = spans.copy_back;
        let attn_push = attention_push_constants(desc);
        match path {
            AdrenoAttentionPath::Fused => {
                let choice = select_fused_attention_dispatch(
                    desc,
                    self.config.kv_precision,
                    self.device
                        .capabilities()
                        .compute_limits
                        .max_compute_shared_memory_size,
                );
                let pipe = match choice.kind {
                    FusedAttentionKernelKind::GqaGrouped6PrefillF16Kv => {
                        self.pipelines.attn_fused_gqa_prefill_f16kv
                    }
                    FusedAttentionKernelKind::PerHead => fused_pipe,
                };
                self.batch_recorder.push_barrier(
                    pipe,
                    &[q_in, k_attn_span, v_attn_span, o_out],
                    &attn_push,
                    checked_grid(&self.device, choice.grid)?,
                );
            }
            AdrenoAttentionPath::Decomposed3Stage => {
                self.dispatch_decomposed_3stage_attention(
                    qk_pipe,
                    pv_pipe,
                    q_in,
                    k_attn_span,
                    v_attn_span,
                    o_out,
                    &attn_push,
                    desc,
                )?;
            }
        }

        if let Some((elem_off, slice_len)) = copy_back {
            self.batch_recorder.push_barrier(
                self.pipelines.copy_slice_offset,
                &[
                    BufferSpan::whole(self.scratch.sign_tmp),
                    BufferSpan::whole(attended_buf),
                ],
                &[0, elem_off, slice_len],
                checked_grid(&self.device, [slice_len.div_ceil(WORKGROUP_X), 1, 1])?,
            );
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Records the 3-stage QK^T -> FP16-rounded Softmax -> PV causal attention sequence for one query sub-chunk."
    )]
    fn dispatch_decomposed_3stage_attention(
        &mut self,
        qk_pipe: PipelineId,
        pv_pipe: PipelineId,
        q_in: BufferSpan,
        k_attn_span: BufferSpan,
        v_attn_span: BufferSpan,
        o_out: BufferSpan,
        attn_push: &[u32; 8],
        desc: &AttentionDescriptor,
    ) -> Result<(), Error> {
        let num_heads_u32 = desc.num_heads;
        let head_dim_u32 = desc.head_dim;
        self.batch_recorder.push_barrier(
            qk_pipe,
            &[
                q_in,
                k_attn_span,
                BufferSpan::whole(self.scratch.attn_scores),
            ],
            attn_push,
            checked_grid(
                &self.device,
                [
                    desc.total_seq.div_ceil(WORKGROUP_X),
                    num_heads_u32,
                    desc.query_len,
                ],
            )?,
        );
        self.batch_recorder.push_barrier(
            self.pipelines.attn_softmax_f16,
            &[
                BufferSpan::whole(self.scratch.attn_scores),
                BufferSpan::whole(self.scratch.attn_probs),
            ],
            attn_push,
            checked_grid(&self.device, [1, num_heads_u32, desc.query_len])?,
        );
        self.batch_recorder.push_barrier(
            pv_pipe,
            &[
                BufferSpan::whole(self.scratch.attn_probs),
                v_attn_span,
                o_out,
            ],
            attn_push,
            checked_grid(
                &self.device,
                [
                    head_dim_u32.div_ceil(WORKGROUP_X),
                    num_heads_u32,
                    desc.query_len,
                ],
            )?,
        );
        Ok(())
    }

    fn record_single_kv_append_f16(
        &mut self,
        src_buf: BufferId,
        cache_buf: BufferId,
        kv_width_u32: u32,
        pos_u32: u32,
        tokens_u32: u32,
        barrier_before: bool,
    ) -> Result<(), Error> {
        let half_w = kv_width_u32 / 2;
        if tokens_u32 == 1 {
            let grid = checked_grid(&self.device, [half_w.div_ceil(WORKGROUP_X), 1, 1])?;
            let use_dp = u32::from(self.current_tile_uses_decode_params);
            self.batch_recorder.push(
                self.pipelines.kv_append_f16,
                &[
                    BufferSpan::whole(src_buf),
                    BufferSpan::whole(cache_buf),
                    BufferSpan::whole(self.current_decode_params),
                ],
                &[kv_width_u32, pos_u32, use_dp],
                grid,
                barrier_before,
            );
        } else {
            let grid = checked_grid(&self.device, [half_w.div_ceil(WORKGROUP_X), tokens_u32, 1])?;
            self.batch_recorder.push(
                self.pipelines.kv_append_batched_f16,
                &[BufferSpan::whole(src_buf), BufferSpan::whole(cache_buf)],
                &[kv_width_u32, pos_u32, tokens_u32],
                grid,
                barrier_before,
            );
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Appends single-token or batched K/V rows to device FP16/F32 caches concurrently."
    )]
    fn record_kv_append_tokens(
        &mut self,
        key_buf: BufferId,
        val_buf: BufferId,
        k_cache: BufferId,
        v_cache: BufferId,
        kv_width_u32: u32,
        pos_u32: u32,
        tokens_u32: u32,
    ) -> Result<(), Error> {
        match (self.config.kv_precision, tokens_u32 == 1) {
            (VulkanKvPrecision::Fp16, _) => {
                self.record_single_kv_append_f16(
                    key_buf,
                    k_cache,
                    kv_width_u32,
                    pos_u32,
                    tokens_u32,
                    true,
                )?;
                self.record_single_kv_append_f16(
                    val_buf,
                    v_cache,
                    kv_width_u32,
                    pos_u32,
                    tokens_u32,
                    false,
                )?;
            }
            (VulkanKvPrecision::Fp32, true) => {
                let grid = checked_grid(&self.device, [kv_width_u32.div_ceil(WORKGROUP_X), 1, 1])?;
                self.batch_recorder.push_barrier(
                    self.pipelines.kv_append_f32,
                    &[BufferSpan::whole(key_buf), BufferSpan::whole(k_cache)],
                    &[kv_width_u32, pos_u32],
                    grid,
                );
                self.batch_recorder.push_concurrent(
                    self.pipelines.kv_append_f32,
                    &[BufferSpan::whole(val_buf), BufferSpan::whole(v_cache)],
                    &[kv_width_u32, pos_u32],
                    grid,
                );
            }
            (VulkanKvPrecision::Fp32, false) => {
                let grid = checked_grid(
                    &self.device,
                    [kv_width_u32.div_ceil(WORKGROUP_X), tokens_u32, 1],
                )?;
                self.batch_recorder.push_barrier(
                    self.pipelines.kv_append_batched_f32,
                    &[BufferSpan::whole(key_buf), BufferSpan::whole(k_cache)],
                    &[kv_width_u32, pos_u32, tokens_u32],
                    grid,
                );
                self.batch_recorder.push_concurrent(
                    self.pipelines.kv_append_batched_f32,
                    &[BufferSpan::whole(val_buf), BufferSpan::whole(v_cache)],
                    &[kv_width_u32, pos_u32, tokens_u32],
                    grid,
                );
            }
        }
        Ok(())
    }

    const fn select_h1024_quant_pipe(
        &self,
        encoding: WeightEncoding,
        pipes: [PipelineId; 5],
    ) -> (PipelineId, BufferId) {
        let [
            q8k_pinned,
            q8k_unpinned,
            q8_0_source,
            q8_0_pinned,
            q8_0_pinned_native,
        ] = pipes;
        match (encoding, self.resolved_pinned_arithmetic) {
            (WeightEncoding::Pq2Q8k, true) => (q8k_pinned, self.scratch.act_q8k),
            (WeightEncoding::Pq2Q8k, false) => (q8k_unpinned, self.scratch.act_q8k),
            (_, false) => (q8_0_source, self.scratch.act_q8_0),
            (WeightEncoding::Ptq1Q8_0, true) => (q8_0_pinned_native, self.scratch.act_q8_0),
            (_, true) => (q8_0_pinned, self.scratch.act_q8_0),
        }
    }

    const fn select_swiglu_h1024_pipe(&self, encoding: WeightEncoding) -> (PipelineId, BufferId) {
        self.select_h1024_quant_pipe(
            encoding,
            [
                self.pipelines.swiglu_hadamard1024_q8k_pinned,
                self.pipelines.swiglu_hadamard1024_q8k_unpinned,
                self.pipelines.swiglu_hadamard1024_q8_0_source,
                self.pipelines.swiglu_hadamard1024_q8_0_pinned,
                self.pipelines.swiglu_hadamard1024_q8_0_pinned_native,
            ],
        )
    }

    const fn select_gated_rms_norm_h1024_pipe(
        &self,
        encoding: WeightEncoding,
    ) -> (PipelineId, BufferId) {
        self.select_h1024_quant_pipe(
            encoding,
            [
                self.pipelines.gated_rms_norm_hadamard1024_q8k_pinned,
                self.pipelines.gated_rms_norm_hadamard1024_q8k_unpinned,
                self.pipelines.gated_rms_norm_hadamard1024_q8_0_source,
                self.pipelines.gated_rms_norm_hadamard1024_q8_0_pinned,
                self.pipelines
                    .gated_rms_norm_hadamard1024_q8_0_pinned_native,
            ],
        )
    }

    const fn select_mul_sigmoid_h1024_pipe(
        &self,
        encoding: WeightEncoding,
    ) -> (PipelineId, BufferId) {
        self.select_h1024_quant_pipe(
            encoding,
            [
                self.pipelines.mul_sigmoid_hadamard1024_q8k_pinned,
                self.pipelines.mul_sigmoid_hadamard1024_q8k_unpinned,
                self.pipelines.mul_sigmoid_hadamard1024_q8_0_source,
                self.pipelines.mul_sigmoid_hadamard1024_q8_0_pinned,
                self.pipelines.mul_sigmoid_hadamard1024_q8_0_pinned_native,
            ],
        )
    }

    fn can_fuse_gated_rms_norm_h1024(
        &self,
        output_w: GpuMatrixWeight,
        val_width: usize,
        has_active_lora: bool,
    ) -> bool {
        can_fuse_gated_rms_norm_hadamard1024(
            self.transforms.block,
            &self.geometry,
            output_w,
            val_width,
            has_active_lora,
        )
    }

    fn can_fuse_mul_sigmoid_h1024(&self, output_w: GpuMatrixWeight, q_width: usize) -> bool {
        can_fuse_mul_sigmoid_hadamard1024(self.transforms.block, &self.geometry, output_w, q_width)
    }

    const fn select_fused_ffn_gate_up_swiglu_pipe(
        &self,
        encoding: WeightEncoding,
        tokens: usize,
        splitk: bool,
    ) -> Option<PipelineId> {
        let single_token = tokens == 1;
        let use_splitk = single_token && splitk;
        let pinned = self.resolved_pinned_arithmetic;
        match encoding {
            WeightEncoding::Pq2Q8k => Some(match (single_token, use_splitk, pinned) {
                (true, true, false) => self.pipelines.pq2_q8k_gate_up_swiglu_splitk_unpinned,
                (true, true, true) => self.pipelines.pq2_q8k_gate_up_swiglu_splitk_pinned,
                (true, false, false) => self.pipelines.pq2_q8k_gate_up_swiglu_gemv_unpinned,
                (true, false, true) => self.pipelines.pq2_q8k_gate_up_swiglu_gemv_pinned,
                (false, _, false) => self.pipelines.pq2_q8k_gate_up_swiglu_4tok_unpinned,
                (false, _, true) => self.pipelines.pq2_q8k_gate_up_swiglu_4tok_pinned,
            }),
            WeightEncoding::Pq2Q8_0 => Some(match (single_token, use_splitk, pinned) {
                (true, true, false) => self.pipelines.pq2_q8_0_gate_up_swiglu_splitk_source,
                (true, true, true) => self.pipelines.pq2_q8_0_gate_up_swiglu_splitk_pinned,
                (true, false, false) => self.pipelines.pq2_q8_0_gate_up_swiglu_gemv_source,
                (true, false, true) => self.pipelines.pq2_q8_0_gate_up_swiglu_gemv_pinned,
                (false, _, false) => self.pipelines.pq2_q8_0_gate_up_swiglu_4tok_source,
                (false, _, true) => self.pipelines.pq2_q8_0_gate_up_swiglu_4tok_pinned,
            }),
            WeightEncoding::Ptq1Q8_0 => Some(match (single_token, use_splitk, pinned) {
                (true, true, false) => self.pipelines.ptq1_q8_0_gate_up_swiglu_splitk_source,
                (true, true, true) => self.pipelines.ptq1_q8_0_gate_up_swiglu_splitk_pinned,
                (true, false, false) => self.pipelines.ptq1_q8_0_gate_up_swiglu_gemv_source,
                (true, false, true) => self.pipelines.ptq1_q8_0_gate_up_swiglu_gemv_pinned,
                (false, _, false) => self.pipelines.ptq1_q8_0_gate_up_swiglu_4tok_source,
                (false, _, true) => self.pipelines.ptq1_q8_0_gate_up_swiglu_4tok_pinned,
            }),
            WeightEncoding::Q8_0 | WeightEncoding::F32 => None,
        }
    }

    fn record_fused_ffn_quantize(
        &mut self,
        act_src: BufferId,
        act_buf: BufferId,
        encoding: WeightEncoding,
        cols: usize,
        tokens: usize,
        barrier: bool,
    ) -> Result<(), Error> {
        let cols_u32 = u32::try_from(cols)
            .map_err(|_| Error::ResourceLimit("projection cols exceed u32".to_owned()))?;
        let tokens_u32 = u32::try_from(tokens)
            .map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
        if encoding == WeightEncoding::Pq2Q8k {
            let q8k_pipe = if self.resolved_pinned_arithmetic {
                self.pipelines.proj.quant_q8k_pinned
            } else {
                self.pipelines.proj.quant_q8k_unpinned
            };
            self.batch_recorder.push(
                q8k_pipe,
                &[BufferSpan::whole(act_src), BufferSpan::whole(act_buf)],
                &[cols_u32, tokens_u32],
                checked_grid(&self.device, [cols_u32 / 256, tokens_u32, 1])?,
                barrier,
            );
            return Ok(());
        }
        let q8_blocks = cols_u32 / 32;
        let q8_bufs = [BufferSpan::whole(act_src), BufferSpan::whole(act_buf)];
        if tokens > 1 {
            let q8_pipe = match (self.resolved_pinned_arithmetic, encoding) {
                (false, _) => self.pipelines.quant_q8_0_source_batched,
                (true, WeightEncoding::Ptq1Q8_0) => self.pipelines.quant_q8_0_pinned_native_batched,
                (true, _) => self.pipelines.quant_q8_0_pinned_batched,
            };
            self.batch_recorder.push(
                q8_pipe,
                &q8_bufs,
                &[q8_blocks, tokens_u32],
                checked_grid(
                    &self.device,
                    [q8_blocks.div_ceil(WORKGROUP_X), tokens_u32, 1],
                )?,
                barrier,
            );
        } else {
            let q8_pipe = match (self.resolved_pinned_arithmetic, encoding) {
                (false, _) => self.pipelines.quant_q8_0_source,
                (true, WeightEncoding::Ptq1Q8_0) => self.pipelines.quant_q8_0_pinned_native,
                (true, _) => self.pipelines.quant_q8_0_pinned,
            };
            self.batch_recorder.push(
                q8_pipe,
                &q8_bufs,
                &[q8_blocks],
                checked_grid(&self.device, [q8_blocks.div_ceil(WORKGROUP_X), 1, 1])?,
                barrier,
            );
        }
        Ok(())
    }

    fn prepare_fused_ffn_activation(
        &mut self,
        src_buf: BufferId,
        ffn_gate: GpuMatrixWeight,
        out_buf: BufferId,
        tokens: usize,
        prequantized: Option<PreQuantizedBasis>,
    ) -> Result<BufferId, Error> {
        let is_q8k = ffn_gate.encoding == WeightEncoding::Pq2Q8k;
        let act_buf = if is_q8k {
            self.scratch.act_q8k
        } else {
            self.scratch.act_q8_0
        };
        let basis = ffn_gate.basis();
        let cols = ffn_gate.cols;
        let matched_prequantized = basis == (true, false)
            && cols == self.geometry.embedding
            && match prequantized {
                Some(PreQuantizedBasis::Q8k) => is_q8k,
                Some(PreQuantizedBasis::Q8_0) => !is_q8k,
                None => false,
            };
        if matched_prequantized {
            return Ok(act_buf);
        }

        let tokens_u32 = u32::try_from(tokens)
            .map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
        if self.can_fuse_hadamard_1024(basis, cols, &[(ffn_gate, out_buf)]) {
            let blocks1024 = u32::try_from(cols / 1024)
                .map_err(|_| Error::ResourceLimit("Hadamard1024 grid exceeds u32".to_owned()))?;
            let grid = checked_grid(&self.device, [blocks1024, tokens_u32, 1])?;
            let (sign_buf, push) = self.fused_hadamard1024_push(cols, basis.1)?;
            let pipe = if is_q8k {
                if self.resolved_pinned_arithmetic {
                    self.pipelines.fused_hadamard1024_q8k_pinned
                } else {
                    self.pipelines.fused_hadamard1024_q8k_unpinned
                }
            } else {
                match (self.resolved_pinned_arithmetic, ffn_gate.encoding) {
                    (false, _) => self.pipelines.fused_hadamard1024_q8_0_source,
                    (true, WeightEncoding::Ptq1Q8_0) => {
                        self.pipelines.fused_hadamard1024_q8_0_pinned_native
                    }
                    (true, _) => self.pipelines.fused_hadamard1024_q8_0_pinned,
                }
            };
            self.batch_recorder.push_barrier(
                pipe,
                &[
                    BufferSpan::whole(src_buf),
                    BufferSpan::whole(sign_buf),
                    BufferSpan::whole(act_buf),
                ],
                &push,
                grid,
            );
            return Ok(act_buf);
        }

        let mut sync = ProjectionGroupSync::default();
        let act_src =
            self.apply_forward_basis_transform_tokens(src_buf, cols, basis, tokens, &mut sync)?;
        let barrier = act_src != src_buf || !sync.src_barrier_emitted;
        self.record_fused_ffn_quantize(act_src, act_buf, ffn_gate.encoding, cols, tokens, barrier)?;
        Ok(act_buf)
    }

    fn can_use_fused_ffn_for(
        &self,
        ffn_gate: GpuMatrixWeight,
        ffn_up: GpuMatrixWeight,
        tokens: usize,
    ) -> bool {
        let lora_active = self.multi_rank_scale.is_some_and(|scale| scale != 0.0)
            && (ffn_gate.multi_rank.is_some() || ffn_up.multi_rank.is_some());
        fused_ffn_gate_up_swiglu_grid_limits(
            &self.device.capabilities().compute_limits,
            ffn_gate,
            ffn_up,
            tokens,
            lora_active,
        )
        .is_some()
    }

    fn try_record_fused_ffn_gate_up_swiglu(
        &mut self,
        src_buf: BufferId,
        ffn_gate: GpuMatrixWeight,
        ffn_up: GpuMatrixWeight,
        mid_buf: BufferId,
        tokens: usize,
        prequantized: Option<PreQuantizedBasis>,
    ) -> Result<bool, Error> {
        let lora_active = self.multi_rank_scale.is_some_and(|scale| scale != 0.0)
            && (ffn_gate.multi_rank.is_some() || ffn_up.multi_rank.is_some());
        let Some(grid) = fused_ffn_gate_up_swiglu_grid_limits(
            &self.device.capabilities().compute_limits,
            ffn_gate,
            ffn_up,
            tokens,
            lora_active,
        ) else {
            return Ok(false);
        };
        let blocks_per_row = ffn_gate.cols / 128;
        let splitk = should_use_gate_up_swiglu_splitk_limits(
            &self.device.capabilities().compute_limits,
            tokens,
            ffn_gate.cols,
            ffn_gate.rows,
            blocks_per_row,
        );
        let Some(pipe) =
            self.select_fused_ffn_gate_up_swiglu_pipe(ffn_gate.encoding, tokens, splitk)
        else {
            return Ok(false);
        };
        let act_buf =
            self.prepare_fused_ffn_activation(src_buf, ffn_gate, mid_buf, tokens, prequantized)?;
        let rows_u32 = u32::try_from(ffn_gate.rows)
            .map_err(|_| Error::ResourceLimit("projection rows exceed u32".to_owned()))?;
        let blocks_u32 = u32::try_from(blocks_per_row)
            .map_err(|_| Error::ResourceLimit("blocks_per_row exceed u32".to_owned()))?;
        let tokens_u32 = u32::try_from(tokens)
            .map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
        let words_per_token = if ffn_gate.encoding == WeightEncoding::Pq2Q8k {
            blocks_per_row * Q8K_4PLANE_WORDS_PER_HALF
        } else {
            (ffn_gate.cols / 32) * Q8_0_WORDS_PER_BLOCK
        };
        let act_words = u32::try_from(words_per_token)
            .map_err(|_| Error::ResourceLimit("act_words exceed u32".to_owned()))?;
        self.batch_recorder.push_barrier(
            pipe,
            &[
                ffn_gate.span,
                ffn_up.span,
                BufferSpan::whole(act_buf),
                BufferSpan::whole(mid_buf),
            ],
            &[rows_u32, blocks_u32, tokens_u32, act_words],
            grid,
        );
        Ok(true)
    }

    fn record_ffn_tokens_with_step_offset(
        &mut self,
        layer_idx: usize,
        tokens: usize,
        row_step_offset: usize,
        prequantized: Option<PreQuantizedBasis>,
    ) -> Result<(), Error> {
        self.record_ffn_tokens_inner(layer_idx, tokens, prequantized)?;
        self.record_residual_projection_tokens_with_step_offset(
            self.scratch.delta,
            tokens,
            row_step_offset,
            layer_idx,
            ResidualProjectionSite::FfnDown,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Validates eligibility and records fused single-pass decode gate+up+SwiGLU+H1024+quant and ffn_down."
    )]
    fn try_record_fused_ffn_gate_up_swiglu_h1024_decode(
        &mut self,
        src_buf: BufferId,
        ffn_gate: GpuMatrixWeight,
        ffn_up: GpuMatrixWeight,
        ffn_down: GpuMatrixWeight,
        act_out_buf: BufferId,
        prequantized: Option<PreQuantizedBasis>,
    ) -> Result<bool, Error> {
        let lora_active = self.multi_rank_scale.is_some_and(|scale| scale != 0.0)
            && (ffn_gate.multi_rank.is_some()
                || ffn_up.multi_rank.is_some()
                || ffn_down.multi_rank.is_some());
        let cols = self.geometry.feed_forward;
        if lora_active
            || self.transforms.block != 1024
            || !cols.is_multiple_of(1024)
            || !ffn_down.rotated
            || ffn_down.grouped_ssm
            || ffn_gate.encoding != ffn_up.encoding
            || ffn_gate.encoding != ffn_down.encoding
            || !matches!(
                ffn_gate.encoding,
                WeightEncoding::Pq2Q8k | WeightEncoding::Ptq1Q8_0
            )
            || ffn_gate.basis() != ffn_up.basis()
            || ffn_gate.rows != ffn_up.rows
            || ffn_gate.cols != ffn_up.cols
            || ffn_gate.rows != cols
            || ffn_down.cols != cols
            || ffn_gate.cols == 0
            || !ffn_gate.cols.is_multiple_of(128)
        {
            return Ok(false);
        }
        let cols_u32 = u32::try_from(cols)
            .map_err(|_| Error::ResourceLimit("feed_forward exceeds u32".to_owned()))?;
        let blocks_per_row = ffn_gate.cols / 128;
        let blocks_u32 = u32::try_from(blocks_per_row)
            .map_err(|_| Error::ResourceLimit("blocks_per_row exceed u32".to_owned()))?;
        let blocks1024 = u32::try_from(cols / 1024)
            .map_err(|_| Error::ResourceLimit("Hadamard1024 grid exceeds u32".to_owned()))?;
        let (sign_buf, has_signs) = if let Some(&sb) = self.transforms.sign_buffers.get(&cols) {
            (sb, 1_u32)
        } else {
            (self.scratch.dummy_state, 0_u32)
        };
        let act_in_buf =
            self.prepare_fused_ffn_activation(src_buf, ffn_gate, act_out_buf, 1, prequantized)?;
        // act_out_buf (proj_c) is strictly disjoint from act_in_buf (act_q8k/act_q8_0) and sized
        // >= feed_forward * 4 bytes, which exceeds both Q8_K_4plane and Q8_0 activation footprints.
        let fused_pipe = match (ffn_gate.encoding, self.resolved_pinned_arithmetic) {
            (WeightEncoding::Pq2Q8k, true) => {
                self.pipelines
                    .pq2_q8k_gate_up_swiglu_h1024_q8k_decode_pinned
            }
            (WeightEncoding::Pq2Q8k, false) => {
                self.pipelines
                    .pq2_q8k_gate_up_swiglu_h1024_q8k_decode_unpinned
            }
            (WeightEncoding::Ptq1Q8_0, true) => {
                self.pipelines
                    .ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode_pinned
            }
            (WeightEncoding::Ptq1Q8_0, false) => {
                self.pipelines
                    .ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode_source
            }
            _ => return Ok(false),
        };
        self.batch_recorder.push_barrier(
            fused_pipe,
            &[
                ffn_gate.span,
                ffn_up.span,
                BufferSpan::whole(act_in_buf),
                BufferSpan::whole(sign_buf),
                BufferSpan::whole(act_out_buf),
            ],
            &[cols_u32, blocks_u32, hadamard_norm_bits(1024), has_signs],
            checked_grid(&self.device, [blocks1024, 1, 1])?,
        );
        let down_rows_u32 = u32::try_from(ffn_down.rows)
            .map_err(|_| Error::ResourceLimit("ffn_down rows exceed u32".to_owned()))?;
        let down_blocks = cols / 128;
        let down_blocks_u32 = u32::try_from(down_blocks)
            .map_err(|_| Error::ResourceLimit("ffn_down blocks exceed u32".to_owned()))?;
        let splitk = supports_splitk_gemv(&self.device)
            && ((down_rows_u32 <= 4096 && down_blocks >= 8)
                || (down_rows_u32 <= 12_288 && down_blocks >= 32));
        let (down_pipe, down_act_words) = match ffn_down.encoding {
            WeightEncoding::Pq2Q8k => (
                if splitk {
                    self.pipelines
                        .proj
                        .select_pq2_q8k_decode_splitk(self.resolved_pinned_arithmetic, false)
                } else {
                    self.pipelines.proj.select_pq2_q8k(
                        self.resolved_pinned_arithmetic,
                        BatchTokenPath::Single,
                        false,
                        false,
                    )
                },
                u32::try_from(down_blocks * Q8K_4PLANE_WORDS_PER_HALF).map_err(|_| {
                    Error::ResourceLimit("ffn_down act_words exceed u32".to_owned())
                })?,
            ),
            WeightEncoding::Ptq1Q8_0 => (
                if splitk {
                    self.pipelines
                        .proj
                        .select_ptq1_q8_0_decode_splitk(self.resolved_pinned_arithmetic)
                } else {
                    self.pipelines.proj.select_ptq1_q8_0(
                        self.resolved_pinned_arithmetic,
                        BatchTokenPath::Single,
                        false,
                    )
                },
                u32::try_from((cols / 32) * Q8_0_WORDS_PER_BLOCK).map_err(|_| {
                    Error::ResourceLimit("ffn_down act_words exceed u32".to_owned())
                })?,
            ),
            _ => return Ok(false),
        };
        let down_grid = BatchTokenPath::Single.gemm_grid_for_rows(down_rows_u32, 1, false);
        self.batch_recorder.push_barrier(
            down_pipe,
            &[
                ffn_down.span,
                BufferSpan::whole(act_out_buf),
                BufferSpan::whole(self.scratch.delta),
            ],
            &[down_rows_u32, down_blocks_u32, 1, down_act_words],
            checked_grid(&self.device, down_grid)?,
        );
        Ok(true)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Selects between single-pass fused H1024 decode, fused gate/up+SwiGLU, split H1024, and generic FFN dispatch."
    )]
    fn record_ffn_tokens_inner(
        &mut self,
        layer_idx: usize,
        tokens: usize,
        prequantized: Option<PreQuantizedBasis>,
    ) -> Result<(), Error> {
        let ffn_gate = self.layers[layer_idx].ffn_gate;
        let ffn_up = self.layers[layer_idx].ffn_up;
        let ffn_down = self.layers[layer_idx].ffn_down;

        let gate_out_buf = self.scratch.proj_a;
        let up_out_buf = self.scratch.proj_b;
        let mid_buf = self.scratch.proj_c;

        if tokens == 1
            && self.try_record_fused_ffn_gate_up_swiglu_h1024_decode(
                self.scratch.norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                mid_buf,
                prequantized,
            )?
        {
            return Ok(());
        }

        if self.try_record_fused_ffn_gate_up_swiglu(
            self.scratch.norm,
            ffn_gate,
            ffn_up,
            mid_buf,
            tokens,
            prequantized,
        )? {
            return self.record_projection_group_tokens(
                mid_buf,
                &[(ffn_down, self.scratch.delta)],
                tokens,
            );
        }

        self.record_projection_group_tokens_with_prequantized(
            self.scratch.norm,
            &[(ffn_gate, gate_out_buf), (ffn_up, up_out_buf)],
            tokens,
            prequantized,
        )?;

        let can_fuse_swiglu_h1024 = matches!(
            ffn_down.encoding,
            WeightEncoding::Pq2Q8k
                | WeightEncoding::Pq2Q8_0
                | WeightEncoding::Ptq1Q8_0
                | WeightEncoding::Q8_0
        ) && ffn_down.rotated
            && !ffn_down.grouped_ssm
            && self.transforms.block == 1024
            && self.geometry.feed_forward.is_multiple_of(1024);

        if can_fuse_swiglu_h1024 {
            let cols = self.geometry.feed_forward;
            let cols_u32 = u32::try_from(cols)
                .map_err(|_| Error::ResourceLimit("feed_forward exceeds u32".to_owned()))?;
            let tokens_u32 = u32::try_from(tokens)
                .map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
            let blocks1024 = u32::try_from(cols / 1024)
                .map_err(|_| Error::ResourceLimit("Hadamard1024 grid exceeds u32".to_owned()))?;
            let (sign_buf, has_signs) = if let Some(&sb) = self.transforms.sign_buffers.get(&cols) {
                (sb, 1_u32)
            } else {
                (self.scratch.dummy_state, 0_u32)
            };
            let has_active_lora =
                ffn_down.multi_rank.is_some() && self.multi_rank_scale.is_some_and(|s| s != 0.0);
            let write_mid = u32::from(has_active_lora);
            let (pipe, act_buf) = self.select_swiglu_h1024_pipe(ffn_down.encoding);
            self.batch_recorder.push_barrier(
                pipe,
                &[
                    BufferSpan::whole(gate_out_buf),
                    BufferSpan::whole(up_out_buf),
                    BufferSpan::whole(sign_buf),
                    BufferSpan::whole(act_buf),
                    BufferSpan::whole(mid_buf),
                ],
                &[cols_u32, hadamard_norm_bits(1024), has_signs, write_mid],
                checked_grid(&self.device, [blocks1024, tokens_u32, 1])?,
            );
            self.dispatch_projection_weights(
                mid_buf,
                cols,
                &[(ffn_down, self.scratch.delta)],
                tokens,
            )?;
            if has_active_lora {
                self.record_projection_group_adapters_tokens(
                    mid_buf,
                    &[(ffn_down, self.scratch.delta)],
                    tokens,
                )?;
            }
            return Ok(());
        }

        let total_inter_u32 = u32::try_from(tokens * self.geometry.feed_forward)
            .map_err(|_| Error::ResourceLimit("batched feed_forward exceeds u32".to_owned()))?;
        let swiglu_pipe = if self.resolved_pinned_arithmetic {
            self.pipelines.proj.swiglu_pinned
        } else {
            self.pipelines.proj.swiglu_unpinned
        };
        self.batch_recorder.push_barrier(
            swiglu_pipe,
            &[
                BufferSpan::whole(gate_out_buf),
                BufferSpan::whole(up_out_buf),
                BufferSpan::whole(mid_buf),
            ],
            &[total_inter_u32],
            checked_grid(&self.device, [total_inter_u32.div_ceil(WORKGROUP_X), 1, 1])?,
        );

        self.record_projection_group_tokens(mid_buf, &[(ffn_down, self.scratch.delta)], tokens)?;
        Ok(())
    }

    fn record_final_logits(
        &mut self,
        tile_tokens: usize,
        output_mode: LogitOutputMode,
    ) -> Result<(), Error> {
        let logit_rows = if output_mode == LogitOutputMode::AllLogits {
            tile_tokens
        } else {
            1
        };
        let logit_rows_u32 = u32::try_from(logit_rows)
            .map_err(|_| Error::ResourceLimit("logit row count exceeds u32".to_owned()))?;
        let embed_u32 = u32::try_from(self.geometry.embedding)
            .map_err(|_| Error::ResourceLimit("embedding exceeds u32".to_owned()))?;
        let final_prequantized = if self.layers.is_empty() {
            let hidden_src = if tile_tokens > 1 && logit_rows == 1 {
                let last_off =
                    u32::try_from((tile_tokens - 1) * self.geometry.embedding).map_err(|_| {
                        Error::ResourceLimit("last hidden offset exceeds u32".to_owned())
                    })?;
                self.record_copy_slice(
                    self.scratch.hidden,
                    last_off,
                    self.scratch.proj_a,
                    embed_u32,
                    true,
                )?;
                self.scratch.proj_a
            } else {
                self.scratch.hidden
            };
            self.push_rms_norm_barrier(
                BufferSpan::whole(hidden_src),
                BufferSpan::whole(self.output_norm_w),
                BufferSpan::whole(self.scratch.norm),
                self.geometry.embedding,
                logit_rows_u32,
                self.geometry.epsilon.to_bits(),
            )?;
            None
        } else {
            let eps_bits = self.geometry.epsilon.to_bits();
            let prequantized = self.try_push_fused_add_rms_norm_hadamard1024(
                self.output_norm_w,
                &[(self.output_weight, self.scratch.logits)],
                true,
                logit_rows,
                eps_bits,
                true,
            )?;
            if prequantized.is_none() {
                self.push_add_rms_norm_barrier(
                    BufferSpan::whole(self.scratch.hidden),
                    BufferSpan::whole(self.scratch.delta),
                    BufferSpan::whole(self.output_norm_w),
                    BufferSpan::whole(self.scratch.norm),
                    self.geometry.embedding,
                    logit_rows_u32,
                    eps_bits,
                )?;
            }
            prequantized
        };
        self.record_projection_group_tokens_with_prequantized(
            self.scratch.norm,
            &[(self.output_weight, self.scratch.logits)],
            logit_rows,
            final_prequantized,
        )?;
        if output_mode == LogitOutputMode::Argmax {
            let vocab_u32 = u32::try_from(self.geometry.vocabulary)
                .map_err(|_| Error::ResourceLimit("vocabulary exceeds u32".to_owned()))?;
            let partials_wg = vocab_u32.div_ceil(256).max(1);
            self.batch_recorder.push_barrier(
                self.pipelines.vocab_argmax_stage1,
                &[
                    BufferSpan::whole(self.scratch.logits),
                    BufferSpan::whole(self.scratch.argmax_partials),
                ],
                &[vocab_u32],
                checked_grid(&self.device, [partials_wg, 1, 1])?,
            );
            self.batch_recorder.push_barrier(
                self.pipelines.vocab_argmax_stage2,
                &[
                    BufferSpan::whole(self.scratch.argmax_partials),
                    BufferSpan::whole(self.scratch.argmax_out),
                ],
                &[partials_wg],
                checked_grid(&self.device, [1, 1, 1])?,
            );
        } else if let LogitOutputMode::TopK(keep) = output_mode {
            self.record_compact_vocab(keep)?;
        }
        Ok(())
    }

    fn record_compact_vocab(&mut self, keep: usize) -> Result<(), Error> {
        let pipeline = self.pipelines.vocab_top_k_tiles.ok_or(Error::Unsupported)?;
        let scratch = self
            .scratch
            .compact_vocab
            .as_ref()
            .ok_or(Error::Unsupported)?;
        let keep = u32::try_from(keep)
            .map_err(|_| Error::ResourceLimit("compact vocabulary cutoff exceeds u32".into()))?;
        let mut count = u32::try_from(self.geometry.vocabulary)
            .map_err(|_| Error::ResourceLimit("vocabulary exceeds u32".into()))?;
        let mut stride = VOCAB_SORT_TILE;
        let mut source = self.scratch.logits;
        let mut bank = 0;
        let mut merge = 0;
        loop {
            let groups = count.div_ceil(stride);
            let output = if groups == 1 {
                scratch.output
            } else {
                scratch.candidates[bank]
            };
            self.batch_recorder.push_barrier(
                pipeline,
                &[BufferSpan::whole(source), BufferSpan::whole(output)],
                &[count, stride, keep, merge],
                checked_grid(&self.device, [groups, 1, 1])?,
            );
            if groups == 1 {
                return Ok(());
            }
            count = groups * keep;
            stride = (VOCAB_SORT_TILE / keep) * keep;
            source = output;
            bank ^= 1;
            merge = 1;
        }
    }

    fn read_compact_vocab(&self, out: &mut [(u32, f32)]) -> Result<(), Error> {
        let scratch = self
            .scratch
            .compact_vocab
            .as_ref()
            .ok_or(Error::Unsupported)?;
        let mut raw = [0; (MAX_COMPACT_TOP_K + 1) * COMPACT_PAIR_BYTES];
        let used = &mut raw[..out.len() * COMPACT_PAIR_BYTES];
        self.device.read_buffer_bytes(scratch.output, used)?;
        let (pairs, _) = used.as_chunks::<COMPACT_PAIR_BYTES>();
        for (slot, &[a, b, c, d, e, f, g, h]) in out.iter_mut().zip(pairs) {
            let value = f32::from_le_bytes([a, b, c, d]);
            let id = u32::from_le_bytes([e, f, g, h]);
            if !value.is_finite()
                || !usize::try_from(id).is_ok_and(|id| id < self.geometry.vocabulary)
            {
                return Err(Error::InvalidInput(
                    "GPU batched graph produced invalid compact logits".to_owned(),
                ));
            }
            *slot = (id, value);
        }
        Ok(())
    }
}

const MAX_STACK_PROJECTION_TARGETS: usize = 8;

fn with_filtered_targets<T: Copy, F, R>(
    items: &[T],
    mut predicate: impl FnMut(&T) -> bool,
    f: F,
) -> Result<R, Error>
where
    F: FnOnce(&[T]) -> Result<R, Error>,
{
    with_mapped_filtered_targets(items, |item| predicate(item).then_some(*item), f)
}

fn with_mapped_filtered_targets<T, U: Copy, F, R>(
    items: &[T],
    mut map_fn: impl FnMut(&T) -> Option<U>,
    f: F,
) -> Result<R, Error>
where
    F: FnOnce(&[U]) -> Result<R, Error>,
{
    let Some((first_idx, first_val)) = items
        .iter()
        .enumerate()
        .find_map(|(idx, item)| map_fn(item).map(|mapped| (idx, mapped)))
    else {
        return f(&[]);
    };
    if items.len() <= MAX_STACK_PROJECTION_TARGETS {
        let mut stack = [first_val; MAX_STACK_PROJECTION_TARGETS];
        stack[0] = first_val;
        let mut len = 1_usize;
        for item in &items[first_idx + 1..] {
            if let Some(mapped) = map_fn(item) {
                stack[len] = mapped;
                len += 1;
            }
        }
        return f(&stack[..len]);
    }
    let mut heap = Vec::with_capacity(items.len() - first_idx);
    heap.push(first_val);
    for item in &items[first_idx + 1..] {
        if let Some(mapped) = map_fn(item) {
            heap.push(mapped);
        }
    }
    f(&heap)
}

fn with_active_lora_targets<F, R>(targets: &[(GpuMatrixWeight, BufferId)], f: F) -> Result<R, Error>
where
    F: FnOnce(&[(GpuLoraFactor, BufferId)]) -> Result<R, Error>,
{
    with_mapped_filtered_targets(
        targets,
        |&(weight, out_buf)| weight.multi_rank.map(|lora| (lora, out_buf)),
        f,
    )
}

fn fused_ffn_gate_up_swiglu_grid_limits(
    limits: &crate::VulkanComputeLimits,
    ffn_gate: GpuMatrixWeight,
    ffn_up: GpuMatrixWeight,
    tokens: usize,
    lora_active: bool,
) -> Option<[u32; 3]> {
    if !(1..=FUSED_FFN_GATE_UP_SWIGLU_MAX_TOKENS).contains(&tokens)
        || lora_active
        || ffn_gate.encoding != ffn_up.encoding
        || !matches!(
            ffn_gate.encoding,
            WeightEncoding::Pq2Q8k | WeightEncoding::Pq2Q8_0 | WeightEncoding::Ptq1Q8_0
        )
        || ffn_gate.basis() != ffn_up.basis()
        || ffn_gate.rows != ffn_up.rows
        || ffn_gate.cols != ffn_up.cols
        || ffn_gate.rows == 0
        || ffn_gate.cols == 0
        || !ffn_gate.cols.is_multiple_of(128)
    {
        return None;
    }
    let rows_u32 = u32::try_from(ffn_gate.rows).ok()?;
    let tokens_u32 = u32::try_from(tokens).ok()?;
    let grid = [rows_u32.div_ceil(WORKGROUP_X), tokens_u32.div_ceil(4), 1];
    checked_grid_limits(limits, grid).ok()
}

#[derive(Clone, Copy)]
struct LoraDispatchPipelines {
    f32_matvec: PipelineId,
    f32_matvec_vec4: PipelineId,
    f32_gemm_batched: PipelineId,
    f32_gemm_batched_vec4: PipelineId,
    f32_gemm_32tok_vec4: PipelineId,
    f16_matvec: PipelineId,
    f16_gemm_batched: PipelineId,
    lora_b_accum: PipelineId,
    lora_b_accum_batched: PipelineId,
    lora_b_accum_f16: PipelineId,
    lora_b_accum_batched_f16: PipelineId,
    supports_32tok_gemm: bool,
}

impl LoraDispatchPipelines {
    const fn from_executor(pipelines: &VulkanLayerPipelines, device: &AdrenoVulkanDevice) -> Self {
        Self {
            f32_matvec: pipelines.f32_matvec,
            f32_matvec_vec4: pipelines.f32_matvec_vec4,
            f32_gemm_batched: pipelines.f32_gemm_batched,
            f32_gemm_batched_vec4: pipelines.f32_gemm_batched_vec4,
            f32_gemm_32tok_vec4: pipelines.f32_gemm_32tok_vec4,
            f16_matvec: pipelines.f16_matvec,
            f16_gemm_batched: pipelines.f16_gemm_batched,
            lora_b_accum: pipelines.lora_b_accum,
            lora_b_accum_batched: pipelines.lora_b_accum_batched,
            lora_b_accum_f16: pipelines.lora_b_accum_f16,
            lora_b_accum_batched_f16: pipelines.lora_b_accum_batched_f16,
            supports_32tok_gemm: supports_32tok_gemm(device),
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Records an F32 projection or F32 LoRA-A dispatch into any CommandBatchRecorder."
)]
fn push_f32_projection_to_batch(
    batch: &mut CommandBatchRecorder,
    limits: &crate::VulkanComputeLimits,
    pipes: LoraDispatchPipelines,
    weight_span: BufferSpan,
    act_buf: BufferId,
    out_buf: BufferId,
    shape: [usize; 2],
    tokens: usize,
    barrier_before: bool,
) -> Result<(), Error> {
    let [cols, rows] = shape;
    let cols_u32 = u32::try_from(cols)
        .map_err(|_| Error::ResourceLimit("projection cols exceed u32".to_owned()))?;
    let rows_u32 = u32::try_from(rows)
        .map_err(|_| Error::ResourceLimit("projection rows exceed u32".to_owned()))?;
    let tokens_u32 =
        u32::try_from(tokens).map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
    let (kind, tok_tiles_y) =
        select_f32_gemm_dispatch(tokens, cols, weight_span.offset, pipes.supports_32tok_gemm);
    let pipe = match kind {
        F32GemmKernel::MatvecScalar => pipes.f32_matvec,
        F32GemmKernel::MatvecVec4 => pipes.f32_matvec_vec4,
        F32GemmKernel::Gemm4Scalar => pipes.f32_gemm_batched,
        F32GemmKernel::Gemm4Vec4 => pipes.f32_gemm_batched_vec4,
        F32GemmKernel::Gemm32Vec4 => pipes.f32_gemm_32tok_vec4,
    };
    let push_2 = [cols_u32, rows_u32];
    let push_3 = [cols_u32, rows_u32, tokens_u32];
    let push = if tokens == 1 {
        &push_2[..]
    } else {
        &push_3[..]
    };
    batch.push(
        pipe,
        &[
            weight_span,
            BufferSpan::whole(act_buf),
            BufferSpan::whole(out_buf),
        ],
        push,
        checked_grid_limits(limits, [rows_u32, tok_tiles_y, 1])?,
        barrier_before,
    );
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Records a LoRA A projection reading immutable src_buf into a disjoint rank buffer."
)]
fn push_linear_lora_a_to_batch(
    batch: &mut CommandBatchRecorder,
    limits: &crate::VulkanComputeLimits,
    pipes: LoraDispatchPipelines,
    src_buf: BufferId,
    ranks_buf: BufferId,
    lora: GpuLoraFactor,
    tokens: usize,
    barrier_before: bool,
) -> Result<(), Error> {
    if !lora.is_f16 {
        return push_f32_projection_to_batch(
            batch,
            limits,
            pipes,
            lora.a_span,
            src_buf,
            ranks_buf,
            [lora.in_features, lora.rank],
            tokens,
            barrier_before,
        );
    }
    let in_u32 = u32::try_from(lora.in_features)
        .map_err(|_| Error::ResourceLimit("LoRA in_features exceeds u32".to_owned()))?;
    let rank_u32 = u32::try_from(lora.rank)
        .map_err(|_| Error::ResourceLimit("LoRA rank exceeds u32".to_owned()))?;
    let tokens_u32 =
        u32::try_from(tokens).map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;

    // `src_buf` holds unrotated original activations across the whole projection group.
    if tokens == 1 {
        batch.push(
            pipes.f16_matvec,
            &[
                lora.a_span,
                BufferSpan::whole(src_buf),
                BufferSpan::whole(ranks_buf),
            ],
            &[in_u32, rank_u32],
            checked_grid_limits(limits, [rank_u32, 1, 1])?,
            barrier_before,
        );
    } else {
        let tok_tiles = tokens_u32.div_ceil(4);
        batch.push(
            pipes.f16_gemm_batched,
            &[
                lora.a_span,
                BufferSpan::whole(src_buf),
                BufferSpan::whole(ranks_buf),
            ],
            &[in_u32, rank_u32, tokens_u32],
            checked_grid_limits(limits, [rank_u32, tok_tiles, 1])?,
            barrier_before,
        );
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Records a LoRA B accumulation from rank buffer into target out_buf."
)]
fn push_linear_lora_b_to_batch(
    batch: &mut CommandBatchRecorder,
    limits: &crate::VulkanComputeLimits,
    pipes: LoraDispatchPipelines,
    ranks_buf: BufferId,
    out_buf: BufferId,
    lora: GpuLoraFactor,
    user_scale: f32,
    tokens: usize,
    barrier_before: bool,
) -> Result<(), Error> {
    let effective_scale = user_scale * lora.scaling;
    if !effective_scale.is_finite() {
        return Err(Error::InvalidInput(
            "non-finite effective GPU LoRA scale".to_owned(),
        ));
    }
    let out_u32 = u32::try_from(lora.out_features)
        .map_err(|_| Error::ResourceLimit("LoRA out_features exceeds u32".to_owned()))?;
    let rank_u32 = u32::try_from(lora.rank)
        .map_err(|_| Error::ResourceLimit("LoRA rank exceeds u32".to_owned()))?;
    let tokens_u32 =
        u32::try_from(tokens).map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
    let grid_x = if lora.is_f16 {
        out_u32.div_ceil(2).div_ceil(WORKGROUP_X)
    } else {
        out_u32.div_ceil(WORKGROUP_X)
    };

    if tokens == 1 {
        let pipe = if lora.is_f16 {
            pipes.lora_b_accum_f16
        } else {
            pipes.lora_b_accum
        };
        batch.push(
            pipe,
            &[
                lora.b_span,
                BufferSpan::whole(ranks_buf),
                BufferSpan::whole(out_buf),
            ],
            &[out_u32, rank_u32, effective_scale.to_bits()],
            checked_grid_limits(limits, [grid_x, 1, 1])?,
            barrier_before,
        );
    } else {
        let tok_tiles = tokens_u32.div_ceil(4);
        let pipe = if lora.is_f16 {
            pipes.lora_b_accum_batched_f16
        } else {
            pipes.lora_b_accum_batched
        };
        batch.push(
            pipe,
            &[
                lora.b_span,
                BufferSpan::whole(ranks_buf),
                BufferSpan::whole(out_buf),
            ],
            &[out_u32, rank_u32, tokens_u32, effective_scale.to_bits()],
            checked_grid_limits(limits, [grid_x, tok_tiles, 1])?,
            barrier_before,
        );
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Schedules non-blocking LoRA A dispatches across disjoint rank buffers followed by concurrent LoRA B accumulations."
)]
fn record_projection_group_adapters_to_batch(
    batch: &mut CommandBatchRecorder,
    limits: &crate::VulkanComputeLimits,
    pipes: LoraDispatchPipelines,
    src_buf: BufferId,
    rank_bufs: [BufferId; 4],
    targets: &[(GpuMatrixWeight, BufferId)],
    scale: f32,
    tokens: usize,
) -> Result<(), Error> {
    with_active_lora_targets(targets, |active| {
        if active.is_empty() {
            return Ok(());
        }
        for (chunk_idx, chunk) in active.chunks(rank_bufs.len()).enumerate() {
            for (idx, &(lora, _)) in chunk.iter().enumerate() {
                push_linear_lora_a_to_batch(
                    batch,
                    limits,
                    pipes,
                    src_buf,
                    rank_bufs[idx],
                    lora,
                    tokens,
                    idx == 0 && chunk_idx > 0,
                )?;
            }
            for (idx, &(lora, out_buf)) in chunk.iter().enumerate() {
                push_linear_lora_b_to_batch(
                    batch,
                    limits,
                    pipes,
                    rank_bufs[idx],
                    out_buf,
                    lora,
                    scale,
                    tokens,
                    idx == 0,
                )?;
            }
        }
        Ok(())
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "Packs f32 activations to padded f16 B layout for CoopMat without owning executor state."
)]
fn push_pack_b_f16_coopmat_to_batch(
    batch: &mut CommandBatchRecorder,
    limits: &crate::VulkanComputeLimits,
    cm: CoopMatPipelines,
    src_f32_buf: BufferId,
    b_f16_scratch: BufferId,
    cols: usize,
    tokens: usize,
    barrier_before: bool,
) -> Result<(u32, u32), Error> {
    let cols_u32 = u32::try_from(cols)
        .map_err(|_| Error::ResourceLimit("coopmat cols exceed u32".to_owned()))?;
    let tokens_u32 = u32::try_from(tokens)
        .map_err(|_| Error::ResourceLimit("coopmat tokens exceed u32".to_owned()))?;
    let k_padded = cols_u32.div_ceil(cm.k_tile) * cm.k_tile;
    let n_padded = tokens_u32.div_ceil(cm.n_tile) * cm.n_tile;
    let pack_elems = k_padded
        .checked_mul(n_padded)
        .ok_or_else(|| Error::ResourceLimit("coopmat B pack elements overflow".to_owned()))?;
    batch.push(
        cm.pack_b_f16,
        &[
            BufferSpan::whole(src_f32_buf),
            BufferSpan::whole(b_f16_scratch),
        ],
        &[tokens_u32, cols_u32, k_padded, n_padded],
        checked_grid_limits(limits, [pack_elems.div_ceil(64), 1, 1])?,
        barrier_before,
    );
    Ok((k_padded, n_padded))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Records one PQ2_0 or PTQ1_0 x f16 CoopMat GEMM stage with explicit barrier and padded B dimensions."
)]
fn push_coopmat_gemm_to_batch(
    batch: &mut CommandBatchRecorder,
    limits: &crate::VulkanComputeLimits,
    cm: CoopMatPipelines,
    gemm_pipe: PipelineId,
    weight_span: BufferSpan,
    rows: usize,
    cols: usize,
    b_f16_scratch: BufferId,
    out_buf: BufferId,
    tokens: usize,
    k_padded: u32,
    n_padded: u32,
    barrier_before: bool,
) -> Result<(), Error> {
    let rows_u32 = u32::try_from(rows)
        .map_err(|_| Error::ResourceLimit("coopmat rows exceed u32".to_owned()))?;
    let tokens_u32 = u32::try_from(tokens)
        .map_err(|_| Error::ResourceLimit("coopmat tokens exceed u32".to_owned()))?;
    let blocks_u32 = u32::try_from(cols / 128)
        .map_err(|_| Error::ResourceLimit("coopmat blocks exceed u32".to_owned()))?;
    batch.push(
        gemm_pipe,
        &[
            weight_span,
            BufferSpan::whole(b_f16_scratch),
            BufferSpan::whole(out_buf),
        ],
        &[rows_u32, blocks_u32, tokens_u32, k_padded, n_padded],
        checked_grid_limits(
            limits,
            [
                rows_u32.div_ceil(cm.m_tile),
                tokens_u32.div_ceil(cm.n_tile),
                1,
            ],
        )?,
        barrier_before,
    );
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Records one PQ2_0 x f16 CoopMat GEMM stage with explicit barrier and padded B dimensions."
)]
fn push_pq2_coopmat_gemm_to_batch(
    batch: &mut CommandBatchRecorder,
    limits: &crate::VulkanComputeLimits,
    cm: CoopMatPipelines,
    weight_span: BufferSpan,
    rows: usize,
    cols: usize,
    b_f16_scratch: BufferId,
    out_buf: BufferId,
    tokens: usize,
    k_padded: u32,
    n_padded: u32,
    barrier_before: bool,
) -> Result<(), Error> {
    push_coopmat_gemm_to_batch(
        batch,
        limits,
        cm,
        cm.pq2_q8k_gemm,
        weight_span,
        rows,
        cols,
        b_f16_scratch,
        out_buf,
        tokens,
        k_padded,
        n_padded,
        barrier_before,
    )
}

fn coopmat_prefill_dispatch_plan(
    caps: &VulkanDeviceCapabilities,
    use_coopmat_prefill: bool,
    coopmat: Option<CoopMatPipelines>,
    b_f16_scratch: Option<BufferId>,
    group: &[(GpuMatrixWeight, BufferId)],
    tokens: usize,
) -> Option<(CoopMatPipelines, BufferId)> {
    if !use_coopmat_prefill || group.is_empty() {
        return None;
    }
    let cm = coopmat?;
    let scratch = b_f16_scratch?;
    let tokens_u32 = u32::try_from(tokens).ok()?;
    let n_padded = tokens_u32.div_ceil(cm.n_tile) * cm.n_tile;
    let max_wg = caps.compute_limits.max_compute_work_group_count;
    let all_qualify = group.iter().all(|(w, _)| {
        if !matches!(
            w.encoding,
            WeightEncoding::Pq2Q8k | WeightEncoding::Ptq1Q8_0
        ) || can_use_coopmat_prefill(caps, tokens, w.rows, w.cols).is_none()
        {
            return false;
        }
        let Ok(rows_u32) = u32::try_from(w.rows) else {
            return false;
        };
        let Ok(cols_u32) = u32::try_from(w.cols) else {
            return false;
        };
        let k_padded = cols_u32.div_ceil(cm.k_tile) * cm.k_tile;
        let Some(pack_elems) = k_padded.checked_mul(n_padded) else {
            return false;
        };
        pack_elems.div_ceil(64) <= max_wg[0]
            && rows_u32.div_ceil(cm.m_tile) <= max_wg[0]
            && tokens_u32.div_ceil(cm.n_tile) <= max_wg[1]
    });
    all_qualify.then_some((cm, scratch))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shares one pack_b_f16 dispatch across all eligible PQ2_0/PTQ1_0 siblings with barrier_before=false on idx>0."
)]
fn record_coopmat_subgroup_into_batch(
    batch: &mut CommandBatchRecorder,
    limits: &crate::VulkanComputeLimits,
    cm: CoopMatPipelines,
    b_f16_scratch: BufferId,
    act_buf: BufferId,
    src_buf: BufferId,
    cols: usize,
    group: &[(GpuMatrixWeight, BufferId)],
    tokens: usize,
    sync: &mut ProjectionGroupSync,
) -> Result<(), Error> {
    let pack_barrier = act_buf != src_buf || !sync.src_barrier_emitted || sync.used_b_f16;
    let (k_padded, n_padded) = push_pack_b_f16_coopmat_to_batch(
        batch,
        limits,
        cm,
        act_buf,
        b_f16_scratch,
        cols,
        tokens,
        pack_barrier,
    )?;
    sync.src_barrier_emitted = true;
    sync.used_b_f16 = true;
    for (idx, &(weight, out_buf)) in group.iter().enumerate() {
        let gemm_pipe = match weight.encoding {
            WeightEncoding::Pq2Q8k => cm.pq2_q8k_gemm,
            WeightEncoding::Ptq1Q8_0 => cm.ptq1_q8_0_gemm,
            _ => {
                return Err(Error::InvalidInput(
                    "unsupported CoopMat weight encoding".to_owned(),
                ));
            }
        };
        push_coopmat_gemm_to_batch(
            batch,
            limits,
            cm,
            gemm_pipe,
            weight.span,
            weight.rows,
            weight.cols,
            b_f16_scratch,
            out_buf,
            tokens,
            k_padded,
            n_padded,
            idx == 0,
        )?;
    }
    Ok(())
}

impl VulkanBatchedGraphExecutor {
    fn try_push_fused_add_rms_norm_hadamard1024(
        &mut self,
        norm_w: BufferId,
        targets: &[(GpuMatrixWeight, BufferId)],
        allow_skip_norm_out: bool,
        tokens: usize,
        eps_bits: u32,
        allow_coopmat_override: bool,
    ) -> Result<Option<PreQuantizedBasis>, Error> {
        let dim = self.geometry.embedding;
        let Some(plan) = plan_fused_add_rms_norm_hadamard1024_for(
            self.transforms.block,
            dim,
            tokens,
            targets,
            self.resolved_pinned_arithmetic,
        ) else {
            return Ok(None);
        };
        if allow_coopmat_override
            && with_filtered_targets(
                targets,
                |(w, _)| w.basis() == (true, false),
                |rot_group| Ok(self.coopmat_subgroup_plan(rot_group, tokens).is_some()),
            )?
        {
            return Ok(None);
        }

        let dim_u32 = u32::try_from(dim)
            .map_err(|_| Error::ResourceLimit("add_rms_norm dim exceeds u32".to_owned()))?;
        let tokens_u32 = u32::try_from(tokens)
            .map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
        let (sign_buf, has_signs) = if let Some(&sb) = self.transforms.sign_buffers.get(&dim) {
            (sb, 1_u32)
        } else {
            (self.scratch.dummy_state, 0_u32)
        };
        let has_active_lora = self.multi_rank_scale.is_some_and(|s| s != 0.0);
        let needs_norm_out = !allow_skip_norm_out
            || targets.iter().any(|(w, _)| {
                !w.rotated || w.grouped_ssm || (w.multi_rank.is_some() && has_active_lora)
            });
        let write_norm = u32::from(needs_norm_out);

        let use_dual_wave = supports_512_add_rms_norm_hadamard1024(&self.device);
        let (pipe, act_buf) = match plan.basis {
            PreQuantizedBasis::Q8k => {
                let pipe = match (use_dual_wave, self.resolved_pinned_arithmetic) {
                    (true, true) => self.pipelines.add_rms_norm_hadamard1024_512_q8k_pinned,
                    (true, false) => self.pipelines.add_rms_norm_hadamard1024_512_q8k_unpinned,
                    (false, true) => self.pipelines.add_rms_norm_hadamard1024_q8k_pinned,
                    (false, false) => self.pipelines.add_rms_norm_hadamard1024_q8k_unpinned,
                };
                (pipe, self.scratch.act_q8k)
            }
            PreQuantizedBasis::Q8_0 => {
                let pipe = match (
                    use_dual_wave,
                    self.resolved_pinned_arithmetic,
                    plan.needs_ptq1,
                ) {
                    (true, false, _) => self.pipelines.add_rms_norm_hadamard1024_512_q8_0_source,
                    (true, true, true) => {
                        self.pipelines
                            .add_rms_norm_hadamard1024_512_q8_0_pinned_native
                    }
                    (true, true, false) => self.pipelines.add_rms_norm_hadamard1024_512_q8_0_pinned,
                    (false, false, _) => self.pipelines.add_rms_norm_hadamard1024_q8_0_source,
                    (false, true, true) => {
                        self.pipelines.add_rms_norm_hadamard1024_q8_0_pinned_native
                    }
                    (false, true, false) => self.pipelines.add_rms_norm_hadamard1024_q8_0_pinned,
                };
                (pipe, self.scratch.act_q8_0)
            }
        };

        self.batch_recorder.push_barrier(
            pipe,
            &[
                BufferSpan::whole(self.scratch.hidden),
                BufferSpan::whole(self.scratch.delta),
                BufferSpan::whole(norm_w),
                BufferSpan::whole(self.scratch.norm),
                BufferSpan::whole(sign_buf),
                BufferSpan::whole(act_buf),
            ],
            &[
                dim_u32,
                eps_bits,
                hadamard_norm_bits(1024),
                has_signs,
                write_norm,
            ],
            checked_grid(&self.device, [1, tokens_u32, 1])?,
        );
        Ok(Some(plan.basis))
    }

    fn record_projection_group_tokens(
        &mut self,
        src_buf: BufferId,
        targets: &[(GpuMatrixWeight, BufferId)],
        tokens: usize,
    ) -> Result<(), Error> {
        self.record_projection_group_tokens_with_prequantized(src_buf, targets, tokens, None)
    }

    fn record_projection_group_tokens_with_prequantized(
        &mut self,
        src_buf: BufferId,
        targets: &[(GpuMatrixWeight, BufferId)],
        tokens: usize,
        prequantized: Option<PreQuantizedBasis>,
    ) -> Result<(), Error> {
        if targets.is_empty() {
            return Ok(());
        }
        // Group sibling projections by `(rotated, grouped_ssm)` basis, emitting unrotated
        // siblings first so `src_buf` stays read-only across both basis groups.
        let mut bases: [(bool, bool); 4] = [(false, false); 4];
        let mut base_count = 0_usize;
        for (weight, _) in targets {
            let b = weight.basis();
            if !bases[..base_count].contains(&b) {
                bases[base_count] = b;
                base_count += 1;
            }
        }
        if base_count > 1 {
            bases[..base_count].sort_unstable();
        }

        let mut sync = ProjectionGroupSync::default();
        for &basis in &bases[..base_count] {
            with_filtered_targets(
                targets,
                |(w, _)| w.basis() == basis,
                |group| {
                    self.record_basis_projection_subgroup_tokens(
                        src_buf,
                        basis,
                        group,
                        tokens,
                        &mut sync,
                        prequantized,
                    )
                },
            )?;
        }
        self.record_projection_group_adapters_tokens(src_buf, targets, tokens)
    }

    fn record_projection_group_adapters_tokens(
        &mut self,
        src_buf: BufferId,
        targets: &[(GpuMatrixWeight, BufferId)],
        tokens: usize,
    ) -> Result<(), Error> {
        let Some(scale) = self.multi_rank_scale.filter(|&s| s != 0.0) else {
            return Ok(());
        };
        let rank_bufs = [
            self.scratch.lora_ranks,
            self.scratch.lora_ranks_staging[0],
            self.scratch.lora_ranks_staging[1],
            self.scratch.lora_ranks_staging[2],
        ];
        let pipes = LoraDispatchPipelines::from_executor(&self.pipelines, &self.device);
        record_projection_group_adapters_to_batch(
            &mut self.batch_recorder,
            &self.device.capabilities().compute_limits,
            pipes,
            src_buf,
            rank_bufs,
            targets,
            scale,
            tokens,
        )
    }

    fn push_f32_projection_dispatch(
        &mut self,
        weight_span: BufferSpan,
        act_buf: BufferId,
        out_buf: BufferId,
        shape: [usize; 2],
        tokens: usize,
        barrier_before: bool,
    ) -> Result<(), Error> {
        let pipes = LoraDispatchPipelines::from_executor(&self.pipelines, &self.device);
        push_f32_projection_to_batch(
            &mut self.batch_recorder,
            &self.device.capabilities().compute_limits,
            pipes,
            weight_span,
            act_buf,
            out_buf,
            shape,
            tokens,
            barrier_before,
        )
    }

    fn can_fuse_hadamard_1024(
        &self,
        basis: (bool, bool),
        cols: usize,
        group: &[(GpuMatrixWeight, BufferId)],
    ) -> bool {
        can_fuse_hadamard_1024_for(self.transforms.block, &self.geometry, basis, cols, group)
    }

    fn fused_hadamard1024_push(
        &self,
        cols: usize,
        grouped_ssm: bool,
    ) -> Result<(BufferId, [u32; 7]), Error> {
        let cols_u32 = u32::try_from(cols)
            .map_err(|_| Error::ResourceLimit("transform width exceeds u32".to_owned()))?;
        let (sign_buf, has_signs) = if let Some(&sb) = self.transforms.sign_buffers.get(&cols) {
            (sb, 1_u32)
        } else {
            (self.scratch.dummy_state, 0_u32)
        };
        let (use_permute, kh, rep, hd) = if grouped_ssm {
            let kh = u32::try_from(self.geometry.ssm_keys)
                .map_err(|_| Error::ResourceLimit("ssm_keys exceeds u32".to_owned()))?;
            let rep = u32::try_from(self.geometry.ssm_values / self.geometry.ssm_keys)
                .map_err(|_| Error::ResourceLimit("repetitions exceeds u32".to_owned()))?;
            let hd = u32::try_from(self.geometry.ssm_head)
                .map_err(|_| Error::ResourceLimit("ssm_head exceeds u32".to_owned()))?;
            (1_u32, kh, rep, hd)
        } else {
            (0_u32, 1_u32, 1_u32, 1_u32)
        };
        Ok((
            sign_buf,
            [
                cols_u32,
                hadamard_norm_bits(1024),
                has_signs,
                use_permute,
                kh,
                rep,
                hd,
            ],
        ))
    }

    fn record_basis_projection_subgroup_tokens(
        &mut self,
        src_buf: BufferId,
        basis: (bool, bool),
        group: &[(GpuMatrixWeight, BufferId)],
        tokens: usize,
        sync: &mut ProjectionGroupSync,
        prequantized: Option<PreQuantizedBasis>,
    ) -> Result<(), Error> {
        let cols = group[0].0.cols;
        let fused_h1024 = self.can_fuse_hadamard_1024(basis, cols, group);
        let needs_q8k = group
            .iter()
            .any(|(w, _)| w.encoding == WeightEncoding::Pq2Q8k);
        let needs_q8_0_source_or_pinned = group
            .iter()
            .any(|(w, _)| matches!(w.encoding, WeightEncoding::Pq2Q8_0 | WeightEncoding::Q8_0));
        let needs_ptq1_q8_0 = group
            .iter()
            .any(|(w, _)| w.encoding == WeightEncoding::Ptq1Q8_0);

        if basis == (true, false)
            && cols == self.geometry.embedding
            && !group.iter().any(|(w, _)| w.encoding == WeightEncoding::F32)
        {
            let matched = match prequantized {
                Some(PreQuantizedBasis::Q8k) => {
                    needs_q8k && !needs_q8_0_source_or_pinned && !needs_ptq1_q8_0
                }
                Some(PreQuantizedBasis::Q8_0) => {
                    !needs_q8k
                        && (needs_q8_0_source_or_pinned || needs_ptq1_q8_0)
                        && !(needs_q8_0_source_or_pinned
                            && needs_ptq1_q8_0
                            && self.resolved_pinned_arithmetic)
                }
                None => false,
            };
            if let Some(basis_kind) = prequantized.filter(|_| matched) {
                let first_barrier = sync.consume_prequantized_first_barrier(basis_kind);
                return self.dispatch_projection_weights_with_first_barrier(
                    src_buf,
                    cols,
                    group,
                    tokens,
                    first_barrier,
                );
            }
        }

        let coopmat_plan = self.coopmat_subgroup_plan(group, tokens);
        let act_buf = if fused_h1024 && coopmat_plan.is_none() {
            src_buf
        } else {
            self.apply_forward_basis_transform_tokens(src_buf, cols, basis, tokens, sync)?
        };

        if let Some((cm, b_f16_scratch)) = coopmat_plan {
            return record_coopmat_subgroup_into_batch(
                &mut self.batch_recorder,
                &self.device.capabilities().compute_limits,
                cm,
                b_f16_scratch,
                act_buf,
                src_buf,
                cols,
                group,
                tokens,
                sync,
            );
        }

        if fused_h1024 {
            return self.dispatch_fused_hadamard1024_projection_group(
                src_buf,
                cols,
                basis.1,
                group,
                tokens,
                needs_q8k,
                needs_q8_0_source_or_pinned && needs_ptq1_q8_0 && self.resolved_pinned_arithmetic,
                sync,
            );
        }

        if needs_q8_0_source_or_pinned && needs_ptq1_q8_0 && self.resolved_pinned_arithmetic {
            with_filtered_targets(
                group,
                |(w, _)| w.encoding != WeightEncoding::Ptq1Q8_0,
                |q8_0_pq2| {
                    self.dispatch_prepared_projection_group_tokens(
                        src_buf, act_buf, cols, q8_0_pq2, tokens, sync,
                    )
                },
            )?;
            return with_filtered_targets(
                group,
                |(w, _)| w.encoding == WeightEncoding::Ptq1Q8_0,
                |q8_0_ptq1| {
                    self.dispatch_prepared_projection_group_tokens(
                        src_buf, act_buf, cols, q8_0_ptq1, tokens, sync,
                    )
                },
            );
        }

        self.dispatch_prepared_projection_group_tokens(src_buf, act_buf, cols, group, tokens, sync)
    }

    fn coopmat_subgroup_plan(
        &self,
        group: &[(GpuMatrixWeight, BufferId)],
        tokens: usize,
    ) -> Option<(CoopMatPipelines, BufferId)> {
        coopmat_prefill_dispatch_plan(
            self.device.capabilities(),
            self.config.use_coopmat_prefill,
            self.pipelines.coopmat,
            self.scratch.b_f16_scratch,
            group,
            tokens,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Encodes fused 1024-element basis-transform+quantization dispatch without mutating `src_buf` for LoRA."
    )]
    fn dispatch_fused_hadamard1024_projection_group(
        &mut self,
        src_buf: BufferId,
        cols: usize,
        grouped_ssm: bool,
        group: &[(GpuMatrixWeight, BufferId)],
        tokens: usize,
        needs_q8k: bool,
        split_pinned_ptq1: bool,
        sync: &mut ProjectionGroupSync,
    ) -> Result<(), Error> {
        let tokens_u32 = u32::try_from(tokens)
            .map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
        let blocks1024 = u32::try_from(cols / 1024)
            .map_err(|_| Error::ResourceLimit("Hadamard1024 grid exceeds u32".to_owned()))?;
        let grid = checked_grid(&self.device, [blocks1024, tokens_u32, 1])?;
        let (sign_buf, push) = self.fused_hadamard1024_push(cols, grouped_ssm)?;

        if needs_q8k {
            let q8k_pipe = if self.resolved_pinned_arithmetic {
                self.pipelines.fused_hadamard1024_q8k_pinned
            } else {
                self.pipelines.fused_hadamard1024_q8k_unpinned
            };
            let barrier = !sync.src_barrier_emitted || sync.used_q8k;
            self.batch_recorder.push(
                q8k_pipe,
                &[
                    BufferSpan::whole(src_buf),
                    BufferSpan::whole(sign_buf),
                    BufferSpan::whole(self.scratch.act_q8k),
                ],
                &push,
                grid,
                barrier,
            );
            sync.src_barrier_emitted = true;
            sync.used_q8k = true;
        }

        if split_pinned_ptq1 {
            let barrier = !sync.src_barrier_emitted || sync.used_q8_0;
            self.batch_recorder.push(
                self.pipelines.fused_hadamard1024_q8_0_pinned,
                &[
                    BufferSpan::whole(src_buf),
                    BufferSpan::whole(sign_buf),
                    BufferSpan::whole(self.scratch.act_q8_0),
                ],
                &push,
                grid,
                barrier,
            );
            sync.src_barrier_emitted = true;
            sync.used_q8_0 = true;
            with_filtered_targets(
                group,
                |(w, _)| w.encoding != WeightEncoding::Ptq1Q8_0,
                |q8_0_pq2| self.dispatch_projection_weights(src_buf, cols, q8_0_pq2, tokens),
            )?;
            self.batch_recorder.push_barrier(
                self.pipelines.fused_hadamard1024_q8_0_pinned_native,
                &[
                    BufferSpan::whole(src_buf),
                    BufferSpan::whole(sign_buf),
                    BufferSpan::whole(self.scratch.act_q8_0),
                ],
                &push,
                grid,
            );
            return with_filtered_targets(
                group,
                |(w, _)| w.encoding == WeightEncoding::Ptq1Q8_0,
                |q8_0_ptq1| self.dispatch_projection_weights(src_buf, cols, q8_0_ptq1, tokens),
            );
        }

        let q8_kind = group.iter().find_map(|(w, _)| match w.encoding {
            WeightEncoding::Pq2Q8_0 => Some(WeightEncoding::Pq2Q8_0),
            WeightEncoding::Ptq1Q8_0 => Some(WeightEncoding::Ptq1Q8_0),
            WeightEncoding::Q8_0 => Some(WeightEncoding::Q8_0),
            WeightEncoding::Pq2Q8k | WeightEncoding::F32 => None,
        });
        if let Some(kind) = q8_kind {
            let pipe = match (self.resolved_pinned_arithmetic, kind) {
                (false, _) => self.pipelines.fused_hadamard1024_q8_0_source,
                (true, WeightEncoding::Ptq1Q8_0) => {
                    self.pipelines.fused_hadamard1024_q8_0_pinned_native
                }
                (true, _) => self.pipelines.fused_hadamard1024_q8_0_pinned,
            };
            let barrier = !sync.src_barrier_emitted || sync.used_q8_0;
            self.batch_recorder.push(
                pipe,
                &[
                    BufferSpan::whole(src_buf),
                    BufferSpan::whole(sign_buf),
                    BufferSpan::whole(self.scratch.act_q8_0),
                ],
                &push,
                grid,
                barrier,
            );
            sync.src_barrier_emitted = true;
            sync.used_q8_0 = true;
        }
        self.dispatch_projection_weights(src_buf, cols, group, tokens)
    }

    fn apply_forward_basis_transform_tokens(
        &mut self,
        src_buf: BufferId,
        cols: usize,
        basis: (bool, bool),
        tokens: usize,
        sync: &mut ProjectionGroupSync,
    ) -> Result<BufferId, Error> {
        let (rotated, grouped_ssm) = basis;
        if !rotated {
            return Ok(src_buf);
        }
        let cols_u32 = u32::try_from(cols)
            .map_err(|_| Error::ResourceLimit("transform width exceeds u32".to_owned()))?;
        let tokens_u32 = u32::try_from(tokens)
            .map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
        let mut cur = src_buf;

        if grouped_ssm {
            let rep = u32::try_from(self.geometry.ssm_values / self.geometry.ssm_keys)
                .map_err(|_| Error::ResourceLimit("repetitions exceeds u32".to_owned()))?;
            let kh = u32::try_from(self.geometry.ssm_keys)
                .map_err(|_| Error::ResourceLimit("ssm_keys exceeds u32".to_owned()))?;
            let hd = u32::try_from(self.geometry.ssm_head)
                .map_err(|_| Error::ResourceLimit("ssm_head exceeds u32".to_owned()))?;
            let barrier = !sync.src_barrier_emitted || sync.used_perm_tmp;
            if tokens == 1 {
                self.batch_recorder.push(
                    self.pipelines.permute_ssm_heads,
                    &[
                        BufferSpan::whole(cur),
                        BufferSpan::whole(self.scratch.perm_tmp),
                    ],
                    &[kh, rep, hd],
                    checked_grid(&self.device, [cols_u32.div_ceil(WORKGROUP_X), 1, 1])?,
                    barrier,
                );
            } else {
                self.batch_recorder.push(
                    self.pipelines.permute_ssm_heads_batched,
                    &[
                        BufferSpan::whole(cur),
                        BufferSpan::whole(self.scratch.perm_tmp),
                    ],
                    &[kh, rep, hd, tokens_u32],
                    checked_grid(
                        &self.device,
                        [cols_u32.div_ceil(WORKGROUP_X), tokens_u32, 1],
                    )?,
                    barrier,
                );
            }
            sync.src_barrier_emitted = true;
            sync.used_perm_tmp = true;
            cur = self.scratch.perm_tmp;
        }

        if let Some(&sign_buf) = self.transforms.sign_buffers.get(&cols) {
            let barrier = cur != src_buf || !sync.src_barrier_emitted || sync.used_sign_tmp;
            self.record_mul_sign_tokens_with_barrier(
                cur,
                sign_buf,
                self.scratch.sign_tmp,
                cols_u32,
                tokens_u32,
                barrier,
            )?;
            sync.src_barrier_emitted = true;
            sync.used_sign_tmp = true;
            cur = self.scratch.sign_tmp;
        }

        if self.transforms.block >= 2 && cols.is_multiple_of(self.transforms.block) {
            let block_u32 = u32::try_from(self.transforms.block)
                .map_err(|_| Error::InvalidInput("Hadamard block exceeds u32".to_owned()))?;
            let blk_cnt = u32::try_from(cols / self.transforms.block)
                .map_err(|_| Error::ResourceLimit("Hadamard grid exceeds u32".to_owned()))?;
            let barrier = cur != src_buf || !sync.src_barrier_emitted || sync.used_transformed;
            if tokens == 1 {
                self.batch_recorder.push(
                    self.pipelines.proj.hadamard,
                    &[
                        BufferSpan::whole(cur),
                        BufferSpan::whole(self.scratch.transformed),
                    ],
                    &[block_u32, hadamard_norm_bits(block_u32)],
                    checked_grid(&self.device, [blk_cnt, 1, 1])?,
                    barrier,
                );
            } else {
                self.batch_recorder.push(
                    self.pipelines.hadamard_batched,
                    &[
                        BufferSpan::whole(cur),
                        BufferSpan::whole(self.scratch.transformed),
                    ],
                    &[
                        block_u32,
                        hadamard_norm_bits(block_u32),
                        blk_cnt,
                        tokens_u32,
                    ],
                    checked_grid(&self.device, [blk_cnt, tokens_u32, 1])?,
                    barrier,
                );
            }
            sync.src_barrier_emitted = true;
            sync.used_transformed = true;
            cur = self.scratch.transformed;
        }

        Ok(cur)
    }

    fn dispatch_prepared_projection_group_tokens(
        &mut self,
        src_buf: BufferId,
        act_buf: BufferId,
        cols: usize,
        group: &[(GpuMatrixWeight, BufferId)],
        tokens: usize,
        sync: &mut ProjectionGroupSync,
    ) -> Result<(), Error> {
        if group.is_empty() {
            return Ok(());
        }
        let cols_u32 = u32::try_from(cols)
            .map_err(|_| Error::ResourceLimit("projection cols exceed u32".to_owned()))?;
        let tokens_u32 = u32::try_from(tokens)
            .map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
        let multi_token = tokens > 1;

        let needs_q8k = group
            .iter()
            .any(|(w, _)| w.encoding == WeightEncoding::Pq2Q8k);
        let q8_0_kind = group.iter().find_map(|(w, _)| match w.encoding {
            WeightEncoding::Pq2Q8_0 => Some(WeightEncoding::Pq2Q8_0),
            WeightEncoding::Ptq1Q8_0 => Some(WeightEncoding::Ptq1Q8_0),
            WeightEncoding::Q8_0 => Some(WeightEncoding::Q8_0),
            WeightEncoding::Pq2Q8k | WeightEncoding::F32 => None,
        });

        let quant_emitted = if needs_q8k {
            let q8k_pipe = if self.resolved_pinned_arithmetic {
                self.pipelines.proj.quant_q8k_pinned
            } else {
                self.pipelines.proj.quant_q8k_unpinned
            };
            let barrier = act_buf != src_buf || !sync.src_barrier_emitted || sync.used_q8k;
            self.batch_recorder.push(
                q8k_pipe,
                &[
                    BufferSpan::whole(act_buf),
                    BufferSpan::whole(self.scratch.act_q8k),
                ],
                &[cols_u32, tokens_u32],
                checked_grid(&self.device, [cols_u32 / 256, tokens_u32, 1])?,
                barrier,
            );
            sync.src_barrier_emitted = true;
            sync.used_q8k = true;
            true
        } else {
            false
        };

        if let Some(q8_kind) = q8_0_kind {
            let q8_blocks = cols_u32 / 32;
            let q8_bufs = [
                BufferSpan::whole(act_buf),
                BufferSpan::whole(self.scratch.act_q8_0),
            ];
            let barrier = if act_buf == src_buf {
                !sync.src_barrier_emitted || sync.used_q8_0
            } else {
                !quant_emitted
            };
            if multi_token {
                let q8_pipe = match (self.resolved_pinned_arithmetic, q8_kind) {
                    (false, _) => self.pipelines.quant_q8_0_source_batched,
                    (true, WeightEncoding::Ptq1Q8_0) => {
                        self.pipelines.quant_q8_0_pinned_native_batched
                    }
                    (true, _) => self.pipelines.quant_q8_0_pinned_batched,
                };
                self.batch_recorder.push(
                    q8_pipe,
                    &q8_bufs,
                    &[q8_blocks, tokens_u32],
                    checked_grid(
                        &self.device,
                        [q8_blocks.div_ceil(WORKGROUP_X), tokens_u32, 1],
                    )?,
                    barrier,
                );
            } else {
                let q8_pipe = match (self.resolved_pinned_arithmetic, q8_kind) {
                    (false, _) => self.pipelines.quant_q8_0_source,
                    (true, WeightEncoding::Ptq1Q8_0) => self.pipelines.quant_q8_0_pinned_native,
                    (true, _) => self.pipelines.quant_q8_0_pinned,
                };
                self.batch_recorder.push(
                    q8_pipe,
                    &q8_bufs,
                    &[q8_blocks],
                    checked_grid(&self.device, [q8_blocks.div_ceil(WORKGROUP_X), 1, 1])?,
                    barrier,
                );
            }
            sync.src_barrier_emitted = true;
            sync.used_q8_0 = true;
        } else if !quant_emitted && act_buf == src_buf {
            let first_barrier = !sync.src_barrier_emitted;
            sync.src_barrier_emitted = true;
            return self.dispatch_projection_weights_with_first_barrier(
                act_buf,
                cols,
                group,
                tokens,
                first_barrier,
            );
        }

        self.dispatch_projection_weights(act_buf, cols, group, tokens)
    }

    fn dispatch_projection_weights(
        &mut self,
        f32_act_buf: BufferId,
        cols: usize,
        group: &[(GpuMatrixWeight, BufferId)],
        tokens: usize,
    ) -> Result<(), Error> {
        self.dispatch_projection_weights_with_first_barrier(f32_act_buf, cols, group, tokens, true)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Dispatches all weight-encoded matrix projections (`Pq2Q8k`, `Pq2Q8_0`, `Ptq1Q8_0`, `Q8_0`, `F32`) from already-quantized or float activation scratch."
    )]
    fn dispatch_projection_weights_with_first_barrier(
        &mut self,
        f32_act_buf: BufferId,
        cols: usize,
        group: &[(GpuMatrixWeight, BufferId)],
        tokens: usize,
        first_barrier: bool,
    ) -> Result<(), Error> {
        if group.is_empty() {
            return Ok(());
        }
        let tokens_u32 = u32::try_from(tokens)
            .map_err(|_| Error::ResourceLimit("tokens exceed u32".to_owned()))?;
        let multi_token = tokens > 1;
        let use_decode_splitk = !multi_token && cols > 1024 && supports_splitk_gemv(&self.device);
        let batch_path = BatchTokenPath::for_tokens(&self.device, tokens);
        let use_128x32 =
            batch_path == BatchTokenPath::ThirtyTwo && supports_32tok_128x32(&self.device);

        for (idx, (weight, out_buf)) in group.iter().enumerate() {
            let rows_u32 = u32::try_from(weight.rows)
                .map_err(|_| Error::ResourceLimit("projection rows exceed u32".to_owned()))?;
            let barrier_before = idx == 0 && first_barrier;
            match weight.encoding {
                WeightEncoding::Pq2Q8k => {
                    let blocks_per_row = cols / 128;
                    let blocks_u32 = u32::try_from(blocks_per_row).map_err(|_| {
                        Error::ResourceLimit("blocks_per_row exceed u32".to_owned())
                    })?;
                    let act_words = u32::try_from(blocks_per_row * Q8K_4PLANE_WORDS_PER_HALF)
                        .map_err(|_| Error::ResourceLimit("act_words exceed u32".to_owned()))?;
                    let pipe = if use_decode_splitk
                        && ((rows_u32 <= 4096 && blocks_per_row >= 8)
                            || (rows_u32 <= 12_288 && blocks_per_row >= 32))
                    {
                        self.pipelines
                            .proj
                            .select_pq2_q8k_decode_splitk(self.resolved_pinned_arithmetic, false)
                    } else if (2..=usize::try_from(spirv::ATTN_FLASH_GQA6_MAX_VERIFY_TOKENS)
                        .unwrap_or(8))
                        .contains(&tokens)
                        && cols >= 128
                    {
                        let lpr_log2 = select_verify_mcr_lpr_log2(weight.rows);
                        let lpr_idx = usize::try_from(lpr_log2).unwrap_or(0).min(2);
                        let pipe = if tokens <= 4 {
                            if self.resolved_pinned_arithmetic {
                                self.pipelines.pq2_q8k_verify_mcr_gemv_4tok_pinned[lpr_idx]
                            } else {
                                self.pipelines.pq2_q8k_verify_mcr_gemv_4tok_unpinned[lpr_idx]
                            }
                        } else if self.resolved_pinned_arithmetic {
                            self.pipelines.pq2_q8k_verify_mcr_gemv_pinned[lpr_idx]
                        } else {
                            self.pipelines.pq2_q8k_verify_mcr_gemv_unpinned[lpr_idx]
                        };
                        let rows_per_wg = 64_u32 >> lpr_log2;
                        let mcr_grid = [rows_u32.div_ceil(rows_per_wg), 1, 1];
                        self.batch_recorder.push(
                            pipe,
                            &[
                                weight.span,
                                BufferSpan::whole(self.scratch.act_q8k),
                                BufferSpan::whole(*out_buf),
                            ],
                            &[rows_u32, blocks_u32, tokens_u32, act_words],
                            checked_grid(&self.device, mcr_grid)?,
                            barrier_before,
                        );
                        continue;
                    } else {
                        self.pipelines.proj.select_pq2_q8k(
                            self.resolved_pinned_arithmetic,
                            batch_path,
                            false,
                            use_128x32,
                        )
                    };
                    let pq2_grid = batch_path.gemm_grid_for_rows(rows_u32, tokens_u32, use_128x32);
                    self.batch_recorder.push(
                        pipe,
                        &[
                            weight.span,
                            BufferSpan::whole(self.scratch.act_q8k),
                            BufferSpan::whole(*out_buf),
                        ],
                        &[rows_u32, blocks_u32, tokens_u32, act_words],
                        checked_grid(&self.device, pq2_grid)?,
                        barrier_before,
                    );
                }
                WeightEncoding::Pq2Q8_0 | WeightEncoding::Ptq1Q8_0 | WeightEncoding::Q8_0 => {
                    let blocks_per_row = if weight.encoding == WeightEncoding::Q8_0 {
                        cols / 32
                    } else {
                        cols / 128
                    };
                    let blocks_u32 = u32::try_from(blocks_per_row).map_err(|_| {
                        Error::ResourceLimit("blocks_per_row exceed u32".to_owned())
                    })?;
                    let act_words = u32::try_from((cols / 32) * Q8_0_WORDS_PER_BLOCK)
                        .map_err(|_| Error::ResourceLimit("act_words exceed u32".to_owned()))?;
                    let splitk = use_decode_splitk
                        && ((rows_u32 <= 4096 && blocks_per_row >= 8)
                            || (rows_u32 <= 12_288 && blocks_per_row >= 32));
                    let (pipe, use_tile_128) = match weight.encoding {
                        WeightEncoding::Pq2Q8_0 => (
                            if splitk {
                                self.pipelines.proj.select_pq2_q8_0_decode_splitk()
                            } else {
                                self.pipelines.proj.select_pq2_q8_0(batch_path, use_128x32)
                            },
                            use_128x32,
                        ),
                        WeightEncoding::Ptq1Q8_0 => (
                            if splitk {
                                self.pipelines
                                    .proj
                                    .select_ptq1_q8_0_decode_splitk(self.resolved_pinned_arithmetic)
                            } else {
                                self.pipelines.proj.select_ptq1_q8_0(
                                    self.resolved_pinned_arithmetic,
                                    batch_path,
                                    use_128x32,
                                )
                            },
                            use_128x32,
                        ),
                        WeightEncoding::Q8_0 => (
                            if splitk {
                                self.pipelines.proj.select_q8_0_q8_0_decode_splitk()
                            } else {
                                self.pipelines.proj.select_q8_0_q8_0(batch_path, use_128x32)
                            },
                            use_128x32,
                        ),
                        WeightEncoding::Pq2Q8k | WeightEncoding::F32 => {
                            return Err(Error::InvalidInput("unexpected encoding".to_owned()));
                        }
                    };
                    let proj_grid =
                        batch_path.gemm_grid_for_rows(rows_u32, tokens_u32, use_tile_128);
                    self.batch_recorder.push(
                        pipe,
                        &[
                            weight.span,
                            BufferSpan::whole(self.scratch.act_q8_0),
                            BufferSpan::whole(*out_buf),
                        ],
                        &[rows_u32, blocks_u32, tokens_u32, act_words],
                        checked_grid(&self.device, proj_grid)?,
                        barrier_before,
                    );
                }
                WeightEncoding::F32 => {
                    self.push_f32_projection_dispatch(
                        weight.span,
                        f32_act_buf,
                        *out_buf,
                        [cols, weight.rows],
                        tokens,
                        barrier_before,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn push_rms_norm_barrier(
        &mut self,
        in_span: BufferSpan,
        w_span: BufferSpan,
        out_span: BufferSpan,
        dim: usize,
        rows_u32: u32,
        eps_bits: u32,
    ) -> Result<(), Error> {
        let dim_u32 = u32::try_from(dim)
            .map_err(|_| Error::ResourceLimit("rms_norm dim exceeds u32".to_owned()))?;
        let use_vec4 = dim > 256
            && dim.is_multiple_of(4)
            && dim <= spirv::MAX_RMS_NORM_VEC4_DIM
            && in_span.offset.is_multiple_of(16)
            && w_span.offset.is_multiple_of(16)
            && out_span.offset.is_multiple_of(16);
        let pipe = if use_vec4 {
            self.pipelines.rms_norm_vec4
        } else {
            self.pipelines.rms_norm
        };
        self.batch_recorder.push_barrier(
            pipe,
            &[in_span, w_span, out_span],
            &[dim_u32, eps_bits],
            checked_grid(&self.device, [1, rows_u32, 1])?,
        );
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Dispatches fused add+RMSNorm across vec4 multi-wave and scalar fallback pipelines."
    )]
    fn push_add_rms_norm_barrier(
        &mut self,
        res_span: BufferSpan,
        delta_span: BufferSpan,
        w_span: BufferSpan,
        out_span: BufferSpan,
        dim: usize,
        rows_u32: u32,
        eps_bits: u32,
    ) -> Result<(), Error> {
        let dim_u32 = u32::try_from(dim)
            .map_err(|_| Error::ResourceLimit("add_rms_norm dim exceeds u32".to_owned()))?;
        let use_vec4 = dim > 256
            && dim.is_multiple_of(4)
            && dim <= spirv::MAX_RMS_NORM_VEC4_DIM
            && res_span.offset.is_multiple_of(16)
            && delta_span.offset.is_multiple_of(16)
            && w_span.offset.is_multiple_of(16)
            && out_span.offset.is_multiple_of(16);
        let pipe = if use_vec4 {
            self.pipelines.add_rms_norm_vec4
        } else {
            self.pipelines.add_rms_norm
        };
        self.batch_recorder.push_barrier(
            pipe,
            &[res_span, delta_span, w_span, out_span],
            &[dim_u32, eps_bits],
            checked_grid(&self.device, [1, rows_u32, 1])?,
        );
        Ok(())
    }
}

impl Decoder for VulkanBatchedGraphExecutor {
    type Checkpoint = VulkanBatchedCheckpoint;

    fn identity(&self) -> &str {
        &self.identity_sha256
    }

    fn vocab_size(&self) -> usize {
        self.geometry.vocabulary
    }

    fn checkpoint_bytes(&self) -> usize {
        let words_per_tok = match self.config.kv_precision {
            VulkanKvPrecision::Fp16 => self.geometry.kv_width() / 2,
            VulkanKvPrecision::Fp32 => self.geometry.kv_width(),
        };
        let kv_bytes_per_layer = self
            .position
            .saturating_mul(words_per_tok)
            .saturating_mul(2 * size_of::<u32>());
        let mut payload_bytes = 0_usize;
        for layer in &self.layers {
            payload_bytes = payload_bytes.saturating_add(match &layer.attention {
                GpuLayerAttention::Recurrent {
                    conv_state_elems,
                    matrix_state_elems,
                    ..
                } => conv_state_elems
                    .saturating_add(*matrix_state_elems)
                    .saturating_mul(size_of::<f32>()),
                GpuLayerAttention::Full { .. } => kv_bytes_per_layer,
            });
        }
        size_of::<VulkanBatchedCheckpoint>()
            .saturating_add(self.identity_sha256.capacity())
            .saturating_add(
                self.layers
                    .len()
                    .saturating_mul(size_of::<LayerStateCheckpoint>()),
            )
            .saturating_add(payload_bytes)
    }

    fn admit_work(&self, ingest_tokens: usize, evaluate_tokens: usize) -> RuntimeResult<()> {
        if self.device.is_faulted() {
            return Err(Error::DeviceFault(
                "Vulkan batched executor faulted and requires terminal teardown".to_owned(),
            )
            .into_runtime_error());
        }
        if !self.state_consistent {
            return Err(Error::InvalidInput(
                "executor state is inconsistent after failed evaluation and requires reset or restore"
                    .to_owned(),
            )
            .into_runtime_error());
        }
        ingest_tokens.checked_add(evaluate_tokens).ok_or_else(|| {
            Error::ResourceLimit("requested token work count overflow".to_owned())
                .into_runtime_error()
        })?;
        Ok(())
    }

    fn reset(&mut self) -> RuntimeResult<()> {
        Self::reset(self).map_err(Error::into_runtime_error)
    }

    fn evaluate(&mut self, token: u32) -> RuntimeResult<Vec<f32>> {
        self.evaluate_token(token)
            .map_err(Error::into_runtime_error)
    }

    fn evaluate_into(&mut self, token: u32, output: &mut Vec<f32>) -> RuntimeResult<()> {
        self.evaluate_token_into(token, output)
            .map_err(Error::into_runtime_error)
    }

    fn evaluate_finite_into<'a>(
        &mut self,
        token: u32,
        output: &'a mut Vec<f32>,
    ) -> RuntimeResult<FiniteLogits<'a>> {
        output.clear();
        self.validate_execution_ready(&[token])
            .map_err(Error::into_runtime_error)?;
        if let Err(err) = self.run_tile_gpu_into(&[token], Some(output), &|| Ok(())) {
            output.clear();
            return Err(err.into_runtime_error());
        }
        if output.len() != self.geometry.vocabulary || output.is_empty() || output.len() > 1_048_576
        {
            output.clear();
            self.state_consistent = false;
            self.kv_tracker.invalidate();
            return Err(Error::InvalidInput(
                "GPU returned invalid logit vocabulary extent".to_owned(),
            )
            .into_runtime_error());
        }
        let prev_consistent = self.state_consistent;
        self.state_consistent = false;
        let finite = match FiniteLogits::new(output.as_slice()) {
            Ok(finite) => finite,
            Err(err) => {
                self.kv_tracker.invalidate();
                return Err(err);
            }
        };
        self.state_consistent = prev_consistent;
        self.commit_tile_position(1);
        Ok(finite)
    }

    fn supports_top_logit(&self) -> bool {
        true
    }

    fn evaluate_top_logit(&mut self, token: u32) -> RuntimeResult<(u32, f32)> {
        self.ingest_block_and_evaluate_top_logit(&[token], &mut || Ok(()))
            .map_err(Error::into_runtime_error)
    }

    fn max_compact_top_k(&self) -> usize {
        if self.scratch.compact_vocab.is_some() {
            MAX_COMPACT_TOP_K
        } else {
            1
        }
    }

    fn evaluate_compact_top_k(
        &mut self,
        token: u32,
        output: &mut [(u32, f32)],
    ) -> RuntimeResult<()> {
        if let [candidate] = output {
            *candidate = self.evaluate_top_logit(token)?;
            return Ok(());
        }
        if !(3..=self.max_compact_top_k() + 1).contains(&output.len())
            || self.scratch.compact_vocab.is_none()
            || output.len() > self.geometry.vocabulary
        {
            return Err(
                Error::InvalidInput("unsupported GPU compact cutoff".to_owned())
                    .into_runtime_error(),
            );
        }
        self.ingest_tokens_with_output(&[token], TileOutputTarget::TopK(output), &|| Ok(()))
            .map_err(Error::into_runtime_error)?;
        self.compact_logit_position = Some(self.position);
        Ok(())
    }

    fn read_current_finite_logits<'a>(
        &mut self,
        output: &'a mut Vec<f32>,
    ) -> RuntimeResult<FiniteLogits<'a>> {
        output.clear();
        if self.compact_logit_position.take() != Some(self.position) {
            return Err(
                Error::InvalidInput("GPU has no compact logits to materialize".to_owned())
                    .into_runtime_error(),
            );
        }
        self.device
            .read_buffer_f32_into(self.scratch.logits, self.geometry.vocabulary, output)
            .map_err(Error::into_runtime_error)?;
        FiniteLogits::new(output)
    }

    fn ingest(&mut self, token: u32) -> RuntimeResult<()> {
        self.ingest_token(token).map_err(Error::into_runtime_error)
    }

    fn ingest_block(
        &mut self,
        tokens: &[u32],
        check: &(impl Fn() -> RuntimeResult<()> + ?Sized),
    ) -> RuntimeResult<()> {
        if tokens.is_empty()
            || tokens.len() > MAX_PREFILL_BLOCK_TOKENS
            || tokens
                .iter()
                .any(|&token| !usize::try_from(token).is_ok_and(|value| value < self.vocab_size()))
        {
            return Err(Error::InvalidInput(
                "invalid native prefill block bounds or tokens".to_owned(),
            )
            .into_runtime_error());
        }
        let pending_check_err: std::cell::RefCell<Option<bonsai_prism_runtime::Error>> =
            std::cell::RefCell::new(None);
        let erased = || -> Result<(), Error> {
            if let Err(err) = check() {
                *pending_check_err.borrow_mut() = Some(err);
                return Err(Error::Cancelled);
            }
            Ok(())
        };
        let check: &dyn Fn() -> Result<(), Error> = &erased;
        let res = self.ingest_tokens_batched_with_check(tokens, check);
        res.map_err(|err| {
            pending_check_err
                .borrow_mut()
                .take()
                .unwrap_or_else(|| err.into_runtime_error())
        })
    }

    fn batched_evaluation_capacity(&self) -> usize {
        let capacity = self
            .config
            .verification_tile_tokens
            .min(self.scratch.allocated_tile_tokens);
        if capacity >= 2 { capacity } else { 0 }
    }

    fn evaluate_batch_into(
        &mut self,
        tokens: &[u32],
        output: &mut Vec<Vec<f32>>,
        check: &(impl Fn() -> RuntimeResult<()> + ?Sized),
    ) -> RuntimeResult<()> {
        let result = (|| {
            if !(2..=self.batched_evaluation_capacity()).contains(&tokens.len()) {
                return Err(Error::InvalidInput(
                    "Vulkan verifier capacity is disabled or exceeded".to_owned(),
                )
                .into_runtime_error());
            }
            check()?;
            self.validate_execution_ready(tokens)
                .map_err(Error::into_runtime_error)?;
            output.try_reserve_exact(tokens.len().saturating_sub(output.len()))?;
            output.resize_with(tokens.len(), Vec::new);
            let check_error = std::cell::RefCell::new(None);
            let check_gpu = || {
                check().map_err(|err| {
                    *check_error.borrow_mut() = Some(err);
                    Error::Cancelled
                })
            };
            self.run_tile_gpu_target_into(
                tokens,
                TileOutputTarget::AllLogits(output),
                true,
                &check_gpu,
            )
            .map_err(|err| {
                check_error
                    .borrow_mut()
                    .take()
                    .unwrap_or_else(|| err.into_runtime_error())
            })?;
            self.commit_tile_position(tokens.len());
            Ok(())
        })();
        if result.is_err() {
            output.clear();
        }
        result
    }

    fn checkpoint(&self) -> RuntimeResult<Self::Checkpoint> {
        Self::checkpoint(self).map_err(Error::into_runtime_error)
    }

    fn checkpoint_into(&self, target: &mut Self::Checkpoint) -> RuntimeResult<()> {
        Self::checkpoint_into(self, target).map_err(Error::into_runtime_error)
    }

    fn restore(&mut self, checkpoint: &Self::Checkpoint) -> RuntimeResult<()> {
        Self::restore(self, checkpoint).map_err(Error::into_runtime_error)
    }

    fn reserve_request(&mut self, prompt_tokens: usize, max_tokens: usize) {
        if max_tokens > 0 {
            self.begin_decode_turn(prompt_tokens);
        }
    }
}

fn meta_str<'a>(model: &'a Model, key: &str) -> Result<&'a str, Error> {
    model
        .metadata
        .get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| Error::InvalidInput(format!("required string metadata missing: {key}")))
}

fn parse_meta_u64(raw: Option<u64>, key: &str) -> Result<usize, Error> {
    let raw = raw.ok_or_else(|| {
        Error::InvalidInput(format!("metadata '{key}' is not an unsigned integer"))
    })?;
    usize::try_from(raw)
        .map_err(|_| Error::ResourceLimit(format!("metadata '{key}' overflows usize")))
}

fn meta_usize(model: &Model, key: &str) -> Result<usize, Error> {
    let val = model
        .metadata
        .get(key)
        .ok_or_else(|| Error::InvalidInput(format!("required integer metadata missing: {key}")))?;
    parse_meta_u64(val.as_u64(), key)
}

fn meta_optional_usize(model: &Model, key: &str, default: usize) -> Result<usize, Error> {
    model
        .metadata
        .get(key)
        .map_or(Ok(default), |val| parse_meta_u64(val.as_u64(), key))
}

fn meta_f32(model: &Model, key: &str) -> Result<f32, Error> {
    let Some(val) = model.metadata.get(key) else {
        return Err(Error::InvalidInput(format!(
            "required float metadata missing: {key}"
        )));
    };
    let Some(raw) = val.as_f64() else {
        return Err(Error::InvalidInput(format!(
            "required float metadata missing: {key}"
        )));
    };
    let f = f64_to_f32_ieee(raw);
    if !f.is_finite() {
        return Err(Error::InvalidInput(format!(
            "metadata float '{key}' is non-finite"
        )));
    }
    Ok(f)
}

fn meta_optional_bool(model: &Model, key: &str, default: bool) -> Result<bool, Error> {
    model.metadata.get(key).map_or(Ok(default), |v| {
        v.as_bool()
            .ok_or_else(|| Error::InvalidInput(format!("metadata '{key}' is not boolean")))
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "Parses and validates all Qwen35 architecture dimensions, RoPE sections, and layer recurrence flags together."
)]
fn parse_model_geometry(
    model: &Model,
    config: &VulkanBatchedConfig,
) -> Result<(GraphGeometry, usize, Vec<bool>), Error> {
    if meta_str(model, "general.architecture")? != "qwen35" {
        return Err(Error::InvalidInput(
            "VulkanBatchedGraphExecutor supports general.architecture=qwen35 only".to_owned(),
        ));
    }
    let block_count = meta_usize(model, "qwen35.block_count")?;
    let mtp = meta_optional_usize(model, "qwen35.nextn_predict_layers", 0)?;
    if block_count == 0 || block_count > MAX_GRAPH_LAYERS || mtp >= block_count {
        return Err(Error::InvalidInput(
            "invalid Qwen35 block or MTP count".to_owned(),
        ));
    }
    let full_layer_count = block_count - mtp;
    let layer_count = match config.max_layer_count {
        Some(n) if n > 0 && n <= full_layer_count => n,
        Some(n) => {
            return Err(Error::InvalidInput(format!(
                "max_layer_count {n} outside 1..={full_layer_count}"
            )));
        }
        None => full_layer_count,
    };

    let train_context = meta_usize(model, "qwen35.context_length")?;
    let context_limit = config
        .context_limit
        .unwrap_or_else(|| train_context.min(8192));
    if context_limit == 0 || context_limit > train_context || context_limit > 1_048_576 {
        return Err(Error::InvalidInput(format!(
            "context_limit {context_limit} outside 1..={train_context}"
        )));
    }

    let embedding = meta_usize(model, "qwen35.embedding_length")?;
    let feed_forward = meta_usize(model, "qwen35.feed_forward_length")?;
    let heads = meta_usize(model, "qwen35.attention.head_count")?;
    let kv_heads = meta_usize(model, "qwen35.attention.head_count_kv")?;
    let head = meta_usize(model, "qwen35.attention.key_length")?;
    let value_length = meta_usize(model, "qwen35.attention.value_length")?;
    let rope = meta_usize(model, "qwen35.rope.dimension_count")?;
    let rope_base = meta_f32(model, "qwen35.rope.freq_base")?;
    let epsilon = meta_f32(model, "qwen35.attention.layer_norm_rms_epsilon")?;
    let ssm_head = meta_usize(model, "qwen35.ssm.state_size")?;
    let ssm_keys = meta_usize(model, "qwen35.ssm.group_count")?;
    let ssm_values = meta_usize(model, "qwen35.ssm.time_step_rank")?;
    let ssm_inner = meta_usize(model, "qwen35.ssm.inner_size")?;
    let convolution = meta_usize(model, "qwen35.ssm.conv_kernel")?;

    let token_embd = model
        .tensors
        .get("token_embd.weight")
        .ok_or_else(|| Error::InvalidInput("missing token_embd.weight".to_owned()))?;
    let vocabulary = token_embd.dimensions.get(1).copied().unwrap_or(0);

    let sizes = [
        embedding,
        feed_forward,
        heads,
        kv_heads,
        head,
        rope,
        ssm_head,
        ssm_keys,
        ssm_values,
        convolution,
        vocabulary,
    ];
    if sizes.contains(&0)
        || sizes[..10].iter().any(|&v| v > 65_535)
        || vocabulary > 2_097_152
        || !heads.is_multiple_of(kv_heads)
        || !ssm_values.is_multiple_of(ssm_keys)
        || rope > head
        || !rope.is_multiple_of(2)
        || rope_base <= 0.0
        || epsilon <= 0.0
        || value_length != head
        || ssm_inner != ssm_head * ssm_values
        || heads * head > MAX_GRAPH_WIDTH
        || (2 * ssm_head * ssm_keys + ssm_inner) > MAX_GRAPH_WIDTH
    {
        return Err(Error::InvalidInput(
            "unsupported or invalid Qwen35 geometry".to_owned(),
        ));
    }

    if config.kv_precision == VulkanKvPrecision::Fp16 && !(kv_heads * head).is_multiple_of(2) {
        return Err(Error::InvalidInput(
            "VulkanKvPrecision::Fp16 requires even kv_heads * head_dim".to_owned(),
        ));
    }

    let sec_arr = model
        .metadata
        .get("qwen35.rope.dimension_sections")
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error::InvalidInput("missing qwen35.rope.dimension_sections".to_owned()))?;
    if sec_arr.len() != 4 {
        return Err(Error::InvalidInput(
            "qwen35.rope.dimension_sections must have length 4".to_owned(),
        ));
    }
    let mut rope_sections = [0_usize; 4];
    let mut sec_sum = 0_usize;
    for (idx, item) in sec_arr.iter().enumerate() {
        let v = item
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| Error::InvalidInput("invalid RoPE section integer".to_owned()))?;
        rope_sections[idx] = v;
        sec_sum = sec_sum
            .checked_add(v)
            .ok_or_else(|| Error::InvalidInput("RoPE section sum overflow".to_owned()))?;
    }
    if sec_sum != rope / 2 {
        return Err(Error::InvalidInput(
            "RoPE dimension sections must sum to rope_dim / 2".to_owned(),
        ));
    }

    let full_interval = meta_optional_usize(model, "qwen35.full_attention_interval", 4)?;
    if full_interval == 0 {
        return Err(Error::InvalidInput(
            "qwen35.full_attention_interval must be positive".to_owned(),
        ));
    }
    let recurrent_flags =
        if let Some(flags_val) = model.metadata.get("qwen35.attention.recurrent_layers") {
            let arr = flags_val.as_array().ok_or_else(|| {
                Error::InvalidInput("qwen35.attention.recurrent_layers must be an array".to_owned())
            })?;
            if arr.len() != block_count {
                return Err(Error::InvalidInput(
                    "qwen35.attention.recurrent_layers length mismatch".to_owned(),
                ));
            }
            let mut flags = Vec::with_capacity(layer_count);
            for item in arr.iter().take(layer_count) {
                flags.push(item.as_bool().ok_or_else(|| {
                    Error::InvalidInput(
                        "qwen35.attention.recurrent_layers must contain bools".to_owned(),
                    )
                })?);
            }
            flags
        } else {
            (0..layer_count)
                .map(|idx| !(idx + 1).is_multiple_of(full_interval))
                .collect()
        };

    let geometry = GraphGeometry {
        embedding,
        feed_forward,
        vocabulary,
        heads,
        kv_heads,
        head,
        rope,
        rope_sections,
        rope_base,
        epsilon,
        ssm_head,
        ssm_keys,
        ssm_values,
        convolution,
        context_limit,
    };
    Ok((geometry, layer_count, recurrent_flags))
}

#[expect(
    clippy::too_many_lines,
    reason = "Reads and validates Hadamard rotation parameters, weight list, and explicit signs in one coherent pass."
)]
fn parse_and_upload_transforms(
    model: &Model,
    geometry: &GraphGeometry,
    guard: &mut BufferCleanupGuard<'_>,
) -> Result<GraphTransforms, Error> {
    let Some(version_val) = model.metadata.get("prism.hadamard.version") else {
        if model
            .metadata
            .keys()
            .any(|key| key.starts_with("prism.hadamard."))
        {
            return Err(Error::InvalidInput(
                "Hadamard metadata requires prism.hadamard.version".to_owned(),
            ));
        }
        return Ok(GraphTransforms::default());
    };

    let version = parse_meta_u64(version_val.as_u64(), "prism.hadamard.version")?;
    let tied = meta_optional_bool(model, "prism.hadamard.tied_output", false)?;
    if !matches!(version, 1 | 2) || (version == 2) != tied {
        return Err(Error::InvalidInput(
            "Hadamard version 2 requires tied_output; version 1 forbids it".to_owned(),
        ));
    }
    let block = meta_usize(model, "prism.hadamard.block_size")?;
    if !block.is_power_of_two() || !(2..=1024).contains(&block) {
        return Err(Error::InvalidInput(format!(
            "GPU Hadamard block size {block} must be a power of 2 in 2..=1024"
        )));
    }
    if meta_str(model, "prism.hadamard.transform")? != "normalized-sylvester-walsh-hadamard"
        || meta_str(model, "prism.hadamard.axis")? != "input-last-dimension"
    {
        return Err(Error::InvalidInput(
            "unsupported Hadamard transform or axis".to_owned(),
        ));
    }

    let mut weights = BTreeSet::new();
    let w_arr = model
        .metadata
        .get("prism.hadamard.weight_names")
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error::InvalidInput("missing prism.hadamard.weight_names".to_owned()))?;
    for entry in w_arr.iter() {
        let name = entry.as_str().ok_or_else(|| {
            Error::InvalidInput("Hadamard weight names must be strings".to_owned())
        })?;
        weights.insert(name.to_owned());
    }
    if tied {
        weights.insert("token_embd.weight".to_owned());
    }

    let mut inverse_embedding = false;
    if let Some(inv_arr) = model
        .metadata
        .get("prism.hadamard.inverse_weight_names")
        .and_then(|v| v.as_array())
    {
        for entry in inv_arr.iter() {
            if entry.as_str() == Some("token_embd.weight") {
                inverse_embedding = true;
            }
        }
    }

    let mut sign_buffers = BTreeMap::new();
    match meta_str(model, "prism.hadamard.sign_mode")? {
        "identity" => {}
        "explicit" => {
            let widths = model
                .metadata
                .get("prism.hadamard.sign_widths")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    Error::InvalidInput("missing prism.hadamard.sign_widths".to_owned())
                })?;
            let values = model
                .metadata
                .get("prism.hadamard.sign_values")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    Error::InvalidInput("missing prism.hadamard.sign_values".to_owned())
                })?;
            let mut offset = 0_usize;
            for width_val in widths.iter() {
                let width = width_val
                    .as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .ok_or_else(|| Error::InvalidInput("invalid sign width".to_owned()))?;
                let end = offset
                    .checked_add(width)
                    .ok_or_else(|| Error::InvalidInput("sign length overflow".to_owned()))?;
                if width == 0 || !width.is_multiple_of(block) || end > values.len() {
                    return Err(Error::InvalidInput(
                        "invalid Hadamard sign width".to_owned(),
                    ));
                }
                let mut vec = Vec::with_capacity(width);
                for idx in offset..end {
                    let Some(val) = values.get(idx) else {
                        return Err(Error::InvalidInput(
                            "Hadamard signs must be +1 or -1".to_owned(),
                        ));
                    };
                    let s = match val.as_i64() {
                        Some(-1) => -1.0_f32,
                        Some(1) => 1.0_f32,
                        _ => {
                            return Err(Error::InvalidInput(
                                "Hadamard signs must be +1 or -1".to_owned(),
                            ));
                        }
                    };
                    vec.push(s);
                }
                let buf = guard.alloc_f32_buffer(&vec)?;
                if sign_buffers.insert(width, buf).is_some() {
                    return Err(Error::InvalidInput(
                        "duplicate Hadamard sign width".to_owned(),
                    ));
                }
                offset = end;
            }
        }
        _ => {
            return Err(Error::InvalidInput(
                "unsupported Hadamard sign mode".to_owned(),
            ));
        }
    }

    let grouped_values = meta_optional_bool(model, "prism.hadamard.gdn_v_grouped", false)?;
    if grouped_values && !geometry.ssm_values.is_multiple_of(geometry.ssm_keys) {
        return Err(Error::InvalidInput(
            "grouped GDN transform has incompatible head geometry".to_owned(),
        ));
    }

    Ok(GraphTransforms {
        block,
        weights,
        inverse_embedding,
        grouped_values,
        sign_buffers,
    })
}

fn validate_model_tensors_subset(
    model: &Model,
    geometry: &GraphGeometry,
    layer_count: usize,
    recurrent_flags: &[bool],
) -> Result<(), Error> {
    let required_common = ["token_embd.weight", "output_norm.weight"];
    for name in required_common {
        let t = model
            .tensors
            .get(name)
            .ok_or_else(|| Error::InvalidInput(format!("missing tensor '{name}'")))?;
        validate_tensor(t).map_err(|e| Error::InvalidInput(e.to_string()))?;
    }
    if let Some(out) = model.tensors.get("output.weight") {
        validate_tensor(out).map_err(|e| Error::InvalidInput(e.to_string()))?;
    }

    for (layer_idx, &is_recurrent) in recurrent_flags.iter().enumerate() {
        let prefix = format!("blk.{layer_idx}.");
        let mut names = vec![
            format!("{prefix}attn_norm.weight"),
            format!("{prefix}post_attention_norm.weight"),
            format!("{prefix}ffn_gate.weight"),
            format!("{prefix}ffn_up.weight"),
            format!("{prefix}ffn_down.weight"),
        ];
        if is_recurrent {
            names.extend([
                format!("{prefix}attn_qkv.weight"),
                format!("{prefix}attn_gate.weight"),
                format!("{prefix}ssm_beta.weight"),
                format!("{prefix}ssm_alpha.weight"),
                format!("{prefix}ssm_conv1d.weight"),
                format!("{prefix}ssm_dt.bias"),
                format!("{prefix}ssm_a"),
                format!("{prefix}ssm_norm.weight"),
                format!("{prefix}ssm_out.weight"),
            ]);
        } else {
            names.extend([
                format!("{prefix}attn_q.weight"),
                format!("{prefix}attn_k.weight"),
                format!("{prefix}attn_v.weight"),
                format!("{prefix}attn_output.weight"),
                format!("{prefix}attn_q_norm.weight"),
                format!("{prefix}attn_k_norm.weight"),
            ]);
        }
        for name in names {
            let t = model
                .tensors
                .get(&name)
                .ok_or_else(|| Error::InvalidInput(format!("missing tensor '{name}'")))?;
            validate_tensor(t).map_err(|e| Error::InvalidInput(e.to_string()))?;
        }
    }
    let _ = (geometry, layer_count);
    Ok(())
}

fn lookup_tensor(model: &Model, name: &str, expected_dims: &[usize]) -> Result<Tensor, Error> {
    let t = model
        .tensors
        .get(name)
        .ok_or_else(|| Error::InvalidInput(format!("missing tensor '{name}'")))?;
    if t.dimensions.len() != expected_dims.len()
        || t.dimensions
            .iter()
            .zip(expected_dims)
            .any(|(&actual, &expected)| actual == 0 || (expected != 0 && actual != expected))
    {
        return Err(Error::InvalidInput(format!(
            "tensor '{name}' shape mismatch: got {:?}, expected {expected_dims:?}",
            t.dimensions
        )));
    }
    Ok(t.clone())
}

fn load_and_upload_vector(
    model: &Model,
    name: &str,
    width: usize,
    row_scratch: &mut Vec<f32>,
    guard: &mut BufferCleanupGuard<'_>,
) -> Result<BufferId, Error> {
    let tensor = lookup_tensor(model, name, &[width])?;
    row_into(&tensor, 0, row_scratch).map_err(|err| Error::InvalidInput(err.to_string()))?;
    ensure_finite_f32(
        row_scratch,
        &format!("vector '{name}' contains non-finite value"),
    )?;
    guard.alloc_f32_buffer(row_scratch)
}

fn parse_blk_target(target: &str) -> Option<(usize, &str)> {
    let rest = target.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    if layer_str.is_empty() || !layer_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let layer_idx = layer_str.parse::<usize>().ok()?;
    Some((layer_idx, suffix))
}

fn is_live_multi_rank_target(target: &str, recurrent_flags: &[bool]) -> bool {
    let Some((layer_idx, suffix)) = parse_blk_target(target) else {
        return false;
    };
    let Some(&is_recurrent) = recurrent_flags.get(layer_idx) else {
        return false;
    };
    match suffix {
        "ffn_down.weight" | "ffn_gate.weight" | "ffn_up.weight" => true,
        "attn_qkv.weight" | "attn_gate.weight" | "ssm_beta.weight" | "ssm_alpha.weight" => {
            is_recurrent
        }
        "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight" => !is_recurrent,
        _ => false,
    }
}

fn decode_lora_words(tensor: &Tensor) -> Result<Vec<u32>, Error> {
    match tensor.kind {
        0 => {
            if !tensor.data.len().is_multiple_of(4) {
                return Err(Error::InvalidInput(format!(
                    "F32 LoRA tensor '{}' byte length is not a multiple of 4",
                    tensor.name
                )));
            }
            let mut words = Vec::with_capacity(tensor.data.len() / 4);
            for chunk in tensor.data.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(*chunk);
                if !v.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "F32 LoRA tensor '{}' contains non-finite value",
                        tensor.name
                    )));
                }
                words.push(v.to_bits());
            }
            Ok(words)
        }
        1 => {
            if !tensor.data.len().is_multiple_of(2) {
                return Err(Error::InvalidInput(format!(
                    "F16 LoRA tensor '{}' byte length is not even",
                    tensor.name
                )));
            }
            let mut words = Vec::with_capacity(tensor.data.len() / 2);
            for chunk in tensor.data.as_chunks::<2>().0 {
                let v = half_to_float(u16::from_le_bytes(*chunk));
                if !v.is_finite() || v.abs() >= 65_520.0 {
                    return Err(Error::InvalidInput(format!(
                        "F16 LoRA tensor '{}' contains non-finite or overflowed value",
                        tensor.name
                    )));
                }
                words.push(v.to_bits());
            }
            Ok(words)
        }
        kind => Err(Error::InvalidInput(format!(
            "unsupported LoRA tensor '{}' encoding {kind}",
            tensor.name
        ))),
    }
}

fn upload_arena_words(
    words: &[u32],
    guard: &mut BufferCleanupGuard<'_>,
) -> Result<BufferSpan, Error> {
    let bytes = u32_slice_bytes(words.len())?;
    let span = guard.arena.alloc(guard.device, bytes)?;
    guard
        .device
        .write_buffer_u32_at(span.buffer, span.offset, words)?;
    Ok(span)
}

fn repack_lora_b_f32_coalesced(words: &[u32], rank: usize, out_features: usize) -> Vec<u32> {
    let mut out = vec![0_u32; rank * out_features];
    for row in 0..out_features {
        let src_base = row * rank;
        for r in 0..rank {
            out[r * out_features + row] = words[src_base + r];
        }
    }
    out
}

fn decode_lora_f16_packed_a(
    tensor: &Tensor,
    in_features: usize,
    rank: usize,
) -> Result<Vec<u32>, Error> {
    let expected_bytes = in_features
        .checked_mul(rank)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| Error::ResourceLimit("F16 LoRA A byte size overflow".to_owned()))?;
    if tensor.data.len() != expected_bytes {
        return Err(Error::InvalidInput(format!(
            "F16 LoRA tensor '{}' byte length mismatch",
            tensor.name
        )));
    }
    let halves = tensor.data.as_chunks::<2>().0;
    let in_words = in_features.div_ceil(2);
    let mut packed = Vec::with_capacity(rank * in_words);
    for r in 0..rank {
        let row_base = r * in_features;
        for pair in 0..in_words {
            let c0 = pair * 2;
            let lo = u16::from_le_bytes(halves[row_base + c0]);
            let hi = if c0 + 1 < in_features {
                u16::from_le_bytes(halves[row_base + c0 + 1])
            } else {
                0
            };
            packed.push(u32::from(lo) | (u32::from(hi) << 16));
        }
    }
    Ok(packed)
}

fn decode_lora_f16_packed_b_coalesced(
    tensor: &Tensor,
    rank: usize,
    out_features: usize,
) -> Result<Vec<u32>, Error> {
    let expected_bytes = rank
        .checked_mul(out_features)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| Error::ResourceLimit("F16 LoRA B byte size overflow".to_owned()))?;
    if tensor.data.len() != expected_bytes {
        return Err(Error::InvalidInput(format!(
            "F16 LoRA tensor '{}' byte length mismatch",
            tensor.name
        )));
    }
    let halves = tensor.data.as_chunks::<2>().0;
    let out_words = out_features.div_ceil(2);
    let mut packed = Vec::with_capacity(rank * out_words);
    for r in 0..rank {
        for pair in 0..out_words {
            let row0 = pair * 2;
            let lo = u16::from_le_bytes(halves[row0 * rank + r]);
            let hi = if row0 + 1 < out_features {
                u16::from_le_bytes(halves[(row0 + 1) * rank + r])
            } else {
                0
            };
            packed.push(u32::from(lo) | (u32::from(hi) << 16));
        }
    }
    Ok(packed)
}

struct PreparedLinearLoraFactor {
    a_words: Vec<u32>,
    b_words: Vec<u32>,
    a_packed_f16: Option<Vec<u32>>,
    b_packed_f16: Option<Vec<u32>>,
    in_features: usize,
    out_features: usize,
    rank: usize,
    scaling: f32,
}

#[derive(Default)]
struct PreparedAdapters {
    multi_rank_linear: BTreeMap<String, PreparedLinearLoraFactor>,
    max_rank: usize,
    content_sha256: String,
    multi_rank_scale: Option<f32>,
    residual_direction_words: Option<Vec<u32>>,
    residual_direction_sha256: Option<String>,
    residual_d_norm_sq_bits: Option<u32>,
    residual_config: Option<ResidualProjectionConfig>,
    residual_v2: Option<PreparedResidualV2>,
}

#[expect(
    clippy::too_many_lines,
    reason = "Validates, repacks/packs F32/F16 LoRA and residual-projection adapters, and hashes adapter content SHA-256."
)]
fn prepare_adapters_upload(
    base_model: &Model,
    geometry: &GraphGeometry,
    recurrent_flags: &[bool],
    _has_separate_output: bool,
    adapters: VulkanBatchedAdapters<'_>,
) -> Result<PreparedAdapters, Error> {
    let mut prepared = PreparedAdapters::default();
    let mut hasher = Hasher::new().map_err(|err| Error::InvalidInput(err.to_string()))?;
    hash_bytes(&mut hasher, b"vk-batched-adapters-v1:")?;

    if let Some(spec) = adapters.multi_rank {
        MultiRankAdapter::validate_scale(spec.scale)
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        let mr_scale = MultiRankAdapter::normalize_scale(spec.scale);
        let validated = MultiRankAdapter::from_model(base_model, spec.adapter, spec.policy)
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        let alpha = validated.alpha();
        let policy_tag = match spec.policy {
            MultiRankPolicy::NpuFriendly => "npu-friendly",
            MultiRankPolicy::AnyLinear => "any-linear",
        };
        hash_str(&mut hasher, b"mr-id:", validated.identity())?;
        hash_str(&mut hasher, b"mr-pol:", policy_tag)?;
        hash_u32(&mut hasher, alpha.to_bits())?;
        hash_usize(&mut hasher, validated.target_count())?;

        for target in validated.targets() {
            if !is_live_multi_rank_target(target, recurrent_flags) {
                return Err(Error::InvalidInput(
                    "multi-rank adapter target is outside the supported live GPU graph".to_owned(),
                ));
            }
            let a_tensor = spec
                .adapter
                .tensors
                .get(&format!("{target}.lora_a"))
                .ok_or_else(|| Error::InvalidInput("multi-rank lora_a missing".to_owned()))?;
            let b_tensor = spec
                .adapter
                .tensors
                .get(&format!("{target}.lora_b"))
                .ok_or_else(|| Error::InvalidInput("multi-rank lora_b missing".to_owned()))?;
            let [in_features, rank] = a_tensor.dimensions.as_slice() else {
                return Err(Error::InvalidInput(
                    "multi-rank lora_a must be rank 2".to_owned(),
                ));
            };
            let [b_rank, out_features] = b_tensor.dimensions.as_slice() else {
                return Err(Error::InvalidInput(
                    "multi-rank lora_b must be rank 2".to_owned(),
                ));
            };
            if *b_rank != *rank {
                return Err(Error::InvalidInput(
                    "multi-rank lora_a/lora_b rank mismatch".to_owned(),
                ));
            }
            let rank_u16 = u16::try_from(*rank).map_err(|_| {
                Error::ResourceLimit("multi-rank adapter rank exceeds u16".to_owned())
            })?;
            let scaling = alpha / f32::from(rank_u16);
            let a_words = decode_lora_words(a_tensor)?;
            let b_words_raw = decode_lora_words(b_tensor)?;
            let b_words = repack_lora_b_f32_coalesced(&b_words_raw, *rank, *out_features);
            let is_f16 = a_tensor.kind == 1 && b_tensor.kind == 1;
            let a_packed_f16 = if is_f16 {
                Some(decode_lora_f16_packed_a(a_tensor, *in_features, *rank)?)
            } else {
                None
            };
            let b_packed_f16 = if is_f16 {
                Some(decode_lora_f16_packed_b_coalesced(
                    b_tensor,
                    *rank,
                    *out_features,
                )?)
            } else {
                None
            };
            hash_str(&mut hasher, b"mr-tgt:", target)?;
            hash_usize(&mut hasher, *in_features)?;
            hash_usize(&mut hasher, *out_features)?;
            hash_usize(&mut hasher, *rank)?;
            hash_u32(&mut hasher, a_tensor.kind)?;
            hash_u32(&mut hasher, b_tensor.kind)?;
            for &w in &a_words {
                hash_u32(&mut hasher, w)?;
            }
            for &w in &b_words {
                hash_u32(&mut hasher, w)?;
            }
            prepared.multi_rank_linear.insert(
                target.to_owned(),
                PreparedLinearLoraFactor {
                    a_words,
                    b_words,
                    a_packed_f16,
                    b_packed_f16,
                    in_features: *in_features,
                    out_features: *out_features,
                    rank: *rank,
                    scaling,
                },
            );
            prepared.max_rank = prepared.max_rank.max(*rank);
        }
        prepared.multi_rank_scale = Some(mr_scale);
    } else {
        hash_bytes(&mut hasher, b"mr-none")?;
    }

    if let Some(spec) = adapters.residual_projection {
        if spec.projection.dim() != geometry.embedding {
            return Err(Error::InvalidInput(format!(
                "residual projection dimension {} does not match model embedding {}",
                spec.projection.dim(),
                geometry.embedding,
            )));
        }
        let validated_cfg = spec
            .config
            .validate(recurrent_flags.len())
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        if let Some(bundle) = spec.projection.bundle() {
            if bundle.num_layers() != recurrent_flags.len() {
                return Err(Error::InvalidInput(format!(
                    "SB2STR02 bundle layer count {} does not match model layer count {}",
                    bundle.num_layers(),
                    recurrent_flags.len(),
                )));
            }
            if validated_cfg.threshold.is_some() {
                return Err(Error::InvalidInput(
                    "v2 residual steering bundle does not accept global threshold".to_owned(),
                ));
            }
            hash_str(
                &mut hasher,
                b"rp-v2-id:",
                spec.projection.execution_identity(),
            )?;
            hash_usize(&mut hasher, spec.projection.dim())?;
            hash_usize(&mut hasher, bundle.num_layers())?;
            hash_u32(&mut hasher, u32::from(bundle.default_norm_preserving()))?;
            hash_u32(&mut hasher, bundle.withdrawal_tokens())?;

            let mut entries = Vec::with_capacity(bundle.entries().len());
            for entry in bundle.entries() {
                let rank_usize = entry.rank();
                let rank_u32 = u32::try_from(rank_usize).map_err(|_| {
                    Error::ResourceLimit("SB2STR02 entry rank exceeds u32".to_owned())
                })?;
                let mut alphas = [0.0_f32; 4];
                let mut threshold_bits = [0_u32; 4];
                for j in 0..rank_usize {
                    alphas[j] = entry.alphas()[j];
                    threshold_bits[j] = entry.thresholds()[j].to_bits();
                }
                let mut basis_words = Vec::with_capacity(rank_usize * geometry.embedding);
                for vec in entry.basis() {
                    basis_words.extend(vec.iter().copied().map(f32::to_bits));
                }
                let cast_words = entry
                    .cast_detector()
                    .map(|det| det.iter().copied().map(f32::to_bits).collect());
                entries.push(PreparedResidualV2Entry {
                    layer_idx: entry.layer_idx(),
                    sites: entry.sites(),
                    rank: rank_u32,
                    rectified_half_space: entry.rectified_half_space(),
                    has_cast_gate: entry.has_cast_gate(),
                    cast_threshold_bits: entry.cast_threshold().to_bits(),
                    alphas,
                    threshold_bits,
                    basis_words,
                    cast_words,
                });
            }
            prepared.residual_direction_sha256 = Some(spec.projection.raw_sha256().to_owned());
            prepared.residual_config = Some(validated_cfg);
            prepared.residual_v2 = Some(PreparedResidualV2 {
                default_norm_preserving: bundle.default_norm_preserving(),
                withdrawal_tokens: bundle.withdrawal_tokens(),
                dummy_cast_words: vec![0_u32; geometry.embedding.max(1)],
                entries,
            });
        } else {
            let d_norm_sq_f32 = f64_to_f32_ieee(spec.projection.d_norm_sq());
            if !d_norm_sq_f32.is_finite() || d_norm_sq_f32 <= 0.0 {
                return Err(Error::InvalidInput(
                    "residual projection direction squared norm must be positive finite in f32"
                        .to_owned(),
                ));
            }
            hash_str(&mut hasher, b"rp-id:", spec.projection.execution_identity())?;
            hash_usize(&mut hasher, spec.projection.dim())?;
            prepared.residual_direction_words = Some(
                spec.projection
                    .direction()
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect(),
            );
            prepared.residual_direction_sha256 = Some(spec.projection.raw_sha256().to_owned());
            prepared.residual_d_norm_sq_bits = Some(d_norm_sq_f32.to_bits());
            prepared.residual_config = Some(validated_cfg);
        }
    } else {
        hash_bytes(&mut hasher, b"rp-none")?;
    }

    let digest = hasher
        .finish()
        .map_err(|err| Error::InvalidInput(err.to_string()))?;
    prepared.content_sha256 = const_hex::encode(digest);
    Ok(prepared)
}

fn parse_and_upload_adapters(
    base_model: &Model,
    geometry: &GraphGeometry,
    recurrent_flags: &[bool],
    has_separate_output: bool,
    adapters: VulkanBatchedAdapters<'_>,
    guard: &mut BufferCleanupGuard<'_>,
) -> Result<UploadedAdapters, Error> {
    let prepared = prepare_adapters_upload(
        base_model,
        geometry,
        recurrent_flags,
        has_separate_output,
        adapters,
    )?;
    let residual_direction_span = prepared
        .residual_direction_words
        .as_deref()
        .map(|words| upload_arena_words(words, guard))
        .transpose()?;
    let residual_v2 = if let Some(v2) = &prepared.residual_v2 {
        let dummy_cast_span = upload_arena_words(&v2.dummy_cast_words, guard)?;
        let mut entries_by_layer: Vec<Option<GpuResidualV2Entry>> =
            (0..recurrent_flags.len()).map(|_| None).collect();
        for entry in &v2.entries {
            let basis_span = upload_arena_words(&entry.basis_words, guard)?;
            let cast_span = entry
                .cast_words
                .as_deref()
                .map(|words| upload_arena_words(words, guard))
                .transpose()?;
            entries_by_layer[entry.layer_idx] = Some(GpuResidualV2Entry {
                sites: entry.sites,
                rank: entry.rank,
                rectified_half_space: entry.rectified_half_space,
                has_cast_gate: entry.has_cast_gate,
                cast_threshold_bits: entry.cast_threshold_bits,
                alphas: entry.alphas,
                threshold_bits: entry.threshold_bits,
                basis_span,
                cast_span,
            });
        }
        Some(GpuResidualV2Bundle {
            default_norm_preserving: v2.default_norm_preserving,
            withdrawal_tokens: v2.withdrawal_tokens,
            dummy_cast_span,
            entries_by_layer,
        })
    } else {
        None
    };
    let mut uploaded = UploadedAdapters {
        max_rank: prepared.max_rank,
        content_sha256: prepared.content_sha256,
        multi_rank_scale: prepared.multi_rank_scale,
        residual_direction_span,
        residual_direction_sha256: prepared.residual_direction_sha256,
        residual_d_norm_sq_bits: prepared.residual_d_norm_sq_bits,
        residual_config: prepared.residual_config,
        residual_v2,
        ..UploadedAdapters::default()
    };
    for (target, factor) in prepared.multi_rank_linear {
        let (a_upload, b_upload, is_f16) =
            if let (Some(ap), Some(bp)) = (&factor.a_packed_f16, &factor.b_packed_f16) {
                (ap.as_slice(), bp.as_slice(), true)
            } else {
                (factor.a_words.as_slice(), factor.b_words.as_slice(), false)
            };
        let a_span = upload_arena_words(a_upload, guard)?;
        let b_span = upload_arena_words(b_upload, guard)?;
        uploaded.multi_rank_linear.insert(
            target,
            GpuLoraFactor {
                a_span,
                b_span,
                in_features: factor.in_features,
                out_features: factor.out_features,
                rank: factor.rank,
                scaling: factor.scaling,
                is_f16,
            },
        );
    }
    Ok(uploaded)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shares reusable host repack and row scratch buffers across all layer matrix uploads."
)]
fn upload_matrix_by_name(
    model: &Model,
    name: &str,
    cols: usize,
    rows: usize,
    transforms: &GraphTransforms,
    adapters: &UploadedAdapters,
    repack_scratch: &mut Vec<u32>,
    row_scratch: &mut Vec<f32>,
    guard: &mut BufferCleanupGuard<'_>,
) -> Result<GpuMatrixWeight, Error> {
    let tensor = lookup_tensor(model, name, &[cols, rows])?;
    upload_matrix_tensor(
        &tensor,
        transforms,
        adapters,
        repack_scratch,
        row_scratch,
        guard,
    )
}

fn infer_model_compile_profile(
    model: &Model,
    config: &VulkanBatchedConfig,
    pinned_arithmetic: bool,
    has_separate_output: bool,
) -> PipelineCompileProfile {
    let mut needs_pq2 = false;
    let mut needs_ptq1 = false;
    let mut needs_q8_0 = false;
    for (name, tensor) in &model.tensors {
        let is_model_weight = name.starts_with("blk.")
            || (has_separate_output && name == "output.weight")
            || (!has_separate_output && name == "token_embd.weight");
        if !is_model_weight || tensor.dimensions.len() != 2 {
            continue;
        }
        match tensor.kind {
            KIND_PQ2 => needs_pq2 = true,
            KIND_PTQ1 => needs_ptq1 = true,
            KIND_Q8_0 => needs_q8_0 = true,
            _ => {}
        }
    }
    if !(needs_pq2 || needs_ptq1 || needs_q8_0) {
        // Conservative fallback if no recognized quantized weight encoding was seen.
        needs_pq2 = true;
        needs_ptq1 = true;
        needs_q8_0 = true;
    }
    PipelineCompileProfile {
        needs_pq2,
        needs_ptq1,
        needs_q8_0,
        pinned_only: Some(pinned_arithmetic),
        needs_f16_kv: config.kv_precision == VulkanKvPrecision::Fp16,
        needs_f32_kv: config.kv_precision == VulkanKvPrecision::Fp32,
        needs_coopmat: config.use_coopmat_prefill && (needs_pq2 || needs_ptq1),
    }
}

fn upload_matrix_tensor(
    tensor: &Tensor,
    transforms: &GraphTransforms,
    adapters: &UploadedAdapters,
    repack_scratch: &mut Vec<u32>,
    row_scratch: &mut Vec<f32>,
    guard: &mut BufferCleanupGuard<'_>,
) -> Result<GpuMatrixWeight, Error> {
    let [cols, rows] = tensor.dimensions.as_slice() else {
        return Err(Error::InvalidInput(format!(
            "matrix '{}' must be rank 2, got {:?}",
            tensor.name, tensor.dimensions
        )));
    };
    let (cols, rows) = (*cols, *rows);
    let (rotated, grouped_ssm) = transforms.basis(&tensor.name);

    let (encoding, span) = match tensor.kind {
        KIND_PQ2 if cols.is_multiple_of(128) => {
            validate_matrix(tensor, KIND_PQ2, 128)?;
            let word_len = repack_coalesced_word_count(KIND_PQ2, cols, rows)?;
            let span = guard
                .arena
                .alloc_u32_in_place(guard.device, word_len, |dst_bytes| {
                    repack_coalesced_into_bytes(KIND_PQ2, &tensor.data, cols, rows, dst_bytes)
                })?;
            let enc = if cols.is_multiple_of(256) {
                WeightEncoding::Pq2Q8k
            } else {
                WeightEncoding::Pq2Q8_0
            };
            (enc, span)
        }
        KIND_PTQ1 if cols.is_multiple_of(128) => {
            validate_matrix(tensor, KIND_PTQ1, 128)?;
            let word_len = repack_coalesced_word_count(KIND_PTQ1, cols, rows)?;
            let span = guard
                .arena
                .alloc_u32_in_place(guard.device, word_len, |dst_bytes| {
                    repack_coalesced_into_bytes(KIND_PTQ1, &tensor.data, cols, rows, dst_bytes)
                })?;
            (WeightEncoding::Ptq1Q8_0, span)
        }
        KIND_Q8_0 if cols.is_multiple_of(32) => {
            validate_matrix(tensor, KIND_Q8_0, 32)?;
            let word_len = repack_coalesced_word_count(KIND_Q8_0, cols, rows)?;
            let span = guard
                .arena
                .alloc_u32_in_place(guard.device, word_len, |dst_bytes| {
                    repack_coalesced_into_bytes(KIND_Q8_0, &tensor.data, cols, rows, dst_bytes)
                })?;
            (WeightEncoding::Q8_0, span)
        }
        _ => {
            let total = cols
                .checked_mul(rows)
                .ok_or_else(|| Error::ResourceLimit("F32 matrix element overflow".to_owned()))?;
            repack_scratch.clear();
            repack_scratch.reserve(total);
            for r in 0..rows {
                row_into(tensor, r, row_scratch)
                    .map_err(|err| Error::InvalidInput(err.to_string()))?;
                ensure_finite_f32(
                    row_scratch,
                    &format!("matrix '{}' contains non-finite value", tensor.name),
                )?;
                repack_scratch.extend(row_scratch.iter().copied().map(f32::to_bits));
            }
            let bytes = u32_slice_bytes(repack_scratch.len())?;
            let span = guard.arena.alloc(guard.device, bytes)?;
            guard
                .device
                .write_buffer_u32_at(span.buffer, span.offset, repack_scratch)?;
            (WeightEncoding::F32, span)
        }
    };
    let multi_rank = adapters
        .multi_rank_linear
        .get(&tensor.name)
        .copied()
        .filter(|lora| lora.in_features == cols && lora.out_features == rows);
    Ok(GpuMatrixWeight {
        span,
        encoding,
        cols,
        rows,
        rotated,
        grouped_ssm,
        multi_rank,
    })
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Uploads all tensors and initial zeroed GPU state buffers for one recurrent GDN layer."
)]
fn upload_recurrent_attention(
    model: &Model,
    prefix: &str,
    geometry: &GraphGeometry,
    transforms: &GraphTransforms,
    adapters: &UploadedAdapters,
    repack_scratch: &mut Vec<u32>,
    row_scratch: &mut Vec<f32>,
    guard: &mut BufferCleanupGuard<'_>,
) -> Result<GpuLayerAttention, Error> {
    let channels = geometry.convolution_width();
    let qkv = upload_matrix_by_name(
        model,
        &format!("{prefix}attn_qkv.weight"),
        geometry.embedding,
        channels,
        transforms,
        adapters,
        repack_scratch,
        row_scratch,
        guard,
    )?;
    let gate = upload_matrix_by_name(
        model,
        &format!("{prefix}attn_gate.weight"),
        geometry.embedding,
        geometry.value_width(),
        transforms,
        adapters,
        repack_scratch,
        row_scratch,
        guard,
    )?;
    let beta = upload_matrix_by_name(
        model,
        &format!("{prefix}ssm_beta.weight"),
        geometry.embedding,
        geometry.ssm_values,
        transforms,
        adapters,
        repack_scratch,
        row_scratch,
        guard,
    )?;
    let alpha = upload_matrix_by_name(
        model,
        &format!("{prefix}ssm_alpha.weight"),
        geometry.embedding,
        geometry.ssm_values,
        transforms,
        adapters,
        repack_scratch,
        row_scratch,
        guard,
    )?;

    let conv_tensor = lookup_tensor(
        model,
        &format!("{prefix}ssm_conv1d.weight"),
        &[geometry.convolution, channels],
    )?;
    let mut conv_flat = vec![0.0_f32; geometry.convolution * channels];
    for ch in 0..channels {
        row_into(&conv_tensor, ch, row_scratch)
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        ensure_finite_f32(row_scratch, "conv1d weight contains non-finite value")?;
        for (tap, &val) in row_scratch.iter().enumerate() {
            conv_flat[tap * channels + ch] = val;
        }
    }
    let convolution_w = guard.alloc_f32_buffer(&conv_flat)?;

    let time_bias = load_and_upload_vector(
        model,
        &format!("{prefix}ssm_dt.bias"),
        geometry.ssm_values,
        row_scratch,
        guard,
    )?;

    let ssm_a_tensor = lookup_tensor(model, &format!("{prefix}ssm_a"), &[geometry.ssm_values])?;
    row_into(&ssm_a_tensor, 0, row_scratch).map_err(|err| Error::InvalidInput(err.to_string()))?;
    if row_scratch.iter().any(|&v| !v.is_finite() || v > 0.0) {
        return Err(Error::InvalidInput(
            "recurrent decay ssm_a must be finite and nonpositive".to_owned(),
        ));
    }
    let ssm_a = guard.alloc_f32_buffer(row_scratch)?;

    let norm_w = load_and_upload_vector(
        model,
        &format!("{prefix}ssm_norm.weight"),
        geometry.ssm_head,
        row_scratch,
        guard,
    )?;
    let output = upload_matrix_by_name(
        model,
        &format!("{prefix}ssm_out.weight"),
        geometry.value_width(),
        geometry.embedding,
        transforms,
        adapters,
        repack_scratch,
        row_scratch,
        guard,
    )?;

    let conv_state_elems = (geometry.convolution - 1) * channels;
    let conv_state = if conv_state_elems > 0 {
        let conv_bytes = f32_slice_bytes(conv_state_elems)?;
        let id = guard.alloc_readback_storage(conv_bytes)?;
        guard.device.fill_buffer_zero(id, 0, conv_bytes)?;
        id
    } else {
        guard.alloc_storage(MIN_NORM_OR_BIAS_BYTES)?
    };

    let matrix_state_elems = geometry.ssm_head * geometry.ssm_head * geometry.ssm_values;
    let matrix_bytes = f32_slice_bytes(matrix_state_elems)?;
    let matrix_state = guard.alloc_readback_storage(matrix_bytes)?;
    guard
        .device
        .fill_buffer_zero(matrix_state, 0, matrix_bytes)?;

    Ok(GpuLayerAttention::Recurrent {
        qkv,
        gate,
        beta,
        alpha,
        convolution_w,
        time_bias,
        ssm_a,
        norm_w,
        output,
        conv_state,
        conv_state_elems,
        matrix_state,
        matrix_state_elems,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "Uploads all tensors and allocates GPU KV caches for one full-attention layer."
)]
fn upload_full_attention(
    model: &Model,
    prefix: &str,
    geometry: &GraphGeometry,
    kv_precision: VulkanKvPrecision,
    transforms: &GraphTransforms,
    adapters: &UploadedAdapters,
    repack_scratch: &mut Vec<u32>,
    row_scratch: &mut Vec<f32>,
    guard: &mut BufferCleanupGuard<'_>,
) -> Result<GpuLayerAttention, Error> {
    let query = upload_matrix_by_name(
        model,
        &format!("{prefix}attn_q.weight"),
        geometry.embedding,
        geometry.head * geometry.heads * 2,
        transforms,
        adapters,
        repack_scratch,
        row_scratch,
        guard,
    )?;
    let key = upload_matrix_by_name(
        model,
        &format!("{prefix}attn_k.weight"),
        geometry.embedding,
        geometry.kv_width(),
        transforms,
        adapters,
        repack_scratch,
        row_scratch,
        guard,
    )?;
    let value = upload_matrix_by_name(
        model,
        &format!("{prefix}attn_v.weight"),
        geometry.embedding,
        geometry.kv_width(),
        transforms,
        adapters,
        repack_scratch,
        row_scratch,
        guard,
    )?;
    let output = upload_matrix_by_name(
        model,
        &format!("{prefix}attn_output.weight"),
        geometry.q_width(),
        geometry.embedding,
        transforms,
        adapters,
        repack_scratch,
        row_scratch,
        guard,
    )?;
    let query_norm_w = load_and_upload_vector(
        model,
        &format!("{prefix}attn_q_norm.weight"),
        geometry.head,
        row_scratch,
        guard,
    )?;
    let key_norm_w = load_and_upload_vector(
        model,
        &format!("{prefix}attn_k_norm.weight"),
        geometry.head,
        row_scratch,
        guard,
    )?;

    let kv_elems = geometry
        .context_limit
        .checked_mul(geometry.kv_width())
        .ok_or_else(|| Error::ResourceLimit("KV cache size overflow".to_owned()))?;
    let cache_bytes = match kv_precision {
        VulkanKvPrecision::Fp16 => u32_slice_bytes(kv_elems / 2)?,
        VulkanKvPrecision::Fp32 => f32_slice_bytes(kv_elems)?,
    }
    .max(MIN_NORM_OR_BIAS_BYTES);
    let k_cache = guard.alloc_storage(cache_bytes)?;
    let v_cache = guard.alloc_storage(cache_bytes)?;
    guard.device.fill_buffer_zero(k_cache, 0, cache_bytes)?;
    guard.device.fill_buffer_zero(v_cache, 0, cache_bytes)?;

    Ok(GpuLayerAttention::Full {
        query,
        key,
        value,
        output,
        query_norm_w,
        key_norm_w,
        k_cache,
        v_cache,
    })
}

struct PreparedTileUpload {
    attention: Option<DecodeAttention>,
    staged_bank: Option<usize>,
    has_full_layers: bool,
}

enum TileHostBuffer {
    QueueIdle(BufferId),
    Staging(IdleStagingBuffer),
}

/// A graph staging allocation admitted by the current bank ownership check.
pub(crate) struct IdleStagingBuffer(BufferId);

impl IdleStagingBuffer {
    pub(crate) const fn id(self) -> BufferId {
        self.0
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum FinalLayerMode {
    FullAllTokens,
    IngestOnly,
    LastTokenLogits,
}

struct AttentionChunkSpans {
    q_in: BufferSpan,
    o_out: BufferSpan,
    copy_back: Option<(u32, u32)>,
}

struct TileScratchPlan {
    allocated_tile_tokens: usize,
    score_bytes: u64,
    sizes: [u64; 27],
}

fn compute_max_wg_tile_tokens(
    geometry: &GraphGeometry,
    max_wg: [u32; 3],
    requested: usize,
) -> usize {
    let wg_x = usize::try_from(max_wg[0]).unwrap_or(65_535);
    let wg_y = usize::try_from(max_wg[1]).unwrap_or(65_535);
    let wg_z = usize::try_from(max_wg[2]).unwrap_or(65_535);
    let wg_block = usize::try_from(WORKGROUP_X).unwrap_or(64);
    let max_heads = [geometry.heads, geometry.kv_heads, geometry.ssm_values, 1]
        .into_iter()
        .max()
        .unwrap_or(1);
    let max_1d_per_tok = [
        geometry.embedding,
        geometry.feed_forward,
        geometry.value_width(),
        geometry.kv_width(),
        geometry.q_width(),
        1,
    ]
    .into_iter()
    .max()
    .unwrap_or(1);

    let cap_y = wg_y / max_heads;
    let cap_1d = wg_x.saturating_mul(wg_block) / max_1d_per_tok;
    requested.min(cap_y).min(wg_z).min(cap_1d).max(1)
}

const fn can_use_flash_gqa6_for(
    geometry: &GraphGeometry,
    kv_precision: VulkanKvPrecision,
    attention_strategy: AttentionStrategy,
    max_compute_shared_memory_size: u32,
) -> bool {
    matches!(kv_precision, VulkanKvPrecision::Fp16)
        && !matches!(attention_strategy, AttentionStrategy::ForceDecomposed)
        && geometry.kv_heads > 0
        && geometry.heads == geometry.kv_heads * 6
        && geometry.head > 0
        && geometry.head <= 256
        && geometry.head.is_multiple_of(2)
        && max_compute_shared_memory_size >= spirv::ATTN_FLASH_GQA6_SHARED_MEMORY_BYTES * 2
}

struct TileScratchInputs {
    embedding: usize,
    max_f32_work: usize,
    act_q8k_words_per_tok: usize,
    act_q8_0_words_per_tok: usize,
    rank_per_tok: usize,
    rope: usize,
    score_per_tok: usize,
    use_flash_gqa6: bool,
    key_scratch_bytes: u64,
    val_scratch_bytes: u64,
    logits_bytes: u64,
}

fn build_tile_scratch_plan(
    inputs: &TileScratchInputs,
    tile_tokens: usize,
    score_tokens: usize,
) -> Result<TileScratchPlan, Error> {
    let hidden_bytes = f32_slice_bytes(tile_tokens * inputs.embedding)?.max(MIN_SCRATCH_BYTES);
    let work_bytes = f32_slice_bytes(tile_tokens * inputs.max_f32_work)?.max(MIN_SCRATCH_BYTES);
    let act_q8k_bytes =
        u32_slice_bytes(tile_tokens * inputs.act_q8k_words_per_tok)?.max(MIN_SCRATCH_BYTES);
    let act_q8_0_bytes =
        u32_slice_bytes(tile_tokens * inputs.act_q8_0_words_per_tok)?.max(MIN_SCRATCH_BYTES);
    let lora_ranks_bytes =
        f32_slice_bytes(tile_tokens * inputs.rank_per_tok)?.max(MIN_SCRATCH_BYTES);
    let rope_bytes = f32_slice_bytes(tile_tokens * inputs.rope)?.max(MIN_SCRATCH_BYTES);
    let score_bytes = if inputs.use_flash_gqa6 {
        MIN_SCRATCH_BYTES
    } else {
        let score_elems = score_tokens
            .checked_mul(inputs.score_per_tok)
            .ok_or_else(|| Error::ResourceLimit("attention score buffer overflow".to_owned()))?;
        f32_slice_bytes(score_elems)?.max(MIN_SCRATCH_BYTES)
    };

    let sizes = [
        hidden_bytes,
        hidden_bytes,
        hidden_bytes,
        work_bytes,
        work_bytes,
        work_bytes,
        act_q8k_bytes,
        act_q8_0_bytes,
        work_bytes,
        work_bytes,
        work_bytes,
        work_bytes,
        work_bytes,
        inputs.key_scratch_bytes,
        inputs.val_scratch_bytes,
        rope_bytes,
        lora_ranks_bytes,
        score_bytes,
        score_bytes,
        inputs.logits_bytes,
        MIN_NORM_OR_BIAS_BYTES,
        hidden_bytes,
        hidden_bytes,
        rope_bytes,
        rope_bytes,
        lora_ranks_bytes,
        lora_ranks_bytes,
    ];
    Ok(TileScratchPlan {
        allocated_tile_tokens: tile_tokens,
        score_bytes,
        sizes,
    })
}

fn plan_coopmat_b_f16_bytes(
    max_proj_in: usize,
    tile_tokens: usize,
    n_tile: u32,
    k_tile: u32,
) -> Result<u64, Error> {
    let k_tile_usize = usize::try_from(k_tile.max(1))
        .map_err(|_| Error::ResourceLimit("coopmat k_tile exceeds usize".to_owned()))?;
    let n_tile_usize = usize::try_from(n_tile.max(1))
        .map_err(|_| Error::ResourceLimit("coopmat n_tile exceeds usize".to_owned()))?;
    let k_padded = max_proj_in.div_ceil(k_tile_usize) * k_tile_usize;
    let n_padded = tile_tokens.div_ceil(n_tile_usize) * n_tile_usize;
    let elems = k_padded
        .checked_mul(n_padded)
        .ok_or_else(|| Error::ResourceLimit("coopmat b_f16 scratch overflow".to_owned()))?;
    let byte_len = elems
        .checked_mul(size_of::<u16>())
        .ok_or_else(|| Error::ResourceLimit("coopmat b_f16 bytes overflow".to_owned()))?;
    let byte_len_u64 = u64::try_from(byte_len)
        .map_err(|_| Error::ResourceLimit("coopmat b_f16 bytes exceed u64".to_owned()))?;
    Ok(byte_len_u64.max(MIN_SCRATCH_BYTES))
}

fn check_tile_scratch_limits(
    plan: &TileScratchPlan,
    extra_scratch_bytes: u64,
    scratch_budget_bytes: u64,
    max_storage_range: u32,
) -> Result<(), Error> {
    let range_u64 = u64::from(max_storage_range);
    if extra_scratch_bytes > range_u64 {
        return Err(Error::ResourceLimit(format!(
            "extra scratch buffer size {extra_scratch_bytes} exceeds maxStorageBufferRange {max_storage_range}"
        )));
    }
    let total_scratch: u64 = plan
        .sizes
        .iter()
        .try_fold(extra_scratch_bytes, |acc, &sz| {
            if sz > range_u64 {
                return Err(Error::ResourceLimit(format!(
                    "scratch buffer size {sz} exceeds maxStorageBufferRange {max_storage_range}"
                )));
            }
            acc.checked_add(sz)
                .ok_or_else(|| Error::ResourceLimit("total scratch size overflow".to_owned()))
        })?;
    if scratch_budget_bytes > 0 && total_scratch > scratch_budget_bytes {
        return Err(Error::ResourceLimit(format!(
            "total GPU graph scratch {total_scratch} exceeds budget {scratch_budget_bytes}"
        )));
    }
    Ok(())
}

#[cfg(test)]
fn plan_tile_scratch(
    geometry: &GraphGeometry,
    max_adapter_rank: usize,
    prefill_tile_tokens: usize,
    scratch_budget_bytes: u64,
    max_storage_range: u32,
    max_wg: [u32; 3],
    use_flash_gqa6: bool,
) -> Result<TileScratchPlan, Error> {
    let (plan, _) = plan_tile_scratch_with_coopmat(
        geometry,
        max_adapter_rank,
        prefill_tile_tokens,
        scratch_budget_bytes,
        max_storage_range,
        max_wg,
        use_flash_gqa6,
        None,
    )?;
    Ok(plan)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Plans tile scratch capacities including optional CoopMat f16 B-packing buffer within budget."
)]
fn plan_tile_scratch_with_coopmat(
    geometry: &GraphGeometry,
    max_adapter_rank: usize,
    prefill_tile_tokens: usize,
    scratch_budget_bytes: u64,
    max_storage_range: u32,
    max_wg: [u32; 3],
    use_flash_gqa6: bool,
    coopmat_tiles: Option<[u32; 2]>,
) -> Result<(TileScratchPlan, Option<u64>), Error> {
    let max_proj_in = [
        geometry.embedding,
        geometry.feed_forward,
        geometry.q_width(),
        geometry.value_width(),
    ]
    .into_iter()
    .max()
    .unwrap_or(geometry.embedding);

    let max_proj_out = [
        geometry.embedding,
        geometry.feed_forward,
        2 * geometry.q_width(),
        geometry.convolution_width(),
        geometry.value_width(),
        geometry.kv_width(),
        geometry.ssm_values,
    ]
    .into_iter()
    .max()
    .unwrap_or(geometry.embedding);

    let max_f32_work = max_proj_in.max(max_proj_out);
    let score_per_tok = geometry
        .context_limit
        .checked_mul(geometry.heads)
        .ok_or_else(|| Error::ResourceLimit("attention score buffer overflow".to_owned()))?;
    let inputs = TileScratchInputs {
        embedding: geometry.embedding,
        max_f32_work,
        act_q8k_words_per_tok: max_proj_in.div_ceil(128) * Q8K_4PLANE_WORDS_PER_HALF,
        act_q8_0_words_per_tok: max_proj_in.div_ceil(32) * Q8_0_WORDS_PER_BLOCK,
        rank_per_tok: max_adapter_rank.max(1),
        rope: geometry.rope,
        score_per_tok,
        use_flash_gqa6,
        key_scratch_bytes: f32_slice_bytes(geometry.key_width())?.max(MIN_SCRATCH_BYTES),
        val_scratch_bytes: f32_slice_bytes(geometry.value_width())?.max(MIN_SCRATCH_BYTES),
        logits_bytes: f32_slice_bytes(geometry.vocabulary)?.max(MIN_SCRATCH_BYTES),
    };

    let coopmat_extra_for = |tokens: usize| -> Result<Option<u64>, Error> {
        let Some([n_tile, k_tile]) = coopmat_tiles.filter(|_| tokens >= 16) else {
            return Ok(None);
        };
        Ok(Some(plan_coopmat_b_f16_bytes(
            max_proj_in,
            tokens,
            n_tile,
            k_tile,
        )?))
    };

    let mut tile_cap = compute_max_wg_tile_tokens(geometry, max_wg, prefill_tile_tokens);
    let b_f16_bytes = loop {
        let candidate = build_tile_scratch_plan(&inputs, tile_cap, 1)?;
        let extra = coopmat_extra_for(tile_cap)?;
        match check_tile_scratch_limits(
            &candidate,
            extra.unwrap_or(0),
            scratch_budget_bytes,
            max_storage_range,
        ) {
            Ok(()) => break extra,
            Err(_) if tile_cap > 1 => {
                tile_cap -= 1;
            }
            Err(err) => return Err(err),
        }
    };

    let mut score_tokens = if use_flash_gqa6 { 1 } else { tile_cap };
    let chosen = loop {
        if let Ok(candidate) = build_tile_scratch_plan(&inputs, tile_cap, score_tokens)
            && check_tile_scratch_limits(
                &candidate,
                b_f16_bytes.unwrap_or(0),
                scratch_budget_bytes,
                max_storage_range,
            )
            .is_ok()
        {
            break candidate;
        }
        score_tokens -= 1;
    };
    Ok((chosen, b_f16_bytes))
}

fn validate_verification_tile_tokens(tokens: usize) -> Result<(), Error> {
    if tokens != 0 && !(2..=MAX_SPECULATIVE_DRAFT_TOKENS).contains(&tokens) {
        return Err(Error::InvalidInput(format!(
            "verification_tile_tokens must be 0 or 2..={MAX_SPECULATIVE_DRAFT_TOKENS}"
        )));
    }
    Ok(())
}

fn verification_logit_bytes(
    vocabulary: usize,
    verification_tile_tokens: usize,
) -> Result<u64, Error> {
    let elements = vocabulary
        .checked_mul(verification_tile_tokens.max(1))
        .ok_or_else(|| Error::ResourceLimit("verification logit buffer overflow".to_owned()))?;
    Ok(f32_slice_bytes(elements)?.max(MIN_SCRATCH_BYTES))
}

fn flash_decode_partial_bytes(geometry: &GraphGeometry) -> Result<u64, Error> {
    let is_gqa6 = geometry.kv_heads > 0 && geometry.heads == geometry.kv_heads * 6;
    if !is_gqa6 {
        return Ok(MIN_SCRATCH_BYTES);
    }
    let elems = usize::try_from(spirv::ATTN_FLASH_GQA6_MAX_VERIFY_TOKENS)
        .ok()
        .and_then(|t| {
            usize::try_from(spirv::ATTN_FLASH_GQA6_MAX_DECODE_SPLITS)
                .ok()
                .and_then(|s| t.checked_mul(s))
        })
        .and_then(|ts| ts.checked_mul(geometry.heads))
        .and_then(|v| v.checked_mul(geometry.head + 2))
        .ok_or_else(|| Error::ResourceLimit("flash decode partial buffer overflow".to_owned()))?;
    Ok(f32_slice_bytes(elems)?.max(MIN_SCRATCH_BYTES))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Allocates all graph scratch, staging, logit, and optional CoopMat f16 buffers within device limits."
)]
fn allocate_scratch(
    geometry: &GraphGeometry,
    max_adapter_rank: usize,
    config: &VulkanBatchedConfig,
    max_storage_range: u32,
    max_wg: [u32; 3],
    use_flash_gqa6: bool,
    coopmat: Option<CoopMatPipelines>,
    guard: &mut BufferCleanupGuard<'_>,
) -> Result<GpuGraphScratch, Error> {
    let logits_bytes =
        verification_logit_bytes(geometry.vocabulary, config.verification_tile_tokens)?;
    if logits_bytes > u64::from(max_storage_range) {
        return Err(Error::ResourceLimit(
            "verification logits exceed maxStorageBufferRange".to_owned(),
        ));
    }
    let extra_logits = logits_bytes - verification_logit_bytes(geometry.vocabulary, 0)?;
    let compact_layout = config
        .compact_sampled_top_k
        .then(|| CompactVocabLayout::plan(geometry.vocabulary, max_storage_range))
        .transpose()?;
    let compact_bytes = compact_layout.as_ref().map_or(0, CompactVocabLayout::bytes);
    let additional_bytes = extra_logits + compact_bytes;
    let scratch_budget_bytes = if config.scratch_budget_bytes == 0 {
        0
    } else {
        config
            .scratch_budget_bytes
            .checked_sub(additional_bytes)
            .filter(|budget| *budget > 0)
            .ok_or_else(|| {
                Error::ResourceLimit("additional logit output exceeds scratch budget".to_owned())
            })?
    };
    let (plan, b_f16_bytes) = plan_tile_scratch_with_coopmat(
        geometry,
        max_adapter_rank,
        config.prefill_tile_tokens,
        scratch_budget_bytes,
        max_storage_range,
        max_wg,
        use_flash_gqa6,
        coopmat.map(|cm| [cm.n_tile, cm.k_tile]),
    )?;
    let sizes = plan.sizes;
    let flash_partial_bytes = flash_decode_partial_bytes(geometry)?;

    Ok(GpuGraphScratch {
        hidden: guard.alloc_storage(sizes[0])?,
        hidden_staging: [
            guard.alloc_storage(sizes[21])?,
            guard.alloc_storage(sizes[22])?,
        ],
        norm: guard.alloc_storage(sizes[1])?,
        delta: guard.alloc_storage(sizes[2])?,
        transformed: guard.alloc_storage(sizes[3])?,
        perm_tmp: guard.alloc_storage(sizes[4])?,
        sign_tmp: guard.alloc_storage(sizes[5])?,
        act_q8k: guard.alloc_storage(sizes[6])?,
        act_q8_0: guard.alloc_storage(sizes[7])?,
        b_f16_scratch: b_f16_bytes
            .map(|bytes| guard.alloc_storage(bytes))
            .transpose()?,
        proj_a: guard.alloc_storage(sizes[8])?,
        proj_b: guard.alloc_storage(sizes[9])?,
        proj_c: guard.alloc_storage(sizes[10])?,
        proj_d: guard.alloc_storage(sizes[11])?,
        proj_e: guard.alloc_storage(sizes[12])?,
        gdn_k: guard.alloc_storage(sizes[13])?,
        gdn_v: guard.alloc_storage(sizes[14])?,
        rope_freqs: guard.alloc_storage(sizes[15])?,
        rope_freqs_staging: [
            guard.alloc_storage(sizes[23])?,
            guard.alloc_storage(sizes[24])?,
        ],
        lora_ranks: guard.alloc_storage(sizes[16])?,
        lora_ranks_staging: [
            guard.alloc_storage(sizes[25])?,
            guard.alloc_storage(sizes[26])?,
            guard.alloc_storage(sizes[26])?,
        ],
        attn_scores: guard.alloc_storage(sizes[17])?,
        attn_probs: guard.alloc_storage(sizes[18])?,
        flash_decode_partials: guard.alloc_storage(flash_partial_bytes)?,
        attn_score_bytes: plan.score_bytes,
        allocated_tile_tokens: plan.allocated_tile_tokens,
        logits: guard.alloc_readback_storage(logits_bytes)?,
        checkpoint_readback: guard.alloc_readback_storage(
            u64::from(max_storage_range).clamp(MIN_SCRATCH_BYTES, CHECKPOINT_READBACK_BYTES),
        )?,
        dummy_state: guard.alloc_storage(sizes[20])?,
        decode_params: guard.alloc_decode_parameters()?,
        decode_params_staging: [
            guard.alloc_decode_parameters()?,
            guard.alloc_decode_parameters()?,
        ],
        argmax_partials: guard.alloc_storage(
            u32_slice_bytes(geometry.vocabulary.div_ceil(256).max(1) * 3)?.max(MIN_SCRATCH_BYTES),
        )?,
        argmax_out: guard.alloc_readback_storage(12_u64.max(MIN_SCRATCH_BYTES))?,
        compact_vocab: compact_layout
            .map(|layout| layout.allocate(guard))
            .transpose()?,
    })
}

struct RopeFrequencyPlan {
    pairs: Vec<(usize, f64)>,
}

impl RopeFrequencyPlan {
    fn new(rope_dim: usize, sections: [usize; 4], base: f32) -> Result<Self, Error> {
        let dimension = f64::from(
            u32::try_from(rope_dim)
                .map_err(|_| Error::ResourceLimit("rope_dim exceeds u32".to_owned()))?,
        );
        let mut pairs = Vec::with_capacity(rope_dim / 2);
        let base = f64::from(base);
        for pair in 0..rope_dim / 2 {
            let sector = pair % 3;
            let axis = if pair < 3 * sections[sector] {
                sector
            } else {
                3
            };
            let exponent = f64::from(
                u32::try_from(pair * 2)
                    .map_err(|_| Error::ResourceLimit("rope pair index exceeds u32".to_owned()))?,
            ) / dimension;
            pairs.push((axis, 1.0_f64 / base.powf(exponent)));
        }
        Ok(Self { pairs })
    }

    fn fill(&self, mrope_positions: [usize; 4], dst: &mut [f32]) -> Result<(), Error> {
        if dst.len() != self.pairs.len() * 2 {
            return Err(Error::InvalidInput(
                "rope frequency buffer length mismatch".to_owned(),
            ));
        }
        let positions = mrope_positions.map(|position| u32::try_from(position).map(f64::from));
        for (&(axis, inverse_frequency), output) in
            self.pairs.iter().zip(dst.as_chunks_mut::<2>().0)
        {
            let position = positions[axis]
                .map_err(|_| Error::ResourceLimit("mrope position exceeds u32".to_owned()))?;
            let angle = position * inverse_frequency;
            output[0] = f64_to_f32_ieee(angle.cos());
            output[1] = f64_to_f32_ieee(angle.sin());
        }
        Ok(())
    }
}

fn hash_config_opt_in_provenance(
    hasher: &mut Hasher,
    config: &VulkanBatchedConfig,
) -> Result<(), Error> {
    if config.verification_tile_tokens != 0 {
        hash_str(hasher, b"verify-all-logits:", "v1")?;
        hash_usize(hasher, config.verification_tile_tokens)?;
    }
    if config.use_coopmat_prefill {
        hash_str(hasher, b"coopmat-prefill:", "v1")?;
    }
    if config.use_chunkwise_gdn_prefill {
        hash_str(hasher, b"chunkwise-gdn-prefill:", "v1")?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Binds all static provenance inputs (device, model, chunk policy, kernel path, shaders, adapters) into one SHA-256."
)]
fn compute_base_provenance(
    device: &AdrenoVulkanDevice,
    model: &Model,
    config: &VulkanBatchedConfig,
    resolved_context_limit: usize,
    resolved_pinned_arithmetic: bool,
    kernel_path: ProjectionKernelPath,
    layer_count: usize,
    pipelines: &VulkanLayerPipelines,
    adapter_content_sha256: &str,
) -> Result<String, Error> {
    let mut hasher = Hasher::new().map_err(|err| Error::InvalidInput(err.to_string()))?;
    hash_str(&mut hasher, b"vk-batched-graph-v2:", &model.identity)?;
    hash_str(&mut hasher, b"dev:", &device.capabilities().identity_sha256)?;
    hash_str(&mut hasher, b"shaders:", pipelines.shader_digests_sha256())?;
    hash_str(&mut hasher, b"path:", kernel_path.as_tag())?;
    hash_str(&mut hasher, b"kv:", config.kv_precision.name())?;
    let strat_tag = match config.attention_strategy {
        AttentionStrategy::Auto => "auto",
        AttentionStrategy::ForceFused => "force-fused",
        AttentionStrategy::ForceDecomposed => "force-decomposed",
    };
    hash_str(&mut hasher, b"attn_strat:", strat_tag)?;
    hash_usize(&mut hasher, config.tdr_policy.layers_per_submit)?;
    hash_usize(&mut hasher, config.tdr_policy.max_stages_per_submit)?;
    hash_usize(&mut hasher, resolved_context_limit)?;
    hash_usize(&mut hasher, layer_count)?;
    hash_u32(&mut hasher, u32::from(resolved_pinned_arithmetic))?;
    hash_u64(&mut hasher, config.scratch_budget_bytes)?;
    hash_usize(&mut hasher, config.prefill_tile_tokens)?;
    hash_config_opt_in_provenance(&mut hasher, config)?;
    hash_str(&mut hasher, b"adapters:", adapter_content_sha256)?;

    // Also include sample attention cache key to tie planner geometry/limits cleanly.
    let sample_desc = AttentionDescriptor {
        query_len: 1,
        total_seq: 1,
        past_len: 0,
        num_heads: 1,
        num_kv_heads: 1,
        head_dim: 2,
        scale: 1.0,
        causal: true,
    };
    let sample_plan = select_attention_plan(
        &sample_desc,
        device.capabilities(),
        config.attention_strategy,
        config.scratch_budget_bytes,
    )?;
    let (qk_digest, pv_digest, fused_digest) = match config.kv_precision {
        VulkanKvPrecision::Fp16 => (
            &pipelines.attn_qk_f16kv_digest,
            &pipelines.attn_pv_f16kv_digest,
            &pipelines.attn_fused_f16kv_digest,
        ),
        VulkanKvPrecision::Fp32 => (
            &pipelines.attn_qk_digest,
            &pipelines.attn_pv_digest,
            &pipelines.attn_fused_digest,
        ),
    };
    let sample_key = attention_cache_key(
        &sample_desc,
        &sample_plan,
        device.capabilities(),
        qk_digest,
        &pipelines.attn_softmax_digest,
        pv_digest,
        fused_digest,
    )?;
    hash_str(&mut hasher, b"attn_sample:", &sample_key)?;
    hash_str(
        &mut hasher,
        b"attn_gqa_prefill_f16kv:",
        &pipelines.attn_fused_gqa_prefill_f16kv_digest,
    )?;

    let digest = hasher
        .finish()
        .map_err(|err| Error::InvalidInput(err.to_string()))?;
    Ok(const_hex::encode(digest))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FusedAttentionKernelKind {
    PerHead,
    GqaGrouped6PrefillF16Kv,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FusedAttentionDispatchChoice {
    kind: FusedAttentionKernelKind,
    grid: [u32; 3],
}

const fn select_fused_attention_dispatch(
    desc: &AttentionDescriptor,
    kv_precision: VulkanKvPrecision,
    max_compute_shared_memory_size: u32,
) -> FusedAttentionDispatchChoice {
    let gqa6_matches = desc.query_len > 1
        && matches!(kv_precision, VulkanKvPrecision::Fp16)
        && desc.num_kv_heads > 0
        && desc.num_heads.is_multiple_of(desc.num_kv_heads)
        && (desc.num_heads / desc.num_kv_heads) == spirv::ATTN_FUSED_GQA6_RATIO
        && desc.total_seq <= spirv::ATTN_FUSED_GQA6_MAX_TOTAL_SEQ
        && (max_compute_shared_memory_size / 2) >= spirv::ATTN_FUSED_GQA6_SHARED_MEMORY_BYTES;
    if gqa6_matches {
        FusedAttentionDispatchChoice {
            kind: FusedAttentionKernelKind::GqaGrouped6PrefillF16Kv,
            grid: [1, desc.num_kv_heads, desc.query_len],
        }
    } else {
        FusedAttentionDispatchChoice {
            kind: FusedAttentionKernelKind::PerHead,
            grid: [1, desc.num_heads, desc.query_len],
        }
    }
}

fn transpose_f32_matrix(src: &[f32], src_rows: usize, src_cols: usize, dst: &mut [f32]) {
    for r in 0..src_rows {
        let row_off = r * src_cols;
        for c in 0..src_cols {
            dst[c * src_rows + r] = src[row_off + c];
        }
    }
}

fn compute_executor_identity(
    base_provenance_sha256: &str,
    multi_rank_scale: Option<f32>,
    residual_config: Option<ResidualProjectionConfig>,
) -> Result<String, Error> {
    let mut hasher = Hasher::new().map_err(|err| Error::InvalidInput(err.to_string()))?;
    hash_str(
        &mut hasher,
        b"vk-batched-exec-id-v1:",
        base_provenance_sha256,
    )?;
    match multi_rank_scale {
        Some(scale) => {
            hash_bytes(&mut hasher, &[1])?;
            hash_u32(&mut hasher, scale.to_bits())?;
        }
        None => hash_bytes(&mut hasher, &[0])?,
    }
    match residual_config {
        Some(cfg) => {
            let norm_alpha = if cfg.alpha == 0.0 { 0.0_f32 } else { cfg.alpha };
            hash_bytes(&mut hasher, &[1, cfg.identity_flags()])?;
            hash_u32(&mut hasher, norm_alpha.to_bits())?;
            hash_u32(
                &mut hasher,
                cfg.layer_min
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(u32::MAX),
            )?;
            hash_u32(
                &mut hasher,
                cfg.layer_max
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(u32::MAX),
            )?;
            match cfg.threshold {
                Some(tau) => {
                    let norm_tau = if tau == 0.0 { 0.0_f32 } else { tau };
                    hash_bytes(&mut hasher, &[1])?;
                    hash_u32(&mut hasher, norm_tau.to_bits())?;
                }
                None => hash_bytes(&mut hasher, &[0])?,
            }
        }
        None => hash_bytes(&mut hasher, &[0])?,
    }
    let digest = hasher
        .finish()
        .map_err(|err| Error::InvalidInput(err.to_string()))?;
    Ok(const_hex::encode(digest))
}

fn f64_to_f32_ieee(value: f64) -> f32 {
    if value == 0.0 {
        return if value.is_sign_negative() {
            -0.0_f32
        } else {
            0.0_f32
        };
    }
    if value.is_nan() {
        return f32::NAN;
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    let bits = value.to_bits();
    let sign = u32::try_from((bits >> 63) & 1).unwrap_or(0) << 31;
    let exp64 = i32::try_from((bits >> 52) & 0x7FF).unwrap_or(0);
    let mant64 = bits & 0x000F_FFFF_FFFF_FFFF;
    let unbiased = exp64 - 1023;
    if unbiased > 127 {
        return f32::from_bits(sign | 0x7F80_0000);
    }
    if unbiased >= -126 {
        let exp32 = u32::try_from(unbiased + 127).unwrap_or(0);
        let mant_hi = u32::try_from(mant64 >> 29).unwrap_or(0);
        let rem = mant64 & ((1_u64 << 29) - 1);
        let half = 1_u64 << 28;
        let round_up = rem > half || (rem == half && (mant_hi & 1) != 0);
        let raw = sign | (exp32 << 23) | mant_hi;
        return f32::from_bits(if round_up { raw + 1 } else { raw });
    }
    let shift = -126 - unbiased;
    if shift > 24 {
        return f32::from_bits(sign);
    }
    let full_mant = (1_u64 << 52) | mant64;
    let total_shift = u32::try_from(29 + shift).unwrap_or(53);
    let sub_mant = u32::try_from(full_mant >> total_shift).unwrap_or(0);
    let rem_mask = (1_u64 << total_shift) - 1;
    let rem = full_mant & rem_mask;
    let half = 1_u64 << (total_shift - 1);
    let round_up = rem > half || (rem == half && (sub_mant & 1) != 0);
    let raw = sign | sub_mant;
    f32::from_bits(if round_up { raw + 1 } else { raw })
}

const fn pipelined_error_requires_invalidation(
    mutated_gpu: bool,
    had_pending_submissions: bool,
) -> bool {
    mutated_gpu || had_pending_submissions
}

fn can_fuse_hadamard_1024_for(
    transform_block: usize,
    geometry: &GraphGeometry,
    basis: (bool, bool),
    cols: usize,
    group: &[(GpuMatrixWeight, BufferId)],
) -> bool {
    let (rotated, grouped_ssm) = basis;
    if !rotated
        || transform_block != 1024
        || cols == 0
        || !cols.is_multiple_of(1024)
        || group.iter().any(|(w, _)| w.encoding == WeightEncoding::F32)
    {
        return false;
    }
    if grouped_ssm {
        let kh = geometry.ssm_keys;
        let rep = geometry.ssm_values.checked_div(kh).unwrap_or(0);
        let hd = geometry.ssm_head;
        return kh > 0 && rep > 0 && hd > 0 && kh * rep * hd == cols;
    }
    true
}

fn can_fuse_gated_rms_norm_hadamard1024(
    transform_block: usize,
    geometry: &GraphGeometry,
    output_w: GpuMatrixWeight,
    val_width: usize,
    has_active_lora: bool,
) -> bool {
    !has_active_lora
        && can_fuse_hadamard_1024_for(
            transform_block,
            geometry,
            output_w.basis(),
            val_width,
            &[(output_w, BufferId(0))],
        )
        && geometry.ssm_head >= 4
        && 1024_usize.is_multiple_of(geometry.ssm_head)
}

fn can_fuse_mul_sigmoid_hadamard1024(
    transform_block: usize,
    geometry: &GraphGeometry,
    output_w: GpuMatrixWeight,
    q_width: usize,
) -> bool {
    can_fuse_hadamard_1024_for(
        transform_block,
        geometry,
        output_w.basis(),
        q_width,
        &[(output_w, BufferId(0))],
    ) && !output_w.grouped_ssm
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FusedAddRmsNormHadamard1024Plan {
    basis: PreQuantizedBasis,
    needs_ptq1: bool,
}

const fn supports_512_add_rms_norm_hadamard1024_limits(
    limits: &crate::VulkanComputeLimits,
    wave64_subgroup_shuffle: bool,
) -> bool {
    let min_smem = if wave64_subgroup_shuffle {
        8_224
    } else {
        10_240
    };
    limits.max_compute_work_group_invocations >= 512
        && limits.max_compute_work_group_size[0] >= 256
        && limits.max_compute_work_group_size[1] >= 2
        && limits.max_compute_shared_memory_size >= min_smem
}

const fn supports_512_add_rms_norm_hadamard1024(device: &AdrenoVulkanDevice) -> bool {
    let caps = device.capabilities();
    supports_512_add_rms_norm_hadamard1024_limits(
        &caps.compute_limits,
        caps.wave64_subgroup_shuffle,
    )
}

fn plan_fused_add_rms_norm_hadamard1024_for(
    transform_block: usize,
    dim: usize,
    tokens: usize,
    targets: &[(GpuMatrixWeight, BufferId)],
    resolved_pinned_arithmetic: bool,
) -> Option<FusedAddRmsNormHadamard1024Plan> {
    if tokens == 0
        || transform_block != 1024
        || dim == 0
        || !dim.is_multiple_of(1024)
        || dim > spirv::MAX_RMS_NORM_VEC4_DIM
    {
        return None;
    }

    let mut has_rot_target = false;
    let mut needs_q8k = false;
    let mut needs_q8_0_non_ptq1 = false;
    let mut needs_ptq1 = false;
    let mut other_basis_uses_q8k = false;
    let mut other_basis_uses_q8_0 = false;

    for &(w, _) in targets {
        if w.basis() == (true, false) {
            has_rot_target = true;
            match w.encoding {
                WeightEncoding::Pq2Q8k => needs_q8k = true,
                WeightEncoding::Pq2Q8_0 | WeightEncoding::Q8_0 => needs_q8_0_non_ptq1 = true,
                WeightEncoding::Ptq1Q8_0 => needs_ptq1 = true,
                WeightEncoding::F32 => return None,
            }
        } else {
            match w.encoding {
                WeightEncoding::Pq2Q8k => other_basis_uses_q8k = true,
                WeightEncoding::Pq2Q8_0 | WeightEncoding::Ptq1Q8_0 | WeightEncoding::Q8_0 => {
                    other_basis_uses_q8_0 = true;
                }
                WeightEncoding::F32 => {}
            }
        }
    }

    let needs_q8_0 = needs_q8_0_non_ptq1 || needs_ptq1;
    let split_pinned_ptq1 = needs_q8_0_non_ptq1 && needs_ptq1 && resolved_pinned_arithmetic;
    if !has_rot_target || !(needs_q8k ^ needs_q8_0) || split_pinned_ptq1 {
        return None;
    }
    if (needs_q8k && other_basis_uses_q8k) || (needs_q8_0 && other_basis_uses_q8_0) {
        return None;
    }

    let basis = if needs_q8k {
        PreQuantizedBasis::Q8k
    } else {
        PreQuantizedBasis::Q8_0
    };
    Some(FusedAddRmsNormHadamard1024Plan { basis, needs_ptq1 })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum F32GemmKernel {
    MatvecScalar,
    MatvecVec4,
    Gemm4Scalar,
    Gemm4Vec4,
    Gemm32Vec4,
}

fn select_f32_gemm_dispatch(
    tokens: usize,
    cols: usize,
    offset: u64,
    supports_32tok: bool,
) -> (F32GemmKernel, u32) {
    let use_vec4 = cols.is_multiple_of(4) && offset.is_multiple_of(16);
    let tokens_u32 = u32::try_from(tokens).unwrap_or(u32::MAX);
    if tokens <= 1 {
        let kernel = if use_vec4 {
            F32GemmKernel::MatvecVec4
        } else {
            F32GemmKernel::MatvecScalar
        };
        (kernel, 1)
    } else if tokens >= 17 && use_vec4 && supports_32tok {
        (F32GemmKernel::Gemm32Vec4, tokens_u32.div_ceil(32))
    } else if use_vec4 {
        (F32GemmKernel::Gemm4Vec4, tokens_u32.div_ceil(4))
    } else {
        (F32GemmKernel::Gemm4Scalar, tokens_u32.div_ceil(4))
    }
}

const fn can_fuse_conv1d_silu_l2_norm_k4_d128(geometry: &GraphGeometry) -> bool {
    let channels = geometry.convolution_width();
    geometry.convolution == 4
        && geometry.ssm_head == 128
        && channels > 0
        && channels.is_multiple_of(128)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_frequency_plan_matches_uncached_f64() -> Result<(), Box<dyn std::error::Error>> {
        for (sections, base) in [([16, 8, 8, 0], 10_000.0_f32), ([9, 4, 3, 16], 1_000_000.0)] {
            let plan = RopeFrequencyPlan::new(64, sections, base)?;
            let mut actual = [0.0_f32; 64];
            for positions in [[0_u32; 4], [63, 63, 63, 0], [127, 511, 1023, u32::MAX]] {
                let [x, y, z, w] = positions;
                plan.fill(
                    [
                        usize::try_from(x)?,
                        usize::try_from(y)?,
                        usize::try_from(z)?,
                        usize::try_from(w)?,
                    ],
                    &mut actual,
                )?;
                for pair in 0_u32..32 {
                    let index = usize::try_from(pair)?;
                    let sector = index % 3;
                    let position = if index / 3 < sections[sector] {
                        positions[sector]
                    } else {
                        positions[3]
                    };
                    let exponent = f64::from(pair * 2) / 64.0;
                    let angle = f64::from(position) * (1.0_f64 / f64::from(base).powf(exponent));
                    assert_eq!(
                        actual[index * 2].to_bits(),
                        f64_to_f32_ieee(angle.cos()).to_bits()
                    );
                    assert_eq!(
                        actual[index * 2 + 1].to_bits(),
                        f64_to_f32_ieee(angle.sin()).to_bits()
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rope_frequency_plan_checks_output_width_and_used_positions() -> Result<(), Error> {
        let plan = RopeFrequencyPlan::new(48, [8, 8, 8, 0], 10_000.0)?;
        assert!(matches!(
            plan.fill([0; 4], &mut [0.0; 47]),
            Err(Error::InvalidInput(_))
        ));
        if let Ok(too_large) = usize::try_from(u64::from(u32::MAX) + 1) {
            let mut actual = [0.0; 48];
            plan.fill([0, 1, 2, too_large], &mut actual)?;
            assert!(matches!(
                plan.fill([0, 1, too_large, 0], &mut actual),
                Err(Error::ResourceLimit(_))
            ));
        }
        Ok(())
    }

    #[test]
    fn tdr_chunk_policy_validates_bounds_and_partitions_layers() -> Result<(), Error> {
        let default_policy = TdrChunkPolicy::default();
        assert_eq!(default_policy.layers_per_submit, 8);
        assert_eq!(default_policy.max_stages_per_submit, 2048);
        assert_eq!(default_policy.expected_submits_for_layers(64)?, 8);
        assert_eq!(default_policy.expected_submits_for_layers(65)?, 9);
        assert_eq!(default_policy.expected_submits_for_layers(0)?, 0);
        assert_eq!(
            default_policy.expected_submits_for_layers(usize::MAX)?,
            usize::MAX.div_ceil(8)
        );

        let ranges = default_policy.layer_chunk_ranges(19)?;
        assert_eq!(ranges, vec![0..8, 8..16, 16..19]);

        assert!(TdrChunkPolicy::new(0, 1024).is_err());
        assert!(TdrChunkPolicy::new(TdrChunkPolicy::MAX_LAYERS_PER_SUBMIT + 1, 1024).is_err());
        assert!(TdrChunkPolicy::new(8, 0).is_err());
        assert!(TdrChunkPolicy::new(8, MAX_DESCRIPTOR_SETS_PER_SUBMIT + 1).is_err());
        Ok(())
    }

    #[test]
    fn f64_to_f32_ieee_matches_exact_bit_cases() {
        for sample in [
            0.0_f64,
            -0.0_f64,
            1e-6_f64,
            10_000.0_f64,
            -1.234_567_89_f64,
            1e-40_f64,
            1e40_f64,
        ] {
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "Test oracle verifies bit-exact equivalence against hardware IEEE f64->f32 cast."
            )]
            let oracle = sample as f32;
            assert_eq!(f64_to_f32_ieee(sample).to_bits(), oracle.to_bits());
        }
        assert!(f64_to_f32_ieee(f64::NAN).is_nan());
        assert_eq!(
            f64_to_f32_ieee(f64::INFINITY).to_bits(),
            f32::INFINITY.to_bits()
        );
        assert_eq!(
            f64_to_f32_ieee(f64::NEG_INFINITY).to_bits(),
            f32::NEG_INFINITY.to_bits()
        );
    }

    #[test]
    fn batched_checkpoint_identity_is_deterministic_and_sensitive_to_state() -> Result<(), Error> {
        let make = |pos: usize, val: f32, nonce: u64, kv_gen: u64| VulkanBatchedCheckpoint {
            executor_identity_sha256: "exec-abc".to_owned(),
            provenance_nonce: nonce,
            position: pos,
            mrope_positions: [pos, pos, pos, 0],
            decode_step: None,
            kv_generation: kv_gen,
            kv_prefix_watermark: pos,
            layers: vec![
                LayerStateCheckpoint::Recurrent {
                    convolution: vec![val, -val],
                    matrix: vec![val; 4],
                },
                LayerStateCheckpoint::Full {
                    precision: VulkanKvPrecision::Fp16,
                    width: 4,
                    keys_words: vec![0x3c00_3c00; pos * 2],
                    values_words: vec![0x4000_4000; pos * 2],
                },
            ],
        };
        let snap_base = make(1, 0.25, 0, 1);
        let snap_repeat = make(1, 0.25, 0, 9);
        let snap_pos2 = make(2, 0.25, 0, 1);
        let snap_val_half = make(1, 0.50, 0, 1);
        let snap_layer_one = make(1, 0.25, 1, 1);
        assert_eq!(snap_base.identity_sha256()?, snap_repeat.identity_sha256()?);
        assert_eq!(snap_repeat.kv_generation(), 9);
        assert_eq!(snap_repeat.kv_prefix_watermark(), 1);
        assert_ne!(snap_base.identity_sha256()?, snap_pos2.identity_sha256()?);
        assert_ne!(
            snap_base.identity_sha256()?,
            snap_val_half.identity_sha256()?
        );
        assert_ne!(
            snap_base.identity_sha256()?,
            snap_layer_one.identity_sha256()?
        );
        Ok(())
    }

    #[test]
    fn kv_prefix_tracker_handles_append_rollback_and_branch_overwrites() {
        let mut tracker = KvPrefixTracker::new();
        assert_eq!(tracker.current_gen, 1);
        assert_eq!(tracker.high_water, 0);

        // Prompt prefill [0..100) + checkpoint C100.
        tracker.begin_write(0, 100);
        let c100_gen = tracker.current_gen;
        let c100_wm = tracker.high_water;
        assert_eq!((c100_gen, c100_wm), (1, 100));

        // Branch A generates [100..150) + mid checkpoint.
        tracker.begin_write(100, 20);
        let branch_a_gen = tracker.current_gen;
        let branch_a_wm = tracker.high_water;
        tracker.begin_write(120, 30);
        assert_eq!(tracker.current_gen, 1);
        assert_eq!(tracker.high_water, 150);
        assert!(tracker.can_skip_kv_restore(true, c100_gen, c100_wm, 100));
        assert!(tracker.can_skip_kv_restore(true, branch_a_gen, branch_a_wm, 120));

        // Append-only rollback to C100 leaves C100 prefix intact without full KV copy.
        assert!(tracker.can_skip_kv_restore(true, c100_gen, c100_wm, 100));

        // Branch B writes at [100..140): C100 [0..100) remains intact across turns,
        // while Branch A [0..120) had [100..120) overwritten and MUST fall back to full KV restore!
        tracker.begin_write(100, 40);
        assert_eq!(tracker.current_gen, 2);
        assert_eq!(tracker.high_water, 140);
        assert!(tracker.can_skip_kv_restore(true, c100_gen, c100_wm, 100));
        assert!(!tracker.can_skip_kv_restore(true, branch_a_gen, branch_a_wm, 120));
        assert_eq!(tracker.intact_prefix_for(branch_a_gen, branch_a_wm), 100);

        // Turn 3 overwrites [100..130) again from C100: C100 STILL fast-restores!
        let next_gen = tracker.current_gen;
        let next_wm = 130_usize;
        assert!(tracker.can_skip_kv_restore(true, next_gen, next_wm, 130));
        tracker.begin_write(100, 30);
        assert!(tracker.can_skip_kv_restore(true, c100_gen, c100_wm, 100));
        assert!(!tracker.can_skip_kv_restore(true, next_gen, next_wm, 130));

        // Deep rollback writing at [50..80) invalidates C100 [50..100) cleanly.
        tracker.begin_write(50, 30);
        assert!(!tracker.can_skip_kv_restore(true, c100_gen, c100_wm, 100));
        assert_eq!(tracker.intact_prefix_for(c100_gen, c100_wm), 50);

        // Full KV restore & inconsistent state force full fallback for stale checkpoints.
        assert!(!tracker.can_skip_kv_restore(false, tracker.current_gen, tracker.high_water, 80));
        assert!(!tracker.can_skip_kv_restore(false, c100_gen, 0, 0));
        tracker.on_full_kv_restore(120);
        assert!(!tracker.can_skip_kv_restore(true, c100_gen, c100_wm, 50));
        tracker.on_reset();
        assert_eq!(tracker.high_water, 0);
        assert_eq!(tracker.intact_prefix_for(c100_gen, c100_wm), 0);
    }

    #[test]
    fn executor_identity_changes_with_adapter_scales() -> Result<(), Error> {
        let base = "base-prov-123";
        let id_none = compute_executor_identity(base, None, None)?;
        let id_mr_1 = compute_executor_identity(base, Some(1.0), None)?;
        let id_mr_0 = compute_executor_identity(base, Some(0.0), None)?;
        let id_mr_half = compute_executor_identity(base, Some(0.5), None)?;
        assert_ne!(id_none, id_mr_1);
        assert_ne!(id_mr_1, id_mr_0);
        assert_ne!(id_mr_1, id_mr_half);
        assert_eq!(id_mr_1, compute_executor_identity(base, Some(1.0), None)?);

        let rp_on = ResidualProjectionConfig {
            alpha: 1.0,
            ..ResidualProjectionConfig::default()
        };
        let rp_np = ResidualProjectionConfig {
            alpha: 1.0,
            norm_preserving: true,
            ..ResidualProjectionConfig::default()
        };
        let id_rp_on = compute_executor_identity(base, Some(1.0), Some(rp_on))?;
        let id_rp_np = compute_executor_identity(base, Some(1.0), Some(rp_np))?;
        let rp_tau = ResidualProjectionConfig {
            alpha: 1.0,
            threshold: Some(0.5),
            ..ResidualProjectionConfig::default()
        };
        let rp_tau_zero = ResidualProjectionConfig {
            alpha: 1.0,
            threshold: Some(0.0),
            ..ResidualProjectionConfig::default()
        };
        let id_rp_tau = compute_executor_identity(base, Some(1.0), Some(rp_tau))?;
        let id_rp_tau_zero = compute_executor_identity(base, Some(1.0), Some(rp_tau_zero))?;
        assert_ne!(id_mr_1, id_rp_on);
        assert_ne!(id_rp_on, id_rp_np);
        assert_ne!(id_rp_on, id_rp_tau);
        assert_ne!(id_rp_on, id_rp_tau_zero);
        assert_ne!(id_rp_tau, id_rp_tau_zero);
        Ok(())
    }

    #[test]
    fn tile_scratch_plan_respects_budget_and_falls_back_cleanly() -> Result<(), Error> {
        let geometry = GraphGeometry {
            embedding: 512,
            feed_forward: 1024,
            vocabulary: 4096,
            heads: 16,
            kv_heads: 4,
            head: 64,
            rope: 64,
            rope_sections: [8, 8, 8, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head: 64,
            ssm_keys: 4,
            ssm_values: 8,
            convolution: 4,
            context_limit: 2048,
        };
        let wg = [65_535, 65_535, 65_535];
        let full = plan_tile_scratch(&geometry, 8, 16, 64 * 1024 * 1024, u32::MAX, wg, false)?;
        assert_eq!(full.allocated_tile_tokens, 16);
        assert_eq!(full.score_bytes, 16 * 2048 * 16 * 4);

        // Constrain budget so full 16-token non-score buffers fit (~1 MiB) while score scratch
        // must step down below 16 tokens without failing initialization.
        let one_tok_scores = 2048_u64 * 16 * 4;
        let non_score_16: u64 = full
            .sizes
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != 17 && idx != 18)
            .map(|(_, &sz)| sz)
            .sum();
        let tight_budget = non_score_16 + 4 * one_tok_scores;
        let sub_score = plan_tile_scratch(&geometry, 8, 16, tight_budget, u32::MAX, wg, false)?;
        assert_eq!(sub_score.allocated_tile_tokens, 16);
        assert_eq!(sub_score.score_bytes, 2 * one_tok_scores);

        // Extremely tight budget shrinks tile_cap toward 1 cleanly.
        let plan_1tok = plan_tile_scratch(&geometry, 8, 1, 0, u32::MAX, wg, false)?;
        let min_needed: u64 = plan_1tok.sizes.iter().sum();
        let shrunk = plan_tile_scratch(&geometry, 8, 16, min_needed, u32::MAX, wg, false)?;
        assert_eq!(shrunk.allocated_tile_tokens, 1);
        assert!(plan_tile_scratch(&geometry, 8, 16, min_needed - 1, u32::MAX, wg, false).is_err());
        Ok(())
    }

    fn test_heterogeneous_f32_tensor(name: &str, dims: &[usize], val: f32) -> Tensor {
        let count: usize = dims.iter().product();
        let bytes: Vec<u8> = vec![val; count]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        Tensor {
            name: name.to_owned(),
            dimensions: dims.to_vec(),
            kind: 0,
            data: std::sync::Arc::<[u8]>::from(bytes).into(),
        }
    }

    fn test_heterogeneous_f16_tensor(name: &str, dims: &[usize]) -> Tensor {
        let count: usize = dims.iter().product();
        let mut bytes = Vec::with_capacity(count * 2);
        for i in 0..count {
            let half: u16 = if i % 2 == 0 { 0x3000 } else { 0xb000 };
            bytes.extend_from_slice(&half.to_le_bytes());
        }
        Tensor {
            name: name.to_owned(),
            dimensions: dims.to_vec(),
            kind: 1,
            data: std::sync::Arc::<[u8]>::from(bytes).into(),
        }
    }

    fn test_heterogeneous_base_model(geometry: &GraphGeometry) -> Model {
        let mut base_tensors = BTreeMap::new();
        for layer in 0..4_usize {
            base_tensors.insert(
                format!("blk.{layer}.ffn_down.weight"),
                test_heterogeneous_f32_tensor(
                    &format!("blk.{layer}.ffn_down.weight"),
                    &[geometry.feed_forward, geometry.embedding],
                    0.125,
                ),
            );
            if layer < 3 {
                base_tensors.insert(
                    format!("blk.{layer}.attn_qkv.weight"),
                    test_heterogeneous_f32_tensor(
                        &format!("blk.{layer}.attn_qkv.weight"),
                        &[geometry.embedding, geometry.convolution_width()],
                        0.125,
                    ),
                );
            } else {
                for (suffix, in_f, out_f) in [
                    ("attn_q.weight", geometry.embedding, 2 * geometry.q_width()),
                    ("attn_k.weight", geometry.embedding, geometry.kv_width()),
                    ("attn_v.weight", geometry.embedding, geometry.kv_width()),
                    ("attn_output.weight", geometry.q_width(), geometry.embedding),
                ] {
                    let name = format!("blk.{layer}.{suffix}");
                    base_tensors.insert(
                        name.clone(),
                        test_heterogeneous_f32_tensor(&name, &[in_f, out_f], 0.125),
                    );
                }
            }
        }
        Model {
            metadata: BTreeMap::from([(
                "general.architecture".to_owned(),
                bonsai_gguf::MetadataValue::from("qwen35"),
            )]),
            tensors: base_tensors,
            identity: "vk-heterogeneous-mr-base".to_owned(),
        }
    }

    fn test_heterogeneous_mr_adapter(blk3_rank: usize) -> Model {
        use bonsai_gguf::MetadataValue;

        let mut tensors = BTreeMap::new();
        let specs = [
            ("blk.0.ffn_down.weight", 32, 16, 2),
            // blk.1.ffn_down.weight intentionally omitted!
            ("blk.2.attn_qkv.weight", 16, 32, 3),
            ("blk.3.ffn_down.weight", 32, 16, blk3_rank),
            ("blk.3.attn_q.weight", 16, 64, 4),
            ("blk.3.attn_k.weight", 16, 16, 4),
            ("blk.3.attn_v.weight", 16, 16, 4),
            ("blk.3.attn_output.weight", 32, 16, 4),
        ];
        for (target, in_f, out_f, rank) in specs {
            tensors.insert(
                format!("{target}.lora_a"),
                test_heterogeneous_f16_tensor(&format!("{target}.lora_a"), &[in_f, rank]),
            );
            tensors.insert(
                format!("{target}.lora_b"),
                test_heterogeneous_f16_tensor(&format!("{target}.lora_b"), &[rank, out_f]),
            );
        }
        Model {
            metadata: BTreeMap::from([
                (
                    "general.architecture".to_owned(),
                    MetadataValue::from("qwen35"),
                ),
                ("general.type".to_owned(), MetadataValue::from("adapter")),
                ("adapter.type".to_owned(), MetadataValue::from("lora")),
                (
                    "adapter.lora.alpha".to_owned(),
                    MetadataValue::from(6.0_f32),
                ),
                (
                    "adapter.lora_alpha".to_owned(),
                    MetadataValue::from(6.0_f32),
                ),
            ]),
            tensors,
            identity: "vk-mr-heterogeneous".to_owned(),
        }
    }

    #[test]
    fn sparse_heterogeneous_multi_rank_adapter_prepares_per_site_ranks_and_scratch_layout()
    -> Result<(), Error> {
        let geometry = GraphGeometry {
            embedding: 16,
            feed_forward: 32,
            vocabulary: 8,
            heads: 2,
            kv_heads: 1,
            head: 16,
            rope: 8,
            rope_sections: [4, 0, 0, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head: 8,
            ssm_keys: 1,
            ssm_values: 2,
            convolution: 2,
            context_limit: 32,
        };
        let base_model = test_heterogeneous_base_model(&geometry);
        let mr_model = test_heterogeneous_mr_adapter(6);
        let recurrent_flags = [true, true, true, false];
        let prepare = |mr: &Model| {
            prepare_adapters_upload(
                &base_model,
                &geometry,
                &recurrent_flags,
                true,
                VulkanBatchedAdapters {
                    multi_rank: Some(VulkanMultiRankAdapterSpec {
                        adapter: mr,
                        policy: MultiRankPolicy::NpuFriendly,
                        scale: 0.5,
                    }),
                    residual_projection: None,
                },
            )
        };
        let prepared = prepare(&mr_model)?;
        assert_eq!(prepared.max_rank, 6);
        assert_eq!(prepared.multi_rank_linear.len(), 7);
        assert!(
            !prepared
                .multi_rank_linear
                .contains_key("blk.1.ffn_down.weight")
        );

        for (name, exp_rank, exp_scaling, exp_a, exp_b) in [
            ("blk.0.ffn_down.weight", 2_usize, 3.0_f32, 32 * 2, 2 * 16),
            ("blk.2.attn_qkv.weight", 3, 2.0, 16 * 3, 3 * 32),
            ("blk.3.ffn_down.weight", 6, 1.0, 32 * 6, 6 * 16),
            ("blk.3.attn_q.weight", 4, 1.5, 16 * 4, 4 * 64),
        ] {
            let factor = &prepared.multi_rank_linear[name];
            assert_eq!(factor.rank, exp_rank);
            assert_eq!(factor.scaling.to_bits(), exp_scaling.to_bits());
            assert_eq!(factor.a_words.len(), exp_a);
            assert_eq!(factor.b_words.len(), exp_b);
        }

        let plan_small = plan_tile_scratch(
            &geometry,
            prepared.max_rank,
            16,
            64 * 1024 * 1024,
            u32::MAX,
            [65_535, 65_535, 65_535],
            false,
        )?;
        assert_eq!(plan_small.sizes[16], MIN_SCRATCH_BYTES);
        let plan_large = plan_tile_scratch(
            &geometry,
            prepared.max_rank,
            256,
            64 * 1024 * 1024,
            u32::MAX,
            [65_535, 65_535, 65_535],
            false,
        )?;
        assert_eq!(plan_large.allocated_tile_tokens, 256);
        assert_eq!(plan_large.sizes[16], 256 * 6 * 4);

        let mr_alt = test_heterogeneous_mr_adapter(4);
        let prepared_alt = prepare(&mr_alt)?;
        assert_eq!(prepared_alt.max_rank, 4);
        assert_ne!(prepared.content_sha256, prepared_alt.content_sha256);
        let plan_alt = plan_tile_scratch(
            &geometry,
            prepared_alt.max_rank,
            256,
            64 * 1024 * 1024,
            u32::MAX,
            [65_535, 65_535, 65_535],
            false,
        )?;
        assert_eq!(plan_alt.sizes[16], (256 * 4 * 4).max(MIN_SCRATCH_BYTES));
        Ok(())
    }

    fn build_five_family_vk_base_model(geometry: &GraphGeometry) -> Model {
        use bonsai_gguf::MetadataValue;

        let mut base_model = test_heterogeneous_base_model(geometry);
        for (name, in_f, out_f) in [
            (
                "blk.0.ffn_gate.weight",
                geometry.embedding,
                geometry.feed_forward,
            ),
            (
                "blk.0.ffn_up.weight",
                geometry.embedding,
                geometry.feed_forward,
            ),
            (
                "blk.0.ssm_out.weight",
                geometry.ssm_head * geometry.ssm_values,
                geometry.embedding,
            ),
        ] {
            base_model.tensors.insert(
                name.to_owned(),
                test_heterogeneous_f32_tensor(name, &[in_f, out_f], 0.125),
            );
        }
        let mut sign_values: Vec<i32> = (0..16).map(|i| if i % 3 == 0 { -1 } else { 1 }).collect();
        sign_values.extend((0..32).map(|i| if i % 5 == 0 { -1 } else { 1 }));
        for (key, value) in [
            ("prism.hadamard.version", MetadataValue::from(1_u32)),
            ("prism.hadamard.block_size", MetadataValue::from(16_u32)),
            (
                "prism.hadamard.transform",
                MetadataValue::from("normalized-sylvester-walsh-hadamard"),
            ),
            (
                "prism.hadamard.axis",
                MetadataValue::from("input-last-dimension"),
            ),
            ("prism.hadamard.sign_mode", MetadataValue::from("explicit")),
            (
                "prism.hadamard.sign_widths",
                MetadataValue::from(vec![16_u32, 32_u32]),
            ),
            (
                "prism.hadamard.sign_values",
                MetadataValue::from(sign_values),
            ),
            (
                "prism.hadamard.weight_names",
                MetadataValue::from(vec![
                    "blk.0.ffn_down.weight",
                    "blk.1.ffn_down.weight",
                    "blk.2.ffn_down.weight",
                    "blk.3.ffn_down.weight",
                    "blk.3.attn_q.weight",
                    "blk.3.attn_k.weight",
                    "blk.3.attn_v.weight",
                    "blk.3.attn_output.weight",
                ]),
            ),
        ] {
            base_model.metadata.insert(key.to_owned(), value);
        }
        base_model
    }

    fn build_five_family_vk_adapter(specs: &[(&str, usize, usize, usize)]) -> Model {
        use bonsai_gguf::MetadataValue;

        let mut tensors = BTreeMap::new();
        for &(target, in_f, out_f, rank) in specs {
            tensors.insert(
                format!("{target}.lora_a"),
                test_heterogeneous_f16_tensor(&format!("{target}.lora_a"), &[in_f, rank]),
            );
            tensors.insert(
                format!("{target}.lora_b"),
                test_heterogeneous_f16_tensor(&format!("{target}.lora_b"), &[rank, out_f]),
            );
        }
        Model {
            metadata: BTreeMap::from([
                (
                    "general.architecture".to_owned(),
                    MetadataValue::from("qwen35"),
                ),
                ("general.type".to_owned(), MetadataValue::from("adapter")),
                ("adapter.type".to_owned(), MetadataValue::from("lora")),
                (
                    "adapter.lora.alpha".to_owned(),
                    MetadataValue::from(6.0_f32),
                ),
                (
                    "adapter.lora_alpha".to_owned(),
                    MetadataValue::from(6.0_f32),
                ),
            ]),
            tensors,
            identity: "vk-5fam-hadamard-mr".to_owned(),
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Validates 5-family Hadamard adapter preparation, scratch allocation, and executor identities."
    )]
    fn five_family_hadamard_npu_friendly_adapter_prepares_bytes_scratch_and_identities()
    -> Result<(), Error> {
        let geometry = GraphGeometry {
            embedding: 16,
            feed_forward: 32,
            vocabulary: 8,
            heads: 2,
            kv_heads: 1,
            head: 16,
            rope: 8,
            rope_sections: [4, 0, 0, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head: 8,
            ssm_keys: 1,
            ssm_values: 2,
            convolution: 2,
            context_limit: 32,
        };
        let base_model = build_five_family_vk_base_model(&geometry);
        let specs = [
            ("blk.0.ffn_down.weight", 32_usize, 16_usize, 2_usize),
            ("blk.2.ffn_down.weight", 32, 16, 3),
            ("blk.3.ffn_down.weight", 32, 16, 5),
            ("blk.3.attn_q.weight", 16, 64, 4),
            ("blk.3.attn_k.weight", 16, 16, 2),
            ("blk.3.attn_v.weight", 16, 16, 6),
            ("blk.3.attn_output.weight", 32, 16, 3),
        ];
        let mr_model = build_five_family_vk_adapter(&specs);
        let recurrent_flags = [true, true, true, false];
        let prepared = prepare_adapters_upload(
            &base_model,
            &geometry,
            &recurrent_flags,
            true,
            VulkanBatchedAdapters {
                multi_rank: Some(VulkanMultiRankAdapterSpec {
                    adapter: &mr_model,
                    policy: MultiRankPolicy::NpuFriendly,
                    scale: 1.0,
                }),
                residual_projection: None,
            },
        )?;
        assert_eq!(prepared.max_rank, 6);
        assert_eq!(prepared.multi_rank_linear.len(), 7);
        assert!(
            !prepared
                .multi_rank_linear
                .contains_key("blk.1.ffn_down.weight")
        );

        let mut total_words = 0_usize;
        for &(target, in_f, out_f, rank) in &specs {
            let factor = &prepared.multi_rank_linear[target];
            let exp_scaling = 6.0_f32
                / f32::from(
                    u16::try_from(rank)
                        .map_err(|_| Error::InvalidInput("rank overflow".to_owned()))?,
                );
            assert_eq!(factor.rank, rank);
            assert_eq!(factor.scaling.to_bits(), exp_scaling.to_bits());
            assert_eq!(factor.a_words.len(), in_f * rank);
            assert_eq!(factor.b_words.len(), rank * out_f);
            total_words += factor.a_words.len() + factor.b_words.len();
        }
        assert_eq!(total_words, 1_200);
        assert_eq!(total_words * 4, 4_800);

        let scratch_plan = plan_tile_scratch(
            &geometry,
            prepared.max_rank,
            256,
            64 * 1024 * 1024,
            u32::MAX,
            [65_535, 65_535, 65_535],
            false,
        )?;
        assert_eq!(scratch_plan.sizes[16], 256 * 6 * 4);

        let id_none = compute_executor_identity(&prepared.content_sha256, None, None)?;
        let id_zero = compute_executor_identity(&prepared.content_sha256, Some(0.0), None)?;
        let id_active = compute_executor_identity(&prepared.content_sha256, Some(1.0), None)?;
        assert_ne!(id_none, id_zero);
        assert_ne!(id_zero, id_active);
        assert_ne!(id_none, id_active);

        for forbidden in [
            ("blk.0.ffn_gate.weight", 16_usize, 32_usize, 2_usize),
            ("blk.0.ffn_up.weight", 16, 32, 2),
            ("blk.0.ssm_out.weight", 16, 16, 2),
        ] {
            let bad = build_five_family_vk_adapter(&[forbidden]);
            assert!(
                prepare_adapters_upload(
                    &base_model,
                    &geometry,
                    &recurrent_flags,
                    true,
                    VulkanBatchedAdapters {
                        multi_rank: Some(VulkanMultiRankAdapterSpec {
                            adapter: &bad,
                            policy: MultiRankPolicy::NpuFriendly,
                            scale: 1.0,
                        }),
                        residual_projection: None,
                    },
                )
                .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn default_prefill_tile32_and_double_buffered_staging_plan() -> Result<(), Error> {
        let cfg = VulkanBatchedConfig::default();
        assert_eq!(cfg.prefill_tile_tokens, 64);

        let geometry = GraphGeometry {
            embedding: 512,
            feed_forward: 1024,
            vocabulary: 4096,
            heads: 16,
            kv_heads: 4,
            head: 64,
            rope: 64,
            rope_sections: [8, 8, 8, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head: 64,
            ssm_keys: 4,
            ssm_values: 8,
            convolution: 4,
            context_limit: 2048,
        };
        let plan = plan_tile_scratch(
            &geometry,
            8,
            cfg.prefill_tile_tokens,
            64 * 1024 * 1024,
            u32::MAX,
            [65_535, 65_535, 65_535],
            false,
        )?;
        assert_eq!(plan.allocated_tile_tokens, 64);
        let expected_hidden = (64_u64 * 512 * 4).max(MIN_SCRATCH_BYTES);
        let expected_rope = (64_u64 * 64 * 4).max(MIN_SCRATCH_BYTES);
        let expected_lora = (64_u64 * 8 * 4).max(MIN_SCRATCH_BYTES);
        assert_eq!(plan.sizes[0], expected_hidden);
        assert_eq!(plan.sizes[21], expected_hidden);
        assert_eq!(plan.sizes[22], expected_hidden);
        assert_eq!(plan.sizes[23], expected_rope);
        assert_eq!(plan.sizes[24], expected_rope);
        assert_eq!(plan.sizes[25], expected_lora);
        assert_eq!(plan.sizes[26], expected_lora);

        let flash_plan = plan_tile_scratch(
            &geometry,
            8,
            cfg.prefill_tile_tokens,
            64 * 1024 * 1024,
            u32::MAX,
            [65_535, 65_535, 65_535],
            true,
        )?;
        assert_eq!(flash_plan.allocated_tile_tokens, 64);
        assert_eq!(flash_plan.score_bytes, MIN_SCRATCH_BYTES);
        assert_eq!(flash_plan.sizes[17], MIN_SCRATCH_BYTES);
        assert_eq!(flash_plan.sizes[18], MIN_SCRATCH_BYTES);
        Ok(())
    }

    #[test]
    fn verification_logit_storage_is_bounded_and_opt_in() -> Result<(), Error> {
        assert_eq!(VulkanBatchedConfig::default().verification_tile_tokens, 0);
        for tokens in [0, 2, MAX_SPECULATIVE_DRAFT_TOKENS] {
            validate_verification_tile_tokens(tokens)?;
        }
        assert!(validate_verification_tile_tokens(1).is_err());
        assert!(validate_verification_tile_tokens(MAX_SPECULATIVE_DRAFT_TOKENS + 1).is_err());
        assert_eq!(verification_logit_bytes(4096, 0)?, 4096 * 4);
        assert_eq!(verification_logit_bytes(4096, 8)?, 4096 * 8 * 4);
        assert_eq!(verification_logit_bytes(1, 8)?, 32.max(MIN_SCRATCH_BYTES));
        assert!(verification_logit_bytes(usize::MAX, 8).is_err());
        Ok(())
    }

    #[test]
    fn fused_attention_dispatch_uses_gqa6_for_prefill_and_falls_back_cleanly() {
        let base_desc = AttentionDescriptor {
            query_len: 32,
            total_seq: 128,
            past_len: 96,
            num_heads: 24,
            num_kv_heads: 4,
            head_dim: 256,
            scale: 0.0625,
            causal: true,
        };
        let shared_32k = 32_768_u32;

        // Prefill with t_len > 1, 6:1 GQA, Fp16 KV, and 32 KiB shared memory routes to GQA6.
        let gqa6 = select_fused_attention_dispatch(&base_desc, VulkanKvPrecision::Fp16, shared_32k);
        assert_eq!(
            gqa6,
            FusedAttentionDispatchChoice {
                kind: FusedAttentionKernelKind::GqaGrouped6PrefillF16Kv,
                grid: [1, 4, 32],
            }
        );

        // Single-token decode keeps existing per-head fused shader even for 6:1 GQA + Fp16 KV.
        let decode_desc = AttentionDescriptor {
            query_len: 1,
            total_seq: 97,
            ..base_desc
        };
        assert_eq!(
            select_fused_attention_dispatch(&decode_desc, VulkanKvPrecision::Fp16, shared_32k),
            FusedAttentionDispatchChoice {
                kind: FusedAttentionKernelKind::PerHead,
                grid: [1, 24, 1],
            }
        );

        // Non-6:1 GQA ratio (4:1 and non-divisible) falls back cleanly to per-head fused shader.
        let gqa4_desc = AttentionDescriptor {
            num_heads: 16,
            num_kv_heads: 4,
            ..base_desc
        };
        assert_eq!(
            select_fused_attention_dispatch(&gqa4_desc, VulkanKvPrecision::Fp16, shared_32k),
            FusedAttentionDispatchChoice {
                kind: FusedAttentionKernelKind::PerHead,
                grid: [1, 16, 32],
            }
        );
        let odd_desc = AttentionDescriptor {
            num_heads: 13,
            num_kv_heads: 2,
            ..base_desc
        };
        assert_eq!(
            select_fused_attention_dispatch(&odd_desc, VulkanKvPrecision::Fp16, shared_32k),
            FusedAttentionDispatchChoice {
                kind: FusedAttentionKernelKind::PerHead,
                grid: [1, 13, 32],
            }
        );

        // Fp32 KV precision and tight shared memory fall back cleanly to per-head fused shader.
        assert_eq!(
            select_fused_attention_dispatch(&base_desc, VulkanKvPrecision::Fp32, shared_32k),
            FusedAttentionDispatchChoice {
                kind: FusedAttentionKernelKind::PerHead,
                grid: [1, 24, 32],
            }
        );
        assert_eq!(
            select_fused_attention_dispatch(
                &base_desc,
                VulkanKvPrecision::Fp16,
                spirv::ATTN_FUSED_GQA6_SHARED_MEMORY_BYTES * 2 - 4,
            ),
            FusedAttentionDispatchChoice {
                kind: FusedAttentionKernelKind::PerHead,
                grid: [1, 24, 32],
            }
        );
    }

    #[test]
    fn tdr_policy_raises_default_decode_layers_per_submit_to_64() -> Result<(), Error> {
        let default_policy = TdrChunkPolicy::default();
        assert_eq!(default_policy.effective_layers_per_submit(1), 64);
        assert_eq!(default_policy.effective_layers_per_submit(32), 8);
        let mut decode = default_policy.layer_chunk_ranges_for_tokens(36, 1)?;
        assert_eq!(decode.len(), 1);
        assert_eq!(decode.next(), Some(0..36));
        assert_eq!(decode.next(), None);
        assert!(default_policy.layer_chunk_ranges_for_tokens(36, 32)?.eq([
            0..8,
            8..16,
            16..24,
            24..32,
            32..36
        ]));
        assert!(
            default_policy
                .layer_chunk_ranges_for_tokens(65, 1)?
                .eq([0..64, 64..65])
        );

        let explicit_one = TdrChunkPolicy::new(1, 1024)?;
        assert_eq!(explicit_one.effective_layers_per_submit(1), 1);
        assert!(
            explicit_one
                .layer_chunk_ranges_for_tokens(3, 1)?
                .eq([0..1, 1..2, 2..3])
        );
        Ok(())
    }

    #[test]
    #[ignore = "Requires live Qualcomm Adreno Vulkan hardware."]
    fn live_fused_conv1d_gdn_gates_matches_separate_dispatches_bitwise() -> Result<(), Error> {
        const QK_HEADS: u16 = 2;
        const VALUE_HEADS: u16 = 3;
        const HEADS: u16 = QK_HEADS + VALUE_HEADS;
        const CHANNELS: u16 = 128 * HEADS;
        let mut device = AdrenoVulkanDevice::open()?;
        let use_subgroup = device.capabilities().wave64_subgroup_shuffle;
        let conv = device.create_compute_pipeline(
            &spirv::conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32_with_subgroup(
                use_subgroup,
            ),
            3,
            4,
        )?;
        let gates = device.create_compute_pipeline(&spirv::gdn_gates_batched_f32(), 4, 2)?;
        let fused = device.create_compute_pipeline(
            &spirv::conv1d_silu_l2_norm_gdn_gates_k4_d128_f32(use_subgroup),
            7,
            4,
        )?;
        for tokens in [1_u16, 2, 4, 8] {
            let mut buffers = BufferCleanupGuard::new(&mut device);
            let qkv = vec![0.125; usize::from(tokens) * usize::from(CHANNELS)];
            let state = vec![-0.0625; 3 * usize::from(CHANNELS)];
            let gate_elems = usize::from(tokens) * usize::from(VALUE_HEADS);
            let alpha: Vec<_> = [-50.0, 1.0, 19.999, 20.0, 20.001, 45.0]
                .into_iter()
                .cycle()
                .take(gate_elems)
                .collect();
            let beta: Vec<_> = [-88.0, -1.0, -0.0, 0.0, 1.0, 88.0]
                .into_iter()
                .cycle()
                .take(gate_elems)
                .collect();
            let weights = buffers.alloc_f32_buffer(&vec![0.0625; 4 * usize::from(CHANNELS)])?;
            let bias = buffers.alloc_f32_buffer(&[0.25, -0.125, 0.0])?;
            let ssm_a = buffers.alloc_f32_buffer(&[-0.5, 0.0, -1.0])?;
            let ref_qkv = buffers.alloc_f32_buffer(&qkv)?;
            let ref_state = buffers.alloc_f32_buffer(&state)?;
            let ref_alpha = buffers.alloc_f32_buffer(&alpha)?;
            let ref_beta = buffers.alloc_f32_buffer(&beta)?;
            let fused_qkv = buffers.alloc_f32_buffer(&qkv)?;
            let fused_state = buffers.alloc_f32_buffer(&state)?;
            let fused_alpha = buffers.alloc_f32_buffer(&alpha)?;
            let fused_beta = buffers.alloc_f32_buffer(&beta)?;
            let push = [
                u32::from(CHANNELS),
                u32::from(tokens),
                u32::from(QK_HEADS),
                1.0e-6_f32.to_bits(),
            ];
            let conv_grid = [u32::from(HEADS), 1, 1];
            buffers.device.submit_compute(
                conv,
                &[ref_qkv, ref_state, weights],
                &push,
                conv_grid,
            )?;
            buffers.device.submit_compute(
                gates,
                &[ref_alpha, ref_beta, bias, ssm_a],
                &[u32::from(VALUE_HEADS), u32::from(tokens)],
                [1, u32::from(tokens), 1],
            )?;
            buffers.device.submit_compute(
                fused,
                &[
                    fused_qkv,
                    fused_state,
                    weights,
                    fused_alpha,
                    fused_beta,
                    bias,
                    ssm_a,
                ],
                &push,
                conv_grid,
            )?;
            for (label, len, reference, candidate) in [
                ("qkv", qkv.len(), ref_qkv, fused_qkv),
                ("convolution state", state.len(), ref_state, fused_state),
                ("alpha", gate_elems, ref_alpha, fused_alpha),
                ("beta", gate_elems, ref_beta, fused_beta),
            ] {
                let mut expected = vec![0; len * 4];
                let mut actual = vec![0; len * 4];
                buffers.device.read_buffer_bytes(reference, &mut expected)?;
                buffers.device.read_buffer_bytes(candidate, &mut actual)?;
                assert_eq!(actual, expected, "{label}, {tokens} tokens");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "Requires live Qualcomm Adreno Vulkan hardware."]
    #[expect(
        clippy::too_many_lines,
        reason = "Compares 2-row vec4 GDN decode/scan against scalar GDN scan across live Adreno shapes."
    )]
    fn live_gdn_2row_vec4_matches_scalar_gdn_scan_within_1e5() -> Result<(), Error> {
        let mut dev = AdrenoVulkanDevice::open()?;
        let use_subgroup = dev.capabilities().wave64_subgroup_shuffle;
        let scan_scalar = dev.create_compute_pipeline(
            &spirv::gdn_scan_batched_f32_with_subgroup(use_subgroup),
            5,
            5,
        )?;
        let scan_2row = dev.create_compute_pipeline(
            &spirv::gdn_scan_batched_2row_vec4_f32_with_subgroup(use_subgroup),
            5,
            5,
        )?;
        let step_2row = dev.create_compute_pipeline(
            &spirv::gdn_step_2row_vec4_f32_with_subgroup(use_subgroup),
            5,
            4,
        )?;
        let scan_4row_d128 = dev.create_compute_pipeline(
            &spirv::gdn_scan_batched_4row_d128_vec4_f32_with_subgroup(use_subgroup),
            5,
            5,
        )?;
        let step_4row_d128 = dev.create_compute_pipeline(
            &spirv::gdn_step_4row_d128_vec4_f32_with_subgroup(use_subgroup),
            5,
            4,
        )?;

        for &(v_heads, k_heads, head_dim, tokens) in &[
            (4_usize, 2_usize, 64_usize, 16_usize),
            (16, 4, 128, 16),
            (16, 4, 256, 8),
        ] {
            let channels = 2 * k_heads * head_dim + v_heads * head_dim;
            let state_elems = v_heads * head_dim * head_dim;
            let val_width = v_heads * head_dim;
            let pat = |len: usize, mul: usize, add: usize, m: usize, sub: i16, scale: f32| {
                (0..len)
                    .map(|i| {
                        let rem = i16::try_from((i * mul + add) % m).unwrap_or(0) - sub;
                        f32::from(rem) * scale
                    })
                    .collect::<Vec<f32>>()
            };
            let init_state = pat(state_elems, 17, 3, 29, 14, 0.01);
            let qkv_in = pat(tokens * channels, 31, 7, 41, 20, 0.02);
            let alpha_in: Vec<f32> = (0..tokens * v_heads)
                .map(|i| {
                    f32::mul_add(
                        f32::from(u16::try_from((i * 13 + 5) % 11).unwrap_or(0)),
                        0.025,
                        0.7,
                    )
                })
                .collect();
            let beta_in: Vec<f32> = (0..tokens * v_heads)
                .map(|i| {
                    f32::mul_add(
                        f32::from(u16::try_from((i * 19 + 1) % 17).unwrap_or(0)),
                        0.02,
                        0.1,
                    )
                })
                .collect();

            let st_buf0 = dev.create_storage_buffer(f32_slice_bytes(state_elems)?)?;
            let st_buf1 = dev.create_storage_buffer(f32_slice_bytes(state_elems)?)?;
            let st_buf2 = dev.create_storage_buffer(f32_slice_bytes(state_elems)?)?;
            let qkv_buf = dev.create_storage_buffer(f32_slice_bytes(qkv_in.len())?)?;
            let alpha_buf = dev.create_storage_buffer(f32_slice_bytes(alpha_in.len())?)?;
            let beta_buf = dev.create_storage_buffer(f32_slice_bytes(beta_in.len())?)?;
            let out_buf0 = dev.create_storage_buffer(f32_slice_bytes(tokens * val_width)?)?;
            let out_buf1 = dev.create_storage_buffer(f32_slice_bytes(tokens * val_width)?)?;
            let tok_qkv_buf = dev.create_storage_buffer(f32_slice_bytes(channels)?)?;
            let tok_alpha_buf = dev.create_storage_buffer(f32_slice_bytes(v_heads)?)?;
            let tok_beta_buf = dev.create_storage_buffer(f32_slice_bytes(v_heads)?)?;
            let tok_out_buf = dev.create_storage_buffer(f32_slice_bytes(val_width)?)?;

            dev.write_buffer_f32(st_buf0, &init_state)?;
            dev.write_buffer_f32(st_buf1, &init_state)?;
            dev.write_buffer_f32(st_buf2, &init_state)?;
            dev.write_buffer_f32(qkv_buf, &qkv_in)?;
            dev.write_buffer_f32(alpha_buf, &alpha_in)?;
            dev.write_buffer_f32(beta_buf, &beta_in)?;

            let vh_u = u32::try_from(v_heads).map_err(|_| Error::ResourceLimit("vh".to_owned()))?;
            let kh_u = u32::try_from(k_heads).map_err(|_| Error::ResourceLimit("kh".to_owned()))?;
            let hd_u =
                u32::try_from(head_dim).map_err(|_| Error::ResourceLimit("hd".to_owned()))?;
            let tok_u =
                u32::try_from(tokens).map_err(|_| Error::ResourceLimit("tok".to_owned()))?;
            let hd_f32 = f32::from(u16::try_from(head_dim).unwrap_or(1));
            let scale_bits = (1.0_f32 / hd_f32.sqrt()).to_bits();

            dev.submit_compute(
                scan_scalar,
                &[st_buf0, qkv_buf, alpha_buf, beta_buf, out_buf0],
                &[vh_u, kh_u, hd_u, scale_bits, tok_u],
                [hd_u, vh_u, 1],
            )?;
            dev.submit_compute(
                scan_2row,
                &[st_buf1, qkv_buf, alpha_buf, beta_buf, out_buf1],
                &[vh_u, kh_u, hd_u, scale_bits, tok_u],
                [hd_u.div_ceil(2), vh_u, 1],
            )?;
            let mut out2 = Vec::with_capacity(tokens * val_width);
            let mut tmp_o = vec![0.0_f32; val_width];
            for t in 0..tokens {
                dev.write_buffer_f32(tok_qkv_buf, &qkv_in[t * channels..(t + 1) * channels])?;
                dev.write_buffer_f32(tok_alpha_buf, &alpha_in[t * v_heads..(t + 1) * v_heads])?;
                dev.write_buffer_f32(tok_beta_buf, &beta_in[t * v_heads..(t + 1) * v_heads])?;
                dev.submit_compute(
                    step_2row,
                    &[
                        st_buf2,
                        tok_qkv_buf,
                        tok_alpha_buf,
                        tok_beta_buf,
                        tok_out_buf,
                    ],
                    &[vh_u, kh_u, hd_u, scale_bits],
                    [hd_u.div_ceil(2), vh_u, 1],
                )?;
                dev.read_buffer_f32(tok_out_buf, &mut tmp_o)?;
                out2.extend_from_slice(&tmp_o);
            }

            let mut out0 = vec![0.0_f32; tokens * val_width];
            let mut out1 = vec![0.0_f32; tokens * val_width];
            let mut st0 = vec![0.0_f32; state_elems];
            let mut st1 = vec![0.0_f32; state_elems];
            let mut st2 = vec![0.0_f32; state_elems];
            dev.read_buffer_f32(out_buf0, &mut out0)?;
            dev.read_buffer_f32(out_buf1, &mut out1)?;
            dev.read_buffer_f32(st_buf0, &mut st0)?;
            dev.read_buffer_f32(st_buf1, &mut st1)?;
            dev.read_buffer_f32(st_buf2, &mut st2)?;

            let mut max_out_diff = 0.0_f32;
            for (i, ((&a, &b), &c)) in out0.iter().zip(&out1).zip(&out2).enumerate() {
                assert_eq!(
                    b.to_bits(),
                    c.to_bits(),
                    "2row scan vs step mismatch at {i}"
                );
                max_out_diff = max_out_diff.max((a - b).abs());
            }
            let mut max_st_diff = 0.0_f32;
            for (i, ((&a, &b), &c)) in st0.iter().zip(&st1).zip(&st2).enumerate() {
                assert_eq!(
                    b.to_bits(),
                    c.to_bits(),
                    "2row state scan vs step mismatch at {i}"
                );
                max_st_diff = max_st_diff.max((a - b).abs());
            }
            assert!(
                max_out_diff <= 1e-4 && max_st_diff <= 1e-4,
                "GDN 2row_vec4 ({v_heads},{k_heads},{head_dim},T={tokens}) max_out_diff={max_out_diff}, max_st_diff={max_st_diff}"
            );

            if head_dim == 128 {
                let st_buf3 = dev.create_storage_buffer(f32_slice_bytes(state_elems)?)?;
                let st_buf4 = dev.create_storage_buffer(f32_slice_bytes(state_elems)?)?;
                let out_buf3 = dev.create_storage_buffer(f32_slice_bytes(tokens * val_width)?)?;
                dev.write_buffer_f32(st_buf3, &init_state)?;
                dev.write_buffer_f32(st_buf4, &init_state)?;

                dev.submit_compute(
                    scan_4row_d128,
                    &[st_buf3, qkv_buf, alpha_buf, beta_buf, out_buf3],
                    &[vh_u, kh_u, hd_u, scale_bits, tok_u],
                    [hd_u / 4, vh_u, 1],
                )?;

                let mut out4 = Vec::with_capacity(tokens * val_width);
                for t in 0..tokens {
                    dev.write_buffer_f32(tok_qkv_buf, &qkv_in[t * channels..(t + 1) * channels])?;
                    dev.write_buffer_f32(tok_alpha_buf, &alpha_in[t * v_heads..(t + 1) * v_heads])?;
                    dev.write_buffer_f32(tok_beta_buf, &beta_in[t * v_heads..(t + 1) * v_heads])?;
                    dev.submit_compute(
                        step_4row_d128,
                        &[
                            st_buf4,
                            tok_qkv_buf,
                            tok_alpha_buf,
                            tok_beta_buf,
                            tok_out_buf,
                        ],
                        &[vh_u, kh_u, hd_u, scale_bits],
                        [hd_u / 4, vh_u, 1],
                    )?;
                    dev.read_buffer_f32(tok_out_buf, &mut tmp_o)?;
                    out4.extend_from_slice(&tmp_o);
                }

                let mut out3 = vec![0.0_f32; tokens * val_width];
                let mut st3 = vec![0.0_f32; state_elems];
                let mut st4 = vec![0.0_f32; state_elems];
                dev.read_buffer_f32(out_buf3, &mut out3)?;
                dev.read_buffer_f32(st_buf3, &mut st3)?;
                dev.read_buffer_f32(st_buf4, &mut st4)?;

                let mut max_4row_out_diff = 0.0_f32;
                for (i, ((&a, &b), &c)) in out0.iter().zip(&out3).zip(&out4).enumerate() {
                    assert_eq!(
                        b.to_bits(),
                        c.to_bits(),
                        "4row_d128 scan vs step mismatch at {i}"
                    );
                    max_4row_out_diff = max_4row_out_diff.max((a - b).abs());
                }
                let mut max_4row_st_diff = 0.0_f32;
                for (i, ((&a, &b), &c)) in st0.iter().zip(&st3).zip(&st4).enumerate() {
                    assert_eq!(
                        b.to_bits(),
                        c.to_bits(),
                        "4row_d128 state scan vs step mismatch at {i}"
                    );
                    max_4row_st_diff = max_4row_st_diff.max((a - b).abs());
                }
                assert!(
                    max_4row_out_diff <= 1e-4 && max_4row_st_diff <= 1e-4,
                    "GDN 4row_d128_vec4 ({v_heads},{k_heads},{head_dim},T={tokens}) max_out_diff={max_4row_out_diff}, max_st_diff={max_4row_st_diff}"
                );
            }
        }

        // Also test full recurrent batch chain: conv1d_k4 -> gdn_gates -> l2_norm -> gdn_scan inside CommandBatchRecorder
        {
            let v_heads = 4_usize;
            let k_heads = 2_usize;
            let head_dim = 64_usize;
            let tokens = 16_usize;
            let channels = 2 * k_heads * head_dim + v_heads * head_dim;
            let qk_heads = 2 * k_heads;
            let state_elems = v_heads * head_dim * head_dim;
            let conv_elems = 3 * channels;
            let val_width = v_heads * head_dim;

            let conv_k4 = dev.create_compute_pipeline(
                &spirv::conv1d_silu_batched_inplace_tap_major_k4_f32(),
                3,
                2,
            )?;
            let gates_p = dev.create_compute_pipeline(&spirv::gdn_gates_batched_f32(), 4, 2)?;
            let l2_p = dev.create_compute_pipeline(
                &spirv::l2_norm_batched_strided_f32_with_subgroup(use_subgroup),
                1,
                5,
            )?;

            let qkv_init: Vec<f32> = (0..tokens * channels)
                .map(|i| f32::from(i16::try_from((i * 23 + 9) % 41).unwrap_or(0) - 20) * 0.25)
                .collect();
            let conv_w: Vec<f32> = (0..4 * channels)
                .map(|i| f32::from(i16::try_from((i * 11 + 3) % 19).unwrap_or(0) - 9) * 0.1)
                .collect();
            let a_init: Vec<f32> = (0..tokens * v_heads)
                .map(|i| f32::from(i16::try_from((i * 7 + 1) % 13).unwrap_or(0) - 6) * 0.3)
                .collect();
            let b_init: Vec<f32> = (0..tokens * v_heads)
                .map(|i| f32::from(i16::try_from((i * 17 + 5) % 15).unwrap_or(0) - 7) * 0.3)
                .collect();
            let t_bias = vec![0.1_f32; v_heads];
            let ssm_a = vec![-0.25_f32; v_heads];

            let run_chain = |dev: &mut AdrenoVulkanDevice,
                             use_2row: bool|
             -> Result<(Vec<f32>, Vec<f32>), Error> {
                let qkv_buf = dev.create_storage_buffer(f32_slice_bytes(qkv_init.len())?)?;
                let conv_st_buf = dev.create_storage_buffer(f32_slice_bytes(conv_elems)?)?;
                let conv_w_buf = dev.create_storage_buffer(f32_slice_bytes(conv_w.len())?)?;
                let alpha_buf = dev.create_storage_buffer(f32_slice_bytes(a_init.len())?)?;
                let beta_buf = dev.create_storage_buffer(f32_slice_bytes(b_init.len())?)?;
                let bias_buf = dev.create_storage_buffer(f32_slice_bytes(t_bias.len())?)?;
                let decay_a_buf = dev.create_storage_buffer(f32_slice_bytes(ssm_a.len())?)?;
                let mat_st_buf = dev.create_storage_buffer(f32_slice_bytes(state_elems)?)?;
                let out_buf = dev.create_storage_buffer(f32_slice_bytes(tokens * val_width)?)?;

                dev.write_buffer_f32(qkv_buf, &qkv_init)?;
                dev.write_buffer_f32(conv_st_buf, &vec![0.0_f32; conv_elems])?;
                dev.write_buffer_f32(conv_w_buf, &conv_w)?;
                dev.write_buffer_f32(alpha_buf, &a_init)?;
                dev.write_buffer_f32(beta_buf, &b_init)?;
                dev.write_buffer_f32(bias_buf, &t_bias)?;
                dev.write_buffer_f32(decay_a_buf, &ssm_a)?;
                dev.write_buffer_f32(mat_st_buf, &vec![0.0_f32; state_elems])?;

                let ch_u = u32::try_from(channels).unwrap_or(0);
                let tok_u = u32::try_from(tokens).unwrap_or(0);
                let vh_u = u32::try_from(v_heads).unwrap_or(0);
                let kh_u = u32::try_from(k_heads).unwrap_or(0);
                let qkh_u = u32::try_from(qk_heads).unwrap_or(0);
                let hd_u = u32::try_from(head_dim).unwrap_or(0);
                let scale_bits = (1.0_f32 / 8.0_f32).to_bits();

                let mut rec = CommandBatchRecorder::default();
                rec.push_barrier(
                    conv_k4,
                    &[
                        BufferSpan::whole(qkv_buf),
                        BufferSpan::whole(conv_st_buf),
                        BufferSpan::whole(conv_w_buf),
                    ],
                    &[ch_u, tok_u],
                    [ch_u.div_ceil(WORKGROUP_X), 1, 1],
                );
                rec.push_concurrent(
                    gates_p,
                    &[
                        BufferSpan::whole(alpha_buf),
                        BufferSpan::whole(beta_buf),
                        BufferSpan::whole(bias_buf),
                        BufferSpan::whole(decay_a_buf),
                    ],
                    &[vh_u, tok_u],
                    [vh_u.div_ceil(WORKGROUP_X), tok_u, 1],
                );
                rec.push_barrier(
                    l2_p,
                    &[BufferSpan::whole(qkv_buf)],
                    &[qkh_u, hd_u, 1e-6_f32.to_bits(), ch_u, tok_u],
                    [1, qkh_u, tok_u],
                );
                if use_2row {
                    rec.push_barrier(
                        scan_2row,
                        &[
                            BufferSpan::whole(mat_st_buf),
                            BufferSpan::whole(qkv_buf),
                            BufferSpan::whole(alpha_buf),
                            BufferSpan::whole(beta_buf),
                            BufferSpan::whole(out_buf),
                        ],
                        &[vh_u, kh_u, hd_u, scale_bits, tok_u],
                        [hd_u.div_ceil(2), vh_u, 1],
                    );
                } else {
                    rec.push_barrier(
                        scan_scalar,
                        &[
                            BufferSpan::whole(mat_st_buf),
                            BufferSpan::whole(qkv_buf),
                            BufferSpan::whole(alpha_buf),
                            BufferSpan::whole(beta_buf),
                            BufferSpan::whole(out_buf),
                        ],
                        &[vh_u, kh_u, hd_u, scale_bits, tok_u],
                        [hd_u, vh_u, 1],
                    );
                }
                dev.submit_compute_batch(&rec)?;
                let mut out = vec![0.0_f32; tokens * val_width];
                let mut st = vec![0.0_f32; state_elems];
                dev.read_buffer_f32(out_buf, &mut out)?;
                dev.read_buffer_f32(mat_st_buf, &mut st)?;
                Ok((out, st))
            };

            let (o_sc, s_sc) = run_chain(&mut dev, false)?;
            let (o_2r, s_2r) = run_chain(&mut dev, true)?;
            let d_o = o_sc
                .iter()
                .zip(&o_2r)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let d_s = s_sc
                .iter()
                .zip(&s_2r)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                d_o <= 1e-6 && d_s <= 1e-6,
                "chain diff d_o={d_o}, d_s={d_s}"
            );
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Live GQA-6 FlashAttention-2 and FlashDecoding Split-K hardware parity helper."
    )]
    fn verify_live_flash_gqa6_case(
        dev: &mut AdrenoVulkanDevice,
        kv_pack: PipelineId,
        flash_prefill_1q: PipelineId,
        flash_prefill_bq4: PipelineId,
        flash_splitk_u32: PipelineId,
        flash_splitk_uvec4: PipelineId,
        flash_combine: PipelineId,
        head_dim: usize,
        query_len: usize,
        past_len: usize,
        total_seq: usize,
    ) -> Result<(), Error> {
        let num_kv_heads = 2_usize;
        let num_heads = 12_usize;
        let q_width = num_heads * head_dim;
        let kv_width = num_kv_heads * head_dim;
        let max_splits = usize::try_from(spirv::ATTN_FLASH_GQA6_MAX_DECODE_SPLITS).unwrap_or(32);
        let num_splits = total_seq.div_ceil(64).min(max_splits).max(2);

        let pat = |len: usize, mul: usize, add: usize, m: usize, sub: i16| -> Vec<f32> {
            (0..len)
                .map(|i| f32::from(i16::try_from((i * mul + add) % m).unwrap_or(0) - sub) * 0.03)
                .collect()
        };
        let k_f32 = pat(total_seq * kv_width, 19, 7, 53, 26);
        let v_f32 = pat(total_seq * kv_width, 23, 11, 47, 23);
        let q_prefill = pat(query_len * q_width, 29, 5, 43, 21);
        let q_decode = q_prefill[(query_len - 1) * q_width..].to_vec();

        let key_f32_buf = dev.create_storage_buffer(f32_slice_bytes(k_f32.len())?)?;
        let val_f32_buf = dev.create_storage_buffer(f32_slice_bytes(v_f32.len())?)?;
        let key_cache_buf =
            dev.create_storage_buffer(u32_slice_bytes(total_seq * kv_width / 2)?)?;
        let val_cache_buf =
            dev.create_storage_buffer(u32_slice_bytes(total_seq * kv_width / 2)?)?;
        let q_pre_buf = dev.create_storage_buffer(f32_slice_bytes(q_prefill.len())?)?;
        let o_pre_buf = dev.create_storage_buffer(f32_slice_bytes(q_prefill.len())?)?;
        let q_dec_buf = dev.create_storage_buffer(f32_slice_bytes(q_decode.len())?)?;
        let partial_buf =
            dev.create_storage_buffer(f32_slice_bytes(num_splits * num_heads * (head_dim + 2))?)?;
        let o_dec_buf = dev.create_storage_buffer(f32_slice_bytes(q_decode.len())?)?;

        dev.write_buffer_f32(key_f32_buf, &k_f32)?;
        dev.write_buffer_f32(val_f32_buf, &v_f32)?;
        dev.write_buffer_f32(q_pre_buf, &q_prefill)?;
        dev.write_buffer_f32(q_dec_buf, &q_decode)?;

        let kv_w_u = u32::try_from(kv_width).map_err(|_| Error::ResourceLimit("kv".to_owned()))?;
        let total_u =
            u32::try_from(total_seq).map_err(|_| Error::ResourceLimit("tot".to_owned()))?;
        let q_len_u =
            u32::try_from(query_len).map_err(|_| Error::ResourceLimit("qlen".to_owned()))?;
        let past_u =
            u32::try_from(past_len).map_err(|_| Error::ResourceLimit("past".to_owned()))?;
        let heads_u = u32::try_from(num_heads).map_err(|_| Error::ResourceLimit("h".to_owned()))?;
        let kvh_u =
            u32::try_from(num_kv_heads).map_err(|_| Error::ResourceLimit("kvh".to_owned()))?;
        let dim_u = u32::try_from(head_dim).map_err(|_| Error::ResourceLimit("hd".to_owned()))?;
        let splits_u =
            u32::try_from(num_splits).map_err(|_| Error::ResourceLimit("splits".to_owned()))?;
        let scale = 1.0_f32 / f32::from(u16::try_from(head_dim).unwrap_or(1)).sqrt();
        let scale_bits = scale.to_bits();
        let dec_past_u = u32::try_from((past_len + query_len - 1).min(total_seq - 1))
            .map_err(|_| Error::ResourceLimit("decpast".to_owned()))?;
        let dec_total_u = dec_past_u + 1;
        let decode_params_buf = dev.create_storage_buffer(16)?;
        dev.write_buffer_u32(
            decode_params_buf,
            &[dec_past_u, dec_total_u, dec_past_u, splits_u],
        )?;

        dev.submit_compute(
            kv_pack,
            &[key_f32_buf, val_f32_buf, key_cache_buf, val_cache_buf],
            &[kv_w_u, 0, total_u, (kv_w_u / 2) * total_u],
            [(kv_w_u / 2).div_ceil(WORKGROUP_X), total_u, 1],
        )?;
        let use_bq4 = query_len > 1 && head_dim.is_multiple_of(8);
        let (prefill_pipe, prefill_x, prefill_z) = if use_bq4 {
            (
                flash_prefill_bq4,
                spirv::ATTN_FLASH_GQA6_BQ4_HEAD_SPLITS,
                q_len_u.div_ceil(spirv::ATTN_FLASH_GQA6_BQ4_Q_TILE),
            )
        } else {
            (flash_prefill_1q, 1, q_len_u)
        };
        dev.submit_compute(
            prefill_pipe,
            &[
                q_pre_buf,
                key_cache_buf,
                val_cache_buf,
                o_pre_buf,
                decode_params_buf,
            ],
            &[
                q_len_u, total_u, past_u, heads_u, kvh_u, dim_u, scale_bits, 1, 0,
            ],
            [prefill_x, kvh_u, prefill_z],
        )?;
        let (splitk_pipe, splitk_z) = if head_dim.is_multiple_of(8) {
            (flash_splitk_uvec4, 2_u32)
        } else {
            (flash_splitk_u32, 1_u32)
        };
        dev.submit_compute(
            splitk_pipe,
            &[
                q_dec_buf,
                key_cache_buf,
                val_cache_buf,
                partial_buf,
                decode_params_buf,
            ],
            &[
                1,
                dec_total_u,
                dec_past_u,
                heads_u,
                kvh_u,
                dim_u,
                scale_bits,
                1,
                splits_u,
                1,
            ],
            [splits_u, kvh_u, splitk_z],
        )?;
        dev.submit_compute(
            flash_combine,
            &[partial_buf, o_dec_buf],
            &[heads_u, dim_u, splits_u],
            [heads_u, 1, 1],
        )?;

        let mut k_bytes = vec![0_u8; total_seq * kv_width * 2];
        let mut v_bytes = vec![0_u8; total_seq * kv_width * 2];
        dev.read_buffer_bytes(key_cache_buf, &mut k_bytes)?;
        dev.read_buffer_bytes(val_cache_buf, &mut v_bytes)?;
        let unpack = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half_to_float(u16::from_le_bytes(*c)))
                .collect()
        };
        let k_ref = unpack(&k_bytes);
        let v_ref = unpack(&v_bytes);

        let mut o_pre = vec![0.0_f32; q_prefill.len()];
        let mut o_dec = vec![0.0_f32; q_decode.len()];
        dev.read_buffer_f32(o_pre_buf, &mut o_pre)?;
        dev.read_buffer_f32(o_dec_buf, &mut o_dec)?;

        let mut max_pre_diff = 0.0_f32;
        let mut max_dec_diff = 0.0_f32;
        for qi in 0..query_len {
            let valid = (past_len + qi + 1).min(total_seq);
            for h in 0..num_heads {
                let kvh = h / 6;
                let q_off = qi * q_width + h * head_dim;
                let mut scores = vec![0.0_f32; valid];
                let mut m = f32::NEG_INFINITY;
                for (tk, score_slot) in scores.iter_mut().enumerate() {
                    let k_off = tk * kv_width + kvh * head_dim;
                    let mut dot = 0.0_f32;
                    for d in 0..head_dim {
                        dot = f32::mul_add(q_prefill[q_off + d], k_ref[k_off + d], dot);
                    }
                    let s = dot * scale;
                    *score_slot = s;
                    m = m.max(s);
                }
                let mut denom = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - m).exp();
                    denom += *s;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0_f32;
                    for (tk, &p) in scores.iter().enumerate() {
                        acc = f32::mul_add(p, v_ref[tk * kv_width + kvh * head_dim + d], acc);
                    }
                    let expected = acc / denom;
                    let actual_pre = o_pre[q_off + d];
                    max_pre_diff = max_pre_diff.max((actual_pre - expected).abs());
                    if qi + 1 == query_len {
                        let actual_dec = o_dec[h * head_dim + d];
                        max_dec_diff = max_dec_diff.max((actual_dec - expected).abs());
                    }
                }
            }
        }
        assert!(
            max_pre_diff <= 1e-4 && max_dec_diff <= 1e-4,
            "Flash GQA-6 mismatch (head_dim={head_dim}, q={query_len}, past={past_len}, total={total_seq}, splits={num_splits}): max_pre_diff={max_pre_diff}, max_dec_diff={max_dec_diff}"
        );
        for buf in [
            key_f32_buf,
            val_f32_buf,
            key_cache_buf,
            val_cache_buf,
            q_pre_buf,
            o_pre_buf,
            q_dec_buf,
            partial_buf,
            o_dec_buf,
            decode_params_buf,
        ] {
            dev.free_buffer(buf);
        }
        Ok(())
    }

    #[test]
    #[ignore = "Requires live Qualcomm Adreno Vulkan hardware."]
    fn live_flash_gqa6_prefill_and_decode_splitk_match_cpu_within_1e4() -> Result<(), Error> {
        let mut dev = AdrenoVulkanDevice::open()?;
        let use_subgroup = dev.capabilities().wave64_subgroup_shuffle;
        let kv_pack = dev.create_compute_pipeline(&spirv::kv_append_batched_f16(), 4, 4)?;
        let flash_prefill_1q = dev.create_compute_pipeline(
            &spirv::attn_flash_gqa6_prefill_f16kv_with_subgroup(use_subgroup),
            5,
            9,
        )?;
        let flash_prefill_bq4 = dev.create_compute_pipeline(
            &spirv::attn_flash_gqa6_prefill_bq4_f16kv_with_subgroup(use_subgroup),
            5,
            9,
        )?;
        let flash_splitk_u32 = dev.create_compute_pipeline(
            &spirv::attn_flash_gqa6_decode_splitk_f16kv_with_subgroup(use_subgroup),
            5,
            10,
        )?;
        let flash_splitk_uvec4 = dev.create_compute_pipeline(
            &spirv::attn_flash_gqa6_decode_splitk_uvec4_f16kv_with_subgroup(use_subgroup),
            5,
            10,
        )?;
        let flash_combine =
            dev.create_compute_pipeline(&spirv::attn_flash_decode_combine_f32(), 2, 3)?;

        for (head_dim, query_len, past_len, total_seq) in [
            (128, 1, 63, 64),
            (128, 3, 61, 64),
            (128, 5, 507, 512),
            (128, 32, 2016, 2048),
            (256, 5, 67, 72),
            (130, 5, 59, 64),
        ] {
            verify_live_flash_gqa6_case(
                &mut dev,
                kv_pack,
                flash_prefill_1q,
                flash_prefill_bq4,
                flash_splitk_u32,
                flash_splitk_uvec4,
                flash_combine,
                head_dim,
                query_len,
                past_len,
                total_seq,
            )?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "Requires live Qualcomm Adreno Vulkan hardware."]
    fn live_indirect_decode_replays_split_growth_and_rollback() -> Result<(), Error> {
        let mut dev = AdrenoVulkanDevice::open()?;
        let wave = dev.capabilities().wave64_subgroup_shuffle;
        let split = dev.create_compute_pipeline(
            &spirv::attn_flash_gqa6_decode_splitk_uvec4_f16kv_with_subgroup(wave),
            5,
            10,
        )?;
        let combine =
            dev.create_compute_pipeline(&spirv::attn_flash_decode_combine_with_params_f32(), 3, 3)?;
        let direct = dev.create_compute_pipeline(&spirv::attn_flash_decode_combine_f32(), 2, 3)?;
        let geometry = GraphGeometry {
            heads: 6,
            kv_heads: 1,
            head: 256,
            ..bonsai_27b_test_geometry()
        };
        let q = dev.create_storage_buffer(6 * 256 * 4)?;
        let k = dev.create_storage_buffer(2048 * 256 * 2)?;
        let v = dev.create_storage_buffer(2048 * 256 * 2)?;
        let partial = dev.create_storage_buffer(32 * 6 * 258 * 4)?;
        let output = dev.create_readback_storage_buffer(6 * 256 * 4)?;
        let params = dev.create_decode_parameters(24)?;
        dev.fill_buffer_zero(q, 0, dev.buffer_size_bytes(q)?)?;
        dev.fill_buffer_zero(k, 0, dev.buffer_size_bytes(k)?)?;
        let values: Vec<u32> = (0..2048_u32)
            .flat_map(|i| std::iter::repeat_n((0x3000 + i) * 0x0001_0001, 128))
            .collect();
        dev.write_buffer_u32(v, &values)?;
        let scale = (1.0_f32 / 16.0).to_bits();
        let mut batch = CommandBatchRecorder::new();
        let bindings = [q, k, v, partial, params];
        batch.push_splitk_decode(
            split,
            &bindings.map(BufferSpan::whole),
            &[1, 64, 63, 6, 1, 256, scale, 1, 2, 1],
            [2, 1, 2],
        );
        batch.push_barrier(
            combine,
            &[partial, output, params].map(BufferSpan::whole),
            &[6, 256, 0],
            [6, 1, 1],
        );
        let upload = |dev: &AdrenoVulkanDevice, pos| {
            let words =
                decode_parameters(pos, Some(&geometry), &dev.capabilities().compute_limits)?;
            dev.write_buffer_u32(params, &words)?;
            Ok::<_, Error>(words)
        };
        upload(&dev, 63)?;
        let cached = dev
            .submit_and_record_cached_batches(&batch, 2, true, &|| Ok(()))?
            .ok_or_else(|| {
                Error::ResourceLimit("indirect test requires reusable commands".to_owned())
            })?;
        for pos in [128, 2047, 64, 192] {
            let [past, total, _, count, heads, groups] = upload(&dev, pos)?;
            dev.fill_buffer_zero(partial, 0, dev.buffer_size_bytes(partial)?)?;
            for chunk in &cached {
                dev.submit_cached_chunk(chunk)?;
            }
            let mut actual = [0_u8; 6 * 256 * 4];
            dev.read_buffer_bytes(output, &mut actual)?;
            dev.submit_compute(
                split,
                &bindings,
                &[1, total, past, 6, 1, 256, scale, 1, count, 0],
                [count, heads, groups],
            )?;
            dev.submit_compute(direct, &[partial, output], &[6, 256, count], [6, 1, 1])?;
            let mut expected = [0_u8; 6 * 256 * 4];
            dev.read_buffer_bytes(output, &mut expected)?;
            assert!(actual == expected, "stale split count at position {pos}");
        }
        dev.free_cached_chunks(cached);
        Ok(())
    }

    #[test]
    #[ignore = "requires live Vulkan compute hardware (Adreno)"]
    #[expect(
        clippy::too_many_lines,
        reason = "Live Adreno parity check for vec4 rms_norm and add_rms_norm kernels."
    )]
    fn live_vec4_rms_norms_match_scalar_within_1e5() -> Result<(), Error> {
        let mut dev = AdrenoVulkanDevice::open()?;
        let use_subgroup = dev.capabilities().wave64_subgroup_shuffle;
        let rms_scalar =
            dev.create_compute_pipeline(&spirv::rms_norm_f32_with_subgroup(use_subgroup), 3, 2)?;
        let rms_vec4 = dev.create_compute_pipeline(
            &spirv::rms_norm_vec4_f32_with_subgroup(use_subgroup),
            3,
            2,
        )?;
        let add_rms_scalar = dev.create_compute_pipeline(
            &spirv::add_rms_norm_f32_with_subgroup(use_subgroup),
            4,
            2,
        )?;
        let add_rms_vec4 = dev.create_compute_pipeline(
            &spirv::add_rms_norm_vec4_f32_with_subgroup(use_subgroup),
            4,
            2,
        )?;

        let eps_bits = 1e-6_f32.to_bits();
        for &(dim, rows) in &[(256_usize, 5_usize), (5120_usize, 3_usize)] {
            let total = dim * rows;
            let pat = |len: usize, mul: usize, add: usize, m: usize, sub: i16, scale: f32| {
                (0..len)
                    .map(|i| {
                        f32::from(i16::try_from((i * mul + add) % m).unwrap_or(0) - sub) * scale
                    })
                    .collect::<Vec<f32>>()
            };
            let res_init = pat(total, 17, 5, 31, 15, 0.05);
            let delta = pat(total, 23, 3, 29, 14, 0.03);
            let weight = pat(dim, 11, 7, 19, 9, 0.1);
            let in_buf = dev.create_storage_buffer(f32_slice_bytes(total)?)?;
            let w_buf = dev.create_storage_buffer(f32_slice_bytes(dim)?)?;
            let scalar_out_buf = dev.create_storage_buffer(f32_slice_bytes(total)?)?;
            let vec4_out_buf = dev.create_storage_buffer(f32_slice_bytes(total)?)?;
            let scalar_res_buf = dev.create_storage_buffer(f32_slice_bytes(total)?)?;
            let vec4_res_buf = dev.create_storage_buffer(f32_slice_bytes(total)?)?;
            let delta_buf = dev.create_storage_buffer(f32_slice_bytes(total)?)?;
            dev.write_buffer_f32(in_buf, &res_init)?;
            dev.write_buffer_f32(w_buf, &weight)?;
            dev.write_buffer_f32(scalar_res_buf, &res_init)?;
            dev.write_buffer_f32(vec4_res_buf, &res_init)?;
            dev.write_buffer_f32(delta_buf, &delta)?;

            let dim_u = u32::try_from(dim).map_err(|_| Error::ResourceLimit("dim".to_owned()))?;
            let rows_u =
                u32::try_from(rows).map_err(|_| Error::ResourceLimit("rows".to_owned()))?;
            dev.submit_compute(
                rms_scalar,
                &[in_buf, w_buf, scalar_out_buf],
                &[dim_u, eps_bits],
                [1, rows_u, 1],
            )?;
            dev.submit_compute(
                rms_vec4,
                &[in_buf, w_buf, vec4_out_buf],
                &[dim_u, eps_bits],
                [1, rows_u, 1],
            )?;
            let (mut out_s, mut out_v) = (vec![0.0_f32; total], vec![0.0_f32; total]);
            dev.read_buffer_f32(scalar_out_buf, &mut out_s)?;
            dev.read_buffer_f32(vec4_out_buf, &mut out_v)?;
            let rms_max_diff = out_s
                .iter()
                .zip(&out_v)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                rms_max_diff <= 1e-5,
                "rms_norm_vec4 dim={dim} rms_max_diff={rms_max_diff}"
            );

            dev.submit_compute(
                add_rms_scalar,
                &[scalar_res_buf, delta_buf, w_buf, scalar_out_buf],
                &[dim_u, eps_bits],
                [1, rows_u, 1],
            )?;
            dev.submit_compute(
                add_rms_vec4,
                &[vec4_res_buf, delta_buf, w_buf, vec4_out_buf],
                &[dim_u, eps_bits],
                [1, rows_u, 1],
            )?;
            let (mut res_s, mut res_v) = (vec![0.0_f32; total], vec![0.0_f32; total]);
            dev.read_buffer_f32(scalar_res_buf, &mut res_s)?;
            dev.read_buffer_f32(vec4_res_buf, &mut res_v)?;
            dev.read_buffer_f32(scalar_out_buf, &mut out_s)?;
            dev.read_buffer_f32(vec4_out_buf, &mut out_v)?;
            let residual_diff = res_s
                .iter()
                .zip(&res_v)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let add_norm_diff = out_s
                .iter()
                .zip(&out_v)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                residual_diff == 0.0 && add_norm_diff <= 1e-5,
                "add_rms_norm_vec4 dim={dim} residual_diff={residual_diff}, add_norm_diff={add_norm_diff}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires live Vulkan compute hardware (Adreno)"]
    fn live_f32_vec4_matvec_and_gemm_match_scalar_within_1e4() -> Result<(), Error> {
        let mut dev = AdrenoVulkanDevice::open()?;
        let use_subgroup = dev.capabilities().wave64_subgroup_shuffle;
        let matvec_scalar =
            dev.create_compute_pipeline(&spirv::f32_matvec_with_subgroup(use_subgroup), 3, 2)?;
        let matvec_vec4 =
            dev.create_compute_pipeline(&spirv::f32_matvec_vec4_with_subgroup(use_subgroup), 3, 2)?;
        let gemm_scalar = dev.create_compute_pipeline(
            &spirv::f32_gemm_batched_with_subgroup(use_subgroup),
            3,
            3,
        )?;
        let gemm_vec4 = dev.create_compute_pipeline(
            &spirv::f32_gemm_batched_vec4_with_subgroup(use_subgroup),
            3,
            3,
        )?;

        let cols = 5120_usize;
        let rows = 96_usize;
        let tokens = 6_usize;
        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let rem = i16::try_from((i * 19 + 3) % 37).unwrap_or(0) - 18;
                f32::from(rem) * 0.01
            })
            .collect();
        let inputs: Vec<f32> = (0..tokens * cols)
            .map(|i| {
                let rem = i16::try_from((i * 29 + 11) % 43).unwrap_or(0) - 21;
                f32::from(rem) * 0.02
            })
            .collect();
        let w_buf = dev.create_storage_buffer(f32_slice_bytes(weights.len())?)?;
        let x_buf = dev.create_storage_buffer(f32_slice_bytes(inputs.len())?)?;
        let matvec_scalar_buf = dev.create_storage_buffer(f32_slice_bytes(rows)?)?;
        let matvec_vec4_buf = dev.create_storage_buffer(f32_slice_bytes(rows)?)?;
        let gemm_scalar_buf = dev.create_storage_buffer(f32_slice_bytes(tokens * rows)?)?;
        let gemm_vec4_buf = dev.create_storage_buffer(f32_slice_bytes(tokens * rows)?)?;
        dev.write_buffer_f32(w_buf, &weights)?;
        dev.write_buffer_f32(x_buf, &inputs)?;

        let cols_u = u32::try_from(cols).map_err(|_| Error::ResourceLimit("cols".to_owned()))?;
        let rows_u = u32::try_from(rows).map_err(|_| Error::ResourceLimit("rows".to_owned()))?;
        let tok_u = u32::try_from(tokens).map_err(|_| Error::ResourceLimit("tok".to_owned()))?;

        dev.submit_compute(
            matvec_scalar,
            &[w_buf, x_buf, matvec_scalar_buf],
            &[cols_u, rows_u],
            [rows_u, 1, 1],
        )?;
        dev.submit_compute(
            matvec_vec4,
            &[w_buf, x_buf, matvec_vec4_buf],
            &[cols_u, rows_u],
            [rows_u, 1, 1],
        )?;
        dev.submit_compute(
            gemm_scalar,
            &[w_buf, x_buf, gemm_scalar_buf],
            &[cols_u, rows_u, tok_u],
            [rows_u, tok_u.div_ceil(4), 1],
        )?;
        dev.submit_compute(
            gemm_vec4,
            &[w_buf, x_buf, gemm_vec4_buf],
            &[cols_u, rows_u, tok_u],
            [rows_u, tok_u.div_ceil(4), 1],
        )?;

        let mut ms = vec![0.0_f32; rows];
        let mut mv = vec![0.0_f32; rows];
        let mut gs = vec![0.0_f32; tokens * rows];
        let mut gv = vec![0.0_f32; tokens * rows];
        dev.read_buffer_f32(matvec_scalar_buf, &mut ms)?;
        dev.read_buffer_f32(matvec_vec4_buf, &mut mv)?;
        dev.read_buffer_f32(gemm_scalar_buf, &mut gs)?;
        dev.read_buffer_f32(gemm_vec4_buf, &mut gv)?;
        let max_matvec_diff = ms
            .iter()
            .zip(&mv)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_gemm_diff = gs
            .iter()
            .zip(&gv)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_matvec_diff <= 1e-4 && max_gemm_diff <= 1e-4,
            "f32_vec4 max_matvec_diff={max_matvec_diff}, max_gemm_diff={max_gemm_diff}"
        );
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Validates fallback pipeline bundle cache reuse and lazy model-specialized filtering counts."
    )]
    fn selected_shader_bundle_reuses_exact_fallback_pipeline_cache() -> Result<(), Error> {
        use crate::device::{
            PipelineCacheBinding, decode_pipeline_cache_envelope, encode_pipeline_cache_envelope,
        };
        use ProjectionKernelPath::{IntegerDotPacked4x8, PortableIntegerFallback};

        let baseline = ShaderExperiments::default();
        let p_base = VulkanLayerPipelines::prepare_for_capabilities(None, false, false, baseline)?;
        let p_sdot = VulkanLayerPipelines::prepare_for_capabilities(None, true, false, baseline)?;
        let p_wave = VulkanLayerPipelines::prepare_for_capabilities(None, false, true, baseline)?;
        let p_both = VulkanLayerPipelines::prepare_for_capabilities(None, true, true, baseline)?;
        let p_fused_gdn = VulkanLayerPipelines::prepare_for_capabilities(
            None,
            false,
            false,
            ShaderExperiments {
                fuse_gdn_gates: true,
                ..baseline
            },
        )?;
        let p_compact = VulkanLayerPipelines::prepare_for_capabilities(
            None,
            false,
            false,
            ShaderExperiments {
                compact_sampled_top_k: true,
                ..baseline
            },
        )?;
        assert!(VulkanBatchedConfig::default().fuse_gdn_gates);
        assert!(p_base.conv1d_gdn_gates.is_none());
        assert!(p_fused_gdn.conv1d_gdn_gates.is_some());
        assert!(VulkanBatchedConfig::default().compact_sampled_top_k);
        assert!(VulkanBatchedConfig::default().use_chunkwise_gdn_prefill);
        let p_wy_gdn = VulkanLayerPipelines::prepare(
            false,
            false,
            ShaderExperiments {
                use_chunkwise_gdn_prefill: true,
                ..baseline
            },
        )?;
        assert!(p_base.gdn_wy_chunk_d128.is_none());
        let wy_spec = p_wy_gdn
            .gdn_wy_chunk_d128
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("missing gdn_wy_chunk_d128 spec".to_owned()))?;
        assert_eq!((wy_spec.num_buffers, wy_spec.push_u32s), (5, 5));
        assert_ne!(p_wy_gdn.shader_digests_sha256, p_base.shader_digests_sha256);
        assert!(p_base.vocab_top_k_tiles.is_none());
        assert!(p_compact.vocab_top_k_tiles.is_some());

        let pq2_f16 = PipelineCompileProfile {
            needs_pq2: true,
            needs_ptq1: false,
            needs_q8_0: false,
            pinned_only: Some(true),
            needs_f16_kv: true,
            needs_f32_kv: false,
            needs_coopmat: false,
        };
        let ptq1_f16 = PipelineCompileProfile {
            needs_pq2: false,
            needs_ptq1: true,
            needs_q8_0: false,
            pinned_only: Some(true),
            needs_f16_kv: true,
            needs_f32_kv: false,
            needs_coopmat: false,
        };
        let (all_layer, _) = filter_prepared_specs(&p_base.modules, PipelineCompileProfile::all());
        let (pq2_layer, _) = filter_prepared_specs(&p_base.modules, pq2_f16);
        let (ptq1_layer, _) = filter_prepared_specs(&p_base.modules, ptq1_f16);
        assert_eq!(all_layer.len(), 145);
        assert!(
            pq2_layer.len() < 106,
            "expected lazy PQ2 layer compile < 106, got {}",
            pq2_layer.len()
        );
        assert!(
            ptq1_layer.len() < 96,
            "expected lazy PTQ1 layer compile < 96, got {}",
            ptq1_layer.len()
        );
        assert!(pq2_layer.iter().all(|&i| {
            let tag = p_base.modules[i].tag;
            !tag.starts_with(b"ptq1_") && tag != b"kv_append_f32" && tag != b"attn_qk_scores"
        }));
        assert!(ptq1_layer.iter().all(|&i| {
            let tag = p_base.modules[i].tag;
            !tag.starts_with(b"pq2_") && tag != b"kv_append_f32" && tag != b"attn_qk_scores"
        }));
        assert_ne!(
            p_compact.shader_digests_sha256,
            p_base.shader_digests_sha256
        );
        assert_ne!(
            p_fused_gdn.shader_digests_sha256,
            p_base.shader_digests_sha256
        );
        assert_eq!(
            resolve_projection_kernel(Some(PortableIntegerFallback), true)?,
            PortableIntegerFallback
        );
        assert!(matches!(
            VulkanLayerPipelines::prepare_for_capabilities(
                Some(IntegerDotPacked4x8),
                false,
                true,
                baseline
            ),
            Err(Error::Unsupported)
        ));

        let synthetic_cache_payload = b"pipeline cache";
        for (prepared, use_sdot, use_wave64) in [
            (&p_base, false, false),
            (&p_sdot, true, false),
            (&p_wave, false, true),
            (&p_both, true, true),
            (&p_fused_gdn, false, false),
            (&p_compact, false, false),
        ] {
            assert_eq!(
                (prepared.use_sdot, prepared.use_wave64),
                (use_sdot, use_wave64)
            );
            let binding = PipelineCacheBinding {
                vendor_id: 0x5143,
                device_id: 0x0630_0001,
                driver_version: 1,
                pipeline_cache_uuid: [1; 16],
                shader_bundle_sha256: &prepared.shader_digests_sha256,
            };
            let cache = encode_pipeline_cache_envelope(&binding, synthetic_cache_payload)?;
            assert_eq!(
                decode_pipeline_cache_envelope(&cache, &binding)?,
                synthetic_cache_payload
            );
            if !use_sdot || !use_wave64 {
                let guessed_binding = PipelineCacheBinding {
                    shader_bundle_sha256: &p_both.shader_digests_sha256,
                    ..binding
                };
                assert!(decode_pipeline_cache_envelope(&cache, &guessed_binding).is_err());
            }
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies all prepared layer shader tags and distinct capability-dependent digests."
    )]
    fn prepared_layer_pipelines_v9_includes_fused_kernels_and_distinct_digests() -> Result<(), Error>
    {
        let baseline = ShaderExperiments::default();
        let p_base = VulkanLayerPipelines::prepare(false, false, baseline)?;
        let p_sdot = VulkanLayerPipelines::prepare(true, false, baseline)?;
        let p_wave = VulkanLayerPipelines::prepare(false, true, baseline)?;
        let p_both = VulkanLayerPipelines::prepare(true, true, baseline)?;

        assert_eq!(p_base.modules.len(), 145);
        assert_eq!(p_both.modules.len(), 145);
        assert_eq!(
            p_both.shader_digests_sha256,
            VulkanLayerPipelines::prepare(true, true, baseline)?.shader_digests_sha256
        );
        assert_ne!(p_base.shader_digests_sha256, p_sdot.shader_digests_sha256);
        assert_ne!(p_base.shader_digests_sha256, p_wave.shader_digests_sha256);
        assert_ne!(p_base.shader_digests_sha256, p_both.shader_digests_sha256);

        let tags: Vec<&[u8]> = p_both.modules.iter().map(|m| m.tag).collect();
        for expected in [
            b"attn_flash_gqa6_prefill_bq4_f16kv".as_slice(),
            b"attn_flash_gqa6_decode_splitk_uvec4_f16kv".as_slice(),
            b"attn_flash_gqa6_decode_uvec4_f16kv".as_slice(),
            b"rms_norm_vec4_f32".as_slice(),
            b"add_rms_norm_vec4_f32".as_slice(),
            b"gdn_step_4row_d128_vec4_f32".as_slice(),
            b"gdn_scan_batched_4row_d128_vec4_f32".as_slice(),
            b"f32_matvec_vec4".as_slice(),
            b"f32_gemm_batched_vec4".as_slice(),
            b"f32_gemm_32tok_vec4".as_slice(),
            b"conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32".as_slice(),
            b"gated_rms_norm_pinned_f32".as_slice(),
            b"gated_rms_norm_unpinned_f32".as_slice(),
            b"rms_norm_rope_kv_append_f16".as_slice(),
            b"deinterleave_q_gate_rms_norm_rope".as_slice(),
            b"swiglu_hadamard1024_q8k_pinned".as_slice(),
            b"swiglu_hadamard1024_q8k_unpinned".as_slice(),
            b"swiglu_hadamard1024_q8_0_source".as_slice(),
            b"swiglu_hadamard1024_q8_0_pinned".as_slice(),
            b"swiglu_hadamard1024_q8_0_pinned_native".as_slice(),
            b"pq2_q8k_gate_up_swiglu_gemv_unpinned".as_slice(),
            b"pq2_q8k_gate_up_swiglu_gemv_pinned".as_slice(),
            b"pq2_q8k_gate_up_swiglu_splitk_unpinned".as_slice(),
            b"pq2_q8k_gate_up_swiglu_splitk_pinned".as_slice(),
            b"pq2_q8k_gate_up_swiglu_4tok_unpinned".as_slice(),
            b"pq2_q8k_gate_up_swiglu_4tok_pinned".as_slice(),
            b"pq2_q8_0_gate_up_swiglu_gemv_source".as_slice(),
            b"pq2_q8_0_gate_up_swiglu_gemv_pinned".as_slice(),
            b"pq2_q8_0_gate_up_swiglu_splitk_source".as_slice(),
            b"pq2_q8_0_gate_up_swiglu_splitk_pinned".as_slice(),
            b"pq2_q8_0_gate_up_swiglu_4tok_source".as_slice(),
            b"pq2_q8_0_gate_up_swiglu_4tok_pinned".as_slice(),
            b"ptq1_q8_0_gate_up_swiglu_gemv_source".as_slice(),
            b"ptq1_q8_0_gate_up_swiglu_gemv_pinned".as_slice(),
            b"ptq1_q8_0_gate_up_swiglu_splitk_source".as_slice(),
            b"ptq1_q8_0_gate_up_swiglu_splitk_pinned".as_slice(),
            b"ptq1_q8_0_gate_up_swiglu_4tok_source".as_slice(),
            b"ptq1_q8_0_gate_up_swiglu_4tok_pinned".as_slice(),
            b"pq2_q8k_gate_up_swiglu_h1024_q8k_decode_unpinned".as_slice(),
            b"pq2_q8k_gate_up_swiglu_h1024_q8k_decode_pinned".as_slice(),
            b"ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode_source".as_slice(),
            b"ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode_pinned".as_slice(),
            b"add_rms_norm_hadamard1024_q8k_pinned".as_slice(),
            b"add_rms_norm_hadamard1024_q8k_unpinned".as_slice(),
            b"add_rms_norm_hadamard1024_q8_0_source".as_slice(),
            b"add_rms_norm_hadamard1024_q8_0_pinned".as_slice(),
            b"add_rms_norm_hadamard1024_q8_0_pinned_native".as_slice(),
            b"add_rms_norm_hadamard1024_512_q8k_pinned".as_slice(),
            b"add_rms_norm_hadamard1024_512_q8k_unpinned".as_slice(),
            b"add_rms_norm_hadamard1024_512_q8_0_source".as_slice(),
            b"add_rms_norm_hadamard1024_512_q8_0_pinned".as_slice(),
            b"add_rms_norm_hadamard1024_512_q8_0_pinned_native".as_slice(),
            b"gated_rms_norm_hadamard1024_q8k_pinned".as_slice(),
            b"gated_rms_norm_hadamard1024_q8k_unpinned".as_slice(),
            b"gated_rms_norm_hadamard1024_q8_0_source".as_slice(),
            b"gated_rms_norm_hadamard1024_q8_0_pinned".as_slice(),
            b"gated_rms_norm_hadamard1024_q8_0_pinned_native".as_slice(),
            b"mul_sigmoid_hadamard1024_q8k_pinned".as_slice(),
            b"mul_sigmoid_hadamard1024_q8k_unpinned".as_slice(),
            b"mul_sigmoid_hadamard1024_q8_0_source".as_slice(),
            b"mul_sigmoid_hadamard1024_q8_0_pinned".as_slice(),
            b"mul_sigmoid_hadamard1024_q8_0_pinned_native".as_slice(),
            b"vocab_argmax_stage1".as_slice(),
            b"vocab_argmax_stage2".as_slice(),
            b"residual_project_f32".as_slice(),
            b"residual_steer_v2_f32".as_slice(),
            b"attn_flash_gqa6_verify_splitk_f16kv".as_slice(),
            b"attn_flash_verify_combine".as_slice(),
            b"gdn_scan_batched_4row_d128_vec4_replay_f32".as_slice(),
            b"soft_max_short_f32".as_slice(),
            b"sum_rows_short_f32".as_slice(),
            b"pq2_q8k_verify_mcr_gemv_4tok_pinned_lpr0".as_slice(),
            b"pq2_q8k_verify_mcr_gemv_4tok_pinned_lpr1".as_slice(),
            b"pq2_q8k_verify_mcr_gemv_4tok_pinned_lpr2".as_slice(),
            b"pq2_q8k_verify_mcr_gemv_4tok_unpinned_lpr0".as_slice(),
            b"pq2_q8k_verify_mcr_gemv_4tok_unpinned_lpr1".as_slice(),
            b"pq2_q8k_verify_mcr_gemv_4tok_unpinned_lpr2".as_slice(),
            b"pq2_q8k_verify_mcr_gemv_pinned_lpr0".as_slice(),
            b"pq2_q8k_verify_mcr_gemv_pinned_lpr1".as_slice(),
            b"pq2_q8k_verify_mcr_gemv_pinned_lpr2".as_slice(),
            b"pq2_q8k_verify_mcr_gemv_unpinned_lpr0".as_slice(),
            b"pq2_q8k_verify_mcr_gemv_unpinned_lpr1".as_slice(),
            b"pq2_q8k_verify_mcr_gemv_unpinned_lpr2".as_slice(),
        ] {
            assert!(
                tags.contains(&expected),
                "missing prepared layer shader tag {:?}",
                String::from_utf8_lossy(expected)
            );
        }
        Ok(())
    }

    fn unit_residual_projection(dim: usize) -> Result<ResidualProjection, Error> {
        let mut raw_dir = Vec::with_capacity(dim * 4);
        for i in 0..dim {
            let v = if i == 0 { 1.0_f32 } else { 0.0_f32 };
            raw_dir.extend_from_slice(&v.to_le_bytes());
        }
        ResidualProjection::from_bytes(&raw_dir, dim)
            .map_err(|err| Error::InvalidInput(err.to_string()))
    }

    #[test]
    fn prepare_adapters_upload_validates_and_encodes_residual_projection() -> Result<(), Error> {
        let geometry = GraphGeometry {
            embedding: 16,
            feed_forward: 32,
            vocabulary: 8,
            heads: 2,
            kv_heads: 1,
            head: 16,
            rope: 8,
            rope_sections: [4, 0, 0, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head: 8,
            ssm_keys: 1,
            ssm_values: 2,
            convolution: 2,
            context_limit: 32,
        };
        let base_model = test_heterogeneous_base_model(&geometry);
        let recurrent_flags = [true, true, true, false];
        let proj = unit_residual_projection(geometry.embedding)?;
        let wrong_proj = unit_residual_projection(8)?;

        let dim_err = prepare_adapters_upload(
            &base_model,
            &geometry,
            &recurrent_flags,
            true,
            VulkanBatchedAdapters {
                multi_rank: None,
                residual_projection: Some(VulkanResidualProjectionSpec {
                    projection: &wrong_proj,
                    config: ResidualProjectionConfig::default(),
                }),
            },
        );
        assert!(dim_err.is_err());

        let range_err = prepare_adapters_upload(
            &base_model,
            &geometry,
            &recurrent_flags,
            true,
            VulkanBatchedAdapters {
                multi_rank: None,
                residual_projection: Some(VulkanResidualProjectionSpec {
                    projection: &proj,
                    config: ResidualProjectionConfig {
                        layer_max: Some(4),
                        ..ResidualProjectionConfig::default()
                    },
                }),
            },
        );
        assert!(range_err.is_err());

        let base_none = prepare_adapters_upload(
            &base_model,
            &geometry,
            &recurrent_flags,
            true,
            VulkanBatchedAdapters::default(),
        )?;
        let prepared = prepare_adapters_upload(
            &base_model,
            &geometry,
            &recurrent_flags,
            true,
            VulkanBatchedAdapters {
                multi_rank: None,
                residual_projection: Some(VulkanResidualProjectionSpec {
                    projection: &proj,
                    config: ResidualProjectionConfig {
                        alpha: 1.0,
                        norm_preserving: true,
                        layer_min: Some(1),
                        layer_max: Some(2),
                        ..ResidualProjectionConfig::default()
                    },
                }),
            },
        )?;
        assert_ne!(base_none.content_sha256, prepared.content_sha256);
        assert_eq!(
            prepared.residual_direction_sha256.as_deref(),
            Some(proj.raw_sha256())
        );
        assert_eq!(prepared.residual_d_norm_sq_bits, Some(1.0_f32.to_bits()));
        let words = prepared
            .residual_direction_words
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("missing uploaded direction words".to_owned()))?;
        assert_eq!(words.len(), geometry.embedding);
        assert_eq!(words[0], 1.0_f32.to_bits());
        assert!(words[1..].iter().all(|&w| w == 0.0_f32.to_bits()));
        Ok(())
    }

    const fn test_residual_geometry() -> GraphGeometry {
        GraphGeometry {
            embedding: 16,
            feed_forward: 32,
            vocabulary: 8,
            heads: 2,
            kv_heads: 1,
            head: 16,
            rope: 8,
            rope_sections: [4, 0, 0, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head: 8,
            ssm_keys: 1,
            ssm_values: 2,
            convolution: 2,
            context_limit: 32,
        }
    }

    #[test]
    fn prepare_adapters_upload_supports_v1_threshold() -> Result<(), Error> {
        let geometry = test_residual_geometry();
        let base_model = test_heterogeneous_base_model(&geometry);
        let recurrent_flags = [true, true, true, false];
        let proj = unit_residual_projection(geometry.embedding)?;

        let prepared_tau = prepare_adapters_upload(
            &base_model,
            &geometry,
            &recurrent_flags,
            true,
            VulkanBatchedAdapters {
                multi_rank: None,
                residual_projection: Some(VulkanResidualProjectionSpec {
                    projection: &proj,
                    config: ResidualProjectionConfig {
                        alpha: 1.0,
                        threshold: Some(0.5),
                        ..ResidualProjectionConfig::default()
                    },
                }),
            },
        )?;
        assert_eq!(
            prepared_tau.residual_config.and_then(|c| c.threshold),
            Some(0.5)
        );
        assert!(prepared_tau.residual_v2.is_none());
        Ok(())
    }

    #[test]
    fn prepare_adapters_upload_supports_v2_bundle_and_rejects_v2_threshold() -> Result<(), Error> {
        let geometry = test_residual_geometry();
        let base_model = test_heterogeneous_base_model(&geometry);
        let recurrent_flags = [true, true, true, false];

        let mut dir0 = vec![0.0_f32; geometry.embedding];
        dir0[0] = 1.0;
        let mut dir1 = vec![0.0_f32; geometry.embedding];
        dir1[1] = 1.0;
        let mut cast_det = vec![0.0_f32; geometry.embedding];
        cast_det[2] = 1.0;
        let v2_entry = bonsai_prism_runtime::model::lora::ResidualSteeringEntry::new(
            1,
            ResidualProjectionSites {
                token_embd: false,
                attn_output: true,
                ssm_out: true,
                ffn_down: false,
            },
            true,
            vec![1.0, 0.5],
            vec![0.25, 0.0],
            vec![dir0, dir1],
            Some((0.4, cast_det)),
        )
        .map_err(|err| Error::InvalidInput(err.to_string()))?;
        let v2_bundle = bonsai_prism_runtime::model::lora::ResidualSteeringBundle::from_entries(
            geometry.embedding,
            4,
            true,
            8,
            vec![v2_entry],
        )
        .map_err(|err| Error::InvalidInput(err.to_string()))?;
        let v2_bytes = v2_bundle
            .to_bytes()
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        let v2_proj = ResidualProjection::from_bytes_auto(&v2_bytes, geometry.embedding, 4)
            .map_err(|err| Error::InvalidInput(err.to_string()))?;

        let prepared_v2 = prepare_adapters_upload(
            &base_model,
            &geometry,
            &recurrent_flags,
            true,
            VulkanBatchedAdapters {
                multi_rank: None,
                residual_projection: Some(VulkanResidualProjectionSpec {
                    projection: &v2_proj,
                    config: ResidualProjectionConfig {
                        alpha: 1.0,
                        norm_preserving: true,
                        ..ResidualProjectionConfig::default()
                    },
                }),
            },
        )?;
        let v2_prep = prepared_v2
            .residual_v2
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("missing prepared v2 steering".to_owned()))?;
        assert!(v2_prep.default_norm_preserving);
        assert_eq!(v2_prep.withdrawal_tokens, 8);
        assert_eq!(v2_prep.entries.len(), 1);
        assert_eq!(v2_prep.entries[0].layer_idx, 1);
        assert_eq!(v2_prep.entries[0].rank, 2);
        assert!(v2_prep.entries[0].rectified_half_space);
        assert!(v2_prep.entries[0].has_cast_gate);
        assert_eq!(v2_prep.entries[0].basis_words.len(), 2 * geometry.embedding);
        assert_eq!(
            v2_prep.entries[0].cast_words.as_ref().map(Vec::len),
            Some(geometry.embedding)
        );

        let v2_tau_err = prepare_adapters_upload(
            &base_model,
            &geometry,
            &recurrent_flags,
            true,
            VulkanBatchedAdapters {
                multi_rank: None,
                residual_projection: Some(VulkanResidualProjectionSpec {
                    projection: &v2_proj,
                    config: ResidualProjectionConfig {
                        alpha: 1.0,
                        threshold: Some(0.5),
                        ..ResidualProjectionConfig::default()
                    },
                }),
            },
        );
        assert!(v2_tau_err.is_err());
        Ok(())
    }

    #[test]
    fn stack_projection_target_filters_handle_empty_stack_and_overflow_groups() -> Result<(), Error>
    {
        let targets4 = [
            (false, None, 10_usize),
            (true, Some(40_usize), 11),
            (true, None, 12),
            (false, Some(41_usize), 13),
        ];
        with_filtered_targets(
            &targets4,
            |&(rotated, _, _)| rotated,
            |slice| {
                assert_eq!(slice.len(), 2);
                assert_eq!(slice[0].2, 11);
                assert_eq!(slice[1].2, 12);
                Ok(())
            },
        )?;
        with_filtered_targets(
            &targets4,
            |&(_, _, id)| id == 999,
            |slice| {
                assert_eq!(slice, []);
                Ok(())
            },
        )?;
        with_mapped_filtered_targets(
            &targets4,
            |&(_, lora, id)| lora.map(|r| (r, id)),
            |active| {
                assert_eq!(active, &[(40, 11), (41, 13)]);
                Ok(())
            },
        )?;

        let no_lora = [(true, None::<usize>, 20_usize), (false, None, 21)];
        with_mapped_filtered_targets(
            &no_lora,
            |&(_, lora, id)| lora.map(|r| (r, id)),
            |active| {
                assert_eq!(active, []);
                Ok(())
            },
        )?;

        let targets10: Vec<_> = (0_usize..10)
            .map(|i| (i % 2 == 0, (i % 3 == 0).then_some(i), 100 + i))
            .collect();
        with_filtered_targets(
            &targets10,
            |&(rotated, _, _)| rotated,
            |slice| {
                assert_eq!(slice.len(), 5);
                Ok(())
            },
        )?;
        with_mapped_filtered_targets(
            &targets10,
            |&(_, lora, id)| lora.map(|r| (r, id)),
            |active| {
                assert_eq!(active, &[(0, 100), (3, 103), (6, 106), (9, 109)]);
                Ok(())
            },
        )?;
        Ok(())
    }

    #[test]
    fn pipelined_error_requires_invalidation_after_queued_work() {
        assert!(!pipelined_error_requires_invalidation(false, false));
        assert!(pipelined_error_requires_invalidation(true, false));
        assert!(pipelined_error_requires_invalidation(false, true));
        assert!(pipelined_error_requires_invalidation(true, true));
    }

    fn dummy_test_scratch() -> GpuGraphScratch {
        GpuGraphScratch {
            hidden: BufferId(100),
            hidden_staging: [BufferId(101), BufferId(102)],
            norm: BufferId(103),
            delta: BufferId(104),
            transformed: BufferId(105),
            perm_tmp: BufferId(106),
            sign_tmp: BufferId(107),
            act_q8k: BufferId(108),
            act_q8_0: BufferId(109),
            b_f16_scratch: None,
            proj_a: BufferId(110),
            proj_b: BufferId(111),
            proj_c: BufferId(112),
            proj_d: BufferId(113),
            proj_e: BufferId(114),
            gdn_k: BufferId(115),
            gdn_v: BufferId(116),
            rope_freqs: BufferId(117),
            rope_freqs_staging: [BufferId(118), BufferId(119)],
            lora_ranks: BufferId(120),
            lora_ranks_staging: [BufferId(121), BufferId(122), BufferId(123)],
            attn_scores: BufferId(124),
            attn_probs: BufferId(125),
            flash_decode_partials: BufferId(126),
            attn_score_bytes: 64,
            allocated_tile_tokens: 1,
            logits: BufferId(127),
            checkpoint_readback: BufferId(134),
            dummy_state: BufferId(128),
            decode_params: BufferId(129),
            decode_params_staging: [BufferId(132), BufferId(133)],
            argmax_partials: BufferId(130),
            argmax_out: BufferId(131),
            compact_vocab: None,
        }
    }

    #[test]
    fn state_and_scratch_buffer_isolation_rejects_aliased_gdn_and_kv_buffers() {
        let scratch = dummy_test_scratch();
        let dummy_w = GpuMatrixWeight {
            span: BufferSpan::whole(BufferId(1)),
            rows: 16,
            cols: 16,
            encoding: WeightEncoding::F32,
            rotated: false,
            grouped_ssm: false,
            multi_rank: None,
        };
        let make_recurrent = |conv_state: BufferId, matrix_state: BufferId| GpuLayer {
            attn_norm_w: BufferId(2),
            post_norm_w: BufferId(3),
            attention: GpuLayerAttention::Recurrent {
                qkv: dummy_w,
                gate: dummy_w,
                beta: dummy_w,
                alpha: dummy_w,
                convolution_w: BufferId(4),
                time_bias: BufferId(5),
                ssm_a: BufferId(6),
                norm_w: BufferId(7),
                output: dummy_w,
                conv_state,
                conv_state_elems: 64,
                matrix_state,
                matrix_state_elems: 256,
            },
            ffn_gate: dummy_w,
            ffn_up: dummy_w,
            ffn_down: dummy_w,
        };
        let make_full = |k_cache: BufferId, v_cache: BufferId| GpuLayer {
            attn_norm_w: BufferId(2),
            post_norm_w: BufferId(3),
            attention: GpuLayerAttention::Full {
                query: dummy_w,
                key: dummy_w,
                value: dummy_w,
                output: dummy_w,
                query_norm_w: BufferId(8),
                key_norm_w: BufferId(9),
                k_cache,
                v_cache,
            },
            ffn_gate: dummy_w,
            ffn_up: dummy_w,
            ffn_down: dummy_w,
        };

        assert!(
            validate_state_and_scratch_isolation(
                &[
                    make_recurrent(BufferId(200), BufferId(201)),
                    make_full(BufferId(202), BufferId(203)),
                ],
                &scratch
            )
            .is_ok()
        );
        assert!(
            validate_state_and_scratch_isolation(
                &[make_recurrent(BufferId(200), scratch.proj_a)],
                &scratch
            )
            .is_err()
        );
        assert!(
            validate_state_and_scratch_isolation(
                &[
                    make_recurrent(BufferId(200), BufferId(201)),
                    make_recurrent(BufferId(204), BufferId(201)),
                ],
                &scratch
            )
            .is_err()
        );
        assert!(
            validate_state_and_scratch_isolation(
                &[
                    make_recurrent(BufferId(200), BufferId(201)),
                    make_full(BufferId(200), BufferId(203)),
                ],
                &scratch
            )
            .is_err()
        );
    }

    #[test]
    fn prequantized_subgroup_skips_first_barrier_after_prior_subgroup_barrier() {
        let mut sync_fresh = ProjectionGroupSync::default();
        assert!(sync_fresh.consume_prequantized_first_barrier(PreQuantizedBasis::Q8k));
        assert!(sync_fresh.src_barrier_emitted);
        assert!(sync_fresh.used_q8k);
        assert!(!sync_fresh.used_q8_0);

        let mut sync_after_unrotated = ProjectionGroupSync {
            src_barrier_emitted: true,
            ..ProjectionGroupSync::default()
        };
        assert!(!sync_after_unrotated.consume_prequantized_first_barrier(PreQuantizedBasis::Q8_0));
        assert!(sync_after_unrotated.src_barrier_emitted);
        assert!(!sync_after_unrotated.used_q8k);
        assert!(sync_after_unrotated.used_q8_0);
    }

    fn bonsai_27b_test_geometry() -> GraphGeometry {
        GraphGeometry {
            embedding: 5120,
            feed_forward: 17408,
            heads: 24,
            kv_heads: 4,
            head: 256,
            rope: 64,
            rope_sections: [16, 16, 16, 16],
            rope_base: 1_000_000.0,
            vocabulary: 248_320,
            context_limit: 4096,
            ssm_head: 128,
            ssm_keys: 16,
            ssm_values: 48,
            convolution: 4,
            epsilon: 1e-6,
        }
    }

    fn dummy_h1024_weight(
        encoding: WeightEncoding,
        rotated: bool,
        grouped_ssm: bool,
        cols: usize,
    ) -> GpuMatrixWeight {
        GpuMatrixWeight {
            span: BufferSpan::whole(BufferId(1)),
            rows: 5120,
            cols,
            encoding,
            rotated,
            grouped_ssm,
            multi_rank: None,
        }
    }

    #[test]
    fn gated_rms_norm_hadamard1024_eligibility_matches_contracts() {
        let geom = bonsai_27b_test_geometry();
        for enc in [
            WeightEncoding::Pq2Q8k,
            WeightEncoding::Pq2Q8_0,
            WeightEncoding::Ptq1Q8_0,
            WeightEncoding::Q8_0,
        ] {
            let ssm_out = dummy_h1024_weight(enc, true, true, 6144);
            assert!(can_fuse_gated_rms_norm_hadamard1024(
                1024, &geom, ssm_out, 6144, false
            ));
            let ungrouped = dummy_h1024_weight(enc, true, false, 6144);
            assert!(can_fuse_gated_rms_norm_hadamard1024(
                1024, &geom, ungrouped, 6144, false
            ));
            assert!(!can_fuse_gated_rms_norm_hadamard1024(
                1024, &geom, ssm_out, 6144, true
            ));
            assert!(!can_fuse_gated_rms_norm_hadamard1024(
                1024,
                &geom,
                dummy_h1024_weight(enc, false, true, 6144),
                6144,
                false
            ));
            assert!(!can_fuse_gated_rms_norm_hadamard1024(
                256, &geom, ssm_out, 6144, false
            ));
            assert!(!can_fuse_gated_rms_norm_hadamard1024(
                1024, &geom, ssm_out, 512, false
            ));
        }
        assert!(!can_fuse_gated_rms_norm_hadamard1024(
            1024,
            &geom,
            dummy_h1024_weight(WeightEncoding::F32, true, true, 6144),
            6144,
            false
        ));

        for bad_hd in [2_usize, 96, 192, 2048] {
            let mut bad_geom = geom;
            bad_geom.ssm_head = bad_hd;
            let val_width = bad_geom.value_width();
            let ssm_out = dummy_h1024_weight(WeightEncoding::Pq2Q8k, true, true, val_width);
            assert!(
                !can_fuse_gated_rms_norm_hadamard1024(1024, &bad_geom, ssm_out, val_width, false),
                "ssm_head={bad_hd} must fall back"
            );
        }
    }

    #[test]
    fn mul_sigmoid_hadamard1024_eligibility_matches_contracts() {
        let geom = bonsai_27b_test_geometry();
        for enc in [
            WeightEncoding::Pq2Q8k,
            WeightEncoding::Pq2Q8_0,
            WeightEncoding::Ptq1Q8_0,
            WeightEncoding::Q8_0,
        ] {
            let attn_out = dummy_h1024_weight(enc, true, false, 6144);
            assert!(can_fuse_mul_sigmoid_hadamard1024(
                1024, &geom, attn_out, 6144
            ));
            assert!(!can_fuse_mul_sigmoid_hadamard1024(
                1024,
                &geom,
                dummy_h1024_weight(enc, false, false, 6144),
                6144
            ));
            assert!(!can_fuse_mul_sigmoid_hadamard1024(
                1024,
                &geom,
                dummy_h1024_weight(enc, true, true, 6144),
                6144
            ));
            assert!(!can_fuse_mul_sigmoid_hadamard1024(
                256, &geom, attn_out, 6144
            ));
            assert!(!can_fuse_mul_sigmoid_hadamard1024(
                1024, &geom, attn_out, 512
            ));
        }
        assert!(!can_fuse_mul_sigmoid_hadamard1024(
            1024,
            &geom,
            dummy_h1024_weight(WeightEncoding::F32, true, false, 6144),
            6144
        ));
    }

    #[test]
    fn add_rms_norm_hadamard1024_and_f32_32tok_and_conv1d_l2_routing_contracts() {
        let q8k_target = (
            dummy_h1024_weight(WeightEncoding::Pq2Q8k, true, false, 5120),
            BufferId(10),
        );
        let alpha_f32 = (
            dummy_h1024_weight(WeightEncoding::F32, false, false, 5120),
            BufferId(11),
        );
        for tokens in [1_usize, 4, 32, 64] {
            let plan = plan_fused_add_rms_norm_hadamard1024_for(
                1024,
                5120,
                tokens,
                &[q8k_target, alpha_f32],
                true,
            );
            assert_eq!(
                plan,
                Some(FusedAddRmsNormHadamard1024Plan {
                    basis: PreQuantizedBasis::Q8k,
                    needs_ptq1: false,
                }),
                "tokens={tokens} should fuse add_rms_norm+hadamard1024"
            );
        }
        assert_eq!(
            plan_fused_add_rms_norm_hadamard1024_for(1024, 5120, 0, &[q8k_target], true),
            None
        );

        assert_eq!(
            select_f32_gemm_dispatch(1, 5120, 0, true),
            (F32GemmKernel::MatvecVec4, 1)
        );
        assert_eq!(
            select_f32_gemm_dispatch(4, 5120, 0, true),
            (F32GemmKernel::Gemm4Vec4, 1)
        );
        assert_eq!(
            select_f32_gemm_dispatch(16, 5120, 0, true),
            (F32GemmKernel::Gemm4Vec4, 4)
        );
        assert_eq!(
            select_f32_gemm_dispatch(17, 5120, 0, true),
            (F32GemmKernel::Gemm32Vec4, 1)
        );
        assert_eq!(
            select_f32_gemm_dispatch(32, 5120, 0, true),
            (F32GemmKernel::Gemm32Vec4, 1)
        );
        assert_eq!(
            select_f32_gemm_dispatch(64, 5120, 16, true),
            (F32GemmKernel::Gemm32Vec4, 2)
        );
        assert_eq!(
            select_f32_gemm_dispatch(32, 5122, 0, true),
            (F32GemmKernel::Gemm4Scalar, 8)
        );
        assert_eq!(
            select_f32_gemm_dispatch(32, 5120, 4, true),
            (F32GemmKernel::Gemm4Scalar, 8)
        );
        assert_eq!(
            select_f32_gemm_dispatch(32, 5120, 0, false),
            (F32GemmKernel::Gemm4Vec4, 8)
        );

        let geom = bonsai_27b_test_geometry();
        assert!(can_fuse_conv1d_silu_l2_norm_k4_d128(&geom));
        let mut bad_conv = geom;
        bad_conv.convolution = 3;
        assert!(!can_fuse_conv1d_silu_l2_norm_k4_d128(&bad_conv));
        let mut bad_head = geom;
        bad_head.ssm_head = 64;
        assert!(!can_fuse_conv1d_silu_l2_norm_k4_d128(&bad_head));
        let mut zero_ch = geom;
        zero_ch.ssm_keys = 0;
        zero_ch.ssm_values = 0;
        assert!(!can_fuse_conv1d_silu_l2_norm_k4_d128(&zero_ch));
    }

    #[test]
    #[ignore = "Requires live Qualcomm Adreno Vulkan hardware."]
    #[expect(
        clippy::too_many_lines,
        reason = "Live Adreno parity check for fused gated_rms_norm_hadamard1024 and mul_sigmoid_hadamard1024 against decomposed 2-dispatch baselines."
    )]
    fn live_fused_gated_rms_norm_and_mul_sigmoid_hadamard1024_match_decomposed() -> Result<(), Error>
    {
        let mut dev = AdrenoVulkanDevice::open()?;
        let use_subgroup = dev.capabilities().wave64_subgroup_shuffle;
        let norm_bits = hadamard_norm_bits(1024);
        let eps_bits = 1e-6_f32.to_bits();

        // Check both GDN grouped_ssm=true (27B geometry: ssm_head=128, kh=16, v=48, cols=6144)
        // and ungrouped ssm_head=64, cols=2048 across 2 tokens.
        for &(cols, ssm_head, kh, rep, use_permute, tokens) in &[
            (6144_usize, 128_usize, 16_usize, 3_usize, 1_u32, 2_usize),
            (2048_usize, 64_usize, 8_usize, 4_usize, 0_u32, 2_usize),
        ] {
            let total = cols * tokens;
            let pat = |len: usize, mul: usize, add: usize, m: usize, sub: i16, scale: f32| {
                (0..len)
                    .map(|i| {
                        f32::from(i16::try_from((i * mul + add) % m).unwrap_or(0) - sub) * scale
                    })
                    .collect::<Vec<f32>>()
            };
            let vals = pat(total, 17, 5, 31, 15, 0.04);
            let gate = pat(total, 23, 3, 29, 14, 0.05);
            let norm_w = pat(ssm_head, 11, 7, 19, 9, 0.12);
            let signs: Vec<f32> = (0..cols)
                .map(|i| if (i * 7 + 3) % 2 == 0 { 1.0 } else { -1.0 })
                .collect();

            let in_buf = dev.create_storage_buffer(f32_slice_bytes(total)?)?;
            let w_buf = dev.create_storage_buffer(f32_slice_bytes(ssm_head)?)?;
            let gate_buf = dev.create_storage_buffer(f32_slice_bytes(total)?)?;
            let sign_buf = dev.create_storage_buffer(f32_slice_bytes(cols)?)?;
            let mid_ref_buf = dev.create_storage_buffer(f32_slice_bytes(total)?)?;
            let mid_fused_buf = dev.create_storage_buffer(f32_slice_bytes(total)?)?;
            let q8k_bytes = tokens * (cols / 128) * Q8K_4PLANE_WORDS_PER_HALF * 4;
            let q8_0_bytes = tokens * (cols / 32) * Q8_0_WORDS_PER_BLOCK * 4;
            let q8k_bytes_u64 = u64::try_from(q8k_bytes)
                .map_err(|_| Error::ResourceLimit("q8k buffer overflow".to_owned()))?;
            let q8_0_bytes_u64 = u64::try_from(q8_0_bytes)
                .map_err(|_| Error::ResourceLimit("q8_0 buffer overflow".to_owned()))?;
            let ref_q8k_buf = dev.create_storage_buffer(q8k_bytes_u64)?;
            let fused_q8k_buf = dev.create_storage_buffer(q8k_bytes_u64)?;
            let ref_q8_0_buf = dev.create_storage_buffer(q8_0_bytes_u64)?;
            let fused_q8_0_buf = dev.create_storage_buffer(q8_0_bytes_u64)?;

            dev.write_buffer_f32(in_buf, &vals)?;
            dev.write_buffer_f32(w_buf, &norm_w)?;
            dev.write_buffer_f32(gate_buf, &gate)?;
            dev.write_buffer_f32(sign_buf, &signs)?;

            let cols_u =
                u32::try_from(cols).map_err(|_| Error::ResourceLimit("cols".to_owned()))?;
            let tok_u =
                u32::try_from(tokens).map_err(|_| Error::ResourceLimit("tokens".to_owned()))?;
            let blk1024_u = cols_u / 1024;
            let hd_u =
                u32::try_from(ssm_head).map_err(|_| Error::ResourceLimit("head".to_owned()))?;
            let kh_u = u32::try_from(kh).map_err(|_| Error::ResourceLimit("kh".to_owned()))?;
            let rep_u = u32::try_from(rep).map_err(|_| Error::ResourceLimit("rep".to_owned()))?;
            let norm_rows_u = tok_u * (cols_u / hd_u);

            for &pinned in &[false, true] {
                let p_gated = dev.create_compute_pipeline(
                    &spirv::gated_rms_norm_f32_with_subgroup(pinned, use_subgroup),
                    4,
                    2,
                )?;
                let p_h1024_q8k = dev.create_compute_pipeline(
                    &spirv::fused_basis_hadamard1024_q8k_4plane_with_subgroup(pinned, use_subgroup),
                    3,
                    7,
                )?;
                let p_fused_gated_q8k = dev.create_compute_pipeline(
                    &spirv::gated_rms_norm_hadamard1024_q8k_4plane_with_subgroup(
                        pinned,
                        use_subgroup,
                    ),
                    5,
                    8,
                )?;

                dev.submit_compute(
                    p_gated,
                    &[in_buf, w_buf, gate_buf, mid_ref_buf],
                    &[hd_u, eps_bits],
                    [1, norm_rows_u, 1],
                )?;
                dev.submit_compute(
                    p_h1024_q8k,
                    &[mid_ref_buf, sign_buf, ref_q8k_buf],
                    &[cols_u, norm_bits, 1, use_permute, kh_u, rep_u, hd_u],
                    [blk1024_u, tok_u, 1],
                )?;
                dev.submit_compute(
                    p_fused_gated_q8k,
                    &[in_buf, w_buf, gate_buf, sign_buf, fused_q8k_buf],
                    &[
                        cols_u,
                        eps_bits,
                        norm_bits,
                        1,
                        use_permute,
                        kh_u,
                        rep_u,
                        hd_u,
                    ],
                    [blk1024_u, tok_u, 1],
                )?;

                let (mut ref_b, mut fused_b) = (vec![0_u8; q8k_bytes], vec![0_u8; q8k_bytes]);
                dev.read_buffer_bytes(ref_q8k_buf, &mut ref_b)?;
                dev.read_buffer_bytes(fused_q8k_buf, &mut fused_b)?;
                assert_quant_blocks_close(
                    &ref_b,
                    &fused_b,
                    Q8K_4PLANE_WORDS_PER_HALF * 4,
                    &format!(
                        "gated_rms_norm_hadamard1024 Q8K cols={cols} hd={ssm_head} pinned={pinned}"
                    ),
                );

                for &native_scale in &[false, true] {
                    if !pinned && native_scale {
                        continue;
                    }
                    let p_h1024_q8 = dev.create_compute_pipeline(
                        &spirv::fused_basis_hadamard1024_q8_0_with_subgroup(
                            pinned,
                            native_scale,
                            use_subgroup,
                        ),
                        3,
                        7,
                    )?;
                    let p_fused_gated_q8 = dev.create_compute_pipeline(
                        &spirv::gated_rms_norm_hadamard1024_q8_0_with_subgroup(
                            pinned,
                            native_scale,
                            use_subgroup,
                        ),
                        5,
                        8,
                    )?;

                    dev.submit_compute(
                        p_h1024_q8,
                        &[mid_ref_buf, sign_buf, ref_q8_0_buf],
                        &[cols_u, norm_bits, 1, use_permute, kh_u, rep_u, hd_u],
                        [blk1024_u, tok_u, 1],
                    )?;
                    dev.submit_compute(
                        p_fused_gated_q8,
                        &[in_buf, w_buf, gate_buf, sign_buf, fused_q8_0_buf],
                        &[
                            cols_u,
                            eps_bits,
                            norm_bits,
                            1,
                            use_permute,
                            kh_u,
                            rep_u,
                            hd_u,
                        ],
                        [blk1024_u, tok_u, 1],
                    )?;

                    let (mut ref8, mut fused8) = (vec![0_u8; q8_0_bytes], vec![0_u8; q8_0_bytes]);
                    dev.read_buffer_bytes(ref_q8_0_buf, &mut ref8)?;
                    dev.read_buffer_bytes(fused_q8_0_buf, &mut fused8)?;
                    assert_quant_blocks_close(
                        &ref8,
                        &fused8,
                        Q8_0_WORDS_PER_BLOCK * 4,
                        &format!(
                            "gated_rms_norm_hadamard1024 Q8_0 cols={cols} hd={ssm_head} pinned={pinned} native={native_scale}"
                        ),
                    );
                }
            }

            // Full-attention mul_sigmoid_hadamard1024 parity (including write_mid=1).
            if use_permute == 1 {
                let p_ms = dev.create_compute_pipeline(&spirv::mul_sigmoid_f32(), 2, 1)?;
                let total_u =
                    u32::try_from(total).map_err(|_| Error::ResourceLimit("total".to_owned()))?;
                dev.write_buffer_f32(mid_ref_buf, &vals)?;
                dev.submit_compute(
                    p_ms,
                    &[mid_ref_buf, gate_buf],
                    &[total_u],
                    [total_u.div_ceil(WORKGROUP_X), 1, 1],
                )?;

                for &pinned in &[false, true] {
                    let p_h1024_q8k = dev.create_compute_pipeline(
                        &spirv::fused_basis_hadamard1024_q8k_4plane_with_subgroup(
                            pinned,
                            use_subgroup,
                        ),
                        3,
                        7,
                    )?;
                    let p_ms_q8k = dev.create_compute_pipeline(
                        &spirv::mul_sigmoid_hadamard1024_q8k_4plane_with_subgroup(
                            pinned,
                            use_subgroup,
                        ),
                        5,
                        4,
                    )?;

                    dev.submit_compute(
                        p_h1024_q8k,
                        &[mid_ref_buf, sign_buf, ref_q8k_buf],
                        &[cols_u, norm_bits, 1, 0, 1, 1, 1],
                        [blk1024_u, tok_u, 1],
                    )?;
                    dev.submit_compute(
                        p_ms_q8k,
                        &[in_buf, gate_buf, sign_buf, fused_q8k_buf, mid_fused_buf],
                        &[cols_u, norm_bits, 1, 1],
                        [blk1024_u, tok_u, 1],
                    )?;

                    let (mut mid_r, mut mid_f) = (vec![0.0_f32; total], vec![0.0_f32; total]);
                    dev.read_buffer_f32(mid_ref_buf, &mut mid_r)?;
                    dev.read_buffer_f32(mid_fused_buf, &mut mid_f)?;
                    let mid_diff = mid_r
                        .iter()
                        .zip(&mid_f)
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        mid_diff <= 1e-6,
                        "mul_sigmoid write_mid diff={mid_diff} pinned={pinned}"
                    );
                    let (mut ref_b, mut fused_b) = (vec![0_u8; q8k_bytes], vec![0_u8; q8k_bytes]);
                    dev.read_buffer_bytes(ref_q8k_buf, &mut ref_b)?;
                    dev.read_buffer_bytes(fused_q8k_buf, &mut fused_b)?;
                    assert_quant_blocks_close(
                        &ref_b,
                        &fused_b,
                        Q8K_4PLANE_WORDS_PER_HALF * 4,
                        &format!("mul_sigmoid_hadamard1024 Q8K pinned={pinned}"),
                    );

                    for &native_scale in &[false, true] {
                        if !pinned && native_scale {
                            continue;
                        }
                        let p_h1024_q8 = dev.create_compute_pipeline(
                            &spirv::fused_basis_hadamard1024_q8_0_with_subgroup(
                                pinned,
                                native_scale,
                                use_subgroup,
                            ),
                            3,
                            7,
                        )?;
                        let p_ms_q8 = dev.create_compute_pipeline(
                            &spirv::mul_sigmoid_hadamard1024_q8_0_with_subgroup(
                                pinned,
                                native_scale,
                                use_subgroup,
                            ),
                            5,
                            4,
                        )?;

                        dev.submit_compute(
                            p_h1024_q8,
                            &[mid_ref_buf, sign_buf, ref_q8_0_buf],
                            &[cols_u, norm_bits, 1, 0, 1, 1, 1],
                            [blk1024_u, tok_u, 1],
                        )?;
                        dev.submit_compute(
                            p_ms_q8,
                            &[in_buf, gate_buf, sign_buf, fused_q8_0_buf, mid_fused_buf],
                            &[cols_u, norm_bits, 1, 1],
                            [blk1024_u, tok_u, 1],
                        )?;

                        let (mut ref8, mut fused8) =
                            (vec![0_u8; q8_0_bytes], vec![0_u8; q8_0_bytes]);
                        dev.read_buffer_bytes(ref_q8_0_buf, &mut ref8)?;
                        dev.read_buffer_bytes(fused_q8_0_buf, &mut fused8)?;
                        assert_quant_blocks_close(
                            &ref8,
                            &fused8,
                            Q8_0_WORDS_PER_BLOCK * 4,
                            &format!(
                                "mul_sigmoid_hadamard1024 Q8_0 pinned={pinned} native={native_scale}"
                            ),
                        );
                    }
                }
            }
        }
        Ok(())
    }

    fn assert_quant_blocks_close(expected: &[u8], actual: &[u8], stride: usize, label: &str) {
        assert_eq!(expected.len(), actual.len(), "{label}: length mismatch");
        for (blk_idx, (eb, ab)) in expected
            .chunks_exact(stride)
            .zip(actual.chunks_exact(stride))
            .enumerate()
        {
            let e_scale = f32::from_le_bytes([eb[0], eb[1], eb[2], eb[3]]);
            let a_scale = f32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]);
            assert!(
                (e_scale - a_scale).abs() <= 1e-5,
                "{label} blk={blk_idx}: scale mismatch e={e_scale} a={a_scale}"
            );
            for (byte_idx, (&ev, &av)) in eb[16..].iter().zip(&ab[16..]).enumerate() {
                let diff = (i16::from(ev.cast_signed()) - i16::from(av.cast_signed())).abs();
                assert!(
                    diff <= 1,
                    "{label} blk={blk_idx} byte={byte_idx}: i8 diff={diff} (e={} a={})",
                    ev.cast_signed(),
                    av.cast_signed()
                );
            }
        }
    }

    #[test]
    fn indirect_decode_grid_preserves_splits_and_checks_each_upload() -> Result<(), Error> {
        let mut limits = crate::VulkanComputeLimits {
            max_compute_shared_memory_size: 16_384,
            max_compute_work_group_count: [32, 4, 2],
            max_compute_work_group_invocations: 512,
            max_compute_work_group_size: [256, 2, 1],
            max_storage_buffer_range: 1 << 30,
            max_push_constants_size: 128,
        };
        let mut geometry = bonsai_27b_test_geometry();
        for pos in 0..4096_u32 {
            let total = pos + 1;
            let expected = if total < 64 {
                1
            } else {
                total.div_ceil(64).clamp(2, 32)
            };
            assert_eq!(
                decode_parameters(usize::try_from(pos).unwrap_or(0), Some(&geometry), &limits)?,
                [pos, total, pos, expected, 4, 2]
            );
        }
        assert_eq!(
            decode_parameters(128, None, &limits)?,
            [128, 129, 128, 1, 1, 1]
        );
        assert!(decode_parameters(usize::MAX, Some(&geometry), &limits).is_err());
        limits.max_compute_work_group_count = [2, 4, 2];
        assert!(decode_parameters(127, Some(&geometry), &limits).is_ok());
        assert!(decode_parameters(128, Some(&geometry), &limits).is_err());
        limits.max_compute_work_group_count = [32, 4, 1];
        assert!(decode_parameters(128, Some(&geometry), &limits).is_err());
        geometry.head = 130;
        assert_eq!(
            decode_parameters(128, Some(&geometry), &limits)?,
            [128, 129, 128, 3, 4, 1]
        );
        limits.max_compute_work_group_count[1] = 3;
        assert!(decode_parameters(128, Some(&geometry), &limits).is_err());
        Ok(())
    }

    #[test]
    fn compact_decode_program_reuses_exact_key_and_bounds_replacements() {
        let plain = DecodeCbCacheKey {
            has_active_lora: false,
            has_active_residual: false,
            attention: DecodeAttention::Direct,
            output_mode: LogitOutputMode::Logits,
            staged_bank: None,
            tile_tokens: 1,
        };
        let program = |generation| CachedDecodeProgram {
            generation,
            layer_chunks: Vec::new(),
        };
        let mut programs = HashMap::from([(plain, program(0))]);
        let first = DecodeCbCacheKey {
            output_mode: LogitOutputMode::TopK(21),
            ..plain
        };
        assert!(take_superseded_compact_program(&mut programs, first).is_none());
        programs.insert(first, program(1));
        assert!(take_superseded_compact_program(&mut programs, first).is_none());
        assert!(take_superseded_compact_program(&mut programs, plain).is_none());
        assert_eq!(programs[&first].generation, 1);

        let cutoff = DecodeCbCacheKey {
            output_mode: LogitOutputMode::TopK(3),
            ..first
        };
        let split = DecodeCbCacheKey {
            attention: DecodeAttention::SplitK,
            ..cutoff
        };
        let lora = DecodeCbCacheKey {
            has_active_lora: true,
            ..split
        };
        let residual = DecodeCbCacheKey {
            has_active_residual: true,
            ..lora
        };
        for key in [cutoff, split, lora, residual, first] {
            assert!(take_superseded_compact_program(&mut programs, key).is_some());
            assert_eq!(programs.len(), 1);
            assert_eq!(programs[&plain].generation, 0);
            assert!(programs.insert(key, program(2)).is_none());
        }
    }

    #[test]
    fn dual_wave_h1024_capability_bounds_decode_cb_cache_key_and_pool_contracts()
    -> Result<(), Error> {
        let p_both = VulkanLayerPipelines::prepare(true, true, ShaderExperiments::default())?;
        let by_tag: BTreeMap<&[u8], &PreparedShaderSpec> =
            p_both.modules.iter().map(|m| (m.tag, m)).collect();
        for (tag_256, tag_512) in [
            (
                b"add_rms_norm_hadamard1024_q8k_pinned".as_slice(),
                b"add_rms_norm_hadamard1024_512_q8k_pinned".as_slice(),
            ),
            (
                b"add_rms_norm_hadamard1024_q8k_unpinned".as_slice(),
                b"add_rms_norm_hadamard1024_512_q8k_unpinned".as_slice(),
            ),
            (
                b"add_rms_norm_hadamard1024_q8_0_source".as_slice(),
                b"add_rms_norm_hadamard1024_512_q8_0_source".as_slice(),
            ),
            (
                b"add_rms_norm_hadamard1024_q8_0_pinned".as_slice(),
                b"add_rms_norm_hadamard1024_512_q8_0_pinned".as_slice(),
            ),
            (
                b"add_rms_norm_hadamard1024_q8_0_pinned_native".as_slice(),
                b"add_rms_norm_hadamard1024_512_q8_0_pinned_native".as_slice(),
            ),
        ] {
            let s256 = by_tag
                .get(tag_256)
                .ok_or_else(|| Error::InvalidInput("missing 256-thread h1024 spec".to_owned()))?;
            let s512 = by_tag
                .get(tag_512)
                .ok_or_else(|| Error::InvalidInput("missing 512-thread h1024 spec".to_owned()))?;
            assert_eq!(spirv::extract_local_size(&s256.words)?, [256, 1, 1]);
            assert_eq!(spirv::extract_local_size(&s512.words)?, [256, 2, 1]);
            assert_ne!(s256.digest, s512.digest);
        }

        let direct_decode = by_tag
            .get(b"attn_flash_gqa6_decode_uvec4_f16kv".as_slice())
            .ok_or_else(|| Error::InvalidInput("missing direct uvec4 decode spec".to_owned()))?;
        assert_eq!(direct_decode.num_buffers, 5);
        assert_eq!(direct_decode.push_u32s, 10);
        assert_eq!(spirv::extract_local_size(&direct_decode.words)?, [64, 1, 1]);
        let combine = by_tag[b"attn_flash_decode_combine".as_slice()];
        assert_eq!((combine.num_buffers, combine.push_u32s), (3, 3));
        assert_eq!(
            combine.words,
            spirv::attn_flash_decode_combine_with_params_f32()
        );

        let limits = crate::VulkanComputeLimits {
            max_compute_shared_memory_size: 8_224,
            max_compute_work_group_count: [65_535, 65_535, 65_535],
            max_compute_work_group_invocations: 512,
            max_compute_work_group_size: [256, 2, 1],
            max_storage_buffer_range: 1 << 30,
            max_push_constants_size: 128,
        };
        assert!(supports_512_add_rms_norm_hadamard1024_limits(&limits, true));
        assert!(!supports_512_add_rms_norm_hadamard1024_limits(
            &limits, false
        ));
        let mut smem_10k = limits;
        smem_10k.max_compute_shared_memory_size = 10_240;
        assert!(supports_512_add_rms_norm_hadamard1024_limits(
            &smem_10k, false
        ));
        let mut wg_y1 = limits;
        wg_y1.max_compute_work_group_size[1] = 1;
        assert!(!supports_512_add_rms_norm_hadamard1024_limits(&wg_y1, true));

        let k_direct = DecodeCbCacheKey {
            has_active_lora: false,
            has_active_residual: false,
            attention: DecodeAttention::Direct,
            output_mode: LogitOutputMode::Logits,
            staged_bank: None,
            tile_tokens: 1,
        };
        let k_split2 = DecodeCbCacheKey {
            has_active_lora: false,
            has_active_residual: false,
            attention: DecodeAttention::SplitK,
            output_mode: LogitOutputMode::Logits,
            staged_bank: None,
            tile_tokens: 1,
        };
        let k_lora = DecodeCbCacheKey {
            has_active_lora: true,
            has_active_residual: false,
            attention: DecodeAttention::Direct,
            output_mode: LogitOutputMode::Logits,
            staged_bank: None,
            tile_tokens: 1,
        };
        assert_ne!(k_direct, k_split2);
        assert_ne!(k_direct, k_lora);

        let policy = TdrChunkPolicy::default();
        assert!(policy.max_stages_per_submit <= MAX_DESCRIPTOR_SETS_PER_SUBMIT);
        assert!(policy.max_stages_per_submit * 6 <= crate::device::MAX_DESCRIPTORS_PER_SUBMIT);
        Ok(())
    }

    #[test]
    fn snapdragon_gpu_mcr_and_coopmat_policy() {
        assert_eq!(select_verify_mcr_lpr_log2(1_024), 2);
        assert_eq!(select_verify_mcr_lpr_log2(4_096), 2);
        assert_eq!(select_verify_mcr_lpr_log2(8_192), 1);
        assert_eq!(select_verify_mcr_lpr_log2(16_384), 1);
        assert_eq!(select_verify_mcr_lpr_log2(32_768), 0);

        let limits = crate::VulkanComputeLimits {
            max_compute_shared_memory_size: 8_224,
            max_compute_work_group_count: [65_535, 65_535, 65_535],
            max_compute_work_group_invocations: 512,
            max_compute_work_group_size: [256, 2, 1],
            max_storage_buffer_range: 1 << 30,
            max_push_constants_size: 128,
        };
        let cm_caps = VulkanDeviceCapabilities {
            device_name: "Qualcomm(R) Adreno(TM) X2-90 GPU".to_owned(),
            family: crate::AdrenoFamily::X2,
            vendor_id: 0x5143,
            device_id: 1,
            driver_version: 1,
            api_version: ash::vk::API_VERSION_1_3,
            subgroup_size: 64,
            wave64_subgroup_shuffle: true,
            shader_float16: true,
            shader_integer_dot_product: true,
            integer_dot_4x8_packed_signed_accelerated: true,
            cooperative_matrix_shapes: vec![crate::CoopMatShape {
                m_size: 16,
                n_size: 16,
                k_size: 16,
                a_type: "f16".to_owned(),
                b_type: "f16".to_owned(),
                c_type: "f32".to_owned(),
                result_type: "f32".to_owned(),
                scope: 3,
                saturating_accumulation: false,
            }],
            qcom_cooperative_matrix_conversion: false,
            compute_limits: limits,
            memory_heaps: Vec::new(),
            identity_sha256: String::new(),
        };
        assert!(can_use_coopmat_prefill(&cm_caps, 16, 128, 256).is_some());
        assert!(can_use_coopmat_prefill(&cm_caps, 8, 128, 256).is_none());
        assert!(can_use_coopmat_prefill(&cm_caps, 16, 128, 192).is_none());
    }

    fn test_coopmat_capabilities() -> VulkanDeviceCapabilities {
        VulkanDeviceCapabilities {
            device_name: "Qualcomm(R) Adreno(TM) X2-90 GPU".to_owned(),
            family: crate::AdrenoFamily::X2,
            vendor_id: 0x5143,
            device_id: 1,
            driver_version: 1,
            api_version: ash::vk::API_VERSION_1_3,
            subgroup_size: 64,
            wave64_subgroup_shuffle: true,
            shader_float16: true,
            shader_integer_dot_product: true,
            integer_dot_4x8_packed_signed_accelerated: true,
            cooperative_matrix_shapes: vec![crate::CoopMatShape {
                m_size: 16,
                n_size: 16,
                k_size: 16,
                a_type: "f16".to_owned(),
                b_type: "f16".to_owned(),
                c_type: "f32".to_owned(),
                result_type: "f32".to_owned(),
                scope: 3,
                saturating_accumulation: false,
            }],
            qcom_cooperative_matrix_conversion: false,
            compute_limits: crate::VulkanComputeLimits {
                max_compute_shared_memory_size: 32_768,
                max_compute_work_group_count: [65_535, 65_535, 65_535],
                max_compute_work_group_invocations: 1024,
                max_compute_work_group_size: [256, 4, 1],
                max_storage_buffer_range: 1 << 30,
                max_push_constants_size: 128,
            },
            memory_heaps: Vec::new(),
            identity_sha256: String::new(),
        }
    }

    const fn test_coopmat_pipelines() -> CoopMatPipelines {
        CoopMatPipelines {
            pack_b_f16: PipelineId::from_test_index(90),
            pq2_q8k_gemm: PipelineId::from_test_index(91),
            ptq1_q8_0_gemm: PipelineId::from_test_index(92),
            m_tile: 16,
            n_tile: 16,
            k_tile: 16,
        }
    }

    const fn test_graph_geometry() -> GraphGeometry {
        GraphGeometry {
            embedding: 512,
            feed_forward: 1024,
            vocabulary: 4096,
            heads: 16,
            kv_heads: 4,
            head: 64,
            rope: 64,
            rope_sections: [8, 8, 8, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head: 64,
            ssm_keys: 4,
            ssm_values: 8,
            convolution: 4,
            context_limit: 2048,
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies PQ2, PTQ1, and mixed CoopMat prefill dispatch share pack_b and gate identity."
    )]
    fn coopmat_prefill_dispatch_shares_pack_b_and_gates_identity() -> Result<(), Error> {
        let caps = test_coopmat_capabilities();
        let cm = test_coopmat_pipelines();
        let make_w = |buf_id, encoding| GpuMatrixWeight {
            span: BufferSpan::whole(BufferId(buf_id)),
            encoding,
            cols: 256,
            rows: 128,
            rotated: true,
            grouped_ssm: false,
            multi_rank: None,
        };
        let qkv_group = [
            (make_w(1, WeightEncoding::Pq2Q8k), BufferId(20)),
            (make_w(2, WeightEncoding::Pq2Q8k), BufferId(21)),
            (make_w(3, WeightEncoding::Pq2Q8k), BufferId(22)),
        ];
        let mixed_group = [
            (make_w(1, WeightEncoding::Pq2Q8k), BufferId(20)),
            (make_w(2, WeightEncoding::F32), BufferId(21)),
        ];
        assert!(
            coopmat_prefill_dispatch_plan(
                &caps,
                false,
                Some(cm),
                Some(BufferId(12)),
                &qkv_group,
                32
            )
            .is_none()
        );
        assert!(
            coopmat_prefill_dispatch_plan(&caps, true, Some(cm), Some(BufferId(12)), &qkv_group, 8)
                .is_none()
        );
        assert!(
            coopmat_prefill_dispatch_plan(
                &caps,
                true,
                Some(cm),
                Some(BufferId(12)),
                &mixed_group,
                32
            )
            .is_none()
        );
        assert!(
            coopmat_prefill_dispatch_plan(
                &caps,
                true,
                Some(cm),
                Some(BufferId(12)),
                &qkv_group,
                32
            )
            .is_some()
        );

        let mut batch = CommandBatchRecorder::new();
        let mut sync = ProjectionGroupSync::default();
        record_coopmat_subgroup_into_batch(
            &mut batch,
            &caps.compute_limits,
            cm,
            BufferId(12),
            BufferId(11),
            BufferId(10),
            256,
            &qkv_group,
            32,
            &mut sync,
        )?;
        assert!(sync.src_barrier_emitted && sync.used_b_f16);
        let stages = batch.stages();
        assert_eq!(stages.len(), 4);
        assert_eq!(
            (stages[0].pipeline, stages[0].barrier_before),
            (cm.pack_b_f16, true)
        );
        assert_eq!(stages[0].workgroups, [(256 * 32) / 64, 1, 1]);
        assert_eq!(
            (stages[1].pipeline, stages[1].barrier_before),
            (cm.pq2_q8k_gemm, true)
        );
        assert_eq!(stages[1].workgroups, [128 / 16, 32 / 16, 1]);
        assert_eq!(
            (stages[2].pipeline, stages[2].barrier_before),
            (cm.pq2_q8k_gemm, false)
        );
        assert_eq!(
            (stages[3].pipeline, stages[3].barrier_before),
            (cm.pq2_q8k_gemm, false)
        );

        let ptq1_and_pq2 = [
            (make_w(1, WeightEncoding::Ptq1Q8_0), BufferId(20)),
            (make_w(2, WeightEncoding::Pq2Q8k), BufferId(21)),
        ];
        assert!(
            coopmat_prefill_dispatch_plan(
                &caps,
                true,
                Some(cm),
                Some(BufferId(12)),
                &ptq1_and_pq2,
                32
            )
            .is_some()
        );
        let mut ptq1_batch = CommandBatchRecorder::new();
        let mut ptq1_sync = ProjectionGroupSync::default();
        record_coopmat_subgroup_into_batch(
            &mut ptq1_batch,
            &caps.compute_limits,
            cm,
            BufferId(12),
            BufferId(11),
            BufferId(10),
            256,
            &ptq1_and_pq2,
            32,
            &mut ptq1_sync,
        )?;
        let ptq1_stages = ptq1_batch.stages();
        assert_eq!(ptq1_stages.len(), 3);
        assert_eq!(
            (ptq1_stages[0].pipeline, ptq1_stages[0].barrier_before),
            (cm.pack_b_f16, true)
        );
        assert_eq!(
            (ptq1_stages[1].pipeline, ptq1_stages[1].barrier_before),
            (cm.ptq1_q8_0_gemm, true)
        );
        assert_eq!(
            (ptq1_stages[2].pipeline, ptq1_stages[2].barrier_before),
            (cm.pq2_q8k_gemm, false)
        );
        Ok(())
    }

    #[test]
    fn coopmat_prefill_config_provenance_and_scratch_sizing() -> Result<(), Error> {
        let default_cfg = VulkanBatchedConfig::default();
        assert!(default_cfg.use_coopmat_prefill);

        let digest_for = |cfg: &VulkanBatchedConfig| -> Result<String, Error> {
            let mut hasher = Hasher::new().map_err(|err| Error::InvalidInput(err.to_string()))?;
            hash_config_opt_in_provenance(&mut hasher, cfg)?;
            let digest = hasher
                .finish()
                .map_err(|err| Error::InvalidInput(err.to_string()))?;
            Ok(const_hex::encode(digest))
        };
        let no_coopmat_cfg = VulkanBatchedConfig {
            use_coopmat_prefill: false,
            ..VulkanBatchedConfig::default()
        };
        assert_eq!(
            digest_for(&default_cfg)?,
            digest_for(&VulkanBatchedConfig::default())?
        );
        assert_ne!(digest_for(&default_cfg)?, digest_for(&no_coopmat_cfg)?);

        let geometry = test_graph_geometry();
        let (_, no_b_f16) = plan_tile_scratch_with_coopmat(
            &geometry,
            8,
            32,
            64 * 1024 * 1024,
            u32::MAX,
            [65_535; 3],
            true,
            None,
        )?;
        let (_, small_tile) = plan_tile_scratch_with_coopmat(
            &geometry,
            8,
            8,
            64 * 1024 * 1024,
            u32::MAX,
            [65_535; 3],
            true,
            Some([16, 16]),
        )?;
        let (_, some_b_f16) = plan_tile_scratch_with_coopmat(
            &geometry,
            8,
            32,
            64 * 1024 * 1024,
            u32::MAX,
            [65_535; 3],
            true,
            Some([16, 16]),
        )?;
        assert!(no_b_f16.is_none() && small_tile.is_none());
        assert_eq!(some_b_f16, Some(1024 * 32 * 2));
        Ok(())
    }

    #[test]
    fn fused_ffn_gate_up_swiglu_tiles_8_16_32_tokens_and_validates_spirv() -> Result<(), Error> {
        let mut limits = test_coopmat_capabilities().compute_limits;
        let make_ffn = |encoding| GpuMatrixWeight {
            span: BufferSpan::whole(BufferId(1)),
            encoding,
            cols: 256,
            rows: 512,
            rotated: true,
            grouped_ssm: false,
            multi_rank: None,
        };
        for encoding in [
            WeightEncoding::Pq2Q8k,
            WeightEncoding::Pq2Q8_0,
            WeightEncoding::Ptq1Q8_0,
        ] {
            let gate = make_ffn(encoding);
            let up = make_ffn(encoding);
            for (tokens, expected_y) in [(1, 1), (4, 1), (8, 2)] {
                assert_eq!(
                    fused_ffn_gate_up_swiglu_grid_limits(&limits, gate, up, tokens, false),
                    Some([512 / 64, expected_y, 1])
                );
            }
            for tokens in [9, 16, 32, 33] {
                assert!(
                    fused_ffn_gate_up_swiglu_grid_limits(&limits, gate, up, tokens, false)
                        .is_none(),
                    "tokens={tokens} must route to LDS-tiled GEMMs + fused swiglu_hadamard1024"
                );
            }
            assert!(fused_ffn_gate_up_swiglu_grid_limits(&limits, gate, up, 8, true).is_none());
        }

        let pq2_gate = make_ffn(WeightEncoding::Pq2Q8k);
        let pq2_up = make_ffn(WeightEncoding::Pq2Q8k);
        limits.max_compute_work_group_count[1] = 1;
        assert_eq!(
            fused_ffn_gate_up_swiglu_grid_limits(&limits, pq2_gate, pq2_up, 4, false),
            Some([8, 1, 1])
        );
        assert!(
            fused_ffn_gate_up_swiglu_grid_limits(&limits, pq2_gate, pq2_up, 8, false).is_none()
        );
        assert!(
            fused_ffn_gate_up_swiglu_grid_limits(&limits, pq2_gate, pq2_up, 16, false).is_none()
        );
        assert!(
            fused_ffn_gate_up_swiglu_grid_limits(&limits, pq2_gate, pq2_up, 32, false).is_none()
        );

        for use_sdot in [false, true] {
            for &pinned in &[false, true] {
                for words in [
                    spirv::pq2_q8k_gate_up_swiglu_4tok_coalesced(use_sdot, pinned, pinned),
                    spirv::pq2_q8_0_gate_up_swiglu_4tok_coalesced(use_sdot, pinned),
                    spirv::ptq1_q8_0_gate_up_swiglu_4tok_coalesced(use_sdot, pinned, pinned),
                ] {
                    spirv::validate_spirv_module(&words, Some(use_sdot))?;
                    assert_eq!(spirv::extract_local_size(&words)?, [64, 1, 1]);
                }
            }
        }
        Ok(())
    }

    const fn test_lora_dispatch_pipelines() -> LoraDispatchPipelines {
        LoraDispatchPipelines {
            f32_matvec: PipelineId::from_test_index(20),
            f32_matvec_vec4: PipelineId::from_test_index(21),
            f32_gemm_batched: PipelineId::from_test_index(22),
            f32_gemm_batched_vec4: PipelineId::from_test_index(23),
            f32_gemm_32tok_vec4: PipelineId::from_test_index(24),
            f16_matvec: PipelineId::from_test_index(25),
            f16_gemm_batched: PipelineId::from_test_index(26),
            lora_b_accum: PipelineId::from_test_index(27),
            lora_b_accum_batched: PipelineId::from_test_index(28),
            lora_b_accum_f16: PipelineId::from_test_index(29),
            lora_b_accum_batched_f16: PipelineId::from_test_index(30),
            supports_32tok_gemm: true,
        }
    }

    #[test]
    fn sibling_projection_and_lora_barriers_overlap_disjoint_outputs() -> Result<(), Error> {
        let caps = test_coopmat_capabilities();
        let cm = test_coopmat_pipelines();
        let lora_pipes = test_lora_dispatch_pipelines();
        let make_target = |w_id, out_id, is_f16| {
            (
                GpuMatrixWeight {
                    span: BufferSpan::whole(BufferId(w_id)),
                    encoding: WeightEncoding::Pq2Q8k,
                    cols: 256,
                    rows: 128,
                    rotated: true,
                    grouped_ssm: false,
                    multi_rank: Some(GpuLoraFactor {
                        a_span: BufferSpan::whole(BufferId(w_id + 50)),
                        b_span: BufferSpan::whole(BufferId(w_id + 60)),
                        in_features: 256,
                        out_features: 128,
                        rank: 8,
                        scaling: 2.0,
                        is_f16,
                    }),
                },
                BufferId(out_id),
            )
        };

        let targets = [
            make_target(1, 30, false),
            make_target(2, 31, true),
            make_target(3, 32, true),
        ];
        let mut batch = CommandBatchRecorder::new();
        let mut sync = ProjectionGroupSync::default();
        record_coopmat_subgroup_into_batch(
            &mut batch,
            &caps.compute_limits,
            cm,
            BufferId(12),
            BufferId(11),
            BufferId(10),
            256,
            &targets,
            16,
            &mut sync,
        )?;
        let rank_bufs = [BufferId(40), BufferId(41), BufferId(42), BufferId(43)];
        record_projection_group_adapters_to_batch(
            &mut batch,
            &caps.compute_limits,
            lora_pipes,
            BufferId(10),
            rank_bufs,
            &targets,
            1.0,
            16,
        )?;
        let barrier_flags: Vec<bool> = batch.stages().iter().map(|s| s.barrier_before).collect();
        assert_eq!(
            barrier_flags,
            [
                true, true, false, false, false, false, false, true, false, false
            ]
        );

        let five_targets = [
            make_target(1, 30, false),
            make_target(2, 31, false),
            make_target(3, 32, false),
            make_target(4, 33, false),
            make_target(5, 34, true),
        ];
        let mut chunked_batch = CommandBatchRecorder::new();
        record_projection_group_adapters_to_batch(
            &mut chunked_batch,
            &caps.compute_limits,
            lora_pipes,
            BufferId(10),
            rank_bufs,
            &five_targets,
            1.0,
            16,
        )?;
        let chunked_flags: Vec<bool> = chunked_batch
            .stages()
            .iter()
            .map(|s| s.barrier_before)
            .collect();
        assert_eq!(
            chunked_flags,
            [
                false, false, false, false, true, false, false, false, true, true
            ]
        );
        Ok(())
    }

    #[test]
    fn decode_cb_cache_key_supports_staged_banks_and_invalidates_cleanly() -> Result<(), Error> {
        let key_for = |drain, attn, bank, taper, lora| {
            resolve_decode_cb_cache_key(
                attn,
                drain,
                bank,
                taper,
                lora,
                false,
                LogitOutputMode::Logits,
                1,
            )
        };
        assert!(key_for(false, Some(DecodeAttention::Direct), Some(0), false, false).is_none());
        assert!(key_for(true, None, Some(0), false, false).is_none());
        assert!(key_for(true, Some(DecodeAttention::Direct), Some(0), true, false).is_none());

        let k_unstaged = key_for(true, Some(DecodeAttention::SplitK), None, false, false)
            .ok_or_else(|| Error::InvalidInput("missing unstaged key".to_owned()))?;
        let k_bank0 = key_for(true, Some(DecodeAttention::SplitK), Some(0), false, false)
            .ok_or_else(|| Error::InvalidInput("missing bank0 key".to_owned()))?;
        let k_bank1 = key_for(true, Some(DecodeAttention::SplitK), Some(1), false, false)
            .ok_or_else(|| Error::InvalidInput("missing bank1 key".to_owned()))?;
        let k_bank0_lora = key_for(true, Some(DecodeAttention::SplitK), Some(0), false, true)
            .ok_or_else(|| Error::InvalidInput("missing bank0 lora key".to_owned()))?;
        assert_ne!(k_unstaged, k_bank0);
        assert_ne!(k_bank0, k_bank1);
        assert_ne!(k_bank0, k_bank0_lora);

        let prog = |generation| CachedDecodeProgram {
            generation,
            layer_chunks: Vec::new(),
        };
        let mut cache = HashMap::from([(k_bank0, prog(3)), (k_bank1, prog(3))]);
        assert_eq!(cache.get(&k_bank0).map(|p| p.generation), Some(3));
        assert_eq!(cache.get(&k_bank1).map(|p| p.generation), Some(3));

        if cache.get(&k_bank0).is_some_and(|p| p.generation != 4) {
            cache.clear();
        }
        assert!(cache.is_empty());

        let topk_bank0 = DecodeCbCacheKey {
            output_mode: LogitOutputMode::TopK(5),
            ..k_bank0
        };
        let topk_bank1 = DecodeCbCacheKey {
            output_mode: LogitOutputMode::TopK(5),
            ..k_bank1
        };
        cache.insert(topk_bank0, prog(4));
        assert!(take_superseded_compact_program(&mut cache, topk_bank1).is_some());
        assert!(cache.is_empty());
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies multi-token verify CB cache keys across t_len=1..=9, AllLogits, and invalidation."
    )]
    fn decode_cb_cache_key_supports_multi_token_verify_and_all_logits() -> Result<(), Error> {
        assert!(
            resolve_decode_cb_cache_key(
                Some(DecodeAttention::None),
                true,
                None,
                false,
                false,
                false,
                LogitOutputMode::AllLogits,
                0,
            )
            .is_none()
        );
        assert!(
            resolve_decode_cb_cache_key(
                Some(DecodeAttention::None),
                true,
                None,
                false,
                false,
                false,
                LogitOutputMode::AllLogits,
                10,
            )
            .is_none()
        );

        let mut seen = Vec::with_capacity(9);
        for t_len in 1_usize..=MAX_DECODE_CB_CACHE_TOKENS {
            let key = resolve_decode_cb_cache_key(
                Some(DecodeAttention::None),
                true,
                None,
                false,
                false,
                false,
                LogitOutputMode::AllLogits,
                t_len,
            )
            .ok_or_else(|| Error::InvalidInput(format!("missing key for t_len={t_len}")))?;
            assert_eq!(usize::from(key.tile_tokens), t_len);
            assert_eq!(key.output_mode, LogitOutputMode::AllLogits);
            let single_key = resolve_decode_cb_cache_key(
                Some(DecodeAttention::None),
                true,
                None,
                false,
                false,
                false,
                LogitOutputMode::Logits,
                t_len,
            )
            .ok_or_else(|| Error::InvalidInput(format!("missing logits key for t_len={t_len}")))?;
            assert_ne!(key, single_key);
            assert!(!seen.contains(&key));
            seen.push(key);
        }

        // Taper window, active LoRA/residual differences, and undrained tiles invalidate/separate cleanly.
        let base = seen[3];
        assert!(
            resolve_decode_cb_cache_key(
                Some(DecodeAttention::None),
                true,
                None,
                true,
                false,
                false,
                LogitOutputMode::AllLogits,
                4,
            )
            .is_none()
        );
        assert!(
            resolve_decode_cb_cache_key(
                Some(DecodeAttention::None),
                false,
                None,
                false,
                false,
                false,
                LogitOutputMode::AllLogits,
                4,
            )
            .is_none()
        );
        let with_lora = resolve_decode_cb_cache_key(
            Some(DecodeAttention::None),
            true,
            None,
            false,
            true,
            false,
            LogitOutputMode::AllLogits,
            4,
        )
        .ok_or_else(|| Error::InvalidInput("missing lora verify key".to_owned()))?;
        let with_residual = resolve_decode_cb_cache_key(
            Some(DecodeAttention::None),
            true,
            None,
            false,
            false,
            true,
            LogitOutputMode::AllLogits,
            4,
        )
        .ok_or_else(|| Error::InvalidInput("missing residual verify key".to_owned()))?;
        assert_ne!(base, with_lora);
        assert_ne!(base, with_residual);
        Ok(())
    }
}
