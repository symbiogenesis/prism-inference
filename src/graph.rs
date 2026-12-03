//! Bounded Qwen3.5 text decoder with full attention and Gated Delta Net.
//!
//! The operation ordering follows Prism's `src/models/qwen35.cpp`. KV values
//! default to IEEE binary16 bits; explicit rotated profiles use packed 3/4-bit
//! records. Convolution and recurrent state remain binary32. This correctness
//! path does not establish device parity or approximation quality.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::Arc;

use bonsai_gguf::{Metadata, MetadataArray, MetadataValue, MetadataValueRef};
use bonsai_ternary::half_to_float;

use crate::kernels::pinned_activations::{silu_in_place, swiglu_in_place};
use crate::kernels::{
    MatvecBackend, MatvecDiagnostics, MatvecScratch, MatvecStatistics, RmsNormWeights,
    RowParallelism, add_rms_norm_into, add_rms_norm_pinned_into, add_scaled_slice_in_place,
    add_slice_in_place_all_finite, append_half_bits, f16_dot, float_dot, is_finite_slice,
    l2_norm_in_place, mul_sigmoid_in_place, mul_slice_in_place, mul_slice_into, rms_norm_into,
    rms_norm_pinned_into, round_f16_slice, row, row_into, scale_slice_into, silu,
    softmax_round_f16,
};
use crate::model::lora::{
    MultiRankAdapter, ResidualProjection, ResidualProjectionConfig, ResidualProjectionSite,
    ResidualSteeringBundle, Scratch as AdapterScratch,
};
use crate::model::{Model, Tensor};
use crate::{Decoder, Result, invalid};

mod swift_state;
#[cfg(feature = "cli")]
pub(crate) const SWIFT_RSQ4_FULL_STATE_BYTES: usize = swift_state::SWIFT_RSQ4_FULL_STATE_BYTES;
#[doc(hidden)]
pub mod swift_state_control {
    //! Release-bundle control exports for the extended Swift state scope.

    use super::swift_state;
    use super::{KvCachePolicy, Metadata};
    use crate::Result;

    /// Maximum context length for the extended Swift K4/V4 state scope.
    pub const CONTEXT_TOKENS: usize = swift_state::CONTEXT_TOKENS;
    /// Packed KV cache bytes per token across all 16 full-attention layers.
    pub const SWIFT_KV_TOKEN_BYTES: usize = swift_state::KV_TOKEN_BYTES;
    /// Total F32 recurrent and convolution state bytes across all 48 linear layers.
    pub const SWIFT_RECURRENT_BYTES: usize = swift_state::RECURRENT_BYTES;
    /// Complete live/checkpoint byte allowance for full-context Swift K4/V4.
    pub const SWIFT_RSQ4_FULL_STATE_BYTES: usize = swift_state::SWIFT_RSQ4_FULL_STATE_BYTES;

    /// Compute the geometry-checked Swift live-state payload ceiling in bytes.
    ///
    /// # Errors
    /// Rejects unrecognized identities, unsupported caches, out-of-range context lengths,
    /// MTP layers, or mismatched Qwen35 geometry/recurrence metadata.
    pub fn ceiling(
        identity: &str,
        metadata: &Metadata,
        context_tokens: usize,
        cache: KvCachePolicy,
    ) -> Result<usize> {
        swift_state::ceiling(identity, metadata, context_tokens, cache)
    }
}
mod projection;
pub use projection::{ProjectedCheckpoint, ProjectedQwen35};
mod prefill;
pub use prefill::TiledPrefillStatistics;
#[cfg(test)]
#[path = "graph/attention_preparation_tests.rs"]
mod attention_preparation_tests;
#[cfg(test)]
#[path = "graph/attention_scratch_tests.rs"]
mod attention_scratch_tests;
mod attention_six;
mod quantized_kv;
pub use quantized_kv::KvCachePolicy;
mod ffn_preparation;
mod fusion;
pub use fusion::{FusionCount, FusionStatistics};
#[cfg(test)]
#[path = "graph/fusion_tests.rs"]
mod fusion_tests;
#[cfg(test)]
#[path = "graph/rms_weight_scope_tests.rs"]
mod rms_weight_scope_tests;
#[cfg(all(test, feature = "parallel-rows"))]
#[path = "graph/sibling_projection_tests.rs"]
mod sibling_projection_tests;
mod timing;
pub mod weight_patch;
pub use timing::{LayerTimings, MAX_TIMED_LAYERS, OperationTiming, TokenTimings};

/// Maximum generic live KV/recurrent element payload, also the default budget.
///
/// This excludes model storage, scratch, checkpoints, page-table/Arc metadata
/// and allocator overhead. The verified Swift session has a separate,
/// geometry-derived aggregate K4/V4 scope; generic constructors retain this cap.
pub const MAX_STATE_BYTES: usize = 4 * 1024 * 1024 * 1024;
/// Graph identity suffix for the generic source-order Qwen35 text decoder.
///
/// This identifies numerical/state layout, without portable checkpoint support
/// or model/device qualification. Complete decoder identities also include the
/// verified model SHA-256.
pub const QWEN35_GRAPH_CONTRACT: &str = "qwen35-text-v1:nonflash-f16:kv-f16:gdn-f32";
/// Graph identity suffix selected only for the exact pinned Swift representations.
///
/// This includes the pinned ARM64 arithmetic ordering. It does not qualify
/// other model artifacts or promise portable state or target-device parity.
pub const SWIFT_GRAPH_CONTRACT: &str =
    "qwen35-text-v1:nonflash-f16:kv-f16:gdn-f32:prism-arm64-fused-v1";
const MAX_WIDTH: usize = 1 << 20;

#[derive(Clone, Copy)]
enum Arithmetic {
    Source,
    PinnedSwift,
}

impl Arithmetic {
    fn normalize(
        self,
        input: &[f32],
        weight: &[f32],
        epsilon: f32,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        match self {
            Self::Source => rms_norm_into(input, weight, epsilon, output),
            Self::PinnedSwift => rms_norm_pinned_into(input, weight, epsilon, output),
        }
    }

    fn add_normalize(
        self,
        values: &mut [f32],
        delta: &[f32],
        weight: &[f32],
        epsilon: f32,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        match self {
            Self::Source => add_rms_norm_into(values, delta, weight, epsilon, output),
            Self::PinnedSwift => add_rms_norm_pinned_into(values, delta, weight, epsilon, output),
        }
    }

    fn silu(self, values: &mut [f32]) {
        match self {
            Self::Source => values.iter_mut().for_each(|value| *value = silu(*value)),
            Self::PinnedSwift => silu_in_place(values),
        }
    }

    fn swiglu_in_place(self, gate: &[f32], up: &mut [f32]) -> Result<()> {
        match self {
            Self::Source => {
                for (up, &gate) in up.iter_mut().zip(gate) {
                    *up *= silu(gate);
                }
                Ok(())
            }
            Self::PinnedSwift => swiglu_in_place(gate, up),
        }
    }

    fn swiglu_in_place_with_parallelism(
        self,
        gate: &[f32],
        up: &mut [f32],
        parallelism: &RowParallelism,
    ) -> Result<()> {
        if gate.len() != up.len() {
            return Err(invalid("SwiGLU requires equal gate and up vector lengths"));
        }
        if up.len() >= 1024 && parallelism.workers() > 1 {
            return parallelism.update_chunks(up, 256, |chunk_idx, up_chunk| {
                let start = chunk_idx * 256;
                let gate_chunk = &gate[start..start + up_chunk.len()];
                self.swiglu_in_place(gate_chunk, up_chunk)
            });
        }
        self.swiglu_in_place(gate, up)
    }

    fn normalize_swiglu_in_place(
        self,
        values: &mut [f32],
        weight: RmsNormWeights<'_>,
        epsilon: f32,
        gate: &[f32],
    ) -> Result<()> {
        match self {
            Self::Source => weight.swiglu_in_place::<false>(values, epsilon, gate),
            Self::PinnedSwift => weight.swiglu_in_place::<true>(values, epsilon, gate),
        }
    }

    fn normalize_swiglu_into(
        self,
        input: &[f32],
        weight: RmsNormWeights<'_>,
        epsilon: f32,
        gate: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::Source => weight.swiglu_into::<false>(input, epsilon, gate, output),
            Self::PinnedSwift => weight.swiglu_into::<true>(input, epsilon, gate, output),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Batch multi-head RMSNorm+RoPE+F16 rounding preserves per-head error/finite semantics."
    )]
    fn normalize_rope_round_f16_heads_into(
        self,
        inputs: &[f32],
        weight: &[f32],
        epsilon: f32,
        in_stride: usize,
        geometry: &Geometry,
        frequencies: &[(f32, f32)],
        outputs: &mut [f32],
    ) -> Result<bool> {
        match self {
            Self::Source => crate::kernels::rms_norm_rope_round_f16_heads_into::<false>(
                inputs,
                weight,
                epsilon,
                geometry.head,
                in_stride,
                geometry.rope,
                frequencies,
                outputs,
            ),
            Self::PinnedSwift => crate::kernels::rms_norm_rope_round_f16_heads_into::<true>(
                inputs,
                weight,
                epsilon,
                geometry.head,
                in_stride,
                geometry.rope,
                frequencies,
                outputs,
            ),
        }
    }

    fn normalize_rope_round_f16_heads_in_place(
        self,
        values: &mut [f32],
        weight: &[f32],
        epsilon: f32,
        geometry: &Geometry,
        frequencies: &[(f32, f32)],
    ) -> Result<bool> {
        match self {
            Self::Source => crate::kernels::rms_norm_rope_round_f16_heads_in_place::<false>(
                values,
                weight,
                epsilon,
                geometry.head,
                geometry.rope,
                frequencies,
            ),
            Self::PinnedSwift => crate::kernels::rms_norm_rope_round_f16_heads_in_place::<true>(
                values,
                weight,
                epsilon,
                geometry.head,
                geometry.rope,
                frequencies,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Pass explicit RMSNorm parameters, Hadamard block geometry, and reusable output buffers."
    )]
    fn normalize_hadamard_into(
        self,
        input: &[f32],
        weight: &[f32],
        epsilon: f32,
        block: usize,
        signs: Option<&[f32]>,
        parallelism: &RowParallelism,
        norm_out: &mut Vec<f32>,
        rotated_out: &mut Vec<f32>,
    ) -> Result<()> {
        match self {
            Self::Source => crate::kernels::rms_norm_hadamard_into::<false>(
                input,
                weight,
                epsilon,
                block,
                signs,
                parallelism,
                norm_out,
                rotated_out,
            ),
            Self::PinnedSwift => crate::kernels::rms_norm_hadamard_into::<true>(
                input,
                weight,
                epsilon,
                block,
                signs,
                parallelism,
                norm_out,
                rotated_out,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Pass explicit residual delta, RMSNorm parameters, Hadamard block geometry, and reusable output buffers."
    )]
    fn add_normalize_hadamard_into(
        self,
        values: &mut [f32],
        delta: &[f32],
        weight: &[f32],
        epsilon: f32,
        block: usize,
        signs: Option<&[f32]>,
        parallelism: &RowParallelism,
        norm_out: &mut Vec<f32>,
        rotated_out: &mut Vec<f32>,
    ) -> Result<()> {
        match self {
            Self::Source => crate::kernels::add_rms_norm_hadamard_into::<false>(
                values,
                delta,
                weight,
                epsilon,
                block,
                signs,
                parallelism,
                norm_out,
                rotated_out,
            ),
            Self::PinnedSwift => crate::kernels::add_rms_norm_hadamard_into::<true>(
                values,
                delta,
                weight,
                epsilon,
                block,
                signs,
                parallelism,
                norm_out,
                rotated_out,
            ),
        }
    }

    fn swiglu_hadamard_read_into_with_parallelism(
        self,
        gate: &[f32],
        up: &[f32],
        block: usize,
        signs: Option<&[f32]>,
        parallelism: &RowParallelism,
        rotated_out: &mut Vec<f32>,
    ) -> Result<()> {
        if gate.len() != up.len()
            || block == 0
            || !block.is_power_of_two()
            || !up.len().is_multiple_of(block)
            || signs.is_some_and(|s| s.len() < up.len())
        {
            return Err(invalid("Hadamard requires a finite power-of-two block"));
        }
        resize_into(up.len(), rotated_out)?;
        if parallelism.workers() > 1 && block >= 256 && up.len() >= block.saturating_mul(16) {
            return parallelism.update_chunks(rotated_out, block, |base_block, chunk| {
                for (local_idx, out_block) in chunk.chunks_exact_mut(block).enumerate() {
                    let offset = (base_block + local_idx) * block;
                    let g_block = &gate[offset..offset + block];
                    let u_block = &up[offset..offset + block];
                    let s_block = signs.map(|s| &s[offset..offset + block]);
                    match self {
                        Self::Source => crate::kernels::swiglu_hadamard_block_read_into::<false>(
                            g_block, u_block, s_block, out_block,
                        )?,
                        Self::PinnedSwift => {
                            crate::kernels::swiglu_hadamard_block_read_into::<true>(
                                g_block, u_block, s_block, out_block,
                            )?;
                        }
                    }
                }
                Ok(())
            });
        }
        for (block_idx, out_block) in rotated_out.chunks_exact_mut(block).enumerate() {
            let offset = block_idx * block;
            let g_block = &gate[offset..offset + block];
            let u_block = &up[offset..offset + block];
            let s_block = signs.map(|s| &s[offset..offset + block]);
            match self {
                Self::Source => crate::kernels::swiglu_hadamard_block_read_into::<false>(
                    g_block, u_block, s_block, out_block,
                )?,
                Self::PinnedSwift => crate::kernels::swiglu_hadamard_block_read_into::<true>(
                    g_block, u_block, s_block, out_block,
                )?,
            }
        }
        Ok(())
    }

    fn scratch(self, backend: MatvecBackend) -> MatvecScratch {
        match self {
            Self::Source => MatvecScratch::with_backend(backend),
            Self::PinnedSwift => MatvecScratch::with_pinned_backend(backend),
        }
    }

    fn gdn_dot(self, first: &[f32], second: &[f32]) -> Result<f32> {
        match self {
            Self::Source => Ok(dot(first, second)),
            Self::PinnedSwift => crate::kernels::pinned_gdn::dot(first, second),
        }
    }

    fn gdn_dot_pair(self, state: &[f32], first: &[f32], second: &[f32]) -> Result<(f32, f32)> {
        match self {
            Self::Source => Ok(crate::kernels::float_dot_pair(state, first, second)),
            Self::PinnedSwift => crate::kernels::pinned_gdn::dot_pair(state, first, second),
        }
    }

    fn gdn_dot_pair_four_rows(
        self,
        states: [&[f32]; 4],
        first: &[f32],
        second: &[f32],
    ) -> Result<[(f32, f32); 4]> {
        match self {
            Self::Source => Ok(crate::kernels::float_dot_pair_four_rows(
                states, first, second,
            )),
            Self::PinnedSwift => {
                crate::kernels::pinned_gdn::dot_pair_four_rows(states, first, second)
            }
        }
    }

    fn gdn_dot_pair_eight_rows(
        self,
        states: [&[f32]; 8],
        first: &[f32],
        second: &[f32],
    ) -> Result<[(f32, f32); 8]> {
        match self {
            Self::Source => Ok(crate::kernels::float_dot_pair_eight_rows(
                states, first, second,
            )),
            Self::PinnedSwift => {
                crate::kernels::pinned_gdn::dot_pair_eight_rows(states, first, second)
            }
        }
    }

    fn gdn_decay_and_dot(self, state: &mut [f32], key: &[f32], decay: f32) -> Result<f32> {
        match self {
            Self::Source => {
                for element in state.iter_mut() {
                    *element *= decay;
                }
                Ok(dot(state, key))
            }
            Self::PinnedSwift => crate::kernels::pinned_gdn::decay_and_dot(state, key, decay),
        }
    }

    fn gdn_decay_and_dot_from(
        self,
        previous: &[f32],
        state: &mut [f32],
        key: &[f32],
        decay: f32,
    ) -> Result<f32> {
        match self {
            Self::Source => {
                scale_slice_into(previous, decay, state);
                Ok(dot(state, key))
            }
            Self::PinnedSwift => {
                crate::kernels::pinned_gdn::decay_and_dot_from(previous, state, key, decay)
            }
        }
    }

    #[expect(
        clippy::suboptimal_flops,
        reason = "Preserve separate multiply/add rounding for generic graph convolution."
    )]
    fn convolution_row(self, history: &[f32], projected: f32, coefficients: &[f32]) -> Result<f32> {
        match self {
            Self::Source => {
                let mut sum = 0.0;
                for (&old, &coefficient) in history.iter().zip(coefficients) {
                    sum += old * coefficient;
                }
                sum += projected * coefficients[history.len()];
                Ok(sum)
            }
            Self::PinnedSwift => {
                crate::kernels::pinned_convolution::row(history, projected, coefficients)
            }
        }
    }

    fn attention_dot(self, query: &[f32], key: &[u16]) -> Result<f32> {
        match self {
            Self::Source => Ok(dot_f16(query, key)),
            Self::PinnedSwift => crate::kernels::pinned_attention::dot_f16(key, query),
        }
    }

    fn attention_current_dot(self, query: &[f32], key: &[f32]) -> Result<f32> {
        match self {
            Self::Source => Ok(dot(query, key)),
            Self::PinnedSwift => crate::kernels::pinned_attention::dot_f32(key, query),
        }
    }

    fn attention_dot_four(self, queries: [&[f32]; 4], key: &[u16]) -> Result<[f32; 4]> {
        match self {
            Self::Source => Ok(crate::kernels::f16_dot_four(queries, key)),
            Self::PinnedSwift => crate::kernels::pinned_attention::dot_f16_four(key, queries),
        }
    }

    fn attention_dot_two_token_four_queries(
        self,
        queries0: [&[f32]; 4],
        queries1: [&[f32]; 4],
        key: &[u16],
    ) -> Result<([f32; 4], [f32; 4])> {
        match self {
            Self::Source => Ok(crate::kernels::f16_dot_two_token_four_queries(
                queries0, queries1, key,
            )),
            Self::PinnedSwift => crate::kernels::pinned_attention::dot_f16_two_token_four_queries(
                key, queries0, queries1,
            ),
        }
    }

    fn attention_dot_two_keys_four_queries(
        self,
        queries: [&[f32]; 4],
        keys: [&[u16]; 2],
    ) -> Result<[[f32; 4]; 2]> {
        match self {
            Self::Source => Ok(crate::kernels::f16_dot_two_keys_four_queries(queries, keys)),
            Self::PinnedSwift => {
                crate::kernels::pinned_attention::dot_f16_two_keys_four_queries(keys, queries)
            }
        }
    }

    fn attention_dot_two_keys_two_token_four_queries(
        self,
        queries0: [&[f32]; 4],
        queries1: [&[f32]; 4],
        keys: [&[u16]; 2],
    ) -> Result<(
        crate::kernels::pinned_attention::TwoKeyFourQueryScores,
        crate::kernels::pinned_attention::TwoKeyFourQueryScores,
    )> {
        match self {
            Self::Source => Ok(crate::kernels::f16_dot_two_keys_two_token_four_queries(
                queries0, queries1, keys,
            )),
            Self::PinnedSwift => {
                crate::kernels::pinned_attention::dot_f16_two_keys_two_token_four_queries(
                    keys, queries0, queries1,
                )
            }
        }
    }

    fn attention_dot_four_keys_four_queries(
        self,
        queries: [&[f32]; 4],
        keys: [&[u16]; 4],
    ) -> Result<[[f32; 4]; 4]> {
        match self {
            Self::Source => Ok(crate::kernels::f16_dot_four_keys_four_queries(
                queries, keys,
            )),
            Self::PinnedSwift => {
                crate::kernels::pinned_attention::dot_f16_four_keys_four_queries(keys, queries)
            }
        }
    }

    fn attention_dot_four_keys_two_token_four_queries(
        self,
        queries0: [&[f32]; 4],
        queries1: [&[f32]; 4],
        keys: [&[u16]; 4],
    ) -> Result<(
        crate::kernels::pinned_attention::FourKeyFourQueryScores,
        crate::kernels::pinned_attention::FourKeyFourQueryScores,
    )> {
        match self {
            Self::Source => Ok(crate::kernels::f16_dot_four_keys_two_token_four_queries(
                queries0, queries1, keys,
            )),
            Self::PinnedSwift => {
                crate::kernels::pinned_attention::dot_f16_four_keys_two_token_four_queries(
                    keys, queries0, queries1,
                )
            }
        }
    }

    fn attention_current_dot_four(self, queries: [&[f32]; 4], key: &[f32]) -> Result<[f32; 4]> {
        match self {
            Self::Source => Ok(crate::kernels::float_dot_four(queries, key)),
            Self::PinnedSwift => crate::kernels::pinned_attention::dot_f32_four(key, queries),
        }
    }

    fn attention_softmax_round_f16(self, scores: &mut [f32]) -> Result<()> {
        match self {
            Self::Source => softmax_round_f16(scores),
            Self::PinnedSwift => crate::kernels::pinned_attention::softmax_round_f16(scores),
        }
    }

    #[cfg(test)]
    fn attention_rope(
        self,
        input: &mut [f32],
        geometry: &Geometry,
        frequencies: &[(f32, f32)],
    ) -> Result<()> {
        match self {
            Self::Source => rope(input, geometry, frequencies),
            Self::PinnedSwift => crate::kernels::pinned_attention::rope_in_place(
                input,
                geometry.head,
                geometry.rope,
                frequencies,
            ),
        }
    }

    #[cfg(test)]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::as_conversions,
        reason = "Preserve the generic graph's binary64 accumulation and final binary32 rounding."
    )]
    fn attention_values(
        self,
        values: &KvCache,
        current: f32,
        dimension: usize,
        probabilities: &[f32],
    ) -> Result<f32> {
        match self {
            Self::Source => {
                let past_sum = values
                    .tokens()
                    .zip(probabilities.iter())
                    .map(|(past, &probability)| {
                        f64::from(probability * half_to_float(past[dimension]))
                    })
                    .sum::<f64>();
                Ok((past_sum + f64::from(probabilities[probabilities.len() - 1] * current)) as f32)
            }
            Self::PinnedSwift => crate::kernels::pinned_attention::dot(
                values
                    .tokens()
                    .map(|past| half_to_float(past[dimension]))
                    .chain(std::iter::once(current)),
                probabilities,
            ),
        }
    }

    fn attention_value_tile(
        self,
        values: &KvCache,
        current: &[f32],
        offset: usize,
        probabilities: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        let last = probabilities.len().saturating_sub(1);
        match self {
            Self::Source => {
                crate::kernels::source_value_tile(
                    values.tokens().take(last),
                    current,
                    offset,
                    probabilities,
                    output,
                );
                Ok(())
            }
            Self::PinnedSwift => crate::kernels::pinned_attention::value_tile(
                values.tokens().take(last),
                current,
                probabilities,
                offset,
                output,
            ),
        }
    }

    fn attention_value_tile_four(
        self,
        values: &KvCache,
        current: &[f32],
        offset: usize,
        probabilities: [&[f32]; 4],
        mut outputs: [&mut [f32]; 4],
        gates: [&[f32]; 4],
    ) -> Result<()> {
        let last = probabilities[0].len().saturating_sub(1);
        match self {
            Self::Source => {
                let [o0, o1, o2, o3] = &mut outputs;
                crate::kernels::source_value_tile_four(
                    values.tokens().take(last),
                    current,
                    offset,
                    probabilities,
                    [o0, o1, o2, o3],
                );
                for (output, gate) in outputs.into_iter().zip(gates) {
                    mul_sigmoid_in_place(output, gate);
                }
                Ok(())
            }
            Self::PinnedSwift => crate::kernels::pinned_attention::value_tile_four_gated(
                values.tokens().take(last),
                current,
                probabilities,
                offset,
                outputs,
                gates,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Preserve each channel's binary64 sum and final binary32 rounding across two tokens."
    )]
    fn attention_value_tile_four_two_tokens(
        self,
        values: &KvCache,
        currents: [&[f32]; 2],
        offset: usize,
        probabilities0: [&[f32]; 4],
        probabilities1: [&[f32]; 4],
        mut outputs0: [&mut [f32]; 4],
        mut outputs1: [&mut [f32]; 4],
        gates: [[&[f32]; 4]; 2],
    ) -> Result<()> {
        let last1 = probabilities1[0].len().saturating_sub(1);
        match self {
            Self::Source => {
                let [o00, o01, o02, o03] = &mut outputs0;
                let [o10, o11, o12, o13] = &mut outputs1;
                crate::kernels::source_value_tile_four_two_tokens(
                    values.tokens().take(last1),
                    currents,
                    offset,
                    probabilities0,
                    probabilities1,
                    [o00, o01, o02, o03],
                    [o10, o11, o12, o13],
                );
                for (outputs, gates) in [outputs0, outputs1].into_iter().zip(gates) {
                    for (output, gate) in outputs.into_iter().zip(gates) {
                        mul_sigmoid_in_place(output, gate);
                    }
                }
                Ok(())
            }
            Self::PinnedSwift => {
                crate::kernels::pinned_attention::value_tile_four_two_tokens_gated(
                    values.tokens().take(last1),
                    currents,
                    probabilities0,
                    probabilities1,
                    offset,
                    outputs0,
                    outputs1,
                    gates,
                )
            }
        }
    }

    fn gdn_add_scaled(self, target: &mut [f32], input: &[f32], scale: f32) -> Result<()> {
        match self {
            Self::Source => {
                add_scaled_slice_in_place(target, input, scale);
                finite(target, "GDN state")
            }
            Self::PinnedSwift => crate::kernels::pinned_gdn::add_scaled(target, input, scale),
        }
    }

    fn gdn_update_and_dot(
        self,
        target: &mut [f32],
        key: &[f32],
        scale: f32,
        query: &[f32],
    ) -> Result<f32> {
        match self {
            Self::Source => {
                add_scaled_slice_in_place(target, key, scale);
                finite(target, "GDN state")?;
                Ok(dot(target, query))
            }
            Self::PinnedSwift => {
                crate::kernels::pinned_gdn::update_and_dot(target, key, scale, query)
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Keep immutable previous state, mutable state output and scalar GDN step parameters explicit."
    )]
    fn gdn_step_row_from(
        self,
        previous: &[f32],
        state: &mut [f32],
        key: &[f32],
        query: &[f32],
        decay: f32,
        value: f32,
        beta: f32,
    ) -> Result<f32> {
        match self {
            Self::Source => {
                let dot_k = self.gdn_decay_and_dot_from(previous, state, key, decay)?;
                let delta = (value - dot_k) * beta;
                self.gdn_update_and_dot(state, key, delta, query)
            }
            Self::PinnedSwift => crate::kernels::pinned_gdn::step_row_from(
                previous, state, key, query, decay, value, beta,
            ),
        }
    }

    fn gdn_step_row_in_place(
        self,
        state: &mut [f32],
        key: &[f32],
        query: &[f32],
        decay: f32,
        value: f32,
        beta: f32,
    ) -> Result<f32> {
        match self {
            Self::Source => {
                let dot_k = self.gdn_decay_and_dot(state, key, decay)?;
                let delta = (value - dot_k) * beta;
                self.gdn_update_and_dot(state, key, delta, query)
            }
            Self::PinnedSwift => {
                crate::kernels::pinned_gdn::step_row_in_place(state, key, query, decay, value, beta)
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Keep multi-token GDN row recurrence parameters and exact single-token rounding order explicit."
    )]
    fn gdn_step_row_tokens_from(
        self,
        previous: &[f32],
        state: &mut [f32],
        inputs: &[crate::kernels::pinned_gdn::ChunkTokenInput<'_>],
        row: usize,
        stride: usize,
        scale: f32,
        output: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::Source => {
                let Some(first) = inputs.first() else {
                    return Err(invalid("empty GDN chunk"));
                };
                output[row] = self.gdn_step_row_from(
                    previous,
                    state,
                    first.key,
                    first.query,
                    first.decay,
                    first.value[row],
                    first.beta,
                )? * scale;
                for (token, input) in inputs.iter().enumerate().skip(1) {
                    output[token * stride + row] = self.gdn_step_row_in_place(
                        state,
                        input.key,
                        input.query,
                        input.decay,
                        input.value[row],
                        input.beta,
                    )? * scale;
                }
                Ok(())
            }
            Self::PinnedSwift => crate::kernels::pinned_gdn::step_row_tokens_from(
                previous, state, inputs, row, stride, scale, output,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Keep 4-row GDN step parameters explicit."
    )]
    fn gdn_step_four_rows_from(
        self,
        previous: [&[f32]; 4],
        states: [&mut [f32]; 4],
        key: &[f32],
        query: &[f32],
        decay: f32,
        values: [f32; 4],
        beta: f32,
    ) -> Result<[f32; 4]> {
        match self {
            Self::Source => {
                let [s0, s1, s2, s3] = states;
                Ok([
                    self.gdn_step_row_from(previous[0], s0, key, query, decay, values[0], beta)?,
                    self.gdn_step_row_from(previous[1], s1, key, query, decay, values[1], beta)?,
                    self.gdn_step_row_from(previous[2], s2, key, query, decay, values[2], beta)?,
                    self.gdn_step_row_from(previous[3], s3, key, query, decay, values[3], beta)?,
                ])
            }
            Self::PinnedSwift => crate::kernels::pinned_gdn::step_four_rows_from(
                previous, states, key, query, decay, values, beta,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Keep 4-row multi-token GDN recurrence parameters explicit."
    )]
    fn gdn_step_four_rows_tokens_from(
        self,
        previous: [&[f32]; 4],
        states: [&mut [f32]; 4],
        inputs: &[crate::kernels::pinned_gdn::ChunkTokenInput<'_>],
        row: usize,
        stride: usize,
        scale: f32,
        output: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::Source => {
                let [s0, s1, s2, s3] = states;
                self.gdn_step_row_tokens_from(previous[0], s0, inputs, row, stride, scale, output)?;
                self.gdn_step_row_tokens_from(
                    previous[1],
                    s1,
                    inputs,
                    row + 1,
                    stride,
                    scale,
                    output,
                )?;
                self.gdn_step_row_tokens_from(
                    previous[2],
                    s2,
                    inputs,
                    row + 2,
                    stride,
                    scale,
                    output,
                )?;
                self.gdn_step_row_tokens_from(
                    previous[3],
                    s3,
                    inputs,
                    row + 3,
                    stride,
                    scale,
                    output,
                )
            }
            Self::PinnedSwift => crate::kernels::pinned_gdn::step_four_rows_tokens_from(
                previous, states, inputs, row, stride, scale, output,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Keep 8-row GDN step parameters explicit."
    )]
    fn gdn_step_eight_rows_from(
        self,
        previous: [&[f32]; 8],
        states: [&mut [f32]; 8],
        key: &[f32],
        query: &[f32],
        decay: f32,
        values: [f32; 8],
        beta: f32,
    ) -> Result<[f32; 8]> {
        match self {
            Self::Source => {
                let [s0, s1, s2, s3, s4, s5, s6, s7] = states;
                Ok([
                    self.gdn_step_row_from(previous[0], s0, key, query, decay, values[0], beta)?,
                    self.gdn_step_row_from(previous[1], s1, key, query, decay, values[1], beta)?,
                    self.gdn_step_row_from(previous[2], s2, key, query, decay, values[2], beta)?,
                    self.gdn_step_row_from(previous[3], s3, key, query, decay, values[3], beta)?,
                    self.gdn_step_row_from(previous[4], s4, key, query, decay, values[4], beta)?,
                    self.gdn_step_row_from(previous[5], s5, key, query, decay, values[5], beta)?,
                    self.gdn_step_row_from(previous[6], s6, key, query, decay, values[6], beta)?,
                    self.gdn_step_row_from(previous[7], s7, key, query, decay, values[7], beta)?,
                ])
            }
            Self::PinnedSwift => {
                // These rows belong exclusively to LayerDelta::Recurrent.
                // Any graph error rejects all deltas before the infallible
                // state swaps; live/checkpoint state stays immutable.
                crate::kernels::pinned_gdn::step_eight_rows_provisional(
                    previous, states, key, query, decay, values, beta,
                )
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Keep 8-row multi-token GDN recurrence parameters explicit."
    )]
    fn gdn_step_eight_rows_tokens_from(
        self,
        previous: [&[f32]; 8],
        states: [&mut [f32]; 8],
        inputs: &[crate::kernels::pinned_gdn::ChunkTokenInput<'_>],
        row: usize,
        stride: usize,
        scale: f32,
        output: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::Source => {
                for (r, state_row) in states.into_iter().enumerate() {
                    self.gdn_step_row_tokens_from(
                        previous[r],
                        state_row,
                        inputs,
                        row + r,
                        stride,
                        scale,
                        output,
                    )?;
                }
                Ok(())
            }
            Self::PinnedSwift => crate::kernels::pinned_gdn::step_eight_rows_tokens_from(
                previous, states, inputs, row, stride, scale, output,
            ),
        }
    }
}
const MAX_LAYERS: usize = 256;
const KV_PAGE_TOKENS: usize = 64;

/// Returns the bounded KV cache reservation token count for one request (`(prompt_len + max_tokens).min(context_limit)`).
#[must_use]
pub const fn kv_request_reserve_tokens(
    prompt_len: usize,
    max_tokens: usize,
    context_limit: usize,
) -> usize {
    let total = prompt_len.saturating_add(max_tokens);
    if total < context_limit {
        total
    } else {
        context_limit
    }
}

/// Completed pages never mutate. Checkpoints share them and independently copy
/// only the bounded tail; appending and restoring never copy a sealed payload.
struct KvCache {
    pages: Vec<Arc<Vec<u16>>>,
    tail: Vec<u16>,
    width: usize,
    page_elements: usize,
    maximum: usize,
    len: usize,
    packed: Option<Box<quantized_kv::PackedCache>>,
}

impl KvCache {
    fn new(width: usize, context: usize) -> Result<Self> {
        let maximum = checked_product(&[width, context])?;
        if width == 0
            || context == 0
            || checked_product(&[maximum, size_of::<u16>()])? > MAX_STATE_BYTES
        {
            return Err(invalid("invalid paged KV cache bounds"));
        }
        Ok(Self {
            pages: Vec::new(),
            tail: Vec::new(),
            width,
            page_elements: checked_product(&[width, context.min(KV_PAGE_TOKENS)])?,
            maximum,
            len: 0,
            packed: None,
        })
    }

    fn tokens(&self) -> impl Iterator<Item = &[u16]> {
        self.pages
            .iter()
            .flat_map(|page| page.chunks_exact(self.width))
            .chain(self.tail.chunks_exact(self.width))
    }

    // Reserve every fallible payload/table growth before any token commits.
    // Sealing moves the tail allocation into an Arc; there is no payload COW
    // or second page-sized allocation, even while snapshots retain old pages.
    // The standard Arc constructor still allocates its fixed-size header.
    fn reserve_append(&mut self) -> Result<()> {
        let next = checked_sum(self.len, self.width)?;
        if next > self.maximum {
            return Err(invalid("KV cache append exceeds context bound"));
        }
        let required = checked_sum(self.tail.len(), self.width)?;
        let remaining = self.maximum - (self.len - self.tail.len());
        let limit = self.page_elements.min(remaining);
        if required > self.tail.capacity() {
            let target = self
                .tail
                .capacity()
                .saturating_mul(2)
                .min(limit)
                .max(required);
            self.tail.try_reserve_exact(target - self.tail.len())?;
        }
        if required == self.page_elements || next == self.maximum {
            self.pages.try_reserve_exact(1)?;
        }
        Ok(())
    }

    fn reserve_request_pages(&mut self, prompt_len: usize, max_tokens: usize) {
        if let Some(packed) = &mut self.packed {
            packed.reserve_request_pages(prompt_len, max_tokens);
            return;
        }
        if self.width == 0 || self.page_elements == 0 {
            return;
        }
        let context_limit = self.maximum / self.width;
        let target_tokens = kv_request_reserve_tokens(prompt_len, max_tokens, context_limit);
        let target_elems = target_tokens.saturating_mul(self.width).min(self.maximum);
        if target_elems <= self.len {
            return;
        }
        let sealed_needed = if target_elems == self.maximum {
            target_elems.div_ceil(self.page_elements)
        } else {
            target_elems / self.page_elements
        };
        if sealed_needed > self.pages.len() {
            let _ = self.pages.try_reserve(sealed_needed - self.pages.len());
        }
        let page_remaining = target_elems.saturating_sub(self.len.saturating_sub(self.tail.len()));
        let tail_target = page_remaining.min(self.page_elements);
        if tail_target > self.tail.capacity() {
            let _ = self.tail.try_reserve_exact(tail_target - self.tail.len());
        }
    }

    fn append(&mut self, values: &[f32]) {
        debug_assert_eq!(values.len(), self.width);
        if let Some(packed) = &mut self.packed {
            packed.commit();
            self.len += self.width;
            return;
        }
        append_half_bits(values, &mut self.tail);
        self.len += self.width;
        if self.tail.len() == self.page_elements || self.len == self.maximum {
            self.pages.push(Arc::new(std::mem::take(&mut self.tail)));
        }
    }

    fn same_representation(&self, other: &Self) -> bool {
        self.width == other.width
            && self.page_elements == other.page_elements
            && self.maximum == other.maximum
            && match (&self.packed, &other.packed) {
                (None, None) => true,
                (Some(left), Some(right)) => left.same_representation(right),
                _ => false,
            }
    }

    fn validate_restore(&self, live: &Self, expected_position: Option<usize>) -> Result<()> {
        if !self.same_representation(live) {
            return Err(invalid("checkpoint KV cache representation mismatch"));
        }
        if self.width == 0
            || self.page_elements == 0
            || self.maximum == 0
            || !self.maximum.is_multiple_of(self.width)
            || !self.page_elements.is_multiple_of(self.width)
            || self.len > self.maximum
            || !self.len.is_multiple_of(self.width)
        {
            return Err(invalid("malformed checkpoint KV cache geometry"));
        }
        let tokens = self.len / self.width;
        if expected_position.is_some_and(|position| tokens != position) {
            return Err(invalid(
                "checkpoint KV cache position does not match checkpoint position",
            ));
        }
        if let (Some(saved_packed), Some(live_packed)) = (&self.packed, &live.packed) {
            if !self.pages.is_empty() || !self.tail.is_empty() {
                return Err(invalid(
                    "quantized checkpoint KV cache must not store F16 buffers",
                ));
            }
            return saved_packed.validate_restore(live_packed, Some(tokens));
        }
        let max_tokens = self.maximum / self.width;
        let page_tokens = self.page_elements / self.width;
        if page_tokens != max_tokens.min(KV_PAGE_TOKENS) {
            return Err(invalid("malformed checkpoint KV cache page geometry"));
        }
        if tokens == max_tokens {
            if !self.tail.is_empty() {
                return Err(invalid("full checkpoint KV cache must have an empty tail"));
            }
            let expected_pages = tokens.div_ceil(page_tokens);
            if self.pages.len() != expected_pages {
                return Err(invalid("malformed checkpoint KV cache page count"));
            }
            for (index, page) in self.pages.iter().enumerate() {
                let expected_elements =
                    if index + 1 < expected_pages || tokens.is_multiple_of(page_tokens) {
                        self.page_elements
                    } else {
                        (tokens % page_tokens) * self.width
                    };
                if page.len() != expected_elements {
                    return Err(invalid("malformed checkpoint KV sealed page length"));
                }
            }
        } else if self.pages.len() != tokens / KV_PAGE_TOKENS
            || self
                .pages
                .iter()
                .any(|page| page.len() != self.page_elements)
            || self.tail.len() != (tokens % KV_PAGE_TOKENS) * self.width
        {
            return Err(invalid(
                "malformed checkpoint KV cache page or tail partition",
            ));
        }
        Ok(())
    }

    fn copy(&self) -> Result<Self> {
        let mut pages = capacity(self.pages.len())?;
        pages.extend(self.pages.iter().map(Arc::clone));
        Ok(Self {
            pages,
            tail: copy_values(&self.tail)?,
            width: self.width,
            page_elements: self.page_elements,
            maximum: self.maximum,
            len: self.len,
            packed: self
                .packed
                .as_ref()
                .map(|cache| cache.copy().map(Box::new))
                .transpose()?,
        })
    }

    fn copy_into(&self, target: &mut Self) -> Result<()> {
        if !self.same_representation(target) {
            *target = self.copy()?;
            return Ok(());
        }
        if self.pages.len() > target.pages.capacity() {
            target
                .pages
                .try_reserve_exact(self.pages.len() - target.pages.len())?;
        }
        if self.tail.len() > target.tail.capacity() {
            target
                .tail
                .try_reserve_exact(self.tail.len() - target.tail.len())?;
        }
        if let (Some(src), Some(dst)) = (&self.packed, &mut target.packed) {
            src.copy_into(dst)?;
        }
        target.pages.clear();
        target.pages.extend(self.pages.iter().map(Arc::clone));
        target.tail.resize(self.tail.len(), 0);
        target.tail.copy_from_slice(&self.tail);
        target.len = self.len;
        Ok(())
    }

    fn reserve_restore(&mut self, saved: &Self, expected_position: Option<usize>) -> Result<()> {
        saved.validate_restore(self, expected_position)?;
        if saved.pages.len() > self.pages.capacity() {
            self.pages
                .try_reserve_exact(saved.pages.len() - self.pages.len())?;
        }
        if saved.tail.len() > self.tail.capacity() {
            self.tail
                .try_reserve_exact(saved.tail.len() - self.tail.len())?;
        }
        if let (Some(live_packed), Some(saved_packed)) = (&mut self.packed, &saved.packed) {
            live_packed.reserve_restore(saved_packed, expected_position)?;
        }
        Ok(())
    }

    fn apply_restore_in_place(&mut self, saved: &Self) {
        self.pages.clear();
        self.pages.extend(saved.pages.iter().map(Arc::clone));
        self.tail.resize(saved.tail.len(), 0);
        self.tail.copy_from_slice(&saved.tail);
        if let (Some(live_packed), Some(saved_packed)) = (&mut self.packed, &saved.packed) {
            live_packed.apply_restore_in_place(saved_packed);
        }
        self.len = saved.len;
    }

    #[cfg(test)]
    fn restore_in_place(&mut self, saved: &Self) -> Result<()> {
        self.reserve_restore(saved, None)?;
        self.apply_restore_in_place(saved);
        Ok(())
    }

    fn clear(&mut self) {
        if let Some(packed) = &mut self.packed {
            packed.clear();
        }
        self.pages.clear();
        self.tail.clear();
        self.len = 0;
    }

    fn truncate_to(&mut self, position: usize) -> Result<()> {
        if self.width == 0
            || self.page_elements == 0
            || !self.page_elements.is_multiple_of(self.width)
            || self.len > self.maximum
            || !self.len.is_multiple_of(self.width)
        {
            return Err(invalid("malformed KV cache geometry"));
        }
        let tokens = self.len / self.width;
        if position > tokens {
            return Err(invalid(
                "KV cache truncation position exceeds cached length",
            ));
        }
        let next_len = checked_product(&[position, self.width])?;
        if let Some(packed) = &mut self.packed {
            if !self.pages.is_empty() || !self.tail.is_empty() {
                return Err(invalid("quantized KV cache must not store F16 buffers"));
            }
            packed.truncate_to(position)?;
            self.len = next_len;
            return Ok(());
        }
        if position == tokens {
            return Ok(());
        }
        let page_tokens = self.page_elements / self.width;
        let keep_pages = position / page_tokens;
        let tail_tokens = position % page_tokens;
        let tail_elements = checked_product(&[tail_tokens, self.width])?;
        if keep_pages < self.pages.len() {
            if self.pages[keep_pages].len() < tail_elements {
                return Err(invalid("malformed KV page extent during truncation"));
            }
            if tail_elements > self.tail.capacity() {
                self.tail
                    .try_reserve_exact(tail_elements - self.tail.len())?;
            }
            if tail_elements == 0 {
                self.tail.clear();
            } else {
                self.tail.resize(tail_elements, 0);
                self.tail
                    .copy_from_slice(&self.pages[keep_pages][..tail_elements]);
            }
            self.pages.truncate(keep_pages);
        } else {
            self.tail.truncate(tail_elements);
        }
        self.len = next_len;
        Ok(())
    }

    fn bytes(&self) -> usize {
        self.pages.capacity() * size_of::<Arc<Vec<u16>>>()
            + self.tail.capacity() * size_of::<u16>()
            + self.packed.as_ref().map_or(0, |cache| cache.bytes())
            + self
                .pages
                .iter()
                .map(|page| {
                    page.capacity() * size_of::<u16>()
                        + size_of::<Vec<u16>>()
                        + 2 * size_of::<usize>()
                })
                .sum::<usize>()
    }
}

#[derive(Clone)]
struct Geometry {
    embedding: usize,
    feed_forward: usize,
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
}

impl Geometry {
    const fn key_width(&self) -> usize {
        self.ssm_head * self.ssm_keys
    }

    const fn value_width(&self) -> usize {
        self.ssm_head * self.ssm_values
    }

    const fn convolution_width(&self) -> usize {
        2 * self.key_width() + self.value_width()
    }

    const fn query_gate_width(&self) -> usize {
        2 * self.head * self.heads
    }

    const fn kv_width(&self) -> usize {
        self.head * self.kv_heads
    }
}

struct FullAttention {
    query: Tensor,
    key: Tensor,
    value: Tensor,
    output: Tensor,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
}

struct RecurrentAttention {
    qkv: Tensor,
    gate: Tensor,
    beta: Tensor,
    alpha: Tensor,
    convolution: crate::kernels::pinned_convolution::Coefficients,
    time_bias: Vec<f32>,
    decay: Vec<f32>,
    norm: Vec<f32>,
    output: Tensor,
}

enum Attention {
    Full(FullAttention),
    Recurrent(RecurrentAttention),
}

struct Layer {
    norm: Vec<f32>,
    post_norm: Vec<f32>,
    attention: Attention,
    up: Tensor,
    gate: Tensor,
    down: Tensor,
}

enum LayerState {
    Full {
        keys: KvCache,
        values: KvCache,
    },
    Recurrent {
        convolution: Vec<f32>,
        matrix: Vec<f32>,
    },
}

impl LayerState {
    fn bytes(&self) -> usize {
        match self {
            Self::Full { keys, values } => keys.bytes() + values.bytes(),
            Self::Recurrent {
                convolution,
                matrix,
            } => (convolution.capacity() + matrix.capacity()) * size_of::<f32>(),
        }
    }
}

enum LayerDelta {
    Full {
        // Keep the current token in reusable binary32 scratch while the graph
        // runs; only a successful evaluation commits the selected cache record.
        key: Vec<f32>,
        value: Vec<f32>,
    },
    Recurrent {
        convolution: Vec<f32>,
        matrix: Vec<f32>,
    },
}

#[derive(Default)]
struct ProjectionScratch {
    transformed: Vec<f32>,
    pre_transformed_len: Option<usize>,
    pre_transformed_grouped: bool,
    matvec: MatvecScratch,
    trellis: crate::kernels::trellis::TrellisScratch,
    fusions: FusionStatistics,
    #[cfg(test)]
    transforms: usize,
}

/// Heap payload for one score scratch vector at the time of observation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AttentionBufferMemory {
    /// Bytes initialized through the vector's current length; may include stale scratch.
    pub len_bytes: usize,
    /// Bytes available through its retained capacity, excluding allocator overhead.
    pub capacity_bytes: usize,
}

impl AttentionBufferMemory {
    const fn from_vec<T>(buffer: &Vec<T>) -> Self {
        Self {
            len_bytes: size_of_val(buffer.as_slice()),
            capacity_bytes: buffer.capacity() * size_of::<T>(),
        }
    }
}

/// Payload snapshots for the selected reusable CPU attention score buffers.
///
/// Does not include transient allocations during growth, other scratch, KV state,
/// allocator overhead, or operating-system memory counters.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AttentionScratchMemory {
    /// F32 score storage shared by ordinary evaluation and prompt tiles.
    pub shared_scores: AttentionBufferMemory,
    /// Packed FP16 probability storage owned by the ordinary attention workspace.
    pub decode_packed_probabilities: AttentionBufferMemory,
    /// Extra F32 score storage for parallel FP16-cache prompt tiles.
    pub tiled_f16_task_scores: AttentionBufferMemory,
    /// Extra F32 worker score storage for packed-cache prompt tiles.
    pub tiled_packed_worker_scores: AttentionBufferMemory,
}

#[derive(Default)]
struct AttentionScratch {
    // Attention projections finish before the FFN starts. Reuse these two
    // vectors for joint Q/gate or recurrent QKV, then FFN up/gate. Recurrent
    // convolution also replaces each QKV element only after its last raw use.
    projected: Vec<f32>,
    query: Vec<f32>,
    gate: Vec<f32>,
    attended: Vec<f32>,
    scores: Vec<f32>,
    packed_probs: Vec<u16>,
    frequencies: Vec<(f32, f32)>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
}

#[derive(Default)]
struct Workspace {
    hidden: Vec<f32>,
    normalized: Vec<f32>,
    attention: Vec<f32>,
    projection: ProjectionScratch,
    adapter: AdapterScratch,
    attention_scratch: AttentionScratch,
    deltas: Vec<LayerDelta>,
    decode_step: Option<usize>,
    turn_prompt_tokens: Option<usize>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct ActiveAdapters<'a> {
    pub(super) multi_rank: Option<&'a MultiRankAdapter>,
    pub(super) multi_rank_scale: f32,
    pub(super) residual_projection: Option<&'a ResidualProjection>,
    pub(super) residual_projection_config: ResidualProjectionConfig,
    pub(super) decode_step: Option<usize>,
}

impl ActiveAdapters<'_> {
    pub(super) const fn is_any_loaded(self) -> bool {
        self.multi_rank.is_some()
    }

    pub(super) fn has_target(self, target: &str) -> bool {
        self.multi_rank
            .is_some_and(|adapter| adapter.has_target(target))
    }

    pub(super) fn affects_multi_rank_any(self, tensors: &[&Tensor]) -> bool {
        self.multi_rank.is_some_and(|adapter| {
            tensors
                .iter()
                .any(|tensor| adapter.affects_linear(&tensor.name, self.multi_rank_scale))
        })
    }

    pub(super) fn affects_any(self, tensors: &[&Tensor]) -> bool {
        self.affects_multi_rank_any(tensors)
    }

    pub(super) fn applies_residual_to_layer(
        self,
        layer_idx: usize,
        site: ResidualProjectionSite,
    ) -> bool {
        self.residual_projection.is_some_and(|proj| {
            self.residual_projection_config
                .applies_to_layer(layer_idx, site)
                && proj.applies_to_layer(layer_idx, site)
        })
    }

    pub(super) fn apply_residual_layer(
        self,
        layer_idx: usize,
        site: ResidualProjectionSite,
        target: &mut [f32],
    ) -> Result<()> {
        if let Some(proj) = self.residual_projection {
            proj.apply_layer_in_place(
                layer_idx,
                site,
                target,
                self.residual_projection_config,
                self.decode_step,
            )?;
        }
        Ok(())
    }

    pub(super) fn apply_residual_layer_rows(
        self,
        layer_idx: usize,
        site: ResidualProjectionSite,
        rows: &mut [Vec<f32>],
        row_offset: usize,
    ) -> Result<()> {
        if let Some(proj) = self.residual_projection
            && self
                .residual_projection_config
                .applies_to_layer(layer_idx, site)
            && proj.applies_to_layer(layer_idx, site)
        {
            for (idx, row) in rows.iter_mut().enumerate() {
                proj.apply_layer_in_place(
                    layer_idx,
                    site,
                    row,
                    self.residual_projection_config,
                    self.decode_step.map(|step| step + row_offset + idx),
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn apply_linear(
        self,
        target: &str,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut AdapterScratch,
    ) -> Result<()> {
        if let Some(adapter) = self.multi_rank {
            adapter.linear(target, input, self.multi_rank_scale, output, scratch)?;
        }
        Ok(())
    }

    pub(super) fn apply_linear_tokens(
        self,
        target: &str,
        inputs: &[Vec<f32>],
        outputs: &mut [Vec<f32>],
        scratch: &mut AdapterScratch,
    ) -> Result<()> {
        if let Some(adapter) = self.multi_rank {
            adapter.linear_tokens(target, inputs, self.multi_rank_scale, outputs, scratch)?;
        }
        Ok(())
    }
}

struct Evaluation<'a, 'executor, 'obj> {
    geometry: &'a Geometry,
    arithmetic: Arithmetic,
    transforms: &'a Transforms,
    position: usize,
    mrope_positions: [usize; 4],
    frequencies_ready: bool,
    projection: &'a mut ProjectionScratch,
    adapters: ActiveAdapters<'a>,
    adapter_scratch: &'a mut AdapterScratch,
    executor: Option<&'executor mut (dyn crate::kernels::Pq2ProjectionExecutor + 'obj)>,
}

struct StagedFfnCompaction {
    layer: usize,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    signs: Vec<f32>,
}

#[derive(Default, Clone)]
pub(super) struct TrellisBandedHead {
    pub(super) bands: Vec<crate::kernels::trellis::TrellisWeight>,
    pub(super) band_row_offsets: Vec<usize>,
    pub(super) vocab_gather: Box<[u32]>,
}

impl TrellisBandedHead {
    pub(super) fn row_into(
        &self,
        token: usize,
        output: &mut Vec<f32>,
        tmp: &mut Vec<f32>,
    ) -> Result<()> {
        let &concat_row = self
            .vocab_gather
            .get(token)
            .ok_or_else(|| invalid("token id out of banded embedding vocabulary range"))?;
        let row = usize::try_from(concat_row)?;
        let band_idx = self
            .band_row_offsets
            .partition_point(|&start| start <= row)
            .checked_sub(1)
            .ok_or_else(|| invalid("banded embedding offset underflow"))?;
        let band = self
            .bands
            .get(band_idx)
            .ok_or_else(|| invalid("banded embedding band index out of range"))?;
        let local_row = row - self.band_row_offsets[band_idx];
        crate::kernels::trellis::trellis_get_row(band, local_row, output, tmp)
    }

    pub(super) fn matvec_into(
        &self,
        input: &[f32],
        output: &mut Vec<f32>,
        backend: MatvecBackend,
        parallelism: &RowParallelism,
        scratch: &mut crate::kernels::trellis::TrellisScratch,
    ) -> Result<()> {
        let total = self.vocab_gather.len();
        if scratch.head_concat.len() != total {
            scratch.head_concat.resize(total, 0.0);
        }
        let mut concat = std::mem::take(&mut scratch.head_concat);
        let mut band_out = std::mem::take(&mut scratch.band_out);
        let result = (|| -> Result<()> {
            for (band, &row0) in self.bands.iter().zip(self.band_row_offsets.iter()) {
                crate::kernels::trellis::trellis_matvec_into(
                    band,
                    input,
                    &mut band_out,
                    backend,
                    parallelism,
                    scratch,
                )?;
                concat[row0..row0 + band.n].copy_from_slice(&band_out);
            }
            prepare(output, total)?;
            for &concat_idx in &self.vocab_gather {
                output.push(concat[usize::try_from(concat_idx)?]);
            }
            Ok(())
        })();
        scratch.head_concat = concat;
        scratch.band_out = band_out;
        result
    }

    pub(super) fn matmul_tokens_into(
        &self,
        inputs: &[Vec<f32>],
        outputs: &mut [Vec<f32>],
        backend: MatvecBackend,
        parallelism: &RowParallelism,
        scratch: &mut crate::kernels::trellis::TrellisScratch,
    ) -> Result<()> {
        if inputs.len() != outputs.len() {
            return Err(invalid("banded trellis token batch counts differ"));
        }
        let count = inputs.len();
        if count == 0 {
            return Ok(());
        }
        let total = self.vocab_gather.len();
        let mut concat_tokens = std::mem::take(&mut scratch.head_concat_tokens);
        if concat_tokens.len() < count {
            concat_tokens.resize_with(count, Vec::new);
        }
        for token_buf in &mut concat_tokens[..count] {
            if token_buf.len() != total {
                token_buf.resize(total, 0.0);
            }
        }
        let mut band_outs = vec![Vec::new(); count];
        let result = (|| -> Result<()> {
            for (band, &row0) in self.bands.iter().zip(self.band_row_offsets.iter()) {
                crate::kernels::trellis::trellis_matmul_tokens_into(
                    band,
                    inputs,
                    &mut band_outs,
                    backend,
                    parallelism,
                    scratch,
                )?;
                for (token_idx, band_out) in band_outs.iter().enumerate() {
                    concat_tokens[token_idx][row0..row0 + band.n].copy_from_slice(band_out);
                }
            }
            for (out_row, concat) in outputs.iter_mut().zip(&concat_tokens[..count]) {
                prepare(out_row, total)?;
                for &concat_idx in &self.vocab_gather {
                    out_row.push(concat[usize::try_from(concat_idx)?]);
                }
            }
            Ok(())
        })();
        scratch.head_concat_tokens = concat_tokens;
        result
    }
}

#[derive(Clone, Default)]
pub(super) struct TrellisWeights {
    pub(super) weights: BTreeMap<String, crate::kernels::trellis::TrellisWeight>,
}

#[derive(Clone)]
pub(super) enum EmbeddingSource {
    Plain(Tensor),
    Trellis(crate::kernels::trellis::TrellisWeight),
    TrellisBanded(TrellisBandedHead),
}

impl EmbeddingSource {
    pub(super) fn row_into(
        &self,
        token: usize,
        output: &mut Vec<f32>,
        tmp: &mut Vec<f32>,
    ) -> Result<()> {
        match self {
            Self::Plain(tensor) => row_into(tensor, token, output),
            Self::Trellis(weight) => {
                crate::kernels::trellis::trellis_get_row(weight, token, output, tmp)
            }
            Self::TrellisBanded(head) => head.row_into(token, output, tmp),
        }
    }
}

#[derive(Clone)]
pub(super) enum OutputHead {
    Plain(Tensor),
    Trellis(crate::kernels::trellis::TrellisWeight),
    TrellisBanded(TrellisBandedHead),
}

impl OutputHead {
    const fn plain(&self) -> Option<&Tensor> {
        match self {
            Self::Plain(tensor) => Some(tensor),
            Self::Trellis(_) | Self::TrellisBanded(_) => None,
        }
    }
}

fn normalize_tile_plain_into(
    geometry: &Geometry,
    arithmetic: Arithmetic,
    weight: &[f32],
    hidden: &[Vec<f32>],
    normalized: &mut [Vec<f32>],
    parallelism: &RowParallelism,
) -> Result<()> {
    if hidden.len() > 1 && parallelism.workers() > 1 {
        let epsilon = geometry.epsilon;
        parallelism.update_chunks(normalized, 1, |base_tok, chunk| {
            for (offset, norm_out) in chunk.iter_mut().enumerate() {
                arithmetic.normalize(&hidden[base_tok + offset], weight, epsilon, norm_out)?;
            }
            Ok(())
        })
    } else {
        for (h, norm_out) in hidden.iter().zip(normalized.iter_mut()) {
            arithmetic.normalize(h, weight, geometry.epsilon, norm_out)?;
        }
        Ok(())
    }
}

pub(super) enum BlockHadamard<'a> {
    Ineligible,
    Eligible(Option<&'a [f32]>),
}

#[derive(Default)]
struct Transforms {
    block: usize,
    weights: BTreeSet<String>,
    inverse_embedding: bool,
    grouped_values: bool,
    signs: BTreeMap<usize, Vec<f32>>,
    tensor_signs: BTreeMap<String, Vec<f32>>,
    compacted_ffn: weight_patch::CompactedFfnRuntime,
    trellis: Option<TrellisWeights>,
}

impl Transforms {
    pub(super) fn trellis_weight(
        &self,
        name: &str,
    ) -> Option<&crate::kernels::trellis::TrellisWeight> {
        self.trellis.as_ref().and_then(|map| map.weights.get(name))
    }
    #[cfg(test)]
    fn read(
        model: &Model,
        geometry: &Geometry,
        layer_count: usize,
        block_count: usize,
    ) -> Result<Self> {
        Self::read_with_compacted_ffn(model, geometry, layer_count, block_count, None)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep validation and graph operation order auditable together."
    )]
    fn read_with_compacted_ffn(
        model: &Model,
        geometry: &Geometry,
        layer_count: usize,
        block_count: usize,
        pre_compacted: Option<&weight_patch::CompactedFfnPlan>,
    ) -> Result<Self> {
        let metadata = &model.metadata;
        let Some(version) = metadata.get("prism.hadamard.version") else {
            if metadata
                .keys()
                .any(|key| key.starts_with("prism.hadamard."))
            {
                return Err(invalid("Hadamard metadata requires prism.hadamard.version"));
            }
            return Ok(Self::default());
        };
        let version = version
            .as_u64()
            .ok_or_else(|| invalid("invalid Hadamard version"))?;
        let tied = optional_bool(metadata, "prism.hadamard.tied_output", false)?;
        if !matches!(version, 1 | 2) || (version == 2) != tied {
            return Err(invalid(
                "Hadamard version 2 requires tied_output; version 1 forbids it",
            ));
        }
        if tied && model.tensors.contains_key("output.weight") {
            return Err(invalid(
                "Hadamard tied output requires output.weight to be absent",
            ));
        }
        let block = integer(metadata, "prism.hadamard.block_size")?;
        if !block.is_power_of_two() || block > 65_536 {
            return Err(invalid(
                "Hadamard block size must be a bounded power of two",
            ));
        }
        if string(metadata, "prism.hadamard.transform")? != "normalized-sylvester-walsh-hadamard"
            || string(metadata, "prism.hadamard.axis")? != "input-last-dimension"
        {
            return Err(invalid("unsupported Hadamard transform or axis"));
        }
        let mut seen_names = BTreeSet::new();
        let mut weights = BTreeSet::new();
        for name in array(metadata, "prism.hadamard.weight_names")?.iter() {
            let name = name
                .as_str()
                .ok_or_else(|| invalid("Hadamard weight names must be strings"))?;
            if !seen_names.insert(name) {
                return Err(invalid(format!("duplicate Hadamard weight: {name}")));
            }
            if is_unloaded_mtp_hadamard_weight(name, layer_count, block_count)
                && !model.tensors.contains_key(name)
            {
                continue;
            }
            if !foldable(name) {
                return Err(invalid(format!("unsupported Hadamard weight: {name}")));
            }
            weights.insert(name.to_owned());
        }
        if weights.is_empty() && !tied {
            return Err(invalid("Hadamard weight_names must not be empty"));
        }
        let mut inverse_embedding = false;
        if let Some(names) = optional_array(metadata, "prism.hadamard.inverse_weight_names")? {
            for name in names.iter() {
                if name.as_str() != Some("token_embd.weight") || inverse_embedding {
                    return Err(invalid(
                        "only one token embedding inverse transform is supported",
                    ));
                }
                inverse_embedding = true;
            }
        }
        if tied {
            if !inverse_embedding {
                return Err(invalid(
                    "Hadamard tied output requires inverse token embedding transform",
                ));
            }
            weights.insert("token_embd.weight".to_owned());
        } else if inverse_embedding && !model.tensors.contains_key("output.weight") {
            return Err(invalid("latent tied output requires Hadamard version 2"));
        }
        let mut signs = BTreeMap::new();
        match string(metadata, "prism.hadamard.sign_mode")? {
            "identity" => {}
            "explicit" => {
                let widths = array(metadata, "prism.hadamard.sign_widths")?;
                let values = array(metadata, "prism.hadamard.sign_values")?;
                if widths.is_empty() {
                    return Err(invalid("explicit Hadamard sign widths must not be empty"));
                }
                let mut offset = 0_usize;
                for width in widths.iter() {
                    let width = metadata_usize(width, "Hadamard sign width")?;
                    let end = offset
                        .checked_add(width)
                        .ok_or_else(|| invalid("sign length overflow"))?;
                    if width == 0
                        || width > MAX_WIDTH
                        || !width.is_multiple_of(block)
                        || end > values.len()
                    {
                        return Err(invalid("invalid Hadamard sign width"));
                    }
                    let vector = (offset..end)
                        .map(
                            |index| match values.get(index).and_then(MetadataValueRef::as_i64) {
                                Some(-1) => Ok(-1.0),
                                Some(1) => Ok(1.0),
                                _ => Err(invalid("Hadamard signs must be +1 or -1")),
                            },
                        )
                        .collect::<Result<Vec<_>>>()?;
                    if signs.insert(width, vector).is_some() {
                        return Err(invalid("duplicate Hadamard sign width"));
                    }
                    offset = end;
                }
                if offset != values.len() {
                    return Err(invalid("Hadamard sign_values length mismatch"));
                }
            }
            _ => return Err(invalid("unsupported Hadamard sign mode")),
        }
        let mut tensor_signs = BTreeMap::new();
        for name in weights
            .iter()
            .map(String::as_str)
            .chain(inverse_embedding.then_some("token_embd.weight"))
        {
            let tensor = model
                .tensors
                .get(name)
                .ok_or_else(|| invalid(format!("Hadamard tensor absent: {name}")))?;
            let width = tensor
                .dimensions
                .first()
                .copied()
                .ok_or_else(|| invalid("Hadamard tensor has no dimensions"))?;
            if let Some(plan) = pre_compacted
                && let Some((layer, weight_patch::FfnTensorRole::Down)) =
                    weight_patch::parse_ffn_tensor_name(name)
                && let Some(entry) = plan.layer_entry(layer)
            {
                let expected_width = (weight_patch::COMPACTED_FFN_GROUP_COUNT
                    - entry.omitted_groups.len())
                    * weight_patch::COMPACTED_FFN_GROUP_WIDTH;
                if width != expected_width || !width.is_multiple_of(block) {
                    return Err(invalid(format!(
                        "Hadamard width does not match compacted {name}"
                    )));
                }
                if !signs.is_empty() {
                    let full_ffn_signs = signs
                        .get(&weight_patch::COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH)
                        .ok_or_else(|| {
                            invalid("compacted FFN requires complete Swift 17,408 FFN signs")
                        })?;
                    tensor_signs.insert(
                        name.to_owned(),
                        weight_patch::compact_signs(full_ffn_signs, &entry.omitted_groups)?,
                    );
                }
                continue;
            }
            if !width.is_multiple_of(block) || (!signs.is_empty() && !signs.contains_key(&width)) {
                return Err(invalid(format!(
                    "Hadamard width or signs do not match {name}"
                )));
            }
        }
        let grouped_values = optional_bool(metadata, "prism.hadamard.gdn_v_grouped", false)?;
        if grouped_values && !geometry.ssm_values.is_multiple_of(geometry.ssm_keys) {
            return Err(invalid(
                "grouped GDN transform has incompatible head geometry",
            ));
        }
        Ok(Self {
            block,
            weights,
            inverse_embedding,
            grouped_values,
            signs,
            tensor_signs,
            compacted_ffn: weight_patch::CompactedFfnRuntime::default(),
            trellis: None,
        })
    }

    #[cfg(test)]
    fn project_into(
        &self,
        weight: &Tensor,
        input: &[f32],
        geometry: &Geometry,
        output: &mut Vec<f32>,
        scratch: &mut ProjectionScratch,
    ) -> Result<()> {
        self.project_group_into([weight], input, geometry, [output], scratch)
    }

    fn basis(&self, weight: &Tensor) -> (bool, bool) {
        let rotated = self.weights.contains(&weight.name);
        (
            rotated,
            rotated && self.grouped_values && weight.name.ends_with(".ssm_out.weight"),
        )
    }

    #[cfg(test)]
    pub(super) fn can_block_hadamard(&self, len: usize) -> bool {
        self.block >= 16
            && self.block.is_power_of_two()
            && len.is_multiple_of(self.block)
            && self.signs.get(&len).is_none_or(|signs| signs.len() >= len)
    }

    pub(super) fn signs_for(&self, weight: &Tensor, len: usize) -> Option<&[f32]> {
        if let Some(signs) = self.tensor_signs.get(&weight.name) {
            return Some(signs.as_slice());
        }
        self.signs.get(&len).map(Vec::as_slice)
    }

    pub(super) fn block_hadamard_for(&self, weight: &Tensor, len: usize) -> BlockHadamard<'_> {
        if self.block < 16 || !self.block.is_power_of_two() || !len.is_multiple_of(self.block) {
            return BlockHadamard::Ineligible;
        }
        let signs = self.signs_for(weight, len);
        if signs.is_some_and(|signs| signs.len() < len) {
            return BlockHadamard::Ineligible;
        }
        BlockHadamard::Eligible(signs)
    }

    pub(super) fn is_compacted_layer(&self, layer: usize) -> bool {
        self.compacted_ffn.compensations.contains_key(&layer)
    }

    pub(super) fn is_compacted_down(&self, down_weight: &Tensor) -> bool {
        self.tensor_signs.contains_key(&down_weight.name)
    }

    pub(super) fn compaction_compensation(
        &self,
        layer: usize,
    ) -> Option<&weight_patch::FfnCompensation> {
        self.compacted_ffn
            .compensations
            .get(&layer)
            .and_then(Option::as_ref)
    }

    #[expect(
        clippy::option_option,
        reason = "Outer Option indicates whether the FFN chain is eligible; inner Option<u32> carries the optional down-projection Hadamard block size."
    )]
    pub(super) fn ffn_chain_hadamard_block_for(&self, down_weight: &Tensor) -> Option<Option<u32>> {
        if self.is_compacted_down(down_weight) {
            return None;
        }
        let (rotated, grouped) = self.basis(down_weight);
        if !rotated {
            return Some(None);
        }
        if grouped {
            return None;
        }
        let len = down_weight.dimensions.first().copied()?;
        if self.block < 32 || !self.block.is_power_of_two() || !len.is_multiple_of(self.block) {
            return None;
        }
        if let Some(signs) = self.signs.get(&len)
            && (signs.len() < len
                || signs[..len]
                    .iter()
                    .any(|&s| s.to_bits() != 1.0_f32.to_bits()))
        {
            return None;
        }
        u32::try_from(self.block).ok().map(Some)
    }

    // The fixed-size group borrows one exact input slice for its whole scope.
    // Nothing is reused across calls, tokens, layers or failed evaluations.
    #[cfg(test)]
    fn project_group_into<const N: usize>(
        &self,
        weights: [&Tensor; N],
        input: &[f32],
        geometry: &Geometry,
        outputs: [&mut Vec<f32>; N],
        scratch: &mut ProjectionScratch,
    ) -> Result<()> {
        self.project_group_into_with_executor(weights, input, geometry, outputs, scratch, &mut None)
    }

    fn executor_claims_weight(
        executor: Option<&(impl crate::kernels::Pq2ProjectionExecutor + ?Sized)>,
        weight: &Tensor,
    ) -> bool {
        let Some(executor) = executor else {
            return false;
        };
        let columns = weight.dimensions.first().copied().unwrap_or(0);
        (matches!(weight.kind, crate::kernels::PQ2 | crate::kernels::PTQ1)
            && columns.is_multiple_of(128)
            && executor.supports_f32(weight))
            || (weight.kind == crate::kernels::PQ2
                && columns.is_multiple_of(256)
                && executor.supports(weight))
            || ((weight.kind == crate::kernels::PTQ1
                || (weight.kind == crate::kernels::PQ2 && !columns.is_multiple_of(256)))
                && executor.supports_q8(weight))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep scoped execution separate from CPU scratch and exact transform ownership."
    )]
    fn project_group_into_with_executor<const N: usize>(
        &self,
        weights: [&Tensor; N],
        input: &[f32],
        geometry: &Geometry,
        mut outputs: [&mut Vec<f32>; N],
        scratch: &mut ProjectionScratch,
        executor: &mut Option<&mut (dyn crate::kernels::Pq2ProjectionExecutor + '_)>,
    ) -> Result<()> {
        let mut pre_transformed = scratch.pre_transformed_len.take();
        let mut pre_transformed_grouped = std::mem::take(&mut scratch.pre_transformed_grouped);
        let mut shared_transformed_ready = false;
        let parallel_row_workers = scratch.matvec.row_workers() > 1;
        let result = (|| {
            if N > 4 {
                return Err(invalid("projection group exceeds four siblings"));
            }
            let mut completed = [false; N];
            if let Some(trellis) = &self.trellis {
                for (index, (weight, output)) in weights.iter().zip(outputs.iter_mut()).enumerate()
                {
                    if let Some(tw) = trellis.weights.get(&weight.name) {
                        if Self::executor_claims_weight(executor.as_deref(), weight) {
                            return Err(invalid(
                                "trellis weights cannot be offloaded to an external executor",
                            ));
                        }
                        crate::kernels::trellis::trellis_matvec_into(
                            tw,
                            input,
                            output,
                            scratch.matvec.requested_backend(),
                            scratch.matvec.row_parallelism(),
                            &mut scratch.trellis,
                        )?;
                        completed[index] = true;
                    }
                }
                if completed.iter().all(|&done| done) {
                    return Ok(());
                }
            }
            for index in 0..N {
                if completed[index] {
                    continue;
                }
                let basis = self.basis(weights[index]);
                let activation = if basis.0 {
                    let can_reuse = scratch.transformed.len() == input.len()
                        && ((!basis.1 && shared_transformed_ready)
                            || (pre_transformed == Some(input.len())
                                && pre_transformed_grouped == basis.1));
                    pre_transformed = None;
                    pre_transformed_grouped = false;
                    if !can_reuse {
                        self.transform_into_with_parallelism(
                            weights[index],
                            input,
                            geometry,
                            scratch.matvec.row_parallelism(),
                            &mut scratch.transformed,
                        )?;
                        #[cfg(test)]
                        {
                            scratch.transforms += 1;
                        }
                    }
                    shared_transformed_ready = !basis.1;
                    scratch.transformed.as_slice()
                } else {
                    input
                };
                let skip_cpu_quantization = executor.as_deref().is_some_and(|exec| {
                    weights
                        .iter()
                        .enumerate()
                        .skip(index)
                        .all(|(candidate, weight)| {
                            completed[candidate]
                                || self.basis(weight) != basis
                                || !scratch
                                    .matvec
                                    .shares_contract_with(weights[index], weight, exec)
                                    .unwrap_or(false)
                                || (matches!(
                                    weight.kind,
                                    crate::kernels::PQ2 | crate::kernels::PTQ1
                                ) && weight
                                    .dimensions
                                    .first()
                                    .is_some_and(|&cols| cols.is_multiple_of(128))
                                    && exec.supports_f32(weight))
                        })
                });
                let mut prepared = if let Some(exec) = executor.as_deref() {
                    if skip_cpu_quantization {
                        scratch.matvec.prepare_f32_executor_with(
                            weights[index],
                            activation,
                            exec,
                        )?
                    } else {
                        scratch
                            .matvec
                            .prepare_with_executor(weights[index], activation, exec)?
                    }
                } else if skip_cpu_quantization {
                    scratch
                        .matvec
                        .prepare_f32_executor(weights[index], activation)?
                } else {
                    scratch
                        .matvec
                        .prepare_borrowed(weights[index], activation)?
                };
                let group_len = weights[index..]
                    .iter()
                    .enumerate()
                    .take_while(|&(offset, w)| {
                        !completed[index + offset]
                            && self.basis(w) == basis
                            && executor
                                .as_deref()
                                .map_or_else(
                                    || prepared.is_compatible(w),
                                    |exec| prepared.is_compatible_with_executor(w, exec),
                                )
                                .unwrap_or(false)
                    })
                    .count();
                let f32_batch_len = if skip_cpu_quantization && let Some(exec) = executor.as_deref()
                {
                    let mixed_len = weights[index..]
                        .iter()
                        .enumerate()
                        .take_while(|&(offset, w)| {
                            !completed[index + offset]
                                && self.basis(w) == basis
                                && prepared
                                    .is_f32_executor_compatible_with(w, exec)
                                    .unwrap_or(false)
                                && exec.supports_f32(w)
                        })
                        .count();
                    if mixed_len >= 2 && exec.supports_f32_group(&weights[index..index + mixed_len])
                    {
                        mixed_len
                    } else if group_len >= 2
                        && group_len != mixed_len
                        && exec.supports_f32_group(&weights[index..index + group_len])
                    {
                        group_len
                    } else {
                        0
                    }
                } else {
                    0
                };
                if f32_batch_len >= 2
                    && let Some(executor) = executor.as_deref_mut()
                {
                    prepared.matvec_group_with_executor(
                        &weights[index..index + f32_batch_len],
                        &mut outputs[index..index + f32_batch_len],
                        executor,
                    )?;
                    completed[index..index + f32_batch_len].fill(true);
                    continue;
                }
                // Compatible CPU packed/BF16 siblings already share their exact
                // basis and activation preparation. Submit their row partitions
                // together, replacing one pool join per matrix with one join
                // per group. Other formats and external executors stay on
                // their existing independently checked execution paths.
                let cpu_group_len = weights[index..index + group_len]
                    .iter()
                    .take_while(|weight| weight.kind == weights[index].kind)
                    .count();
                if parallel_row_workers
                    && cpu_group_len >= 2
                    && matches!(
                        weights[index].kind,
                        crate::kernels::PQ2
                            | crate::kernels::PTQ1
                            | crate::kernels::BF16
                            | crate::kernels::F32
                            | crate::kernels::F16
                            | crate::kernels::Q4_0
                            | crate::kernels::Q8_0
                            | 10..=14
                    )
                    && !weights[index..index + cpu_group_len]
                        .iter()
                        .any(|weight| Self::executor_claims_weight(executor.as_deref(), weight))
                    && weights.iter().enumerate().skip(index + cpu_group_len).all(
                        |(candidate, weight)| {
                            completed[candidate]
                                || self.basis(weight) != basis
                                || !executor
                                    .as_deref()
                                    .map_or_else(
                                        || prepared.is_compatible(weight),
                                        |exec| prepared.is_compatible_with_executor(weight, exec),
                                    )
                                    .unwrap_or(false)
                        },
                    )
                {
                    let tensors = &weights[index..index + cpu_group_len];
                    let outputs = &mut outputs[index..index + cpu_group_len];
                    if weights[index].kind == crate::kernels::F32 {
                        prepared.matvec_f32_siblings_into(tensors, outputs)?;
                    } else if weights[index].kind == crate::kernels::BF16 {
                        prepared.matvec_bf16_siblings_into(tensors, outputs)?;
                    } else if weights[index].kind == crate::kernels::F16 {
                        prepared.matvec_f16_siblings_into(tensors, outputs)?;
                    } else if weights[index].kind == crate::kernels::Q4_0 {
                        prepared.matvec_q4_0_siblings_into(tensors, outputs)?;
                    } else if weights[index].kind == crate::kernels::Q8_0 {
                        prepared.matvec_q8_0_siblings_into(tensors, outputs)?;
                    } else if (10..=14).contains(&weights[index].kind) {
                        prepared.matvec_kquant_siblings_into(tensors, outputs)?;
                    } else if weights[index].kind == crate::kernels::PQ2
                        && weights[index].dimensions[0].is_multiple_of(256)
                    {
                        prepared.matvec_pq2_siblings_into(tensors, outputs)?;
                    } else {
                        prepared.matvec_q8_siblings_into(tensors, outputs)?;
                    }
                    completed[index..index + cpu_group_len].fill(true);
                    continue;
                }
                for (candidate, (weight, output)) in
                    weights.iter().zip(outputs.iter_mut()).enumerate()
                {
                    if !completed[candidate]
                        && self.basis(weight) == basis
                        && executor.as_deref().map_or_else(
                            || prepared.is_compatible(weight),
                            |exec| prepared.is_compatible_with_executor(weight, exec),
                        )?
                    {
                        if let Some(executor) = executor.as_deref_mut() {
                            prepared.matvec_with_executor(weight, output, executor)?;
                        } else {
                            prepared.matvec_into(weight, output)?;
                        }
                        completed[candidate] = true;
                    }
                }
            }
            Ok(())
        })();
        if result.is_err() {
            for output in &mut outputs {
                output.clear();
            }
        }
        result
    }

    fn transform_into(
        &self,
        weight: &Tensor,
        input: &[f32],
        geometry: &Geometry,
        transformed: &mut Vec<f32>,
    ) -> Result<()> {
        self.transform_into_with_parallelism(
            weight,
            input,
            geometry,
            &RowParallelism::default(),
            transformed,
        )
    }

    pub(super) fn grouped_block_hadamard_for(
        &self,
        weight: &Tensor,
        geometry: &Geometry,
    ) -> BlockHadamard<'_> {
        let len = geometry.value_width();
        if !self.weights.contains(&weight.name)
            || !self.grouped_values
            || !weight.name.ends_with(".ssm_out.weight")
            || self.block < 64
            || !self.block.is_power_of_two()
            || geometry.ssm_head == 0
            || !self.block.is_multiple_of(geometry.ssm_head)
            || len == 0
            || !len.is_multiple_of(self.block)
        {
            return BlockHadamard::Ineligible;
        }
        let signs = self.signs.get(&len).map(Vec::as_slice);
        if signs.is_some_and(|signs| signs.len() < len) {
            return BlockHadamard::Ineligible;
        }
        BlockHadamard::Eligible(signs)
    }

    pub(super) fn fuse_gdn_grouped_hadamard_48x8_signs(
        &self,
        weight: &Tensor,
        geometry: &Geometry,
    ) -> BlockHadamard<'_> {
        if geometry.ssm_values == 48
            && geometry.ssm_keys == 16
            && self.block == 1024
            && geometry.ssm_head == 128
            && geometry.value_width() == 48 * 128
        {
            self.grouped_block_hadamard_for(weight, geometry)
        } else {
            BlockHadamard::Ineligible
        }
    }

    #[cfg(test)]
    pub(super) fn can_fuse_gdn_grouped_hadamard_48x8(
        &self,
        weight: &Tensor,
        geometry: &Geometry,
    ) -> bool {
        matches!(
            self.fuse_gdn_grouped_hadamard_48x8_signs(weight, geometry),
            BlockHadamard::Eligible(_)
        )
    }

    pub(super) fn transform_grouped_strided_with_signs_into_with_parallelism(
        &self,
        input: &[f32],
        head_stride: usize,
        geometry: &Geometry,
        valid_signs: Option<&[f32]>,
        parallelism: &RowParallelism,
        transformed: &mut Vec<f32>,
    ) -> Result<()> {
        let len = geometry.value_width();
        resize_into(len, transformed)?;
        let repetitions = geometry.ssm_values / geometry.ssm_keys;
        let heads_per_block = self.block / geometry.ssm_head;
        if parallelism.workers() > 1 && self.block >= 256 && len >= self.block.saturating_mul(2) {
            return parallelism.update_chunks(transformed, self.block, |base_block, chunk| {
                for (local_idx, out_block) in chunk.chunks_exact_mut(self.block).enumerate() {
                    crate::kernels::hadamard_grouped_strided_block_into(
                        input,
                        head_stride,
                        valid_signs,
                        base_block + local_idx,
                        heads_per_block,
                        repetitions,
                        geometry.ssm_keys,
                        geometry.ssm_head,
                        out_block,
                    )?;
                }
                Ok(())
            });
        }
        for (block_idx, out_block) in transformed.chunks_exact_mut(self.block).enumerate() {
            crate::kernels::hadamard_grouped_strided_block_into(
                input,
                head_stride,
                valid_signs,
                block_idx,
                heads_per_block,
                repetitions,
                geometry.ssm_keys,
                geometry.ssm_head,
                out_block,
            )?;
        }
        Ok(())
    }

    fn transform_into_with_parallelism(
        &self,
        weight: &Tensor,
        input: &[f32],
        geometry: &Geometry,
        parallelism: &RowParallelism,
        transformed: &mut Vec<f32>,
    ) -> Result<()> {
        if self.grouped_values && weight.name.ends_with(".ssm_out.weight") {
            if let BlockHadamard::Eligible(valid_signs) =
                self.grouped_block_hadamard_for(weight, geometry)
                && input.len() == geometry.value_width()
            {
                return self.transform_grouped_strided_with_signs_into_with_parallelism(
                    input,
                    geometry.ssm_head,
                    geometry,
                    valid_signs,
                    parallelism,
                    transformed,
                );
            }
            resize_into(input.len(), transformed)?;
            let repetitions = geometry.ssm_values / geometry.ssm_keys;
            let valid_signs = self
                .signs
                .get(&input.len())
                .map(Vec::as_slice)
                .filter(|signs| signs.len() >= input.len());
            if let Some(signs) = valid_signs {
                for key in 0..geometry.ssm_keys {
                    for repeat in 0..repetitions {
                        let source = (repeat * geometry.ssm_keys + key) * geometry.ssm_head;
                        let target = (key * repetitions + repeat) * geometry.ssm_head;
                        mul_slice_into(
                            &input[source..source + geometry.ssm_head],
                            &signs[target..target + geometry.ssm_head],
                            &mut transformed[target..target + geometry.ssm_head],
                        );
                    }
                }
            } else {
                for key in 0..geometry.ssm_keys {
                    for repeat in 0..repetitions {
                        let source = (repeat * geometry.ssm_keys + key) * geometry.ssm_head;
                        let target = (key * repetitions + repeat) * geometry.ssm_head;
                        transformed[target..target + geometry.ssm_head]
                            .copy_from_slice(&input[source..source + geometry.ssm_head]);
                    }
                }
                self.sign(transformed);
            }
        } else {
            let signs = self.signs_for(weight, input.len());
            if self.block > 0
                && input.len().is_multiple_of(self.block)
                && signs.is_none_or(|signs| signs.len() >= input.len())
            {
                resize_into(input.len(), transformed)?;
                if parallelism.workers() > 1
                    && self.block >= 256
                    && input.len() >= self.block.saturating_mul(4)
                {
                    return parallelism.update_chunks(
                        transformed,
                        self.block,
                        |base_block, chunk| {
                            for (local_idx, out_block) in
                                chunk.chunks_exact_mut(self.block).enumerate()
                            {
                                let offset = (base_block + local_idx) * self.block;
                                let in_block = &input[offset..offset + self.block];
                                let sign_block = signs.map(|s| &s[offset..offset + self.block]);
                                crate::kernels::hadamard_into(in_block, sign_block, out_block)?;
                            }
                            Ok(())
                        },
                    );
                }
                for (block_idx, out_block) in transformed.chunks_exact_mut(self.block).enumerate() {
                    let offset = block_idx * self.block;
                    let in_block = &input[offset..offset + self.block];
                    let sign_block = signs.map(|s| &s[offset..offset + self.block]);
                    crate::kernels::hadamard_into(in_block, sign_block, out_block)?;
                }
                return Ok(());
            } else if let Some(signs) = signs {
                resize_into(input.len(), transformed)?;
                let overlap = input.len().min(signs.len());
                mul_slice_into(
                    &input[..overlap],
                    &signs[..overlap],
                    &mut transformed[..overlap],
                );
                if overlap < input.len() {
                    transformed[overlap..].copy_from_slice(&input[overlap..]);
                }
            } else {
                copy_into(input, transformed)?;
            }
        }
        self.rotate_with_parallelism(transformed, parallelism)?;
        Ok(())
    }

    fn sign(&self, input: &mut [f32]) {
        if let Some(signs) = self.signs.get(&input.len()) {
            let overlap = input.len().min(signs.len());
            mul_slice_in_place(&mut input[..overlap], &signs[..overlap]);
        }
    }

    fn rotate(&self, input: &mut [f32]) -> Result<()> {
        for block in input.chunks_exact_mut(self.block) {
            crate::kernels::hadamard(block)?;
        }
        Ok(())
    }

    fn rotate_with_parallelism(
        &self,
        input: &mut [f32],
        parallelism: &RowParallelism,
    ) -> Result<()> {
        if parallelism.workers() > 1
            && self.block >= 256
            && input.len() >= self.block.saturating_mul(16)
            && input.len().is_multiple_of(self.block)
        {
            return parallelism.update_chunks(input, self.block, |_, chunk| self.rotate(chunk));
        }
        self.rotate(input)
    }
}

/// Exact conversation state with shared immutable KV pages and an owned tail.
///
/// Convolution and recurrent payloads are copied exactly, without F16 rounding.
/// A zero-position checkpoint retains only provenance and metadata: construction
/// and reset establish empty KV and positive-zero recurrent/convolution state.
pub struct Qwen35Checkpoint {
    provenance: Arc<()>,
    identity: String,
    context_limit: usize,
    position: usize,
    mrope_position: usize,
    decode_step: Option<usize>,
    layers: Vec<LayerState>,
    projection_plan_digest: Option<[u8; 32]>,
}

/// One logical state component observed for full-model numerical qualification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StateComponent {
    /// One cached key token, reconstructed from the selected cache precision.
    Key(usize),
    /// One cached value token, reconstructed from the selected cache precision.
    Value(usize),
    /// Channel-major convolution history, oldest value first per channel.
    Convolution,
    /// GDN state in value-head, value-row, contiguous-key-column order.
    Recurrent,
}

/// Live decoder-state accounting at one observation, independent of process peaks.
///
/// Payload fields count committed elements, including packed per-head scales.
/// Storage includes live layer tables, buffer capacities and cache metadata;
/// referenced pages are charged in full even when a checkpoint shares them.
/// Model weights, graph/workspace scratch, external checkpoints, allocator
/// overhead and accelerator/process allocations are excluded. Full-context KV
/// is a calculated payload bound, not allocated storage or a measured saving.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StateMemory {
    /// Committed token position shared by the live layers.
    pub position: usize,
    /// Configured total context bound.
    pub context_tokens: usize,
    /// Committed key/value payload, including quantized record scales.
    pub kv_payload_bytes: usize,
    /// Maximum key/value payload at the configured context, excluding metadata.
    pub full_context_kv_payload_bytes: usize,
    /// Live FP32 recurrent and convolution element payload.
    pub recurrent_payload_bytes: usize,
    /// Live layer tables, state buffer capacities and cache metadata.
    pub live_state_storage_bytes: usize,
}

/// Native decoder for the supported Qwen3.5 dense text graph.
///
/// The exact pinned Swift artifact uses its compiled Windows ARM64 arithmetic
/// contract. Other model identities retain the scalar source-order reference.
pub struct Qwen35 {
    provenance: Arc<()>,
    identity: String,
    geometry: Geometry,
    arithmetic: Arithmetic,
    embedding: EmbeddingSource,
    output: OutputHead,
    output_norm: Vec<f32>,
    transforms: Transforms,
    multi_rank_adapter: Option<MultiRankAdapter>,
    multi_rank_adapter_scale: f32,
    residual_projection: Option<ResidualProjection>,
    residual_projection_config: ResidualProjectionConfig,
    layers: Vec<Layer>,
    state: Vec<LayerState>,
    workspace: Workspace,
    context_limit: usize,
    position: usize,
    mrope_position: usize,
    state_consistent: bool,
    vocabulary: usize,
    kv_cache_policy: KvCachePolicy,
    narrow_last_layer: bool,
    tiled_prefill: Option<prefill::TiledPrefill>,
    projection_executor: Option<Box<dyn crate::kernels::Pq2ProjectionExecutor + Send>>,
}

impl Qwen35 {
    /// Borrows each logical state component for numerical qualification.
    ///
    /// The callback receives the block index and component. Recurrent and
    /// convolution slices borrow committed state directly. Each cached token
    /// uses bounded, fallibly allocated storage to reconstruct its selected
    /// FP16 or rotated packed representation as F32.
    /// No observation can mutate state, and callback errors leave state intact.
    /// This supplies no state-import or portable checkpoint contract.
    ///
    /// # Errors
    /// Returns allocation or observer errors without modifying decoder state.
    pub fn visit_state(
        &self,
        observer: &mut impl FnMut(usize, StateComponent, &[f32]) -> Result<()>,
    ) -> Result<()> {
        if self.has_pending_folded_verification() {
            return Err(invalid(
                "cannot observe decoder state with pending folded verification",
            ));
        }
        let mut row = Vec::new();
        for (index, state) in self.state.iter().enumerate() {
            match state {
                LayerState::Full { keys, values } => {
                    for (cache, key) in [(keys, true), (values, false)] {
                        if cache.packed.is_some() {
                            cache.observe_packed(|position, values| {
                                let component = if key {
                                    StateComponent::Key(position)
                                } else {
                                    StateComponent::Value(position)
                                };
                                observer(index, component, values)
                            })?;
                            continue;
                        }
                        for (position, values) in cache.tokens().enumerate() {
                            row.clear();
                            row.try_reserve_exact(values.len())?;
                            row.extend(values.iter().copied().map(half_to_float));
                            let component = if key {
                                StateComponent::Key(position)
                            } else {
                                StateComponent::Value(position)
                            };
                            observer(index, component, &row)?;
                        }
                    }
                }
                LayerState::Recurrent {
                    convolution,
                    matrix,
                } => {
                    observer(index, StateComponent::Convolution, convolution)?;
                    observer(index, StateComponent::Recurrent, matrix)?;
                }
            }
        }
        Ok(())
    }

    /// Validates model contracts and cache bounds before allocating decoder state.
    ///
    /// Uses [`MatvecBackend::Auto`] with per-operation scalar fallback.
    ///
    /// # Errors
    /// Returns an error for malformed tensors, unsupported graph variants, or
    /// a context/state allocation beyond the native runtime's explicit bounds.
    pub fn new(model: Model, context_limit: usize) -> Result<Self> {
        Self::with_backend(model, context_limit, MatvecBackend::Auto)
    }

    /// Validates and creates a decoder with an explicit packed-matrix kernel request.
    ///
    /// Selection applies to every projection, including grouped siblings and the
    /// output head. Unsupported builds, targets and tensor formats fall back to
    /// scalar for each operation, matching [`MatvecScratch::with_backend`]. Other
    /// graph operations retain their reference arithmetic. The request does not
    /// establish whole-model SIMD parity or performance qualification.
    ///
    /// # Errors
    /// Returns the same model validation and allocation errors as [`Self::new`].
    pub fn with_backend(
        model: Model,
        context_limit: usize,
        backend: MatvecBackend,
    ) -> Result<Self> {
        Self::with_state_budget(model, context_limit, MAX_STATE_BYTES, backend)
    }

    /// Constructs a decoder with an optional multi-rank adapter and an explicit KV cache policy.
    ///
    /// # Errors
    /// Rejects invalid scales, mismatched adapter base identities, disallowed or
    /// out-of-graph adapter targets, invalid KV policies, and model loading errors.
    pub fn with_adapters_and_kv(
        model: Model,
        context_limit: usize,
        state_budget_bytes: usize,
        backend: MatvecBackend,
        multi_rank_adapter: Option<(MultiRankAdapter, f32)>,
        kv_cache_policy: KvCachePolicy,
    ) -> Result<Self> {
        Self::with_adapters_and_kv_scope(
            model,
            context_limit,
            state_budget_bytes,
            backend,
            multi_rank_adapter,
            kv_cache_policy,
            false,
        )
    }

    /// Constructs a decoder from a selectively loaded [`CompactedFfnModel`](crate::model::CompactedFfnModel)
    /// with an optional multi-rank adapter and explicit KV cache policy.
    ///
    /// # Errors
    /// Rejects non-Swift FFN geometry/transforms, invalid scales, mismatched
    /// adapter base identities, gate/up adapters on compacted layers, invalid
    /// KV policies, and model/allocation errors.
    pub fn from_compacted_ffn(
        compacted: crate::model::CompactedFfnModel,
        context_limit: usize,
        state_budget_bytes: usize,
        backend: MatvecBackend,
        multi_rank_adapter: Option<(MultiRankAdapter, f32)>,
        kv_cache_policy: KvCachePolicy,
    ) -> Result<Self> {
        Self::from_compacted_ffn_scope(
            compacted,
            context_limit,
            state_budget_bytes,
            backend,
            multi_rank_adapter,
            kv_cache_policy,
            false,
        )
    }

    fn from_compacted_ffn_scope(
        compacted: crate::model::CompactedFfnModel,
        context_limit: usize,
        state_budget_bytes: usize,
        backend: MatvecBackend,
        multi_rank_adapter: Option<(MultiRankAdapter, f32)>,
        kv_cache_policy: KvCachePolicy,
        swift_full_state: bool,
    ) -> Result<Self> {
        let (model, plan, omitted_payload_bytes, _loading_identity) = compacted.into_parts();
        if let Some((adapter, scale)) = &multi_rank_adapter {
            MultiRankAdapter::validate_scale(*scale)?;
            if adapter.base_identity() != model.identity {
                return Err(invalid("multi-rank adapter belongs to another base model"));
            }
        }
        let mut graph = Self::with_state_budget_and_kv_scope_inner(
            model,
            context_limit,
            state_budget_bytes,
            backend,
            kv_cache_policy,
            swift_full_state,
            Some((&plan, omitted_payload_bytes)),
        )?;
        if let Some((adapter, scale)) = multi_rank_adapter {
            graph.attach_multi_rank_adapter(adapter, scale, Some(&plan))?;
        }
        Ok(graph)
    }

    fn attach_multi_rank_adapter(
        &mut self,
        mut adapter: MultiRankAdapter,
        scale: f32,
        compacted_plan: Option<&weight_patch::CompactedFfnPlan>,
    ) -> Result<()> {
        let normalized = MultiRankAdapter::normalize_scale(scale);
        let mut to_compact: Vec<(usize, &[usize])> = Vec::new();
        for target in adapter.targets() {
            let in_graph = self.layers.iter().any(|layer| {
                target == layer.down.name
                    || target == layer.gate.name
                    || target == layer.up.name
                    || match &layer.attention {
                        Attention::Full(weights) => {
                            target == weights.query.name
                                || target == weights.key.name
                                || target == weights.value.name
                                || target == weights.output.name
                        }
                        Attention::Recurrent(weights) => {
                            target == weights.qkv.name
                                || target == weights.gate.name
                                || target == weights.beta.name
                                || target == weights.alpha.name
                        }
                    }
            });
            if !in_graph {
                return Err(invalid(
                    "multi-rank adapter target is outside the supported live graph",
                ));
            }
            if let Some(plan) = compacted_plan
                && let Some((layer_idx, role)) = weight_patch::parse_ffn_tensor_name(target)
                && let Some(entry) = plan.layer_entry(layer_idx)
            {
                match role {
                    weight_patch::FfnTensorRole::Gate | weight_patch::FfnTensorRole::Up => {
                        return Err(invalid(
                            "multi-rank gate/up adapters are unsupported on compacted FFN layers",
                        ));
                    }
                    weight_patch::FfnTensorRole::Down => {
                        let expected_compacted = (weight_patch::COMPACTED_FFN_GROUP_COUNT
                            - entry.omitted_groups.len())
                            * weight_patch::COMPACTED_FFN_GROUP_WIDTH;
                        match adapter.target_in_features(target) {
                            Some(weight_patch::COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH) => {
                                to_compact.push((layer_idx, entry.omitted_groups.as_slice()));
                            }
                            Some(width) if width == expected_compacted => {}
                            _ => {
                                return Err(invalid(
                                    "multi-rank adapter ffn_down input width mismatch on compacted layer",
                                ));
                            }
                        }
                    }
                }
            }
        }
        if !to_compact.is_empty() {
            adapter = adapter.compact_ffn_down_layers(&to_compact)?;
        }
        let identity = self.build_extended_identity(
            Some((&adapter, normalized)),
            self.residual_projection
                .as_ref()
                .map(|proj| (proj, self.residual_projection_config)),
            self.transforms.compacted_ffn.identity_suffix.as_deref(),
        )?;
        self.identity = identity;
        self.multi_rank_adapter = Some(adapter);
        self.multi_rank_adapter_scale = normalized;
        Ok(())
    }

    fn with_adapters_and_kv_scope(
        model: Model,
        context_limit: usize,
        state_budget_bytes: usize,
        backend: MatvecBackend,
        multi_rank_adapter: Option<(MultiRankAdapter, f32)>,
        kv_cache_policy: KvCachePolicy,
        swift_full_state: bool,
    ) -> Result<Self> {
        if let Some((adapter, scale)) = &multi_rank_adapter {
            MultiRankAdapter::validate_scale(*scale)?;
            if adapter.base_identity() != model.identity {
                return Err(invalid("multi-rank adapter belongs to another base model"));
            }
        }
        let mut graph = Self::with_state_budget_and_kv_scope(
            model,
            context_limit,
            state_budget_bytes,
            backend,
            kv_cache_policy,
            swift_full_state,
        )?;
        if let Some((adapter, scale)) = multi_rank_adapter {
            graph.attach_multi_rank_adapter(adapter, scale, None)?;
        }
        Ok(graph)
    }

    const fn adapters(&self) -> ActiveAdapters<'_> {
        ActiveAdapters {
            multi_rank: self.multi_rank_adapter.as_ref(),
            multi_rank_scale: self.multi_rank_adapter_scale,
            residual_projection: self.residual_projection.as_ref(),
            residual_projection_config: self.residual_projection_config,
            decode_step: self.active_decode_step(),
        }
    }

    /// Current per-turn autoregressive decode step (`None` during prompt prefill).
    #[must_use]
    pub const fn decode_step(&self) -> Option<usize> {
        self.active_decode_step()
    }

    /// Sets or clears the explicit per-turn autoregressive decode step (`None` for prefill).
    ///
    /// Clears any automatic turn prompt-length boundary so callers driving `Qwen35`
    /// directly control when decode begins.
    pub const fn set_decode_step(&mut self, decode_step: Option<usize>) {
        self.workspace.decode_step = decode_step;
        self.workspace.turn_prompt_tokens = None;
    }

    pub(crate) const fn active_decode_step(&self) -> Option<usize> {
        match self.workspace.turn_prompt_tokens {
            Some(prompt_len) => self.position.checked_sub(prompt_len),
            None => self.workspace.decode_step,
        }
    }

    pub(crate) const fn sync_decode_step_after_advance(&mut self, advance: usize) {
        if let Some(prompt_len) = self.workspace.turn_prompt_tokens {
            self.workspace.decode_step = self.position.checked_sub(prompt_len);
        } else if let Some(step) = &mut self.workspace.decode_step {
            *step = step.saturating_add(advance);
        }
    }

    #[cfg(any(test, feature = "cli"))]
    pub(crate) const fn decode_turn_state(&self) -> (Option<usize>, Option<usize>) {
        (
            self.workspace.decode_step,
            self.workspace.turn_prompt_tokens,
        )
    }

    pub(crate) const fn begin_decode_turn(&mut self, prompt_tokens: usize) {
        self.workspace.turn_prompt_tokens = Some(prompt_tokens);
        self.workspace.decode_step = self.position.checked_sub(prompt_tokens);
    }

    #[cfg(any(test, feature = "cli"))]
    pub(crate) const fn finish_decode_turn(&mut self) {
        self.workspace.decode_step = self.active_decode_step();
        self.workspace.turn_prompt_tokens = None;
    }

    #[cfg(any(test, feature = "cli"))]
    pub(crate) const fn restore_decode_turn_state(
        &mut self,
        saved: (Option<usize>, Option<usize>),
    ) {
        self.workspace.decode_step = saved.0;
        self.workspace.turn_prompt_tokens = saved.1;
    }

    /// Number of transformer layers in this decoder graph.
    #[must_use]
    pub const fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Hidden residual stream dimension (embedding width) of this decoder graph.
    #[must_use]
    pub const fn embedding_dim(&self) -> usize {
        self.geometry.embedding
    }

    /// Current multi-rank correction scale, or `None` when no multi-rank adapter is loaded.
    #[must_use]
    pub const fn multi_rank_adapter_scale(&self) -> Option<f32> {
        if self.multi_rank_adapter.is_some() {
            Some(self.multi_rank_adapter_scale)
        } else {
            None
        }
    }

    /// Current runtime residual projection configuration, or `None` when none is loaded.
    #[must_use]
    pub const fn residual_projection_config(&self) -> Option<ResidualProjectionConfig> {
        if self.residual_projection.is_some() {
            Some(self.residual_projection_config)
        } else {
            None
        }
    }

    /// Current runtime residual projection scale, or `None` when none is loaded.
    #[must_use]
    pub const fn residual_projection_scale(&self) -> Option<f32> {
        if self.residual_projection.is_some() {
            Some(self.residual_projection_config.alpha)
        } else {
            None
        }
    }

    /// Verified raw direction SHA-256 hex digest when a residual projection is attached.
    #[must_use]
    pub fn residual_projection_sha256(&self) -> Option<&str> {
        self.residual_projection
            .as_ref()
            .map(ResidualProjection::raw_sha256)
    }

    /// Returns `true` when the attached residual projection is a v2 `SB2STR02` bundle.
    #[must_use]
    pub fn residual_projection_is_v2(&self) -> bool {
        self.residual_projection
            .as_ref()
            .is_some_and(ResidualProjection::is_bundle_v2)
    }

    /// Returns `true` when the attached v2 `SB2STR02` bundle sets `default_norm_preserving`.
    #[must_use]
    pub fn residual_projection_default_norm_preserving(&self) -> bool {
        self.residual_projection
            .as_ref()
            .and_then(ResidualProjection::bundle)
            .is_some_and(ResidualSteeringBundle::default_norm_preserving)
    }

    /// Consumes an empty decoder and attaches a verified runtime [`ResidualProjection`].
    ///
    /// Preserves checkpoints isolation by binding the direction digest and validated
    /// configuration into `identity` and renewing `provenance`.
    ///
    /// # Errors
    /// Rejects nonempty/inconsistent graphs, embedding width mismatches, or invalid configs.
    pub fn with_residual_projection(
        mut self,
        projection: ResidualProjection,
        config: ResidualProjectionConfig,
    ) -> Result<Self> {
        if self.position != 0 || !self.state_consistent {
            return Err(invalid(
                "attaching a residual projection requires an empty consistent graph",
            ));
        }
        if projection.dim() != self.geometry.embedding {
            return Err(invalid(
                "residual projection dimension does not match model embedding width",
            ));
        }
        if let Some(bundle) = projection.bundle()
            && bundle.num_layers() != self.layers.len()
        {
            return Err(invalid(
                "SB2STR02 bundle layer count does not match model decoder layer count",
            ));
        }
        let validated = config.validate(self.layers.len())?;
        if projection.is_bundle_v2() && validated.threshold.is_some() {
            return Err(invalid(
                "v2 residual steering bundle does not accept global threshold",
            ));
        }
        let identity = self.build_extended_identity(
            self.multi_rank_adapter
                .as_ref()
                .map(|adapter| (adapter, self.multi_rank_adapter_scale)),
            Some((&projection, validated)),
            self.transforms.compacted_ffn.identity_suffix.as_deref(),
        )?;
        self.residual_projection = Some(projection);
        self.residual_projection_config = validated;
        self.identity = identity;
        self.provenance = Arc::new(());
        Ok(self)
    }

    /// Net packed FFN weight bytes reclaimed by [`Self::with_compacted_ffn`].
    #[must_use]
    pub const fn compacted_ffn_saved_bytes(&self) -> usize {
        self.transforms.compacted_ffn.saved_bytes
    }

    fn base_identity_before_extensions(&self) -> Result<&str> {
        if self.multi_rank_adapter.is_some() && !self.identity.contains(":multi-rank-lora-v1:") {
            return Err(invalid(
                "multi-rank graph identity is missing its adapter contract",
            ));
        }
        if self.residual_projection.is_some()
            && !self.identity.contains(":residual-proj-v1:")
            && !self.identity.contains(":residual-proj-v2:")
        {
            return Err(invalid(
                "residual projection graph identity is missing its adapter contract",
            ));
        }
        let cutoff = [
            ":multi-rank-lora-v1:",
            ":residual-proj-v1:",
            ":residual-proj-v2:",
            ":w8-compacted-ffn-v1:",
            ":w8-selective-compacted-ffn-v1:",
            ":cpu-tiled-ffn-v1:",
        ]
        .into_iter()
        .filter_map(|marker| self.identity.find(marker))
        .min()
        .unwrap_or(self.identity.len());
        Ok(&self.identity[..cutoff])
    }

    fn build_extended_identity(
        &self,
        multi_rank: Option<(&MultiRankAdapter, f32)>,
        residual_projection: Option<(&ResidualProjection, ResidualProjectionConfig)>,
        compacted_suffix: Option<&str>,
    ) -> Result<String> {
        let base_identity = self.base_identity_before_extensions()?;
        let mr_extra = multi_rank.map_or(0, |(adapter, _)| adapter.execution_identity().len() + 32);
        let rp_extra =
            residual_projection.map_or(0, |(proj, _)| proj.execution_identity().len() + 80);
        let compact_extra = compacted_suffix.map_or(0, str::len);
        let mut identity = String::new();
        identity.try_reserve_exact(base_identity.len() + mr_extra + rp_extra + compact_extra)?;
        identity.push_str(base_identity);
        if let Some((adapter, scale)) = multi_rank {
            write!(
                identity,
                ":multi-rank-lora-v1:{}:{:08x}",
                adapter.execution_identity(),
                scale.to_bits()
            )?;
        }
        if let Some((proj, cfg)) = residual_projection {
            let layer_min = cfg
                .layer_min
                .map_or_else(|| "all".to_owned(), |value| value.to_string());
            let layer_max = cfg
                .layer_max
                .map_or_else(|| "all".to_owned(), |value| value.to_string());
            let tag = if proj.is_bundle_v2() {
                ":residual-proj-v2:"
            } else {
                ":residual-proj-v1:"
            };
            write!(
                identity,
                "{tag}{}:{:08x}:{:02x}:{layer_min}:{layer_max}",
                proj.execution_identity(),
                cfg.alpha.to_bits(),
                cfg.identity_flags(),
            )?;
            if let Some(tau) = cfg.threshold {
                let tau_bytes = tau.to_bits().to_le_bytes();
                write!(
                    identity,
                    ":tau:{:02x}{:02x}{:02x}{:02x}",
                    tau_bytes[0], tau_bytes[1], tau_bytes[2], tau_bytes[3]
                )?;
            }
        }
        if let Some(suffix) = compacted_suffix {
            identity.push_str(suffix);
        }
        self.append_tiled_prefill_identity(&mut identity)?;
        Ok(identity)
    }

    fn stage_compacted_ffn_layers(
        &self,
        plan: &weight_patch::CompactedFfnPlan,
        full_ffn_signs: &[f32],
    ) -> Result<(Vec<StagedFfnCompaction>, usize)> {
        let mut staged = Vec::new();
        staged.try_reserve_exact(plan.layers().len())?;
        let mut saved_bytes = 0_usize;

        for entry in plan.layers() {
            let layer = self
                .layers
                .get(entry.layer)
                .ok_or_else(|| invalid("compacted FFN layer is outside the graph"))?;
            if layer.gate.dimensions
                != [
                    weight_patch::COMPACTED_FFN_HIDDEN_WIDTH,
                    weight_patch::COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH,
                ]
                || layer.up.dimensions
                    != [
                        weight_patch::COMPACTED_FFN_HIDDEN_WIDTH,
                        weight_patch::COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH,
                    ]
                || layer.down.dimensions
                    != [
                        weight_patch::COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH,
                        weight_patch::COMPACTED_FFN_HIDDEN_WIDTH,
                    ]
                || self.transforms.basis(&layer.down) != (true, false)
            {
                return Err(invalid(
                    "compacted FFN layer weights do not match Swift block-1024 geometry",
                ));
            }
            if let Some(compensation) = &entry.compensation {
                weight_patch::validate_compensation_dimensions(
                    compensation,
                    layer.up.dimensions[0],
                    layer.down.dimensions[1],
                )?;
            }
            let gate = weight_patch::compact_gate_up_rows(&layer.gate, &entry.omitted_groups)?;
            let up = weight_patch::compact_gate_up_rows(&layer.up, &entry.omitted_groups)?;
            let down = weight_patch::compact_down_cols(&layer.down, &entry.omitted_groups)?;
            let signs = weight_patch::compact_signs(full_ffn_signs, &entry.omitted_groups)?;
            let original_bytes =
                layer.gate.data.len() + layer.up.data.len() + layer.down.data.len();
            let compacted_bytes = gate.data.len() + up.data.len() + down.data.len();
            saved_bytes = saved_bytes
                .checked_add(original_bytes.saturating_sub(compacted_bytes))
                .ok_or_else(|| invalid("compacted FFN saved byte count overflow"))?;
            staged.push(StagedFfnCompaction {
                layer: entry.layer,
                gate,
                up,
                down,
                signs,
            });
        }

        Ok((staged, saved_bytes))
    }

    /// Consumes an empty decoder and physically compacts selected Swift FFN layers.
    ///
    /// For each layer in `plan`, removes `1..=16` `1,024`-element Hadamard groups
    /// from `ffn_gate.weight`, `ffn_up.weight`, and `ffn_down.weight`, slices the
    /// per-layer `17,408`-element Hadamard signs to the retained width, compacts any
    /// surviving `ffn_down` low-rank adapters, and optionally installs normalized
    /// recovery factors [`weight_patch::FfnCompensation`]. Original full-layer FFN
    /// buffers are dropped and `identity` / checkpoint provenance are invalidated.
    ///
    /// # Errors
    /// Rejects nonempty, already-compacted, or executor-attached graphs, layers
    /// outside the graph, non-Swift FFN geometry/transforms, unsupported adapter
    /// targets on compacted layers, and allocation or hashing failures.
    pub fn with_compacted_ffn(mut self, plan: weight_patch::CompactedFfnPlan) -> Result<Self> {
        if self.position != 0
            || !self.state_consistent
            || self.transforms.compacted_ffn.identity_suffix.is_some()
            || self.projection_executor.is_some()
        {
            return Err(invalid(
                "compacted FFN requires an empty uncompacted graph without a projection executor",
            ));
        }
        if self.geometry.embedding != weight_patch::COMPACTED_FFN_HIDDEN_WIDTH
            || self.geometry.feed_forward != weight_patch::COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH
            || self.transforms.block != weight_patch::COMPACTED_FFN_GROUP_WIDTH
        {
            return Err(invalid(
                "compacted FFN requires the pinned Swift block-1024 FFN architecture",
            ));
        }
        let full_signs_sha256 = weight_patch::swift_omission_signs_sha256(&self.transforms)?;
        let full_ffn_signs = self
            .transforms
            .signs
            .get(&weight_patch::COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH)
            .ok_or_else(|| invalid("compacted FFN requires complete Swift 17,408 FFN signs"))?;
        let (staged, saved_bytes) = self.stage_compacted_ffn_layers(&plan, full_ffn_signs)?;
        let layer_omissions: Vec<(usize, &[usize])> = plan
            .layers()
            .iter()
            .map(|entry| (entry.layer, entry.omitted_groups.as_slice()))
            .collect();

        let compacted_mr = self
            .multi_rank_adapter
            .as_ref()
            .map(|adapter| adapter.compact_ffn_down_layers(&layer_omissions))
            .transpose()?;
        let plan_digest = weight_patch::plan_identity_sha256(&plan, &full_signs_sha256)?;
        let compacted_suffix = format!(":{}:{plan_digest}", weight_patch::COMPACTED_FFN_PROFILE);
        let new_identity = self.build_extended_identity(
            compacted_mr
                .as_ref()
                .map(|adapter| (adapter, self.multi_rank_adapter_scale)),
            self.residual_projection
                .as_ref()
                .map(|proj| (proj, self.residual_projection_config)),
            Some(&compacted_suffix),
        )?;

        let mut compensations = BTreeMap::new();
        for (item, entry) in staged.into_iter().zip(plan.into_layers()) {
            let layer = &mut self.layers[item.layer];
            let down_name = layer.down.name.clone();
            layer.gate = item.gate;
            layer.up = item.up;
            layer.down = item.down;
            self.transforms.tensor_signs.insert(down_name, item.signs);
            compensations.insert(item.layer, entry.compensation);
        }
        self.transforms.compacted_ffn = weight_patch::CompactedFfnRuntime {
            saved_bytes,
            identity_suffix: Some(compacted_suffix),
            compensations,
        };
        if let Some(adapter) = compacted_mr {
            self.multi_rank_adapter = Some(adapter);
        }
        self.identity = new_identity;
        self.provenance = Arc::new(());
        Ok(self)
    }

    /// Clears all live state and updates the active multi-rank adapter scale.
    ///
    /// Preserves loaded weights/factors and any active residual projection config,
    /// and renews checkpoint provenance so prior checkpoints cannot be restored
    /// across any adapter-scale transition.
    ///
    /// # Errors
    /// Rejects scale arguments that do not match the loaded adapter set, scales
    /// outside finite `0..=2`, malformed graph identity, or allocation failures.
    pub fn reset_with_adapter_scales(&mut self, multi_rank_scale: Option<f32>) -> Result<()> {
        if self.multi_rank_adapter.is_none() {
            return Err(invalid(
                "adapter scale requires a loaded multi-rank adapter",
            ));
        }
        let residual_cfg = self
            .residual_projection
            .as_ref()
            .map(|_| self.residual_projection_config);
        self.reset_with_adapters(multi_rank_scale, residual_cfg)
    }

    /// Clears all live state and updates the active residual projection configuration.
    ///
    /// Preserves any loaded multi-rank adapter scale and renews checkpoint provenance.
    ///
    /// # Errors
    /// Rejects when no residual projection is loaded or when `config` fails validation.
    pub fn reset_with_residual_projection(
        &mut self,
        config: ResidualProjectionConfig,
    ) -> Result<()> {
        if self.residual_projection.is_none() {
            return Err(invalid(
                "residual projection config update requires a loaded direction",
            ));
        }
        let mr_scale = self
            .multi_rank_adapter
            .as_ref()
            .map(|_| self.multi_rank_adapter_scale);
        self.reset_with_adapters(mr_scale, Some(config))
    }

    /// Clears all live state and updates both multi-rank `LoRA` and residual projection settings.
    ///
    /// # Errors
    /// Rejects missing loaded adapters for supplied settings, out-of-range scales or layer bounds,
    /// malformed graph identity, or allocation failures.
    pub fn reset_with_adapters(
        &mut self,
        multi_rank_scale: Option<f32>,
        residual_config: Option<ResidualProjectionConfig>,
    ) -> Result<()> {
        if self.multi_rank_adapter.is_none() && self.residual_projection.is_none() {
            return Err(invalid("adapter scale requires a loaded adapter"));
        }
        let resolved_mr = match (&self.multi_rank_adapter, multi_rank_scale) {
            (Some(_), Some(scale)) => {
                MultiRankAdapter::validate_scale(scale)?;
                Some(MultiRankAdapter::normalize_scale(scale))
            }
            (Some(_), None) => {
                return Err(invalid("multi-rank adapter requires a multi-rank scale"));
            }
            (None, Some(_)) => {
                return Err(invalid(
                    "multi-rank scale requires a loaded multi-rank adapter",
                ));
            }
            (None, None) => None,
        };
        let resolved_rp = match (&self.residual_projection, residual_config) {
            (Some(proj), Some(cfg)) => {
                let validated = cfg.validate(self.layers.len())?;
                if proj.is_bundle_v2() && validated.threshold.is_some() {
                    return Err(invalid(
                        "v2 residual steering bundle does not accept global threshold",
                    ));
                }
                Some(validated)
            }
            (Some(_), None) => {
                return Err(invalid(
                    "residual projection requires a residual projection config",
                ));
            }
            (None, Some(_)) => {
                return Err(invalid(
                    "residual projection config requires a loaded residual direction",
                ));
            }
            (None, None) => None,
        };

        let identity = self.build_extended_identity(
            self.multi_rank_adapter.as_ref().zip(resolved_mr),
            self.residual_projection.as_ref().zip(resolved_rp),
            self.transforms.compacted_ffn.identity_suffix.as_deref(),
        )?;
        let provenance = Arc::new(());
        self.reset()?;
        self.identity = identity;
        if let Some(scale) = resolved_mr {
            self.multi_rank_adapter_scale = scale;
        }
        if let Some(cfg) = resolved_rp {
            self.residual_projection_config = cfg;
        }
        self.provenance = provenance;
        Ok(())
    }

    /// Creates a decoder within an explicit maximum live-state payload budget.
    ///
    /// Admission charges full-context FP16 K/V plus F32 convolution/recurrent
    /// elements before allocating decoder state. KV allocation remains lazy;
    /// completed pages hold up to 64 tokens and never copy their payload when
    /// sealed or restored. Checkpoints share those immutable pages and copy the
    /// bounded tail plus exact F32 recurrent state. Snapshot admission charges
    /// each referenced page in full, conservatively overcounting shared pages.
    /// The live-state budget excludes model storage, graph scratch, checkpoints,
    /// page-table/Arc metadata and allocator overhead; it does not bound process
    /// memory. Kernel selection follows [`Self::with_backend`].
    ///
    /// # Errors
    /// Rejects zero budgets, budgets above [`MAX_STATE_BYTES`], a graph whose
    /// maximum live-state element payload exceeds the budget, and the same
    /// malformed model/allocation errors as [`Self::new`].
    pub fn with_state_budget(
        model: Model,
        context_limit: usize,
        state_budget_bytes: usize,
        backend: MatvecBackend,
    ) -> Result<Self> {
        Self::with_state_budget_and_kv(
            model,
            context_limit,
            state_budget_bytes,
            backend,
            KvCachePolicy::F16,
        )
    }

    /// Constructs a graph with explicit immutable KV precision and storage bounds.
    ///
    /// Rotated 256-channel profiles change full-attention numerics, cache bytes
    /// and graph identity. They do not compress F32 recurrent state or qualify
    /// quality/performance on Snapdragon X1 or X2. FP16 remains the default.
    ///
    /// # Errors
    /// Rejects unsupported head dimensions and the ordinary graph/budget errors.
    pub fn with_state_budget_and_kv(
        model: Model,
        context_limit: usize,
        state_budget_bytes: usize,
        backend: MatvecBackend,
        kv_cache_policy: KvCachePolicy,
    ) -> Result<Self> {
        Self::with_state_budget_and_kv_scope(
            model,
            context_limit,
            state_budget_bytes,
            backend,
            kv_cache_policy,
            false,
        )
    }

    /// Release-bundle control constructor exposing the scoped Swift state budget check.
    ///
    /// # Errors
    /// Rejects invalid budgets, geometries, or incompatible multi-rank adapters.
    #[doc(hidden)]
    pub fn with_state_budget_and_adapters_scope(
        model: Model,
        context_limit: usize,
        state_budget_bytes: usize,
        backend: MatvecBackend,
        kv_cache_policy: KvCachePolicy,
        multi_rank_adapter: Option<(MultiRankAdapter, f32)>,
    ) -> Result<Self> {
        if multi_rank_adapter.is_some() {
            Self::with_adapters_and_kv_scope(
                model,
                context_limit,
                state_budget_bytes,
                backend,
                multi_rank_adapter,
                kv_cache_policy,
                true,
            )
        } else {
            Self::with_state_budget_and_kv_scope(
                model,
                context_limit,
                state_budget_bytes,
                backend,
                kv_cache_policy,
                true,
            )
        }
    }

    fn with_state_budget_and_kv_scope(
        model: Model,
        context_limit: usize,
        state_budget_bytes: usize,
        backend: MatvecBackend,
        kv_cache_policy: KvCachePolicy,
        swift_full_state: bool,
    ) -> Result<Self> {
        Self::with_state_budget_and_kv_scope_inner(
            model,
            context_limit,
            state_budget_bytes,
            backend,
            kv_cache_policy,
            swift_full_state,
            None,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Validate all geometry and storage bounds before loading graph state."
    )]
    fn with_state_budget_and_kv_scope_inner(
        model: Model,
        context_limit: usize,
        state_budget_bytes: usize,
        backend: MatvecBackend,
        kv_cache_policy: KvCachePolicy,
        swift_full_state: bool,
        pre_compacted: Option<(&weight_patch::CompactedFfnPlan, usize)>,
    ) -> Result<Self> {
        let ceiling = if swift_full_state && state_budget_bytes > MAX_STATE_BYTES {
            swift_state::ceiling(
                &model.identity,
                &model.metadata,
                context_limit,
                kv_cache_policy,
            )?
        } else {
            MAX_STATE_BYTES
        };
        if state_budget_bytes == 0 || state_budget_bytes > ceiling {
            return Err(invalid("invalid native live-state payload budget"));
        }
        let metadata = &model.metadata;
        if string(metadata, "general.architecture")? != "qwen35" {
            return Err(invalid(
                "the native graph supports general.architecture=qwen35 only",
            ));
        }
        reject_unsupported(metadata)?;
        let block_count = integer(metadata, "qwen35.block_count")?;
        let mtp = optional_integer(metadata, "qwen35.nextn_predict_layers", 0)?;
        if block_count == 0 || block_count > MAX_LAYERS || mtp >= block_count {
            return Err(invalid("invalid Qwen35 block or MTP count"));
        }
        let layer_count = block_count - mtp;
        let train_context = integer(metadata, "qwen35.context_length")?;
        if kv_cache_policy != KvCachePolicy::F16 && context_limit > 262_144 {
            return Err(invalid(
                "rotated KV exceeds its declared 262144-token bound",
            ));
        }
        if context_limit == 0 || context_limit > train_context || context_limit > 1_048_576 {
            return Err(invalid(
                "context limit must be positive and within the unscaled training context",
            ));
        }
        let mut geometry = Geometry {
            embedding: integer(metadata, "qwen35.embedding_length")?,
            feed_forward: integer(metadata, "qwen35.feed_forward_length")?,
            heads: integer(metadata, "qwen35.attention.head_count")?,
            kv_heads: integer(metadata, "qwen35.attention.head_count_kv")?,
            head: integer(metadata, "qwen35.attention.key_length")?,
            rope: integer(metadata, "qwen35.rope.dimension_count")?,
            rope_sections: [0; 4],
            rope_base: float(metadata, "qwen35.rope.freq_base")?,
            epsilon: float(metadata, "qwen35.attention.layer_norm_rms_epsilon")?,
            ssm_head: integer(metadata, "qwen35.ssm.state_size")?,
            ssm_keys: integer(metadata, "qwen35.ssm.group_count")?,
            ssm_values: integer(metadata, "qwen35.ssm.time_step_rank")?,
            convolution: integer(metadata, "qwen35.ssm.conv_kernel")?,
        };
        let sizes = [
            geometry.embedding,
            geometry.feed_forward,
            geometry.heads,
            geometry.kv_heads,
            geometry.head,
            geometry.rope,
            geometry.ssm_head,
            geometry.ssm_keys,
            geometry.ssm_values,
            geometry.convolution,
        ];
        if sizes.iter().any(|&value| value == 0 || value > 65_535)
            || !geometry.heads.is_multiple_of(geometry.kv_heads)
            || !geometry.ssm_values.is_multiple_of(geometry.ssm_keys)
            || geometry.rope > geometry.head
            || !geometry.rope.is_multiple_of(2)
            || geometry.rope_base <= 0.0
            || geometry.epsilon <= 0.0
            || integer(metadata, "qwen35.attention.value_length")? != geometry.head
            || integer(metadata, "qwen35.ssm.inner_size")? != geometry.value_width()
            || geometry.convolution_width() > MAX_WIDTH
            || geometry.convolution_width() * geometry.convolution > 16 * MAX_WIDTH
            || geometry.heads * geometry.head > MAX_WIDTH
        {
            return Err(invalid(
                "unsupported or invalid Qwen35 head, RoPE, normalization, or convolution geometry",
            ));
        }
        let sections = array(metadata, "qwen35.rope.dimension_sections")?;
        if sections.len() != 4
            || sections.iter().try_fold(0_usize, |sum, value| {
                checked_sum(sum, metadata_usize(value, "RoPE section")?)
            })? != geometry.rope / 2
        {
            return Err(invalid(
                "RoPE sections must describe exactly half the rotated dimensions",
            ));
        }
        for (destination, value) in geometry.rope_sections.iter_mut().zip(sections.iter()) {
            *destination = metadata_usize(value, "RoPE section")?;
        }
        let mut trellis_consumed = BTreeSet::new();
        let (embedding, output, vocabulary, trellis_map, has_trellis) =
            load_trellis_heads_and_weights(
                &model,
                metadata,
                geometry.embedding,
                &mut trellis_consumed,
            )?;
        let output_norm = vector(&model, "output_norm.weight", geometry.embedding)?;
        let mut transforms = Transforms::read_with_compacted_ffn(
            &model,
            &geometry,
            layer_count,
            block_count,
            pre_compacted.map(|(plan, _)| plan),
        )?;
        if let Some((plan, _)) = pre_compacted {
            if geometry.embedding != weight_patch::COMPACTED_FFN_HIDDEN_WIDTH
                || geometry.feed_forward != weight_patch::COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH
                || transforms.block != weight_patch::COMPACTED_FFN_GROUP_WIDTH
            {
                return Err(invalid(
                    "selective compacted FFN requires the pinned Swift block-1024 FFN architecture",
                ));
            }
            if plan.layers().iter().any(|entry| entry.layer >= layer_count) {
                return Err(invalid("compacted FFN layer is outside the graph"));
            }
        }
        if has_trellis {
            if transforms.inverse_embedding
                || transforms.weights.contains("output.weight")
                || transforms
                    .weights
                    .iter()
                    .any(|name| trellis_map.weights.contains_key(name))
            {
                return Err(invalid(
                    "Hadamard transforms cannot be combined with coded trellis tensors",
                ));
            }
            transforms.trellis = Some(trellis_map);
        }
        let full_interval = optional_integer(metadata, "qwen35.full_attention_interval", 4)?;
        if full_interval == 0 {
            return Err(invalid("full attention interval must be positive"));
        }
        let recurrent_flags =
            if let Some(flags) = optional_array(metadata, "qwen35.attention.recurrent_layers")? {
                if flags.len() != block_count {
                    return Err(invalid("recurrent layer flags must cover all blocks"));
                }
                flags
                    .iter()
                    .map(|value| {
                        value
                            .as_bool()
                            .ok_or_else(|| invalid("recurrent layer flags must be boolean"))
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                (0..block_count)
                    .map(|index| index < layer_count && !(index + 1).is_multiple_of(full_interval))
                    .collect()
            };
        let mut state_bytes = 0_usize;
        for &recurrent in recurrent_flags.iter().take(layer_count) {
            let bytes = if recurrent {
                checked_product(&[
                    checked_sum(
                        checked_product(&[
                            geometry.ssm_head,
                            geometry.ssm_head,
                            geometry.ssm_values,
                        ])?,
                        checked_product(&[geometry.convolution - 1, geometry.convolution_width()])?,
                    )?,
                    size_of::<f32>(),
                ])?
            } else {
                kv_cache_policy.layer_payload_bytes(
                    geometry.head,
                    geometry.kv_heads,
                    context_limit,
                )?
            };
            state_bytes = checked_sum(state_bytes, bytes)?;
        }
        if state_bytes > state_budget_bytes {
            return Err(invalid(
                "KV and recurrent state exceed the native state budget",
            ));
        }
        let verified_swift = matches!(
            model.identity.as_str(),
            crate::model::swift::BONSAI_2_5_PQ2_SHA256
                | crate::model::swift::BONSAI_2_5_PTQ1_SHA256
                | crate::model::swift::NARIQ_2_5BPW_SHA256
                | crate::model::swift::NARIQ_3_0BPW_SHA256
                | crate::model::swift::NARIQ_2_0BPW_SHA256
        );
        // Model owns immutable Arc payloads throughout construction. Validate
        // every payload once, including allowed unused MTP tensors, instead of
        // scanning each large projection again when binding its graph shape.
        // Verified Swift full-state loads already validated finite payloads in
        // `Model::load_verified`, so only dimension/byte-extent invariants remain.
        // Keep this pass after the cheap geometry and state-budget checks.
        for tensor in model.tensors.values() {
            if swift_full_state && verified_swift {
                crate::kernels::validate_tensor_dimensions(tensor)?;
            } else {
                crate::kernels::validate_tensor(tensor)?;
            }
        }
        // Verified loaders set identity to the complete file SHA256. Select the
        // compiled native contract only for the exact current-weight PQ2 and
        // lossless PTQ1 artifacts. Packing does not change the graph's native
        // arithmetic; generic artifacts retain source-order controls.
        let arithmetic = if verified_swift {
            Arithmetic::PinnedSwift
        } else {
            Arithmetic::Source
        };
        let mut layers = capacity(layer_count)?;
        for (index, &recurrent) in recurrent_flags.iter().take(layer_count).enumerate() {
            let prefix = format!("blk.{index}.");
            let attention = if recurrent {
                let channels = geometry.convolution_width();
                let convolution = flatten(&tensor(
                    &model,
                    &format!("{prefix}ssm_conv1d.weight"),
                    &[geometry.convolution, channels],
                )?)?;
                Attention::Recurrent(RecurrentAttention {
                    qkv: tensor(
                        &model,
                        &format!("{prefix}attn_qkv.weight"),
                        &[geometry.embedding, channels],
                    )?,
                    gate: tensor(
                        &model,
                        &format!("{prefix}attn_gate.weight"),
                        &[geometry.embedding, geometry.value_width()],
                    )?,
                    beta: tensor(
                        &model,
                        &format!("{prefix}ssm_beta.weight"),
                        &[geometry.embedding, geometry.ssm_values],
                    )?,
                    alpha: tensor(
                        &model,
                        &format!("{prefix}ssm_alpha.weight"),
                        &[geometry.embedding, geometry.ssm_values],
                    )?,
                    convolution: crate::kernels::pinned_convolution::Coefficients::new(
                        convolution,
                        geometry.convolution,
                        matches!(arithmetic, Arithmetic::PinnedSwift),
                    ),
                    time_bias: vector(
                        &model,
                        &format!("{prefix}ssm_dt.bias"),
                        geometry.ssm_values,
                    )?,
                    decay: {
                        let values =
                            vector(&model, &format!("{prefix}ssm_a"), geometry.ssm_values)?;
                        if values
                            .iter()
                            .any(|&value| !value.is_finite() || value > 0.0)
                        {
                            return Err(invalid(
                                "recurrent decay ssm_a must be finite and nonpositive",
                            ));
                        }
                        values
                    },
                    norm: vector(
                        &model,
                        &format!("{prefix}ssm_norm.weight"),
                        geometry.ssm_head,
                    )?,
                    output: tensor(
                        &model,
                        &format!("{prefix}ssm_out.weight"),
                        &[geometry.value_width(), geometry.embedding],
                    )?,
                })
            } else {
                Attention::Full(FullAttention {
                    query: tensor(
                        &model,
                        &format!("{prefix}attn_q.weight"),
                        &[geometry.embedding, geometry.head * geometry.heads * 2],
                    )?,
                    key: tensor(
                        &model,
                        &format!("{prefix}attn_k.weight"),
                        &[geometry.embedding, geometry.head * geometry.kv_heads],
                    )?,
                    value: tensor(
                        &model,
                        &format!("{prefix}attn_v.weight"),
                        &[geometry.embedding, geometry.head * geometry.kv_heads],
                    )?,
                    output: tensor(
                        &model,
                        &format!("{prefix}attn_output.weight"),
                        &[geometry.head * geometry.heads, geometry.embedding],
                    )?,
                    query_norm: vector(
                        &model,
                        &format!("{prefix}attn_q_norm.weight"),
                        geometry.head,
                    )?,
                    key_norm: vector(
                        &model,
                        &format!("{prefix}attn_k_norm.weight"),
                        geometry.head,
                    )?,
                })
            };
            let expected_ffn = if let Some((plan, _)) = pre_compacted
                && let Some(entry) = plan.layer_entry(index)
            {
                (weight_patch::COMPACTED_FFN_GROUP_COUNT - entry.omitted_groups.len())
                    * weight_patch::COMPACTED_FFN_GROUP_WIDTH
            } else {
                geometry.feed_forward
            };
            let up = tensor(
                &model,
                &format!("{prefix}ffn_up.weight"),
                &[geometry.embedding, expected_ffn],
            )?;
            let gate = tensor(
                &model,
                &format!("{prefix}ffn_gate.weight"),
                &[geometry.embedding, expected_ffn],
            )?;
            let down = tensor(
                &model,
                &format!("{prefix}ffn_down.weight"),
                &[expected_ffn, geometry.embedding],
            )?;
            if let Some((plan, _)) = pre_compacted
                && let Some(entry) = plan.layer_entry(index)
            {
                if transforms.basis(&down) != (true, false) {
                    return Err(invalid(
                        "compacted FFN layer weights do not match Swift block-1024 geometry",
                    ));
                }
                if let Some(compensation) = &entry.compensation {
                    weight_patch::validate_compensation_dimensions(
                        compensation,
                        up.dimensions[0],
                        down.dimensions[1],
                    )?;
                }
            }
            layers.push(Layer {
                norm: vector(
                    &model,
                    &format!("{prefix}attn_norm.weight"),
                    geometry.embedding,
                )?,
                post_norm: vector(
                    &model,
                    &format!("{prefix}post_attention_norm.weight"),
                    geometry.embedding,
                )?,
                attention,
                up,
                gate,
                down,
            });
        }
        reject_unconsumed_tensors(&model, &layers, block_count, mtp, &trellis_consumed)?;
        let mut state = capacity(layer_count)?;
        for layer in &layers {
            state.push(match &layer.attention {
                Attention::Full(_) => LayerState::Full {
                    keys: KvCache::with_policy(
                        geometry.head * geometry.kv_heads,
                        context_limit,
                        kv_cache_policy,
                        true,
                        backend == MatvecBackend::Scalar,
                    )?,
                    values: KvCache::with_policy(
                        geometry.head * geometry.kv_heads,
                        context_limit,
                        kv_cache_policy,
                        false,
                        backend == MatvecBackend::Scalar,
                    )?,
                },
                Attention::Recurrent(_) => LayerState::Recurrent {
                    convolution: zeros((geometry.convolution - 1) * geometry.convolution_width())?,
                    matrix: zeros(geometry.ssm_head * geometry.ssm_head * geometry.ssm_values)?,
                },
            });
        }
        let mut deltas = capacity(layer_count)?;
        for state in &state {
            deltas.push(match state {
                LayerState::Full { .. } => LayerDelta::Full {
                    key: Vec::new(),
                    value: Vec::new(),
                },
                LayerState::Recurrent { .. } => LayerDelta::Recurrent {
                    convolution: Vec::new(),
                    matrix: Vec::new(),
                },
            });
        }
        let contract = if matches!(arithmetic, Arithmetic::PinnedSwift) {
            SWIFT_GRAPH_CONTRACT
        } else {
            QWEN35_GRAPH_CONTRACT
        };
        let contract = if kv_cache_policy == KvCachePolicy::F16 {
            contract.to_owned()
        } else {
            contract.replace(
                "kv-f16",
                &format!("kv-{}-d256-rht3-v1", kv_cache_policy.name()),
            )
        };
        let mut identity = model.identity + ":" + &contract;
        if has_trellis {
            identity.push_str(":trellis-v1");
        }
        if let Some((plan, omitted_payload_bytes)) = pre_compacted {
            let full_signs_sha256 = weight_patch::swift_omission_signs_sha256(&transforms)?;
            let plan_digest = weight_patch::plan_identity_sha256(plan, &full_signs_sha256)?;
            let compacted_suffix = format!(
                ":{}:{plan_digest}",
                weight_patch::SELECTIVE_COMPACTED_FFN_PROFILE
            );
            let compensations = plan
                .layers()
                .iter()
                .map(|entry| (entry.layer, entry.compensation.clone()))
                .collect();
            transforms.compacted_ffn = weight_patch::CompactedFfnRuntime {
                saved_bytes: omitted_payload_bytes,
                identity_suffix: Some(compacted_suffix.clone()),
                compensations,
            };
            identity.push_str(&compacted_suffix);
        }
        Ok(Self {
            provenance: Arc::new(()),
            identity,
            geometry,
            arithmetic,
            embedding,
            output,
            output_norm,
            transforms,
            multi_rank_adapter: None,
            multi_rank_adapter_scale: 0.0,
            residual_projection: None,
            residual_projection_config: ResidualProjectionConfig::disabled(),
            layers,
            state,
            workspace: Workspace {
                deltas,
                adapter: AdapterScratch::new(
                    backend,
                    matches!(arithmetic, Arithmetic::PinnedSwift),
                ),
                projection: ProjectionScratch {
                    matvec: arithmetic.scratch(backend),
                    ..ProjectionScratch::default()
                },
                ..Workspace::default()
            },
            context_limit,
            position: 0,
            mrope_position: 0,
            state_consistent: true,
            vocabulary,
            kv_cache_policy,
            narrow_last_layer: layer_count >= 4,
            tiled_prefill: None,
            projection_executor: None,
        })
    }

    /// Returns the configured packed-matrix kernel request.
    ///
    /// This is a dispatch policy, not a whole-graph effective backend. Individual
    /// projections may fall back to scalar even after a NEON projection succeeds.
    /// Checkpoint restoration and reset preserve this request.
    #[must_use]
    pub const fn requested_backend(&self) -> MatvecBackend {
        self.workspace.projection.matvec.requested_backend()
    }

    /// Immutable cache precision sealed into this decoder's checkpoint identity.
    #[must_use]
    pub const fn kv_cache_policy(&self) -> KvCachePolicy {
        self.kv_cache_policy
    }

    /// Observe live state without copying, expanding or changing cache ownership.
    ///
    /// Unlike checkpoint admission, this includes retained buffer capacities at
    /// position zero after reset. See [`StateMemory`] for excluded storage.
    ///
    /// # Errors
    /// Returns an error if checked accounting arithmetic exceeds address space.
    pub fn state_memory(&self) -> Result<StateMemory> {
        let mut memory = StateMemory {
            position: self.position,
            context_tokens: self.context_limit,
            kv_payload_bytes: 0,
            full_context_kv_payload_bytes: 0,
            recurrent_payload_bytes: 0,
            live_state_storage_bytes: checked_product(&[
                self.state.capacity(),
                size_of::<LayerState>(),
            ])?,
        };
        for state in &self.state {
            memory.live_state_storage_bytes =
                checked_sum(memory.live_state_storage_bytes, state.bytes())?;
            match state {
                LayerState::Full { keys, .. } => {
                    let tokens = keys.len / keys.width;
                    let current = if tokens == 0 {
                        0
                    } else {
                        self.kv_cache_policy.layer_payload_bytes(
                            self.geometry.head,
                            self.geometry.kv_heads,
                            tokens,
                        )?
                    };
                    memory.kv_payload_bytes = checked_sum(memory.kv_payload_bytes, current)?;
                    memory.full_context_kv_payload_bytes = checked_sum(
                        memory.full_context_kv_payload_bytes,
                        self.kv_cache_policy.layer_payload_bytes(
                            self.geometry.head,
                            self.geometry.kv_heads,
                            self.context_limit,
                        )?,
                    )?;
                }
                LayerState::Recurrent {
                    convolution,
                    matrix,
                } => {
                    memory.recurrent_payload_bytes = checked_sum(
                        memory.recurrent_payload_bytes,
                        checked_product(&[
                            checked_sum(convolution.len(), matrix.len())?,
                            size_of::<f32>(),
                        ])?,
                    )?;
                }
            }
        }
        Ok(memory)
    }

    /// Sets explicit packed-base-projection row scheduling for subsequent tokens.
    ///
    /// Weights and prepared Q8 activations remain borrowed and immutable; rows
    /// keep their exact kernel arithmetic. Other graph work remains serial.
    /// Reset and checkpoint restoration preserve this resource policy. It does
    /// not change numerical/state identity or preempt in-flight projections;
    /// ordinary decode cancellation is checked between synchronous operations.
    /// Explicit CPU tiles share this pool and keep cooperative cancellation on
    /// their calling thread while workers finish or stop before the next row.
    pub fn set_row_parallelism(&mut self, parallelism: RowParallelism) {
        self.workspace
            .adapter
            .set_row_parallelism(parallelism.clone());
        self.workspace
            .projection
            .matvec
            .set_row_parallelism(parallelism);
        if let Some(tile) = &mut self.tiled_prefill {
            tile.set_row_parallelism(
                self.workspace
                    .projection
                    .matvec
                    .clone_prefill_row_parallelism(),
            );
        }
    }

    /// Sets a distinct persistent projection-worker policy for CPU tiled prompt prefill,
    /// keeping decode at the configured [`Self::set_row_parallelism`] budget.
    pub fn set_prefill_row_parallelism(&mut self, parallelism: RowParallelism) {
        if let Some(tile) = &mut self.tiled_prefill {
            tile.set_row_parallelism(parallelism.clone());
        }
        self.workspace
            .projection
            .matvec
            .set_prefill_row_parallelism(parallelism);
    }

    /// Configured persistent projection-worker budget for CPU tiled prompt prefill.
    #[must_use]
    pub const fn prefill_row_workers(&self) -> usize {
        self.workspace.projection.matvec.prefill_row_workers()
    }

    /// Configured packed-projection row-worker budget, serial by default.
    #[must_use]
    pub const fn row_workers(&self) -> usize {
        self.workspace.projection.matvec.row_workers()
    }

    /// Cloned row-parallelism handle for external projection executors.
    #[must_use]
    pub fn clone_row_parallelism(&self) -> RowParallelism {
        self.workspace.projection.matvec.clone_row_parallelism()
    }

    /// Install or clear an optional persistent PQ2 projection executor.
    pub fn set_projection_executor(
        &mut self,
        executor: Option<Box<dyn crate::kernels::Pq2ProjectionExecutor + Send>>,
    ) {
        self.projection_executor = executor;
    }

    /// Installed projection executor identity, absent for ordinary CPU execution.
    ///
    /// Installation does not establish successful device execution or qualification.
    #[must_use]
    pub fn projection_executor_identity(&self) -> Option<&str> {
        self.projection_executor
            .as_ref()
            .map(|executor| executor.identity())
    }

    /// Release file-mapped host backing bytes on layer weights already claimed
    /// and resident on the installed projection executor.
    ///
    /// # Errors
    /// Refuses when no projection executor is installed or when CPU tiled prefill
    /// is configured, since tiled `ingest_block` still reads host weights.
    pub fn release_executor_resident_host_weights(&mut self) -> Result<usize> {
        if self.tiled_prefill.is_some() {
            return Err(invalid(
                "cannot release host weights while CPU tiled prefill is enabled",
            ));
        }
        let Some(executor) = self.projection_executor.as_deref_mut() else {
            return Err(invalid(
                "cannot release executor-resident host weights without an installed executor",
            ));
        };
        let mut released = 0_usize;
        let mut release_if_claimed = |tensor: &mut Tensor| {
            if tensor.data.is_mapped()
                && Transforms::executor_claims_weight(Some(&*executor), tensor)
            {
                let released_token = crate::model::TensorBytes::default();
                if executor.release_host_weight_binding(tensor, &released_token) {
                    let bytes = tensor.data.len();
                    tensor.data = released_token;
                    released = released.saturating_add(bytes);
                }
            }
        };
        for layer in &mut self.layers {
            match &mut layer.attention {
                Attention::Full(full) => {
                    release_if_claimed(&mut full.query);
                    release_if_claimed(&mut full.key);
                    release_if_claimed(&mut full.value);
                    release_if_claimed(&mut full.output);
                }
                Attention::Recurrent(recurrent) => {
                    release_if_claimed(&mut recurrent.qkv);
                    release_if_claimed(&mut recurrent.gate);
                    release_if_claimed(&mut recurrent.beta);
                    release_if_claimed(&mut recurrent.alpha);
                    release_if_claimed(&mut recurrent.output);
                }
            }
            release_if_claimed(&mut layer.up);
            release_if_claimed(&mut layer.gate);
            release_if_claimed(&mut layer.down);
        }
        Ok(released)
    }

    /// Enable or disable last-layer (lk.N-1) state-only prefill row narrowing.
    ///
    /// Enabled by default for graphs with at least 4 layers (such as the 64-layer
    /// Qwen3.5-27B hybrid stack). When enabled, state-only token/tile ingestion
    /// (`ingest` and `ingest_block` without output logits) computes only the final
    /// layer's committed state (K/V cache append on a full-attention final
    /// layer or convolution/matrix update on a recurrent final layer), skipping
    /// the unused final-layer query, attention, output, and FFN projections with
    /// zero change to committed state or subsequent token logits.
    pub const fn set_last_layer_prefill_narrowing(&mut self, enabled: bool) {
        self.narrow_last_layer = enabled;
    }

    /// Returns whether last-layer state-only prefill row narrowing is enabled.
    #[must_use]
    pub const fn last_layer_prefill_narrowing(&self) -> bool {
        self.narrow_last_layer
    }

    /// Look up a named projection tensor across all decoder layers.
    #[must_use]
    pub fn projection_tensor(&self, name: &str) -> Option<&Tensor> {
        for layer in &self.layers {
            match &layer.attention {
                Attention::Full(attention) => {
                    for tensor in [
                        &attention.query,
                        &attention.key,
                        &attention.value,
                        &attention.output,
                    ] {
                        if tensor.name == name {
                            return Some(tensor);
                        }
                    }
                }
                Attention::Recurrent(attention) => {
                    for tensor in [
                        &attention.qkv,
                        &attention.gate,
                        &attention.beta,
                        &attention.alpha,
                        &attention.output,
                    ] {
                        if tensor.name == name {
                            return Some(tensor);
                        }
                    }
                }
            }
            for tensor in [&layer.up, &layer.gate, &layer.down] {
                if tensor.name == name {
                    return Some(tensor);
                }
            }
        }
        if let Some(output) = self.output.plain()
            && output.name == name
        {
            return Some(output);
        }
        None
    }

    /// Diagnostics for the latest matrix attempt, including provisional work.
    ///
    /// This describes one projection, not every projection in a token or graph.
    /// Failure before matrix preparation, reset and checkpoint restoration leave
    /// the record unchanged. A successful matrix may precede a later graph
    /// failure; this record does not establish committed conversation state.
    #[must_use]
    pub const fn backend_diagnostics(&self) -> MatvecDiagnostics {
        self.workspace.projection.matvec.diagnostics()
    }

    /// Aggregate matrix dispatch and failure counts for this decoder's lifetime.
    ///
    /// Reset and checkpoint restoration preserve these counts, including failed
    /// and provisional graph work. They do not describe committed token counts
    /// or establish whole-model backend coverage or performance.
    #[must_use]
    pub const fn backend_statistics(&self) -> MatvecStatistics {
        self.workspace.projection.matvec.statistics()
    }

    /// Successful and attempted decode fusion paths over this decoder's lifetime.
    ///
    /// These counts include provisional work and survive reset and restoration.
    /// They identify executed preparation paths, not ISA use, committed tokens,
    /// tiled-prefill coverage or numerical/performance qualification.
    #[must_use]
    pub const fn fusion_statistics(&self) -> FusionStatistics {
        self.workspace.projection.fusions
    }

    /// Current interleaved `MRoPE` coordinate counter for text and subsequent
    /// multimodal inputs.
    ///
    /// Equal to sequence position for text-only conversations; advances by
    /// `grid_width.max(grid_height)` after each evaluated image chunk.
    #[must_use]
    pub const fn mrope_position(&self) -> usize {
        self.mrope_position
    }
}

/// Per-layer cosine alignment `|<h_l, d>| / ||h_l||` captured during one token evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualAlignmentTrace {
    /// Cosine alignment on the residual stream immediately after token embedding lookup.
    pub embedding: f32,
    /// Cosine alignment at the end of each decoder block `0..num_layers`.
    pub layers: Vec<f32>,
}

struct ResidualAlignmentCollector<'a> {
    direction: &'a ResidualProjection,
    layers: Vec<f32>,
    combined_scratch: Vec<f32>,
}

impl<'a> ResidualAlignmentCollector<'a> {
    fn new(direction: &'a ResidualProjection, num_layers: usize, width: usize) -> Result<Self> {
        let mut layers = Vec::new();
        layers.try_reserve_exact(num_layers)?;
        let mut combined_scratch = Vec::new();
        combined_scratch.try_reserve_exact(width)?;
        Ok(Self {
            direction,
            layers,
            combined_scratch,
        })
    }

    fn record_residual(&mut self, hidden: &[f32], pending: Option<&[f32]>) -> Result<()> {
        let cos = if let Some(delta) = pending {
            self.combined_scratch.clear();
            for (&h, &a) in hidden.iter().zip(delta.iter()) {
                self.combined_scratch.push(h + a);
            }
            self.direction.cosine_alignment(&self.combined_scratch)?
        } else {
            self.direction.cosine_alignment(hidden)?
        };
        self.layers.push(cos);
        Ok(())
    }
}

const CAPTURE_MAGIC: &[u8; 8] = b"SB2CAP01";
const CAPTURE_VERSION: u32 = 1;
const CAPTURE_HEADER_BYTES: usize = 28;

/// Post-block hidden-state capture across selected layers and prompt positions (`SB2CAP01`).
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualCapture {
    dim: usize,
    num_layers: usize,
    layer_indices: Vec<usize>,
    token_count: usize,
    vectors: Vec<f32>,
}

impl ResidualCapture {
    /// Hidden dimension width of each captured vector.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Total decoder layer count of the captured model.
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Strictly ascending captured transformer layer indices.
    #[must_use]
    pub fn layer_indices(&self) -> &[usize] {
        &self.layer_indices
    }

    /// Number of captured token positions.
    #[must_use]
    pub const fn token_count(&self) -> usize {
        self.token_count
    }

    /// Flat token-major, layer-minor hidden vectors of length `token_count * layer_count * dim`.
    #[must_use]
    pub fn vectors(&self) -> &[f32] {
        &self.vectors
    }

    /// Returns the captured slice for `(token_slot, layer_slot)` in capture order.
    #[must_use]
    pub fn vector(&self, token_slot: usize, layer_slot: usize) -> Option<&[f32]> {
        if token_slot >= self.token_count || layer_slot >= self.layer_indices.len() {
            return None;
        }
        let stride = token_slot
            .checked_mul(self.layer_indices.len())?
            .checked_add(layer_slot)?
            .checked_mul(self.dim)?;
        let end = stride.checked_add(self.dim)?;
        self.vectors.get(stride..end)
    }

    /// Serializes this capture into canonical little-endian `SB2CAP01` bytes.
    ///
    /// # Errors
    /// Rejects nonfinite float values or integer overflow when encoding header counts.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let dim_u32 = u32::try_from(self.dim)?;
        let num_layers_u32 = u32::try_from(self.num_layers)?;
        let layer_count_u32 = u32::try_from(self.layer_indices.len())?;
        let token_count_u32 = u32::try_from(self.token_count)?;
        let header_and_indices = CAPTURE_HEADER_BYTES
            .checked_add(
                self.layer_indices
                    .len()
                    .checked_mul(size_of::<u32>())
                    .ok_or_else(|| invalid("SB2CAP01 layer index byte count overflow"))?,
            )
            .ok_or_else(|| invalid("SB2CAP01 header byte count overflow"))?;
        let payload_bytes = self
            .vectors
            .len()
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| invalid("SB2CAP01 vector byte count overflow"))?;
        let total_bytes = header_and_indices
            .checked_add(payload_bytes)
            .ok_or_else(|| invalid("SB2CAP01 total byte count overflow"))?;

        let mut out = Vec::new();
        out.try_reserve_exact(total_bytes)?;
        out.extend_from_slice(CAPTURE_MAGIC);
        out.extend_from_slice(&CAPTURE_VERSION.to_le_bytes());
        out.extend_from_slice(&dim_u32.to_le_bytes());
        out.extend_from_slice(&num_layers_u32.to_le_bytes());
        out.extend_from_slice(&layer_count_u32.to_le_bytes());
        out.extend_from_slice(&token_count_u32.to_le_bytes());
        for &layer_idx in &self.layer_indices {
            out.extend_from_slice(&u32::try_from(layer_idx)?.to_le_bytes());
        }
        for &value in &self.vectors {
            if !value.is_finite() {
                return Err(invalid("SB2CAP01 cannot serialize nonfinite float value"));
            }
            out.extend_from_slice(&value.to_le_bytes());
        }
        Ok(out)
    }

    /// Parses and validates an `SB2CAP01` capture buffer.
    ///
    /// # Errors
    /// Rejects truncated/trailing payloads, wrong magic/version, invalid counts,
    /// non-ascending or out-of-range layer indices, or nonfinite vector values.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < CAPTURE_HEADER_BYTES {
            return Err(invalid("SB2CAP01 header is truncated"));
        }
        let mut cursor = 0_usize;
        if capture_take(bytes, &mut cursor, 8)? != CAPTURE_MAGIC {
            return Err(invalid("invalid SB2CAP01 magic"));
        }
        if capture_read_u32(bytes, &mut cursor)? != CAPTURE_VERSION {
            return Err(invalid("unsupported SB2CAP01 version"));
        }
        let dim = usize::try_from(capture_read_u32(bytes, &mut cursor)?)?;
        let num_layers = usize::try_from(capture_read_u32(bytes, &mut cursor)?)?;
        let layer_count = usize::try_from(capture_read_u32(bytes, &mut cursor)?)?;
        let token_count = usize::try_from(capture_read_u32(bytes, &mut cursor)?)?;
        if dim == 0 || num_layers == 0 || token_count == 0 {
            return Err(invalid(
                "SB2CAP01 requires nonzero dim, num_layers, and token_count",
            ));
        }
        if layer_count == 0 || layer_count > num_layers {
            return Err(invalid("SB2CAP01 layer_count must be in 1..=num_layers"));
        }

        let mut layer_indices = Vec::new();
        layer_indices.try_reserve_exact(layer_count)?;
        let mut prev: Option<usize> = None;
        for _ in 0..layer_count {
            let idx = usize::try_from(capture_read_u32(bytes, &mut cursor)?)?;
            if idx >= num_layers {
                return Err(invalid("SB2CAP01 layer index exceeds num_layers"));
            }
            if let Some(p) = prev
                && idx <= p
            {
                return Err(invalid("SB2CAP01 layer_indices must be strictly ascending"));
            }
            prev = Some(idx);
            layer_indices.push(idx);
        }

        let vec_len = checked_product(&[token_count, layer_count, dim])?;
        let vec_bytes = checked_product(&[vec_len, size_of::<f32>()])?;
        let payload = capture_take(bytes, &mut cursor, vec_bytes)?;
        if cursor != bytes.len() {
            return Err(invalid("SB2CAP01 contains trailing bytes"));
        }
        let (chunks, rem) = payload.as_chunks::<4>();
        if !rem.is_empty() {
            return Err(invalid("SB2CAP01 unaligned vector tail"));
        }
        let mut vectors = Vec::new();
        vectors.try_reserve_exact(vec_len)?;
        for &chunk in chunks {
            let value = f32::from_le_bytes(chunk);
            if !value.is_finite() {
                return Err(invalid("SB2CAP01 vector contains nonfinite float"));
            }
            vectors.push(value);
        }

        Ok(Self {
            dim,
            num_layers,
            layer_indices,
            token_count,
            vectors,
        })
    }
}

fn capture_take<'a>(bytes: &'a [u8], cursor: &mut usize, len: usize) -> Result<&'a [u8]> {
    let end = cursor
        .checked_add(len)
        .ok_or_else(|| invalid("SB2CAP01 byte offset overflow"))?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| invalid("SB2CAP01 unexpected end of input"))?;
    *cursor = end;
    Ok(slice)
}

fn capture_read_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32> {
    let slice = capture_take(bytes, cursor, 4)?;
    let array: [u8; 4] = slice
        .try_into()
        .map_err(|_| invalid("SB2CAP01 failed to decode u32"))?;
    Ok(u32::from_le_bytes(array))
}

fn validate_strictly_ascending_bounds(indices: &[usize], limit: usize, label: &str) -> Result<()> {
    if indices.is_empty() {
        return Err(invalid(format!("{label} must be nonempty")));
    }
    let mut prev: Option<usize> = None;
    for &idx in indices {
        if idx >= limit {
            return Err(invalid(format!("{label} index {idx} >= limit {limit}")));
        }
        if let Some(p) = prev
            && idx <= p
        {
            return Err(invalid(format!("{label} must be strictly ascending")));
        }
        prev = Some(idx);
    }
    Ok(())
}

struct ResidualCaptureCollector<'a> {
    layer_indices: &'a [usize],
    dim: usize,
    layer_cursor: usize,
    token_slice: &'a mut [f32],
}

impl<'a> ResidualCaptureCollector<'a> {
    const fn new(layer_indices: &'a [usize], dim: usize, token_slice: &'a mut [f32]) -> Self {
        Self {
            layer_indices,
            dim,
            layer_cursor: 0,
            token_slice,
        }
    }

    fn record_residual(
        &mut self,
        layer_idx: usize,
        hidden: &[f32],
        pending: Option<&[f32]>,
    ) -> Result<()> {
        let Some(&expected) = self.layer_indices.get(self.layer_cursor) else {
            return Ok(());
        };
        if layer_idx != expected {
            return Ok(());
        }
        let start = self
            .layer_cursor
            .checked_mul(self.dim)
            .ok_or_else(|| invalid("SB2CAP01 capture slot overflow"))?;
        let end = start
            .checked_add(self.dim)
            .ok_or_else(|| invalid("SB2CAP01 capture slot end overflow"))?;
        let dst = self
            .token_slice
            .get_mut(start..end)
            .ok_or_else(|| invalid("SB2CAP01 capture destination out of bounds"))?;
        if let Some(delta) = pending {
            for ((out, &h), &a) in dst.iter_mut().zip(hidden.iter()).zip(delta.iter()) {
                let sum = h + a;
                if !sum.is_finite() {
                    return Err(invalid("SB2CAP01 captured nonfinite hidden activation"));
                }
                *out = sum;
            }
        } else {
            finite(hidden, "SB2CAP01 captured hidden activation")?;
            dst.copy_from_slice(hidden);
        }
        self.layer_cursor += 1;
        Ok(())
    }
}

enum ResidualObserver<'a, 'b> {
    Alignment(&'a mut ResidualAlignmentCollector<'b>),
    Capture(&'a mut ResidualCaptureCollector<'b>),
}

impl ResidualObserver<'_, '_> {
    fn record_residual(
        &mut self,
        layer_idx: usize,
        hidden: &[f32],
        pending: Option<&[f32]>,
    ) -> Result<()> {
        match self {
            Self::Alignment(collector) => collector.record_residual(hidden, pending),
            Self::Capture(collector) => collector.record_residual(layer_idx, hidden, pending),
        }
    }
}

impl Qwen35 {
    /// Evaluates one token and records `|<h_l, d>| / ||h_l||` across embedding and every layer.
    ///
    /// # Errors
    /// Rejects invalid tokens, mismatched direction width, failed evaluation, or state inconsistency.
    pub fn evaluate_with_residual_alignment(
        &mut self,
        token: u32,
        probe_dir: &ResidualProjection,
        logits: Option<&mut Vec<f32>>,
    ) -> Result<ResidualAlignmentTrace> {
        if probe_dir.dim() != self.geometry.embedding {
            return Err(invalid(
                "residual alignment direction width does not match embedding dimension",
            ));
        }
        if self.has_pending_folded_verification() {
            return Err(invalid(
                "folded verification state must be committed or flushed before alignment probe",
            ));
        }
        if !self.state_consistent {
            return Err(invalid(
                "decoder state is inconsistent after failed evaluation and requires reset or restore",
            ));
        }
        let token_idx = usize::try_from(token)?;
        if token_idx >= self.vocabulary || self.position >= self.context_limit {
            return Err(invalid(
                "token is outside the vocabulary or context is exhausted",
            ));
        }
        let mut collector =
            ResidualAlignmentCollector::new(probe_dir, self.layers.len(), self.geometry.embedding)?;
        self.embed_token_hidden(token_idx)?;
        let embedding_cos = probe_dir.cosine_alignment(&self.workspace.hidden)?;
        let mrope = [
            self.mrope_position,
            self.mrope_position,
            self.mrope_position,
            0,
        ];
        let mut executor = self.projection_executor.take();
        let result = self.evaluate_hidden_with_executor(
            logits,
            executor.as_mut().map(Self::coerce_executor),
            None,
            None,
            Some(ResidualObserver::Alignment(&mut collector)),
            mrope,
            1,
        );
        self.projection_executor = executor;
        result?;
        Ok(ResidualAlignmentTrace {
            embedding: embedding_cos,
            layers: collector.layers,
        })
    }

    /// Evaluates `tokens` sequentially and captures post-block hidden states (`SB2CAP01`)
    /// at the requested strictly-ascending `layer_indices` and `capture_token_positions`.
    ///
    /// Advances decoder state sequentially across `tokens` (leaving KV/recurrent state
    /// updated identically to calling `ingest` on each token).
    ///
    /// # Errors
    /// Rejects pending folded verification, inconsistent state, empty or out-of-range
    /// token/layer/position lists, context overflow, or nonfinite activations.
    pub fn forward_with_residual_capture(
        &mut self,
        tokens: &[u32],
        layer_indices: &[usize],
        capture_token_positions: &[usize],
    ) -> Result<ResidualCapture> {
        if self.has_pending_folded_verification() {
            return Err(invalid(
                "folded verification state must be committed or flushed before residual capture",
            ));
        }
        if !self.state_consistent {
            return Err(invalid(
                "decoder state is inconsistent after failed evaluation and requires reset or restore",
            ));
        }
        if tokens.is_empty() {
            return Err(invalid("residual capture requires at least one token"));
        }
        if self
            .position
            .checked_add(tokens.len())
            .is_none_or(|end| end > self.context_limit)
        {
            return Err(invalid("residual capture tokens exceed remaining context"));
        }
        for &token in tokens {
            if usize::try_from(token)? >= self.vocabulary {
                return Err(invalid("residual capture token is outside the vocabulary"));
            }
        }
        validate_strictly_ascending_bounds(
            layer_indices,
            self.layers.len(),
            "residual capture layer_indices",
        )?;
        validate_strictly_ascending_bounds(
            capture_token_positions,
            tokens.len(),
            "residual capture capture_token_positions",
        )?;

        let dim = self.geometry.embedding;
        let layer_count = layer_indices.len();
        let token_count = capture_token_positions.len();
        let total_floats = checked_product(&[token_count, layer_count, dim])?;
        let token_stride = checked_product(&[layer_count, dim])?;
        let mut vectors = vec![0.0_f32; total_floats];
        let mut capture_cursor = 0_usize;

        for (pos, &token) in tokens.iter().enumerate() {
            let should_capture = capture_token_positions.get(capture_cursor).copied() == Some(pos);
            if should_capture {
                let slice_start = capture_cursor
                    .checked_mul(token_stride)
                    .ok_or_else(|| invalid("residual capture offset overflow"))?;
                let slice_end = slice_start
                    .checked_add(token_stride)
                    .ok_or_else(|| invalid("residual capture end overflow"))?;
                let token_idx = usize::try_from(token)?;
                self.embed_token_hidden(token_idx)?;
                let mut collector = ResidualCaptureCollector::new(
                    layer_indices,
                    dim,
                    &mut vectors[slice_start..slice_end],
                );
                let mrope = [
                    self.mrope_position,
                    self.mrope_position,
                    self.mrope_position,
                    0,
                ];
                let mut executor = self.projection_executor.take();
                let result = self.evaluate_hidden_with_executor(
                    None,
                    executor.as_mut().map(Self::coerce_executor),
                    None,
                    None,
                    Some(ResidualObserver::Capture(&mut collector)),
                    mrope,
                    1,
                );
                self.projection_executor = executor;
                result?;
                if collector.layer_cursor != layer_count {
                    return Err(invalid(
                        "residual capture failed to record all requested layers",
                    ));
                }
                capture_cursor += 1;
            } else {
                self.evaluate_token_into(token, None)?;
            }
        }

        Ok(ResidualCapture {
            dim,
            num_layers: self.layers.len(),
            layer_indices: layer_indices.to_vec(),
            token_count,
            vectors,
        })
    }

    pub(super) fn apply_embedding_residual_projection_with(
        residual_projection: Option<&ResidualProjection>,
        config: ResidualProjectionConfig,
        hidden: &mut [f32],
        decode_step: Option<usize>,
    ) -> Result<()> {
        if let Some(proj) = residual_projection
            && config.applies_to_embedding()
        {
            if let Some(bundle) = proj.bundle() {
                bundle.apply_layer_in_place(
                    0,
                    ResidualProjectionSite::TokenEmbd,
                    hidden,
                    config.alpha,
                    config.norm_preserving,
                    decode_step,
                )?;
            } else {
                proj.apply_in_place_with_threshold(
                    hidden,
                    config.alpha,
                    config.norm_preserving,
                    config.threshold,
                )?;
            }
        }
        Ok(())
    }

    fn embed_token_hidden(&mut self, token_idx: usize) -> Result<()> {
        let decode_step = self.active_decode_step();
        {
            let hidden = &mut self.workspace.hidden;
            self.embedding.row_into(
                token_idx,
                hidden,
                &mut self.workspace.projection.trellis.tmp,
            )?;
            if self.transforms.inverse_embedding {
                self.transforms.rotate_with_parallelism(
                    hidden,
                    self.workspace.projection.matvec.row_parallelism(),
                )?;
                self.transforms.sign(hidden);
            }
        }
        Self::apply_embedding_residual_projection_with(
            self.residual_projection.as_ref(),
            self.residual_projection_config,
            &mut self.workspace.hidden,
            decode_step,
        )
    }

    /// Ingest a spatially gridded sequence of projected vision patch embeddings
    /// causally using 3D interleaved `MRoPE` coordinates, advancing sequence
    /// position by `grid_width * grid_height` and `mrope_position` by
    /// `grid_width.max(grid_height)`.
    ///
    /// On error or cancellation, decoder state is transactionally restored to
    /// its pre-chunk checkpoint and `logits` (if supplied) is cleared.
    ///
    /// # Errors
    /// Rejects inconsistent state, zero or overflowing grid bounds, mismatched
    /// or nonfinite embeddings, exhausted context, cancellation checks, and
    /// underlying decoder failures.
    pub fn evaluate_image_chunk(
        &mut self,
        embeddings: &[f32],
        grid_width: usize,
        grid_height: usize,
        mut logits: Option<&mut Vec<f32>>,
        check: &(impl Fn() -> Result<()> + ?Sized),
    ) -> Result<()> {
        if let Some(buffer) = logits.as_deref_mut() {
            buffer.clear();
        }
        if self.has_pending_folded_verification() {
            return Err(invalid(
                "folded verification state must be committed or flushed before image chunk evaluation",
            ));
        }
        if !self.state_consistent {
            return Err(invalid(
                "decoder state is inconsistent after failed evaluation and requires reset or restore",
            ));
        }
        if grid_width == 0 || grid_height == 0 {
            return Err(invalid("image chunk grid dimensions must be nonzero"));
        }
        let patch_count = grid_width
            .checked_mul(grid_height)
            .ok_or_else(|| invalid("image chunk patch count overflow"))?;
        let width = self.geometry.embedding;
        let expected_len = patch_count
            .checked_mul(width)
            .ok_or_else(|| invalid("image chunk embedding length overflow"))?;
        if embeddings.len() != expected_len {
            return Err(invalid("image chunk embedding length mismatch"));
        }
        if self
            .position
            .checked_add(patch_count)
            .is_none_or(|end| end > self.context_limit)
        {
            return Err(invalid("image chunk exceeds remaining context"));
        }
        finite(embeddings, "vision embedding input")?;
        check()?;
        let saved = self.checkpoint()?;
        let p0 = self.mrope_position;
        let mut executor = self.projection_executor.take();
        let result = (|| -> Result<()> {
            for patch_idx in 0..patch_count {
                check()?;
                let y = patch_idx / grid_width;
                let x = patch_idx % grid_width;
                let patch = &embeddings[patch_idx * width..(patch_idx + 1) * width];
                copy_into(patch, &mut self.workspace.hidden)?;
                let patch_logits = if patch_idx + 1 == patch_count {
                    logits.as_deref_mut()
                } else {
                    None
                };
                self.evaluate_hidden_with_executor(
                    patch_logits,
                    executor.as_mut().map(Self::coerce_executor),
                    None,
                    None,
                    None,
                    [p0, p0 + y, p0 + x, 0],
                    0,
                )?;
                check()?;
            }
            let axis_advance = grid_width.max(grid_height);
            self.mrope_position = p0
                .checked_add(axis_advance)
                .ok_or_else(|| invalid("MRoPE position overflow"))?;
            Ok(())
        })();
        self.projection_executor = executor;
        if result.is_err() {
            if let Some(buffer) = logits {
                buffer.clear();
            }
            if self.restore(&saved).is_err() {
                self.state_consistent = false;
            }
        }
        result
    }

    const fn coerce_executor(
        executor: &mut Box<dyn crate::kernels::Pq2ProjectionExecutor + Send>,
    ) -> &mut (dyn crate::kernels::Pq2ProjectionExecutor + '_) {
        &mut **executor
    }

    fn evaluate_token_into(&mut self, token: u32, logits: Option<&mut Vec<f32>>) -> Result<()> {
        self.evaluate_token_recorded_into(token, logits, None)
    }

    fn evaluate_token_recorded_into(
        &mut self,
        token: u32,
        logits: Option<&mut Vec<f32>>,
        timings: Option<&mut TokenTimings>,
    ) -> Result<()> {
        let mut executor = self.projection_executor.take();
        let result = self.evaluate_token_recorded_with_executor(
            token,
            logits,
            executor.as_mut().map(Self::coerce_executor),
            None,
            timings,
        );
        self.projection_executor = executor;
        result
    }

    fn evaluate_token_with_executor(
        &mut self,
        token: u32,
        logits: Option<&mut Vec<f32>>,
        executor: Option<&mut (dyn crate::kernels::Pq2ProjectionExecutor + '_)>,
        probe: Option<&mut weight_patch::Intervention<'_>>,
    ) -> Result<()> {
        self.evaluate_token_recorded_with_executor(token, logits, executor, probe, None)
    }

    fn evaluate_token_recorded_with_executor(
        &mut self,
        token: u32,
        logits: Option<&mut Vec<f32>>,
        executor: Option<&mut (dyn crate::kernels::Pq2ProjectionExecutor + '_)>,
        probe: Option<&mut weight_patch::Intervention<'_>>,
        timings: Option<&mut TokenTimings>,
    ) -> Result<()> {
        if self.has_pending_folded_verification() {
            if let Some(buffer) = logits {
                buffer.clear();
            }
            return Err(invalid(
                "folded verification state must be committed or flushed before serial evaluation",
            ));
        }
        if !self.state_consistent {
            return Err(invalid(
                "decoder state is inconsistent after failed evaluation and requires reset or restore",
            ));
        }
        let token = usize::try_from(token)?;
        if token >= self.vocabulary || self.position >= self.context_limit {
            return Err(invalid(
                "token is outside the vocabulary or context is exhausted",
            ));
        }
        self.embed_token_hidden(token)?;
        let mrope = [
            self.mrope_position,
            self.mrope_position,
            self.mrope_position,
            0,
        ];
        self.evaluate_hidden_with_executor(logits, executor, probe, timings, None, mrope, 1)
    }

    #[expect(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "Keep validation and transactional graph operation order auditable together across token and multimodal residuals."
    )]
    fn evaluate_hidden_with_executor(
        &mut self,
        logits: Option<&mut Vec<f32>>,
        executor: Option<&mut (dyn crate::kernels::Pq2ProjectionExecutor + '_)>,
        mut probe: Option<&mut weight_patch::Intervention<'_>>,
        mut timings: Option<&mut TokenTimings>,
        mut observer: Option<ResidualObserver<'_, '_>>,
        mrope_positions: [usize; 4],
        mrope_advance: usize,
    ) -> Result<()> {
        let adapters = ActiveAdapters {
            multi_rank: self.multi_rank_adapter.as_ref(),
            multi_rank_scale: self.multi_rank_adapter_scale,
            residual_projection: self.residual_projection.as_ref(),
            residual_projection_config: self.residual_projection_config,
            decode_step: self.active_decode_step(),
        };
        let Workspace {
            hidden,
            normalized,
            attention,
            projection,
            adapter: adapter_scratch,
            attention_scratch,
            deltas,
            ..
        } = &mut self.workspace;
        let mut evaluation = Evaluation {
            geometry: &self.geometry,
            arithmetic: self.arithmetic,
            transforms: &self.transforms,
            position: self.position,
            mrope_positions,
            frequencies_ready: false,
            projection,
            adapters,
            adapter_scratch,
            executor,
        };
        let total_layers = self.layers.len();
        let narrow_final = logits.is_none() && observer.is_none() && self.narrow_last_layer;
        let mut pending_residual = false;
        for (layer_idx, ((layer, state), delta)) in self
            .layers
            .iter()
            .zip(&mut self.state)
            .zip(deltas.iter_mut())
            .enumerate()
        {
            if let LayerState::Full { keys, values } = &mut *state {
                keys.invalidate_prepared();
                values.invalidate_prepared();
            }
            let is_narrow_final = narrow_final && layer_idx + 1 == total_layers;
            let first_attn_target = match &layer.attention {
                Attention::Full(weights) if is_narrow_final => &weights.key,
                Attention::Full(weights) => &weights.query,
                Attention::Recurrent(weights) => &weights.qkv,
            };
            let attention_timer = timings
                .as_deref_mut()
                .map(|record| record.attention(layer_idx));
            evaluation.normalize_or_add_for_into(
                pending_residual,
                hidden,
                attention,
                &layer.norm,
                normalized,
                first_attn_target,
            )?;
            pending_residual = false;
            if is_narrow_final {
                match (&layer.attention, state) {
                    (Attention::Full(weights), LayerState::Full { .. }) => {
                        evaluation.full_attention_kv_only(
                            weights,
                            normalized,
                            attention_scratch,
                            delta,
                        )?;
                    }
                    (
                        Attention::Recurrent(weights),
                        LayerState::Recurrent {
                            convolution,
                            matrix,
                        },
                    ) => {
                        evaluation.recurrent_attention_state_only(
                            weights,
                            normalized,
                            convolution,
                            matrix,
                            attention_scratch,
                            delta,
                        )?;
                    }
                    _ => return Err(invalid("decoder layer/cache kind mismatch")),
                }
                timing::complete(attention_timer);
                if let Some(obs) = observer.as_mut() {
                    obs.record_residual(layer_idx, hidden, None)?;
                }
                continue;
            }
            match (&layer.attention, state) {
                (Attention::Full(weights), LayerState::Full { keys, values }) => {
                    evaluation.full_attention(
                        weights,
                        normalized,
                        keys,
                        values,
                        attention_scratch,
                        delta,
                        attention,
                    )?;
                    evaluation.adapters.apply_residual_layer(
                        layer_idx,
                        ResidualProjectionSite::AttnOutput,
                        attention,
                    )?;
                }
                (
                    Attention::Recurrent(weights),
                    LayerState::Recurrent {
                        convolution,
                        matrix,
                    },
                ) => {
                    evaluation.recurrent_attention(
                        weights,
                        normalized,
                        convolution,
                        matrix,
                        attention_scratch,
                        delta,
                        attention,
                    )?;
                    evaluation.adapters.apply_residual_layer(
                        layer_idx,
                        ResidualProjectionSite::SsmOut,
                        attention,
                    )?;
                }
                _ => return Err(invalid("decoder layer/cache kind mismatch")),
            }
            timing::complete(attention_timer);
            let ffn_timer = timings.as_deref_mut().map(|record| record.ffn(layer_idx));
            evaluation.add_normalize_for_into(
                hidden,
                attention,
                &layer.post_norm,
                normalized,
                &layer.up,
            )?;
            // Attention no longer reads its projections or gates. Keep the
            // exact FFN operations while reusing their high-water allocations.
            let up = &mut attention_scratch.projected;
            let gate = &mut attention_scratch.gate;
            let selected_probe = probe.as_mut().filter(|probe| probe.layer == layer_idx);
            let compacted_layer = evaluation.transforms.is_compacted_layer(layer_idx);
            let project_ffn_residual = evaluation
                .adapters
                .applies_residual_to_layer(layer_idx, ResidualProjectionSite::FfnDown);
            if selected_probe.is_none()
                && !compacted_layer
                && evaluation.try_project_ffn_chain_into(
                    &layer.gate,
                    &layer.up,
                    &layer.down,
                    normalized,
                    (!project_ffn_residual).then_some(hidden.as_slice()),
                    attention,
                )?
            {
                if project_ffn_residual {
                    evaluation.adapters.apply_residual_layer(
                        layer_idx,
                        ResidualProjectionSite::FfnDown,
                        attention,
                    )?;
                    finite(attention, "decoder layer branch output")?;
                    pending_residual = true;
                } else {
                    std::mem::swap(hidden, attention);
                    finite(hidden, "decoder layer output")?;
                }
            } else {
                if selected_probe.is_some() {
                    evaluation.project_group_into(
                        [&layer.up, &layer.gate],
                        normalized,
                        [&mut *up, &mut *gate],
                    )?;
                    evaluation.arithmetic.swiglu_in_place_with_parallelism(
                        gate,
                        up,
                        evaluation.projection.matvec.row_parallelism(),
                    )?;
                } else {
                    evaluation.project_ffn_swiglu_into(
                        &layer.gate,
                        &layer.up,
                        &layer.down,
                        normalized,
                        gate,
                        up,
                    )?;
                }
                evaluation.project_into(&layer.down, up, attention)?;
                if let Some(probe) = selected_probe {
                    if let Some(omission) = probe.omission {
                        // Keep the full teacher delta before changing the
                        // original-basis hidden input. Both base and standard
                        // adapter then see identical zeroed omitted groups.
                        let teacher = copy_values(attention)?;
                        omission.mask_hidden(up)?;
                        evaluation.project_into(&layer.down, up, attention)?;
                        probe.sink.record_group(normalized, &teacher, attention)?;
                    }
                    if let Some(compensation) = probe.compensation {
                        compensation.apply(normalized, attention)?;
                    }
                    if let Some(patch) = probe.patch {
                        patch.apply(up, attention)?;
                    }
                    probe
                        .sink
                        .record_surrogate(layer_idx, normalized, attention)?;
                    evaluation.adapters.apply_residual_layer(
                        layer_idx,
                        ResidualProjectionSite::FfnDown,
                        attention,
                    )?;
                    add_finite(hidden, attention, "decoder layer output")?;
                    probe.sink.record_ffn(weight_patch::FfnObservation {
                        layer: layer_idx,
                        token_index: self.position,
                        activation: up,
                        residual: hidden,
                    })?;
                    timing::complete(ffn_timer);
                    if let Some(obs) = observer.as_mut() {
                        obs.record_residual(layer_idx, hidden, None)?;
                    }
                    continue;
                }
                if let Some(compensation) = evaluation.transforms.compaction_compensation(layer_idx)
                {
                    compensation.apply(normalized, attention)?;
                }
                evaluation.adapters.apply_residual_layer(
                    layer_idx,
                    ResidualProjectionSite::FfnDown,
                    attention,
                )?;
                pending_residual = true;
            }
            timing::complete(ffn_timer);
            if let Some(obs) = observer.as_mut() {
                obs.record_residual(
                    layer_idx,
                    hidden,
                    pending_residual.then_some(attention.as_slice()),
                )?;
            }
        }
        if let Some(logits) = logits {
            match &self.output {
                OutputHead::Plain(output_tensor) => {
                    evaluation.normalize_or_add_for_into(
                        pending_residual,
                        hidden,
                        attention,
                        &self.output_norm,
                        normalized,
                        output_tensor,
                    )?;
                    evaluation.project_into(output_tensor, normalized, logits)?;
                }
                OutputHead::Trellis(weight) => {
                    if pending_residual {
                        add_finite(hidden, attention, "decoder layer output")?;
                    }
                    evaluation.normalize_plain_into(hidden, &self.output_norm, normalized)?;
                    crate::kernels::trellis::trellis_matvec_into(
                        weight,
                        normalized,
                        logits,
                        evaluation.projection.matvec.requested_backend(),
                        evaluation.projection.matvec.row_parallelism(),
                        &mut evaluation.projection.trellis,
                    )?;
                }
                OutputHead::TrellisBanded(head) => {
                    if pending_residual {
                        add_finite(hidden, attention, "decoder layer output")?;
                    }
                    evaluation.normalize_plain_into(hidden, &self.output_norm, normalized)?;
                    head.matvec_into(
                        normalized,
                        logits,
                        evaluation.projection.matvec.requested_backend(),
                        evaluation.projection.matvec.row_parallelism(),
                        &mut evaluation.projection.trellis,
                    )?;
                }
            }
            finite(logits, "output logits")?;
        } else if pending_residual {
            add_finite(hidden, attention, "decoder layer output")?;
        }
        // Reserve every append before changing numerical state. Deltas retain
        // their allocations across tokens but never alias checkpoint storage.
        for (state, delta) in self.state.iter_mut().zip(deltas.iter()) {
            if let (LayerState::Full { keys, values }, LayerDelta::Full { key, value }) =
                (state, delta)
            {
                keys.prepare_staged_append(key)?;
                values.prepare_staged_append(value)?;
            }
        }
        for (state, delta) in self.state.iter_mut().zip(deltas.iter_mut()) {
            match (state, delta) {
                (LayerState::Full { keys, values }, LayerDelta::Full { key, value }) => {
                    keys.append(key);
                    values.append(value);
                }
                (
                    LayerState::Recurrent {
                        convolution,
                        matrix,
                    },
                    LayerDelta::Recurrent {
                        convolution: new_convolution,
                        matrix: new_matrix,
                    },
                ) => {
                    std::mem::swap(convolution, new_convolution);
                    std::mem::swap(matrix, new_matrix);
                }
                // Every kind was checked by the corresponding attention call.
                _ => {}
            }
        }
        self.position += 1;
        self.mrope_position += mrope_advance;
        self.sync_decode_step_after_advance(1);
        Ok(())
    }
}

fn prepare_ffn_activation_parts(
    transforms: &Transforms,
    geometry: &Geometry,
    projection: &mut ProjectionScratch,
    gate_weight: &Tensor,
    input: &[f32],
) -> Result<bool> {
    let pre_transformed = projection.pre_transformed_len.take();
    let pre_transformed_grouped = std::mem::take(&mut projection.pre_transformed_grouped);
    let basis = transforms.basis(gate_weight);
    if !basis.0 {
        return Ok(false);
    }
    if basis.1
        || pre_transformed_grouped
        || pre_transformed != Some(input.len())
        || projection.transformed.len() != input.len()
    {
        transforms.transform_into_with_parallelism(
            gate_weight,
            input,
            geometry,
            projection.matvec.row_parallelism(),
            &mut projection.transformed,
        )?;
    }
    #[cfg(test)]
    {
        projection.transforms += 1;
    }
    Ok(true)
}

impl Evaluation<'_, '_, '_> {
    fn adapter_affects_any(&self, tensors: &[&Tensor]) -> bool {
        self.adapters.affects_any(tensors)
    }

    fn project_group_into<const N: usize>(
        &mut self,
        tensors: [&Tensor; N],
        input: &[f32],
        mut outputs: [&mut Vec<f32>; N],
    ) -> Result<()> {
        let result = (|| {
            self.transforms.project_group_into_with_executor(
                tensors,
                input,
                self.geometry,
                outputs.each_mut().map(|output| &mut **output),
                self.projection,
                &mut self.executor,
            )?;
            if self.adapters.is_any_loaded() {
                for (tensor, output) in tensors.into_iter().zip(&mut outputs) {
                    self.adapters.apply_linear(
                        &tensor.name,
                        input,
                        output,
                        self.adapter_scratch,
                    )?;
                }
            }
            Ok(())
        })();
        if result.is_err() {
            for output in outputs {
                output.clear();
            }
        }
        result
    }

    fn project_into(
        &mut self,
        tensor: &Tensor,
        input: &[f32],
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.project_group_into([tensor], input, [output])
    }

    fn normalize_plain_into(
        &mut self,
        input: &[f32],
        weight: &[f32],
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.projection.pre_transformed_len = None;
        self.projection.pre_transformed_grouped = false;
        self.arithmetic
            .normalize(input, weight, self.geometry.epsilon, output)
    }

    fn normalize_for_into(
        &mut self,
        input: &[f32],
        weight: &[f32],
        output: &mut Vec<f32>,
        first_target: &Tensor,
    ) -> Result<()> {
        self.projection.pre_transformed_len = None;
        self.projection.pre_transformed_grouped = false;
        if self.transforms.basis(first_target) == (true, false)
            && first_target.dimensions.first().copied() == Some(input.len())
            && let BlockHadamard::Eligible(signs) = self
                .transforms
                .block_hadamard_for(first_target, input.len())
        {
            let parallelism = self.projection.matvec.row_parallelism();
            self.projection.fusions.norm_hadamard.attempt();
            if self
                .arithmetic
                .normalize_hadamard_into(
                    input,
                    weight,
                    self.geometry.epsilon,
                    self.transforms.block,
                    signs,
                    parallelism,
                    output,
                    &mut self.projection.transformed,
                )
                .is_ok()
            {
                self.projection.fusions.norm_hadamard.complete();
                self.projection.pre_transformed_len = Some(input.len());
                self.projection.pre_transformed_grouped = false;
                return Ok(());
            }
            self.projection.fusions.norm_hadamard.fallback();
        }
        self.arithmetic
            .normalize(input, weight, self.geometry.epsilon, output)
    }

    fn normalize_or_add_for_into(
        &mut self,
        pending_residual: bool,
        values: &mut [f32],
        delta: &[f32],
        weight: &[f32],
        output: &mut Vec<f32>,
        first_target: &Tensor,
    ) -> Result<()> {
        if pending_residual {
            self.add_normalize_for_into(values, delta, weight, output, first_target)
        } else {
            self.normalize_for_into(values, weight, output, first_target)
        }
    }

    fn add_normalize_for_into(
        &mut self,
        values: &mut [f32],
        delta: &[f32],
        weight: &[f32],
        output: &mut Vec<f32>,
        first_target: &Tensor,
    ) -> Result<()> {
        self.projection.pre_transformed_len = None;
        self.projection.pre_transformed_grouped = false;
        if self.transforms.basis(first_target) == (true, false)
            && first_target.dimensions.first().copied() == Some(values.len())
            && let BlockHadamard::Eligible(signs) = self
                .transforms
                .block_hadamard_for(first_target, values.len())
        {
            let parallelism = self.projection.matvec.row_parallelism();
            self.projection.fusions.add_norm_hadamard.attempt();
            match self.arithmetic.add_normalize_hadamard_into(
                values,
                delta,
                weight,
                self.geometry.epsilon,
                self.transforms.block,
                signs,
                parallelism,
                output,
                &mut self.projection.transformed,
            ) {
                Ok(()) => {
                    self.projection.fusions.add_norm_hadamard.complete();
                    self.projection.pre_transformed_len = Some(values.len());
                    self.projection.pre_transformed_grouped = false;
                    return Ok(());
                }
                Err(error) => {
                    self.projection.fusions.add_norm_hadamard.fallback();
                    return Err(error);
                }
            }
        }
        self.arithmetic
            .add_normalize(values, delta, weight, self.geometry.epsilon, output)
    }

    fn try_project_ffn_chain_into(
        &mut self,
        gate_weight: &Tensor,
        up_weight: &Tensor,
        down_weight: &Tensor,
        input: &[f32],
        residual: Option<&[f32]>,
        output: &mut Vec<f32>,
    ) -> Result<bool> {
        let Some(hadamard_block) = self.transforms.ffn_chain_hadamard_block_for(down_weight) else {
            return Ok(false);
        };
        let tensors = [gate_weight, up_weight, down_weight];
        if self.adapter_affects_any(&[gate_weight, up_weight])
            || self.adapters.affects_multi_rank_any(&[down_weight])
            || self.transforms.basis(gate_weight) != self.transforms.basis(up_weight)
        {
            return Ok(false);
        }
        let Some(executor) = self.executor.as_deref_mut() else {
            return Ok(false);
        };
        if !executor.supports_f32_ffn_chain(tensors) {
            return Ok(false);
        }
        let use_transformed = prepare_ffn_activation_parts(
            self.transforms,
            self.geometry,
            self.projection,
            gate_weight,
            input,
        )?;
        let activation = if use_transformed {
            self.projection.transformed.as_slice()
        } else {
            input
        };
        let mut prepared = self.projection.matvec.prepare_f32_executor_with(
            gate_weight,
            activation,
            &*executor,
        )?;
        self.projection.fusions.external_ffn_chain.attempt();
        prepared.matvec_ffn_chain_with_executor(
            tensors,
            residual,
            hadamard_block,
            output,
            executor,
        )?;
        self.projection.fusions.external_ffn_chain.complete();
        Ok(true)
    }

    fn project_ffn_swiglu_into(
        &mut self,
        gate_weight: &Tensor,
        up_weight: &Tensor,
        down_weight: &Tensor,
        input: &[f32],
        gate: &mut Vec<f32>,
        up: &mut Vec<f32>,
    ) -> Result<()> {
        if !self.adapter_affects_any(&[gate_weight, up_weight])
            && !self.transforms.is_compacted_down(down_weight)
            && self.transforms.basis(gate_weight) == self.transforms.basis(up_weight)
            && let Some(executor) = self.executor.as_deref_mut()
            && executor.supports_f32_ffn_swiglu(gate_weight, up_weight)
        {
            let use_transformed = prepare_ffn_activation_parts(
                self.transforms,
                self.geometry,
                self.projection,
                gate_weight,
                input,
            )?;
            let activation = if use_transformed {
                self.projection.transformed.as_slice()
            } else {
                input
            };
            let mut prepared = self.projection.matvec.prepare_f32_executor_with(
                gate_weight,
                activation,
                &*executor,
            )?;
            self.projection.fusions.external_ffn_swiglu.attempt();
            prepared.matvec_ffn_swiglu_with_executor(gate_weight, up_weight, up, executor)?;
            self.projection.fusions.external_ffn_swiglu.complete();
            return Ok(());
        }
        self.project_group_into([up_weight, gate_weight], input, [up, gate])?;
        if self.transforms.basis(down_weight) == (true, false)
            && down_weight.dimensions.first().copied() == Some(up.len())
            && let BlockHadamard::Eligible(signs) =
                self.transforms.block_hadamard_for(down_weight, up.len())
        {
            if self.adapters.has_target(&down_weight.name) {
                self.projection.fusions.adapter_swiglu_hadamard.attempt();
                self.arithmetic.swiglu_hadamard_preserving_up_into(
                    gate,
                    up,
                    self.transforms.block,
                    signs,
                    self.projection.matvec.row_parallelism(),
                    &mut self.projection.transformed,
                )?;
                self.projection.fusions.adapter_swiglu_hadamard.complete();
                self.projection.pre_transformed_len = Some(up.len());
                self.projection.pre_transformed_grouped = false;
                return Ok(());
            }
            self.projection.fusions.swiglu_hadamard.attempt();
            if self
                .arithmetic
                .swiglu_hadamard_read_into_with_parallelism(
                    gate,
                    up,
                    self.transforms.block,
                    signs,
                    self.projection.matvec.row_parallelism(),
                    &mut self.projection.transformed,
                )
                .is_ok()
            {
                self.projection.fusions.swiglu_hadamard.complete();
                self.projection.pre_transformed_len = Some(up.len());
                self.projection.pre_transformed_grouped = false;
                return Ok(());
            }
            self.projection.fusions.swiglu_hadamard.fallback();
        }
        self.arithmetic.swiglu_in_place_with_parallelism(
            gate,
            up,
            self.projection.matvec.row_parallelism(),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Separate immutable committed state from reusable transactional scratch."
    )]
    fn full_attention(
        &mut self,
        layer: &FullAttention,
        input: &[f32],
        keys: &mut KvCache,
        values: &mut KvCache,
        scratch: &mut AttentionScratch,
        delta: &mut LayerDelta,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        let LayerDelta::Full { key, value } = delta else {
            return Err(invalid("decoder full-attention delta kind mismatch"));
        };
        self.project_group_into(
            [&layer.query, &layer.key, &layer.value],
            input,
            [&mut scratch.projected, key, value],
        )?;
        self.full_attention_state(
            layer,
            &scratch.projected,
            key,
            value,
            keys,
            values,
            &mut scratch.query,
            &mut scratch.scores,
            &mut scratch.packed_probs,
            &mut scratch.frequencies,
            &mut scratch.attended,
        )?;
        self.project_into(&layer.output, &scratch.attended, output)
    }

    fn full_attention_kv_only(
        &mut self,
        layer: &FullAttention,
        input: &[f32],
        scratch: &mut AttentionScratch,
        delta: &mut LayerDelta,
    ) -> Result<()> {
        let LayerDelta::Full { key, value } = delta else {
            return Err(invalid("decoder full-attention delta kind mismatch"));
        };
        self.project_group_into([&layer.key, &layer.value], input, [key, value])?;
        let g = self.geometry;
        if !self.frequencies_ready {
            rope_frequencies_mrope(g, self.mrope_positions, &mut scratch.frequencies)?;
            self.frequencies_ready = true;
        }
        let arithmetic = self.arithmetic;
        let key_norm: &[f32] = &layer.key_norm;
        let frequencies: &[(f32, f32)] = &scratch.frequencies;
        self.projection
            .matvec
            .row_parallelism()
            .update_paired_chunks(key, g.head, value, g.head, |_, key_chunk, value_chunk| {
                let key_finite = arithmetic.normalize_rope_round_f16_heads_in_place(
                    key_chunk,
                    key_norm,
                    g.epsilon,
                    g,
                    frequencies,
                )?;
                let mut value_finite = true;
                for value_head in value_chunk.chunks_exact_mut(g.head) {
                    value_finite &= round_f16_slice(value_head);
                }
                if !key_finite {
                    return Err(invalid("nonfinite values in binary16 key cache"));
                }
                if !value_finite {
                    return Err(invalid("nonfinite values in binary16 value cache"));
                }
                Ok(())
            })
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Preserve scalar nonflash F16 matmul inputs and binary64 accumulation rounded to binary32."
    )]
    fn full_attention_state(
        &mut self,
        layer: &FullAttention,
        projected: &[f32],
        key: &mut [f32],
        value: &mut [f32],
        keys: &mut KvCache,
        values: &mut KvCache,
        query_scratch: &mut Vec<f32>,
        scores_scratch: &mut Vec<f32>,
        packed_probs_scratch: &mut Vec<u16>,
        frequencies_scratch: &mut Vec<(f32, f32)>,
        attended: &mut Vec<f32>,
    ) -> Result<()> {
        enum FourProbs<'a> {
            Packed(&'a [[u16; 4]]),
            Unpacked([&'a [f32]; 4]),
        }
        let g = self.geometry;
        // Geometry and position are shared by every full-attention layer in
        // this token evaluation. Reuse the exact scalar frequencies for Q/K
        // and subsequent layers; the flag resets for every evaluation attempt.
        if !self.frequencies_ready {
            rope_frequencies_mrope(g, self.mrope_positions, frequencies_scratch)?;
            self.frequencies_ready = true;
        }
        resize_into(g.head * g.heads, query_scratch)?;
        let arithmetic = self.arithmetic;
        let query_norm: &[f32] = &layer.query_norm;
        let frequencies: &[(f32, f32)] = frequencies_scratch;
        let normalize_queries = |base_head: usize, query_chunk: &mut [f32]| {
            let heads = query_chunk.len() / g.head;
            let src = &projected[base_head * 2 * g.head..(base_head + heads) * 2 * g.head];
            // F16 K x Q converts the F32 query to F16 even with F32 precision.
            let query_finite = arithmetic.normalize_rope_round_f16_heads_into(
                src,
                query_norm,
                g.epsilon,
                2 * g.head,
                g,
                frequencies,
                query_chunk,
            )?;
            if !query_finite {
                return Err(invalid("nonfinite values in binary16 attention query"));
            }
            Ok(())
        };
        let key_norm: &[f32] = &layer.key_norm;
        let normalize_key_values = |key_chunk: &mut [f32], value_chunk: &mut [f32]| {
            let key_finite = arithmetic.normalize_rope_round_f16_heads_in_place(
                key_chunk,
                key_norm,
                g.epsilon,
                g,
                frequencies,
            )?;
            let mut value_finite = true;
            for value_head in value_chunk.chunks_exact_mut(g.head) {
                value_finite &= round_f16_slice(value_head);
            }
            if !key_finite {
                return Err(invalid("nonfinite values in binary16 key cache"));
            }
            if !value_finite {
                return Err(invalid("nonfinite values in binary16 value cache"));
            }
            Ok(())
        };
        let parallelism = self.projection.matvec.row_parallelism();
        let heads_per_kv = g.heads / g.kv_heads;
        let mut packed_preencoded = false;
        if parallelism.workers() > 1 && g.kv_heads > 1 {
            // Partition by KV heads so every worker prepares its own query/KV
            // heads under a single barrier. Defer KV errors until every query
            // task succeeds, preserving query-first and earliest-KV-task error
            // precedence without synchronizing successful tasks with each other.
            // Only provisional scratch changes before complete graph publication.
            let key_value_failure = std::sync::Mutex::new(None);
            if let Some(targets) = quantized_kv::begin_prepare_current(keys, values, g.kv_heads)?
                && query_scratch.len() == g.heads * g.head
                && key.len() == g.kv_heads * g.head
                && value.len() == g.kv_heads * g.head
            {
                let key_quantizer = targets.key_quantizer;
                let value_quantizer = targets.value_quantizer;
                let key_record_bytes = targets.key_record_bytes;
                let value_record_bytes = targets.value_record_bytes;
                parallelism.update_quintuple_chunks(
                    query_scratch,
                    heads_per_kv * g.head,
                    key,
                    g.head,
                    value,
                    g.head,
                    targets.key_prepared,
                    key_record_bytes,
                    targets.value_prepared,
                    value_record_bytes,
                    |base_kv, query_chunk, key_chunk, value_chunk, key_out, value_out| {
                        normalize_queries(base_kv * heads_per_kv, query_chunk)?;
                        let kv_result = (|| -> Result<()> {
                            normalize_key_values(key_chunk, value_chunk)?;
                            for (((key_head, out_key), value_head), out_value) in key_chunk
                                .chunks_exact(g.head)
                                .zip(key_out.chunks_exact_mut(key_record_bytes))
                                .zip(value_chunk.chunks_exact(g.head))
                                .zip(value_out.chunks_exact_mut(value_record_bytes))
                            {
                                key_quantizer.encode(key_head, out_key)?;
                                value_quantizer.encode(value_head, out_value)?;
                            }
                            Ok(())
                        })();
                        if let Err(error) = kv_result {
                            let mut failure = key_value_failure.lock().map_err(|_| {
                                invalid("attention preparation failure lock poisoned")
                            })?;
                            if failure.as_ref().is_none_or(|&(base, _)| base_kv < base) {
                                *failure = Some((base_kv, error));
                            }
                        }
                        Ok(())
                    },
                )?;
                packed_preencoded = true;
            } else {
                parallelism.update_triple_chunks(
                    query_scratch,
                    heads_per_kv * g.head,
                    key,
                    g.head,
                    value,
                    g.head,
                    |base_kv, query_chunk, key_chunk, value_chunk| {
                        normalize_queries(base_kv * heads_per_kv, query_chunk)?;
                        if let Err(error) = normalize_key_values(key_chunk, value_chunk) {
                            let mut failure = key_value_failure.lock().map_err(|_| {
                                invalid("attention preparation failure lock poisoned")
                            })?;
                            if failure.as_ref().is_none_or(|&(base, _)| base_kv < base) {
                                *failure = Some((base_kv, error));
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            if let Some((_, error)) = key_value_failure
                .into_inner()
                .map_err(|_| invalid("attention preparation failure lock poisoned"))?
            {
                return Err(error);
            }
        } else {
            parallelism.update_chunks(query_scratch, g.head, normalize_queries)?;
            parallelism.update_paired_chunks(
                key,
                g.head,
                value,
                g.head,
                |_, key_chunk, value_chunk| normalize_key_values(key_chunk, value_chunk),
            )?;
        }
        resize_into(g.head * g.heads, attended)?;
        let score_len = self.position + 1;
        let packed_schedule =
            quantized_kv::grouped_decode_schedule(keys, values, g.heads, parallelism);
        let score_rows = packed_schedule
            .as_ref()
            .map_or(g.heads, quantized_kv::DecodeHeadSchedule::score_rows);
        resize_attention_scores(
            score_rows,
            score_len,
            keys.maximum / keys.width,
            scores_scratch,
        )?;
        let scale = 1.0 / small_float(g.head)?.sqrt();
        let arithmetic = self.arithmetic;
        let query_ref: &[f32] = query_scratch;
        let key_ref: &[f32] = key;
        let value_ref: &[f32] = value;
        if let Some(schedule) = packed_schedule.as_ref() {
            return quantized_kv::attend_with_decode_schedule(
                keys,
                values,
                query_ref,
                projected,
                key_ref,
                value_ref,
                attended,
                scores_scratch,
                scale,
                arithmetic,
                schedule,
                packed_preencoded,
            );
        }
        // Preserve KV-aligned Swift decode groups while minimizing worst-case
        // worker rounds across any worker count (e.g. unit 2 on 6 X2 workers,
        // unit 3 on 8 X1 workers, unit 6 on 4 workers). Other geometries and
        // source-order arithmetic keep their existing dispatch.
        let workers = self.projection.matvec.row_parallelism().workers();
        let head_unit = decode_head_unit(
            g.heads,
            heads_per_kv,
            workers,
            matches!(arithmetic, Arithmetic::PinnedSwift),
        );
        if matches!(arithmetic, Arithmetic::PinnedSwift) {
            resize_attention_packed_probs(
                g.heads,
                score_len,
                keys.maximum / keys.width,
                packed_probs_scratch,
            )?;
        }
        let attend_f16_chunk = |base_unit: usize,
                                attended_chunk: &mut [f32],
                                scores_chunk: &mut [f32],
                                mut packed_chunk: Option<&mut [u16]>|
         -> Result<()> {
            let base_head = base_unit * head_unit;
            let chunk_heads = attended_chunk.len() / g.head;
            let mut head_offset = 0;
            while head_offset < chunk_heads {
                let head = base_head + head_offset;
                let kv_head = head / heads_per_kv;
                let offset = kv_head * g.head;
                if matches!(head_unit, 2 | 3 | 6) {
                    let Some(packed) = packed_chunk.as_deref_mut() else {
                        return Err(invalid("missing packed probabilities for grouped decode"));
                    };
                    let att_slice = &mut attended_chunk
                        [head_offset * g.head..(head_offset + head_unit) * g.head];
                    let score_slice = &mut scores_chunk
                        [head_offset * score_len..(head_offset + head_unit) * score_len];
                    let packed_slice =
                        &mut packed[head_offset * score_len..(head_offset + head_unit) * score_len];
                    match head_unit {
                        6 => {
                            let (packed_group, rem) = packed_slice.as_chunks_mut::<6>();
                            if !rem.is_empty() {
                                return Err(invalid("unaligned six-head packed probability slice"));
                            }
                            attention_six::attend_group::<6>(
                                g,
                                head,
                                query_ref,
                                projected,
                                keys,
                                values,
                                key_ref,
                                value_ref,
                                att_slice,
                                score_slice,
                                packed_group,
                                scale,
                            )?;
                        }
                        3 => {
                            let (packed_group, rem) = packed_slice.as_chunks_mut::<3>();
                            if !rem.is_empty() {
                                return Err(invalid(
                                    "unaligned three-head packed probability slice",
                                ));
                            }
                            attention_six::attend_group::<3>(
                                g,
                                head,
                                query_ref,
                                projected,
                                keys,
                                values,
                                key_ref,
                                value_ref,
                                att_slice,
                                score_slice,
                                packed_group,
                                scale,
                            )?;
                        }
                        _ => {
                            let (packed_group, rem) = packed_slice.as_chunks_mut::<2>();
                            if !rem.is_empty() {
                                return Err(invalid("unaligned two-head packed probability slice"));
                            }
                            attention_six::attend_group::<2>(
                                g,
                                head,
                                query_ref,
                                projected,
                                keys,
                                values,
                                key_ref,
                                value_ref,
                                att_slice,
                                score_slice,
                                packed_group,
                                scale,
                            )?;
                        }
                    }
                    head_offset += head_unit;
                    continue;
                }
                if head_offset + 4 <= chunk_heads && kv_head == (head + 3) / heads_per_kv {
                    let (r01, r23) = attended_chunk
                        [head_offset * g.head..(head_offset + 4) * g.head]
                        .split_at_mut(2 * g.head);
                    let (r0, r1) = r01.split_at_mut(g.head);
                    let (r2, r3) = r23.split_at_mut(g.head);
                    let (s01, s23) = scores_chunk
                        [head_offset * score_len..(head_offset + 4) * score_len]
                        .split_at_mut(2 * score_len);
                    let (s0, s1) = s01.split_at_mut(score_len);
                    let (s2, s3) = s23.split_at_mut(score_len);
                    let queries = std::array::from_fn(|i| {
                        let h = head + i;
                        &query_ref[h * g.head..(h + 1) * g.head]
                    });
                    let mut past_iter = keys.tokens().enumerate();
                    while let Some((pos0, p0)) = past_iter.next() {
                        if let Some((_, p1)) = past_iter.next() {
                            if let Some((_, p2)) = past_iter.next() {
                                if let Some((_, p3)) = past_iter.next() {
                                    let dots4 = arithmetic.attention_dot_four_keys_four_queries(
                                        queries,
                                        [
                                            &p0[offset..offset + g.head],
                                            &p1[offset..offset + g.head],
                                            &p2[offset..offset + g.head],
                                            &p3[offset..offset + g.head],
                                        ],
                                    )?;
                                    for (k_off, dots) in dots4.into_iter().enumerate() {
                                        let pos = pos0 + k_off;
                                        s0[pos] = dots[0] * scale;
                                        s1[pos] = dots[1] * scale;
                                        s2[pos] = dots[2] * scale;
                                        s3[pos] = dots[3] * scale;
                                    }
                                } else {
                                    let dots2 = arithmetic.attention_dot_two_keys_four_queries(
                                        queries,
                                        [
                                            &p0[offset..offset + g.head],
                                            &p1[offset..offset + g.head],
                                        ],
                                    )?;
                                    for (k_off, dots) in dots2.into_iter().enumerate() {
                                        let pos = pos0 + k_off;
                                        s0[pos] = dots[0] * scale;
                                        s1[pos] = dots[1] * scale;
                                        s2[pos] = dots[2] * scale;
                                        s3[pos] = dots[3] * scale;
                                    }
                                    let pos2 = pos0 + 2;
                                    let dots = arithmetic.attention_dot_four(
                                        queries,
                                        &p2[offset..offset + g.head],
                                    )?;
                                    s0[pos2] = dots[0] * scale;
                                    s1[pos2] = dots[1] * scale;
                                    s2[pos2] = dots[2] * scale;
                                    s3[pos2] = dots[3] * scale;
                                }
                            } else {
                                let dots2 = arithmetic.attention_dot_two_keys_four_queries(
                                    queries,
                                    [&p0[offset..offset + g.head], &p1[offset..offset + g.head]],
                                )?;
                                for (k_off, dots) in dots2.into_iter().enumerate() {
                                    let pos = pos0 + k_off;
                                    s0[pos] = dots[0] * scale;
                                    s1[pos] = dots[1] * scale;
                                    s2[pos] = dots[2] * scale;
                                    s3[pos] = dots[3] * scale;
                                }
                            }
                        } else {
                            let dots = arithmetic
                                .attention_dot_four(queries, &p0[offset..offset + g.head])?;
                            s0[pos0] = dots[0] * scale;
                            s1[pos0] = dots[1] * scale;
                            s2[pos0] = dots[2] * scale;
                            s3[pos0] = dots[3] * scale;
                        }
                    }
                    let current_dots = arithmetic
                        .attention_current_dot_four(queries, &key_ref[offset..offset + g.head])?;
                    s0[score_len - 1] = current_dots[0] * scale;
                    s1[score_len - 1] = current_dots[1] * scale;
                    s2[score_len - 1] = current_dots[2] * scale;
                    s3[score_len - 1] = current_dots[3] * scale;
                    let probs = if let Some(packed) = &mut packed_chunk {
                        let (packed_four, rem) = packed
                            [head_offset * score_len..(head_offset + 4) * score_len]
                            .as_chunks_mut::<4>();
                        if !rem.is_empty() || packed_four.len() != score_len {
                            return Err(invalid("invalid four-head packed probability geometry"));
                        }
                        crate::kernels::pinned_attention::softmax_pack_f16(
                            [s0, s1, s2, s3],
                            packed_four,
                        )?;
                        FourProbs::Packed(packed_four)
                    } else {
                        for scores in [&mut *s0, &mut *s1, &mut *s2, &mut *s3] {
                            arithmetic.attention_softmax_round_f16(scores)?;
                        }
                        FourProbs::Unpacked([s0, s1, s2, s3])
                    };
                    let g0 = attention_gate(projected, head, g.head);
                    let g1 = attention_gate(projected, head + 1, g.head);
                    let g2 = attention_gate(projected, head + 2, g.head);
                    let g3 = attention_gate(projected, head + 3, g.head);
                    for (tile, (((out0, out1), out2), out3)) in r0
                        .chunks_mut(crate::kernels::pinned_attention::VALUE_TILE_FOUR)
                        .zip(r1.chunks_mut(crate::kernels::pinned_attention::VALUE_TILE_FOUR))
                        .zip(r2.chunks_mut(crate::kernels::pinned_attention::VALUE_TILE_FOUR))
                        .zip(r3.chunks_mut(crate::kernels::pinned_attention::VALUE_TILE_FOUR))
                        .enumerate()
                    {
                        let dimension = tile * crate::kernels::pinned_attention::VALUE_TILE_FOUR;
                        let len = out0.len();
                        let gates = [
                            &g0[dimension..dimension + len],
                            &g1[dimension..dimension + len],
                            &g2[dimension..dimension + len],
                            &g3[dimension..dimension + len],
                        ];
                        match probs {
                            FourProbs::Packed(packed_four) => {
                                crate::kernels::pinned_attention::value_tile_four_packed_gated(
                                    values.tokens().take(score_len - 1),
                                    &value_ref[offset + dimension..offset + dimension + len],
                                    packed_four,
                                    offset + dimension,
                                    [out0, out1, out2, out3],
                                    gates,
                                )?;
                            }
                            FourProbs::Unpacked(unpacked) => {
                                arithmetic.attention_value_tile_four(
                                    values,
                                    &value_ref[offset + dimension..offset + dimension + len],
                                    offset + dimension,
                                    unpacked,
                                    [out0, out1, out2, out3],
                                    gates,
                                )?;
                            }
                        }
                    }
                    head_offset += 4;
                    continue;
                }
                let result = &mut attended_chunk[head_offset * g.head..(head_offset + 1) * g.head];
                let scores =
                    &mut scores_chunk[head_offset * score_len..(head_offset + 1) * score_len];
                let q = &query_ref[head * g.head..(head + 1) * g.head];
                for (pos, past) in keys.tokens().enumerate() {
                    scores[pos] =
                        arithmetic.attention_dot(q, &past[offset..offset + g.head])? * scale;
                }
                scores[score_len - 1] =
                    arithmetic.attention_current_dot(q, &key_ref[offset..offset + g.head])? * scale;
                // Nonflash V(F16) x softmax(F16) also converts its RHS to F16.
                arithmetic.attention_softmax_round_f16(scores)?;
                let g_head = attention_gate(projected, head, g.head);
                for (tile, out) in result
                    .chunks_mut(crate::kernels::pinned_attention::VALUE_TILE)
                    .enumerate()
                {
                    let dimension = tile * crate::kernels::pinned_attention::VALUE_TILE;
                    let len = out.len();
                    arithmetic.attention_value_tile(
                        values,
                        &value_ref[offset + dimension..offset + dimension + len],
                        offset + dimension,
                        scores,
                        out,
                    )?;
                    mul_sigmoid_in_place(out, &g_head[dimension..dimension + len]);
                }
                head_offset += 1;
            }
            Ok(())
        };
        if matches!(arithmetic, Arithmetic::PinnedSwift) {
            self.projection
                .matvec
                .row_parallelism()
                .update_triple_chunks(
                    attended,
                    head_unit * g.head,
                    scores_scratch,
                    head_unit * score_len,
                    packed_probs_scratch,
                    head_unit * score_len,
                    |base_unit, attended_chunk, scores_chunk, packed_chunk| {
                        attend_f16_chunk(
                            base_unit,
                            attended_chunk,
                            scores_chunk,
                            Some(packed_chunk),
                        )
                    },
                )
        } else {
            self.projection
                .matvec
                .row_parallelism()
                .update_paired_chunks(
                    attended,
                    head_unit * g.head,
                    scores_scratch,
                    head_unit * score_len,
                    |base_unit, attended_chunk, scores_chunk| {
                        attend_f16_chunk(base_unit, attended_chunk, scores_chunk, None)
                    },
                )
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Separate immutable committed state from reusable transactional scratch."
    )]
    fn recurrent_attention(
        &mut self,
        layer: &RecurrentAttention,
        input: &[f32],
        history: &[f32],
        previous: &[f32],
        scratch: &mut AttentionScratch,
        delta: &mut LayerDelta,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.project_group_into(
            [&layer.qkv, &layer.gate, &layer.beta, &layer.alpha],
            input,
            [
                &mut scratch.projected,
                &mut scratch.gate,
                &mut scratch.beta,
                &mut scratch.alpha,
            ],
        )?;
        self.recurrent_attention_state_for_output(
            layer,
            &mut scratch.projected,
            &scratch.gate,
            &scratch.beta,
            &scratch.alpha,
            history,
            previous,
            delta,
            &mut scratch.attended,
        )?;
        self.project_into(&layer.output, &scratch.attended, output)
    }

    fn recurrent_attention_state_only(
        &mut self,
        layer: &RecurrentAttention,
        input: &[f32],
        history: &[f32],
        previous: &[f32],
        scratch: &mut AttentionScratch,
        delta: &mut LayerDelta,
    ) -> Result<()> {
        self.project_group_into(
            [&layer.qkv, &layer.beta, &layer.alpha],
            input,
            [
                &mut scratch.projected,
                &mut scratch.beta,
                &mut scratch.alpha,
            ],
        )?;
        self.recurrent_attention_state(
            layer,
            &mut scratch.projected,
            None,
            &scratch.beta,
            &scratch.alpha,
            history,
            previous,
            delta,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Separate immutable committed state from reusable transactional scratch."
    )]
    fn recurrent_attention_state(
        &self,
        layer: &RecurrentAttention,
        mixed: &mut [f32],
        gate_ref: Option<&[f32]>,
        beta_ref: &[f32],
        alpha_ref: &[f32],
        history: &[f32],
        previous: &[f32],
        delta: &mut LayerDelta,
        attended: Option<&mut Vec<f32>>,
    ) -> Result<()> {
        self.recurrent_attention_conv_step(layer, mixed, history, delta)?;
        let LayerDelta::Recurrent {
            convolution,
            matrix,
        } = delta
        else {
            return Err(invalid("decoder recurrent-attention delta kind mismatch"));
        };
        resize_into(previous.len(), matrix)?;
        if let Some((gate_ref, attended)) = gate_ref.zip(attended) {
            Self::recurrent_attention_gated_heads(
                self.geometry,
                self.arithmetic,
                self.projection.matvec.row_parallelism(),
                layer,
                mixed,
                gate_ref,
                beta_ref,
                alpha_ref,
                previous,
                matrix,
                attended,
                None,
            )?;
        } else {
            self.recurrent_attention_state_heads(
                layer, mixed, beta_ref, alpha_ref, previous, matrix,
            )?;
        }
        finite(convolution, "convolution state")
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Separate immutable committed state from reusable transactional scratch and fused output projection."
    )]
    fn recurrent_attention_state_for_output(
        &mut self,
        layer: &RecurrentAttention,
        mixed: &mut [f32],
        gate_ref: &[f32],
        beta_ref: &[f32],
        alpha_ref: &[f32],
        history: &[f32],
        previous: &[f32],
        delta: &mut LayerDelta,
        attended: &mut Vec<f32>,
    ) -> Result<()> {
        self.recurrent_attention_conv_step(layer, mixed, history, delta)?;
        let LayerDelta::Recurrent {
            convolution,
            matrix,
        } = delta
        else {
            return Err(invalid("decoder recurrent-attention delta kind mismatch"));
        };
        resize_into(previous.len(), matrix)?;
        let parallelism = self.projection.matvec.row_parallelism();
        let mut pre_transformed = None;
        let mut pre_transformed_grouped = false;
        self.projection.pre_transformed_len = None;
        self.projection.pre_transformed_grouped = false;
        Self::recurrent_attention_gated_heads(
            self.geometry,
            self.arithmetic,
            parallelism,
            layer,
            mixed,
            gate_ref,
            beta_ref,
            alpha_ref,
            previous,
            matrix,
            attended,
            Some(FusedGdnDecodeOutput {
                transforms: self.transforms,
                adapters: self.adapters,
                transformed: &mut self.projection.transformed,
                pre_transformed_len: &mut pre_transformed,
                pre_transformed_grouped: &mut pre_transformed_grouped,
            }),
        )?;
        self.projection.pre_transformed_len = pre_transformed;
        self.projection.pre_transformed_grouped = pre_transformed_grouped;
        finite(convolution, "convolution state")
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep convolution and silu/l2 normalization order auditable together."
    )]
    fn recurrent_attention_conv_step(
        &self,
        layer: &RecurrentAttention,
        mixed: &mut [f32],
        history: &[f32],
        delta: &mut LayerDelta,
    ) -> Result<()> {
        let LayerDelta::Recurrent { convolution, .. } = delta else {
            return Err(invalid("decoder recurrent-attention delta kind mismatch"));
        };
        let g = self.geometry;
        let hist_width = g.convolution - 1;
        if hist_width > 0 {
            resize_into(history.len(), convolution)?;
        } else {
            zeros_into(history.len(), convolution)?;
        }
        let key_width = g.key_width();
        let arithmetic = self.arithmetic;
        let parallelism = self.projection.matvec.row_parallelism();
        if hist_width > 0
            && parallelism.workers() > 1
            && mixed.len().is_multiple_of(g.ssm_head)
            && g.ssm_head.is_multiple_of(4)
        {
            let head_hist = g.ssm_head * hist_width;
            let head_coeff = g.ssm_head * g.convolution;
            let qk_heads = (2 * key_width) / g.ssm_head;
            parallelism.update_paired_chunks(
                mixed,
                g.ssm_head,
                convolution,
                head_hist,
                |base_head, mixed_chunk, conv_chunk| {
                    for (offset, (head_mixed, head_conv)) in mixed_chunk
                        .chunks_exact_mut(g.ssm_head)
                        .zip(conv_chunk.chunks_exact_mut(head_hist))
                        .enumerate()
                    {
                        let head = base_head + offset;
                        let h_slice = &history[head * head_hist..(head + 1) * head_hist];
                        let c_slice = layer
                            .convolution
                            .range(head * head_coeff..(head + 1) * head_coeff);
                        if matches!(arithmetic, Arithmetic::PinnedSwift) {
                            if head < qk_heads {
                                crate::kernels::pinned_convolution::step_silu_clamped_l2_into_coefficients(
                                    h_slice,
                                    head_mixed,
                                    c_slice,
                                    g.convolution,
                                    head_mixed.len(),
                                    g.ssm_head,
                                    g.epsilon,
                                    head_conv,
                                )?;
                            } else {
                                crate::kernels::pinned_convolution::step_silu_into_coefficients(
                                    h_slice,
                                    head_mixed,
                                    c_slice,
                                    g.convolution,
                                    head_conv,
                                )?;
                            }
                        } else {
                            for (channel, mixed_value) in head_mixed.iter_mut().enumerate() {
                                let projected = *mixed_value;
                                let start = channel * hist_width;
                                let coefficients = &c_slice.source()
                                    [channel * g.convolution..(channel + 1) * g.convolution];
                                *mixed_value = arithmetic.convolution_row(
                                    &h_slice[start..start + hist_width],
                                    projected,
                                    coefficients,
                                )?;
                                if hist_width == 3 {
                                    head_conv[start] = h_slice[start + 1];
                                    head_conv[start + 1] = h_slice[start + 2];
                                    head_conv[start + 2] = projected;
                                } else {
                                    head_conv[start..start + hist_width - 1]
                                        .copy_from_slice(&h_slice[start + 1..start + hist_width]);
                                    head_conv[start + hist_width - 1] = projected;
                                }
                            }
                            arithmetic.silu(head_mixed);
                            if head < qk_heads {
                                l2_norm(head_mixed, g.epsilon);
                            }
                        }
                    }
                    Ok(())
                },
            )?;
        } else if matches!(arithmetic, Arithmetic::PinnedSwift) {
            crate::kernels::pinned_convolution::step_silu_clamped_l2_into_coefficients(
                history,
                mixed,
                layer.convolution.view(),
                g.convolution,
                2 * key_width,
                g.ssm_head,
                g.epsilon,
                convolution,
            )?;
        } else {
            for (channel, mixed_value) in mixed.iter_mut().enumerate() {
                let projected = *mixed_value;
                let start = channel * hist_width;
                let coefficients = &layer.convolution.view().source()
                    [channel * g.convolution..(channel + 1) * g.convolution];
                *mixed_value = arithmetic.convolution_row(
                    &history[start..start + hist_width],
                    projected,
                    coefficients,
                )?;
                if hist_width == 3 {
                    convolution[start] = history[start + 1];
                    convolution[start + 1] = history[start + 2];
                    convolution[start + 2] = projected;
                } else if hist_width > 0 {
                    convolution[start..start + hist_width - 1]
                        .copy_from_slice(&history[start + 1..start + hist_width]);
                    convolution[start + hist_width - 1] = projected;
                }
            }
            arithmetic.silu(mixed);
            for head in mixed[..2 * key_width].chunks_exact_mut(g.ssm_head) {
                l2_norm(head, g.epsilon);
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Fused 48-head GDN + 6-block Hadamard dispatch keeps AtomicU8 barrier, OnceLock staging, and error handling explicit."
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "Separate immutable committed state from output gate, attended, and optional fused transform buffers."
    )]
    fn recurrent_attention_gated_heads(
        geometry: &Geometry,
        arithmetic: Arithmetic,
        parallelism: &RowParallelism,
        layer: &RecurrentAttention,
        mixed: &[f32],
        gate_ref: &[f32],
        beta_ref: &[f32],
        alpha_ref: &[f32],
        previous: &[f32],
        matrix: &mut [f32],
        attended: &mut Vec<f32>,
        fused_output: Option<FusedGdnDecodeOutput<'_>>,
    ) -> Result<()> {
        let g = geometry;
        let value_width = g.value_width();
        resize_into(value_width, attended)?;
        let scale = 1.0 / small_float(g.ssm_head)?.sqrt();
        let head_state_len = g.ssm_head * g.ssm_head;
        let norm = RmsNormWeights::new(&layer.norm)?;
        let ctx = DecodeGdnHeadContext {
            g,
            arithmetic,
            layer,
            norm,
            mixed,
            gate_ref,
            beta_ref,
            alpha_ref,
            previous,
            scale,
        };
        if let Some(FusedGdnDecodeOutput {
            transforms,
            adapters,
            transformed,
            pre_transformed_len,
            pre_transformed_grouped,
        }) = fused_output
            && let BlockHadamard::Eligible(valid_signs) =
                transforms.fuse_gdn_grouped_hadamard_48x8_signs(&layer.output, g)
            && !adapters.has_target(&layer.output.name)
        {
            *pre_transformed_len = None;
            *pre_transformed_grouped = false;
            resize_into(value_width, transformed)?;
            let remaining: [std::sync::atomic::AtomicU8; 6] =
                std::array::from_fn(|_| std::sync::atomic::AtomicU8::new(8));
            let finished_heads: [std::sync::OnceLock<&mut [f32]>; 48] =
                std::array::from_fn(|_| std::sync::OnceLock::new());
            let block_out_slots: [std::sync::Mutex<Option<&mut [f32]>>; 6] =
                std::array::from_fn(|_| std::sync::Mutex::new(None));
            for (slot, out_block) in block_out_slots
                .iter()
                .zip(transformed.as_chunks_mut::<1024>().0.iter_mut())
            {
                let Ok(mut guard) = slot.lock() else {
                    return Err(invalid("decode GDN block output lock poisoned"));
                };
                *guard = Some(out_block.as_mut_slice());
            }
            let mut tasks: [Option<DecodeGdnHeadTask<'_>>; 48] = std::array::from_fn(|_| None);
            for (source_head, (state_slice, out_slice)) in matrix
                .chunks_exact_mut(head_state_len)
                .zip(attended.chunks_exact_mut(g.ssm_head))
                .enumerate()
            {
                let target_head = (source_head % 16) * 3 + (source_head / 16);
                tasks[target_head] = Some(DecodeGdnHeadTask {
                    target_head,
                    source_head,
                    state: state_slice,
                    output: Some(out_slice),
                    error: None,
                });
            }
            parallelism.dispatch_tasks_with_wait(
                &mut tasks,
                |_, slot| {
                    let Some(task) = slot else {
                        return;
                    };
                    let Some(out_head) = task.output.take() else {
                        task.error = Some(invalid("missing decode GDN head output slice"));
                        return;
                    };
                    if let Err(err) =
                        run_gdn_decode_gated_head(&ctx, task.source_head, task.state, out_head)
                    {
                        task.error = Some(err);
                        return;
                    }
                    if finished_heads[task.target_head].set(out_head).is_err() {
                        task.error = Some(invalid("duplicate decode GDN head completion"));
                        return;
                    }
                    let block_idx = task.target_head / 8;
                    if remaining[block_idx].fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
                        let taken = {
                            let Ok(mut guard) = block_out_slots[block_idx].lock() else {
                                task.error = Some(invalid("decode GDN block output lock poisoned"));
                                return;
                            };
                            guard.take()
                        };
                        let Some(out_block) = taken else {
                            task.error = Some(invalid("missing decode GDN block output slice"));
                            return;
                        };
                        if let Err(err) = hadamard_grouped_block_from_heads(
                            &finished_heads,
                            block_idx,
                            0,
                            valid_signs,
                            out_block,
                        ) {
                            task.error = Some(err);
                        }
                    }
                },
                || {},
            )?;
            if let Some(err) = tasks
                .iter_mut()
                .find_map(|slot| slot.as_mut().and_then(|task| task.error.take()))
            {
                return Err(err);
            }
            *pre_transformed_len = Some(value_width);
            *pre_transformed_grouped = true;
            return Ok(());
        }
        parallelism.update_paired_chunks(
            matrix,
            head_state_len,
            attended,
            g.ssm_head,
            |base_head, state_chunk, attended_chunk| {
                for (offset, (state, output)) in state_chunk
                    .chunks_exact_mut(head_state_len)
                    .zip(attended_chunk.chunks_exact_mut(g.ssm_head))
                    .enumerate()
                {
                    run_gdn_decode_gated_head(&ctx, base_head + offset, state, output)?;
                }
                Ok(())
            },
        )
    }

    fn recurrent_attention_state_heads(
        &self,
        layer: &RecurrentAttention,
        mixed: &[f32],
        beta_ref: &[f32],
        alpha_ref: &[f32],
        previous: &[f32],
        matrix: &mut [f32],
    ) -> Result<()> {
        let g = self.geometry;
        let key_width = g.key_width();
        let head_state_len = g.ssm_head * g.ssm_head;
        let arithmetic = self.arithmetic;
        self.projection.matvec.row_parallelism().update_chunks(
            matrix,
            head_state_len,
            |base_head, state_chunk| {
                for (offset, state) in state_chunk.chunks_exact_mut(head_state_len).enumerate() {
                    let head = base_head + offset;
                    let prev_state = &previous[head * head_state_len..(head + 1) * head_state_len];
                    let key_head = head % g.ssm_keys;
                    let k = &mixed[key_width + key_head * g.ssm_head
                        ..key_width + (key_head + 1) * g.ssm_head];
                    let v = &mixed[2 * key_width + head * g.ssm_head
                        ..2 * key_width + (head + 1) * g.ssm_head];
                    let decay =
                        recurrent_decay(alpha_ref[head], layer.time_bias[head], layer.decay[head])?;
                    let update = sigmoid(beta_ref[head]);
                    let row_stride = g.ssm_head;
                    for (row_idx, &value) in v.iter().enumerate() {
                        let prev_row =
                            &prev_state[row_idx * row_stride..(row_idx + 1) * row_stride];
                        let state_row =
                            &mut state[row_idx * row_stride..(row_idx + 1) * row_stride];
                        let dot_k =
                            arithmetic.gdn_decay_and_dot_from(prev_row, state_row, k, decay)?;
                        let step_delta = (value - dot_k) * update;
                        arithmetic.gdn_add_scaled(state_row, k, step_delta)?;
                        finite(state_row, "GDN state")?;
                    }
                }
                Ok(())
            },
        )
    }
}

struct DecodeGdnHeadContext<'a> {
    g: &'a Geometry,
    arithmetic: Arithmetic,
    layer: &'a RecurrentAttention,
    norm: RmsNormWeights<'a>,
    mixed: &'a [f32],
    gate_ref: &'a [f32],
    beta_ref: &'a [f32],
    alpha_ref: &'a [f32],
    previous: &'a [f32],
    scale: f32,
}

struct DecodeGdnHeadTask<'a> {
    target_head: usize,
    source_head: usize,
    state: &'a mut [f32],
    output: Option<&'a mut [f32]>,
    error: Option<crate::Error>,
}

#[expect(
    clippy::too_many_lines,
    reason = "Keep per-head gated GDN matrix update and normalized gate parity auditable together."
)]
fn run_gdn_decode_gated_head(
    ctx: &DecodeGdnHeadContext<'_>,
    head: usize,
    state: &mut [f32],
    output: &mut [f32],
) -> Result<()> {
    let g = ctx.g;
    let arithmetic = ctx.arithmetic;
    let layer = ctx.layer;
    let key_width = g.key_width();
    let head_state_len = g.ssm_head * g.ssm_head;
    let prev_state = &ctx.previous[head * head_state_len..(head + 1) * head_state_len];
    // ggml repeat tiles key groups; it does not repeat each key head contiguously.
    let key_head = head % g.ssm_keys;
    let q = &ctx.mixed[key_head * g.ssm_head..(key_head + 1) * g.ssm_head];
    let k = &ctx.mixed[key_width + key_head * g.ssm_head..key_width + (key_head + 1) * g.ssm_head];
    let v = &ctx.mixed[2 * key_width + head * g.ssm_head..2 * key_width + (head + 1) * g.ssm_head];
    let decay = recurrent_decay(
        ctx.alpha_ref[head],
        layer.time_bias[head],
        layer.decay[head],
    )?;
    let update = sigmoid(ctx.beta_ref[head]);
    let handled = matches!(arithmetic, Arithmetic::PinnedSwift)
        && crate::kernels::pinned_gdn::try_step_head_provisional(
            prev_state,
            state,
            crate::kernels::pinned_gdn::ChunkTokenInput {
                query: q,
                key: k,
                value: v,
                decay,
                beta: update,
            },
            ctx.scale,
            output,
        )
        .transpose()?
        .is_some();
    if !handled {
        let row_stride = g.ssm_head;
        let row_count = v.len();
        let eight_row_blocks = row_count / 8;
        for block_idx in 0..eight_row_blocks {
            let row_idx = block_idx * 8;
            let prev_rows: [&[f32]; 8] = std::array::from_fn(|r| {
                &prev_state[(row_idx + r) * row_stride..(row_idx + r + 1) * row_stride]
            });
            let state_slice = &mut state[row_idx * row_stride..(row_idx + 8) * row_stride];
            let (h0, h1) = state_slice.split_at_mut(4 * row_stride);
            let (s01, s23) = h0.split_at_mut(2 * row_stride);
            let (s45, s67) = h1.split_at_mut(2 * row_stride);
            let (s0, s1) = s01.split_at_mut(row_stride);
            let (s2, s3) = s23.split_at_mut(row_stride);
            let (s4, s5) = s45.split_at_mut(row_stride);
            let (s6, s7) = s67.split_at_mut(row_stride);
            let values: [f32; 8] = std::array::from_fn(|r| v[row_idx + r]);
            let outs = arithmetic.gdn_step_eight_rows_from(
                prev_rows,
                [s0, s1, s2, s3, s4, s5, s6, s7],
                k,
                q,
                decay,
                values,
                update,
            )?;
            for (r, &out_val) in outs.iter().enumerate() {
                output[row_idx + r] = out_val * ctx.scale;
            }
        }
        let four_row_blocks = row_count / 4;
        for block_idx in (eight_row_blocks * 2)..four_row_blocks {
            let row_idx = block_idx * 4;
            let prev_rows = [
                &prev_state[row_idx * row_stride..(row_idx + 1) * row_stride],
                &prev_state[(row_idx + 1) * row_stride..(row_idx + 2) * row_stride],
                &prev_state[(row_idx + 2) * row_stride..(row_idx + 3) * row_stride],
                &prev_state[(row_idx + 3) * row_stride..(row_idx + 4) * row_stride],
            ];
            let state_slice = &mut state[row_idx * row_stride..(row_idx + 4) * row_stride];
            let (s01, s23) = state_slice.split_at_mut(2 * row_stride);
            let (s0, s1) = s01.split_at_mut(row_stride);
            let (s2, s3) = s23.split_at_mut(row_stride);
            let values = [v[row_idx], v[row_idx + 1], v[row_idx + 2], v[row_idx + 3]];
            let outs = arithmetic.gdn_step_four_rows_from(
                prev_rows,
                [s0, s1, s2, s3],
                k,
                q,
                decay,
                values,
                update,
            )?;
            output[row_idx] = outs[0] * ctx.scale;
            output[row_idx + 1] = outs[1] * ctx.scale;
            output[row_idx + 2] = outs[2] * ctx.scale;
            output[row_idx + 3] = outs[3] * ctx.scale;
        }
        for row_idx in (four_row_blocks * 4)..row_count {
            let prev_row = &prev_state[row_idx * row_stride..(row_idx + 1) * row_stride];
            let state_row = &mut state[row_idx * row_stride..(row_idx + 1) * row_stride];
            output[row_idx] = arithmetic
                .gdn_step_row_from(prev_row, state_row, k, q, decay, v[row_idx], update)?
                * ctx.scale;
        }
    }
    // Pinned qwen35.cpp build_norm_gated explicitly uses
    // ggml_swiglu_split(gate, normalized), not separate SiLU/MUL nodes.
    arithmetic.normalize_swiglu_in_place(
        output,
        ctx.norm,
        g.epsilon,
        &ctx.gate_ref[head * g.ssm_head..(head + 1) * g.ssm_head],
    )
}

struct FusedGdnDecodeOutput<'a> {
    transforms: &'a Transforms,
    adapters: ActiveAdapters<'a>,
    transformed: &'a mut Vec<f32>,
    pre_transformed_len: &'a mut Option<usize>,
    pre_transformed_grouped: &'a mut bool,
}

fn hadamard_grouped_block_from_heads(
    finished_heads: &[std::sync::OnceLock<&mut [f32]>; 48],
    block_idx: usize,
    tok: usize,
    valid_signs: Option<&[f32]>,
    out_block: &mut [f32],
) -> Result<()> {
    let mut block_in = [0.0_f32; 1024];
    let head_off = tok * 128;
    for (h, dst) in block_in.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        let head_slice = finished_heads[block_idx * 8 + h]
            .get()
            .ok_or_else(|| invalid("missing completed GDN head for fused Hadamard"))?;
        dst.copy_from_slice(&head_slice[head_off..head_off + 128]);
    }
    let block_signs = valid_signs.map(|s| &s[block_idx * 1024..(block_idx + 1) * 1024]);
    crate::kernels::hadamard_grouped_strided_block_into(
        &block_in,
        128,
        block_signs,
        0,
        8,
        1,
        1,
        128,
        out_block,
    )
}

impl Decoder for Qwen35 {
    type Checkpoint = Qwen35Checkpoint;

    fn identity(&self) -> &str {
        &self.identity
    }

    fn vocab_size(&self) -> usize {
        self.vocabulary
    }

    fn reset(&mut self) -> Result<()> {
        // Construction and successful reset establish canonical empty state.
        // Evaluation writes only provisional deltas until its infallible commit
        // advances position, and failed restore staging never changes live state.
        // Avoid refilling the recurrent buffers when callers reset twice (for
        // example request-boundary reset followed by runtime prefix preparation).
        self.discard_folded_verification();
        if self.position == 0 && self.mrope_position == 0 && self.state_consistent {
            self.workspace.decode_step = None;
            self.workspace.turn_prompt_tokens = None;
            return Ok(());
        }
        for state in &mut self.state {
            match state {
                LayerState::Full { keys, values } => {
                    keys.clear();
                    values.clear();
                }
                LayerState::Recurrent {
                    convolution,
                    matrix,
                } => {
                    convolution.fill(0.0);
                    matrix.fill(0.0);
                }
            }
        }
        self.position = 0;
        self.mrope_position = 0;
        self.workspace.decode_step = None;
        self.workspace.turn_prompt_tokens = None;
        self.state_consistent = true;
        Ok(())
    }

    fn evaluate(&mut self, token: u32) -> Result<Vec<f32>> {
        let mut logits = Vec::new();
        self.evaluate_into(token, &mut logits)?;
        Ok(logits)
    }

    fn evaluate_into(&mut self, token: u32, logits: &mut Vec<f32>) -> Result<()> {
        let result = self.evaluate_token_into(token, Some(logits));
        if result.is_err() {
            logits.clear();
        }
        result
    }
    fn evaluate_finite_into<'a>(
        &mut self,
        token: u32,
        logits: &'a mut Vec<f32>,
    ) -> Result<crate::sampling::FiniteLogits<'a>> {
        self.evaluate_into(token, logits)?;
        // evaluate_token_with_executor validates the complete output before
        // committing any layer delta, including CPU and installed executors.
        crate::sampling::FiniteLogits::from_validated(logits)
    }
    fn ingest(&mut self, token: u32) -> Result<()> {
        self.evaluate_token_into(token, None)
    }
    fn ingest_block(
        &mut self,
        tokens: &[u32],
        check: &(impl Fn() -> Result<()> + ?Sized),
    ) -> Result<()> {
        self.ingest_prefill_block(tokens, check)
    }
    fn ingest_block_and_evaluate_last_into(
        &mut self,
        tokens: &[u32],
        output: &mut Vec<f32>,
        check: &(impl Fn() -> Result<()> + ?Sized),
    ) -> Result<()> {
        self.ingest_prefill_block_and_evaluate_last_into(tokens, output, check)
    }
    fn ingest_block_and_evaluate_last_finite_into<'a>(
        &mut self,
        tokens: &[u32],
        output: &'a mut Vec<f32>,
        check: &(impl Fn() -> Result<()> + ?Sized),
    ) -> Result<crate::sampling::FiniteLogits<'a>> {
        self.ingest_block_and_evaluate_last_into(tokens, output, check)?;
        // ingest_prefill_block_and_evaluate_last_into validates complete finite
        // output before committing state, or clears `output` on any error.
        crate::sampling::FiniteLogits::from_validated(output)
    }
    fn batched_evaluation_capacity(&self) -> usize {
        self.verification_capacity()
    }
    fn evaluate_batch_into(
        &mut self,
        tokens: &[u32],
        output: &mut Vec<Vec<f32>>,
        check: &(impl Fn() -> Result<()> + ?Sized),
    ) -> Result<()> {
        self.evaluate_verification_block(tokens, output, check)
    }
    fn evaluate_image_chunk(
        &mut self,
        embeddings: &[f32],
        grid_width: usize,
        grid_height: usize,
        logits: Option<&mut Vec<f32>>,
        check: &(impl Fn() -> Result<()> + ?Sized),
    ) -> Result<()> {
        Self::evaluate_image_chunk(self, embeddings, grid_width, grid_height, logits, check)
    }
    fn supports_folded_verification(&self) -> bool {
        Self::supports_folded_verification(self)
    }
    fn has_pending_folded_verification(&self) -> bool {
        Self::has_pending_folded_verification(self)
    }
    fn evaluate_verification_block_folded(
        &mut self,
        carried_tokens: &[u32],
        tokens: &[u32],
        output: &mut Vec<Vec<f32>>,
        check: &(impl Fn() -> Result<()> + ?Sized),
    ) -> Result<()> {
        Self::evaluate_verification_block_folded(self, carried_tokens, tokens, output, check)
    }
    fn commit_folded_verification(&mut self, kept: usize) -> Result<()> {
        Self::commit_folded_verification(self, kept)
    }
    fn commit_full_folded_verification(&mut self, tokens: usize) -> Result<()> {
        Self::commit_full_folded_verification(self, tokens)
    }
    fn supports_folded_correction(&self) -> bool {
        self.projection_executor.is_none() && Self::supports_folded_verification(self)
    }
    fn flush_folded_verification(
        &mut self,
        check: &(impl Fn() -> Result<()> + ?Sized),
    ) -> Result<()> {
        Self::flush_folded_verification(self, check)
    }
    fn discard_folded_verification(&mut self) {
        Self::discard_folded_verification(self);
    }
    fn reserve_request(&mut self, prompt_tokens: usize, max_tokens: usize) {
        if max_tokens > 0 {
            self.begin_decode_turn(prompt_tokens);
        }
        for state in &mut self.state {
            if let LayerState::Full { keys, values } = state {
                keys.reserve_request_pages(prompt_tokens, max_tokens);
                values.reserve_request_pages(prompt_tokens, max_tokens);
            }
        }
    }
    fn checkpoint_bytes(&self) -> usize {
        // Deliberately charge each referenced page in full for every snapshot,
        // including its Arc header and page table. Runtime admission therefore
        // overcounts shared pages rather than undercounting unique pages or
        // retained recurrent snapshots. Tails are private: subsequent append
        // needs no payload COW. Allocator overhead and graph scratch remain
        // outside this element/metadata storage bound, as for live state.
        // Empty checkpoints retain no layer payload. Continue charging their
        // unused layer-table capacity conservatively, without charging the
        // canonical zero recurrent buffers or spare KV capacity after reset.
        size_of::<Qwen35Checkpoint>()
            + self.identity.capacity()
            + self.state.capacity() * size_of::<LayerState>()
            + if self.position == 0 {
                0
            } else {
                self.state.iter().map(LayerState::bytes).sum::<usize>()
            }
    }

    fn checkpoint(&self) -> Result<Self::Checkpoint> {
        if self.has_pending_folded_verification() {
            return Err(invalid(
                "cannot capture checkpoint with pending folded verification",
            ));
        }
        if !self.state_consistent {
            return Err(invalid(
                "decoder state is inconsistent after failed evaluation and requires reset or restore",
            ));
        }
        Ok(Qwen35Checkpoint {
            provenance: self.provenance.clone(),
            identity: copy_string(&self.identity)?,
            context_limit: self.context_limit,
            position: self.position,
            mrope_position: self.mrope_position,
            decode_step: self.active_decode_step(),
            // Graph evaluation commits all layer deltas and position together.
            // Position zero therefore has one exact representation, even after
            // a failed first evaluation has populated workspace scratch.
            layers: if self.position == 0 {
                Vec::new()
            } else {
                copy_state_with_parallelism(
                    &self.state,
                    self.workspace.projection.matvec.row_parallelism(),
                )?
            },
            projection_plan_digest: None,
        })
    }

    fn checkpoint_into(&self, target: &mut Self::Checkpoint) -> Result<()> {
        if self.has_pending_folded_verification() {
            return Err(invalid(
                "cannot capture checkpoint with pending folded verification",
            ));
        }
        if !self.state_consistent {
            return Err(invalid(
                "decoder state is inconsistent after failed evaluation and requires reset or restore",
            ));
        }
        copy_string_into(&self.identity, &mut target.identity)?;
        if self.position == 0 {
            target.layers.clear();
        } else {
            copy_state_into_with_parallelism(
                &self.state,
                &mut target.layers,
                self.workspace.projection.matvec.row_parallelism(),
            )?;
        }
        target.provenance = self.provenance.clone();
        target.context_limit = self.context_limit;
        target.position = self.position;
        target.mrope_position = self.mrope_position;
        target.decode_step = self.active_decode_step();
        target.projection_plan_digest = None;
        Ok(())
    }

    fn restore(&mut self, checkpoint: &Self::Checkpoint) -> Result<()> {
        self.discard_folded_verification();
        if !Arc::ptr_eq(&checkpoint.provenance, &self.provenance)
            || checkpoint.identity != self.identity
            || checkpoint.context_limit != self.context_limit
            || if checkpoint.position == 0 {
                !checkpoint.layers.is_empty()
            } else {
                checkpoint.layers.len() != self.state.len()
            }
            || checkpoint.position > self.context_limit
        {
            return Err(invalid(
                "checkpoint belongs to a different model or context",
            ));
        }
        if checkpoint.mrope_position > checkpoint.position {
            return Err(invalid(
                "checkpoint belongs to a different model or context",
            ));
        }
        if checkpoint.position == 0 {
            // All provenance and shape checks precede this infallible reset of
            // existing live storage; scratch and other snapshots remain private.
            let saved_turn_prompt_tokens = self.workspace.turn_prompt_tokens;
            self.reset()?;
            self.workspace.turn_prompt_tokens = saved_turn_prompt_tokens;
            self.workspace.decode_step = checkpoint.decode_step;
            return Ok(());
        }
        restore_state_in_place_with_parallelism(
            &mut self.state,
            &checkpoint.layers,
            checkpoint.position,
            self.workspace.projection.matvec.row_parallelism(),
        )?;
        self.position = checkpoint.position;
        self.mrope_position = checkpoint.mrope_position;
        self.workspace.decode_step = checkpoint.decode_step;
        self.state_consistent = true;
        Ok(())
    }
}

fn foldable(name: &str) -> bool {
    if name == "output.weight" {
        return true;
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((index, suffix)) = rest.split_once('.') else {
        return false;
    };
    !index.is_empty()
        && index.bytes().all(|byte| byte.is_ascii_digit())
        && matches!(
            suffix,
            "attn_q.weight"
                | "attn_k.weight"
                | "attn_v.weight"
                | "attn_qkv.weight"
                | "attn_gate.weight"
                | "attn_output.weight"
                | "ffn_gate.weight"
                | "ffn_up.weight"
                | "ffn_down.weight"
                | "ssm_out.weight"
        )
}

fn is_unloaded_mtp_hadamard_weight(name: &str, layer_count: usize, block_count: usize) -> bool {
    if layer_count >= block_count {
        return false;
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((index_str, suffix)) = rest.split_once('.') else {
        return false;
    };
    if index_str.is_empty() || !index_str.bytes().all(|byte| byte.is_ascii_digit()) {
        return false;
    }
    let Ok(index) = index_str.parse::<usize>() else {
        return false;
    };
    (layer_count..block_count).contains(&index) && (suffix.starts_with("nextn.") || foldable(name))
}

fn reject_unsupported(metadata: &Metadata) -> Result<()> {
    for key in metadata.keys() {
        if let Some(key) = key.strip_prefix("qwen35.")
            && !matches!(
                key,
                "block_count"
                    | "nextn_predict_layers"
                    | "context_length"
                    | "embedding_length"
                    | "feed_forward_length"
                    | "attention.head_count"
                    | "attention.head_count_kv"
                    | "attention.key_length"
                    | "attention.value_length"
                    | "attention.layer_norm_rms_epsilon"
                    | "attention.recurrent_layers"
                    | "attention.causal"
                    | "rope.dimension_count"
                    | "rope.dimension_sections"
                    | "rope.freq_base"
                    | "rope.scaling.type"
                    | "ssm.state_size"
                    | "ssm.group_count"
                    | "ssm.time_step_rank"
                    | "ssm.inner_size"
                    | "ssm.conv_kernel"
                    | "full_attention_interval"
                    | "expert_count"
                    | "expert_used_count"
            )
        {
            return Err(invalid(format!("unsupported Qwen35 metadata: {key}")));
        }
        if let Some(key) = key.strip_prefix("prism.hadamard.")
            && !matches!(
                key,
                "version"
                    | "tied_output"
                    | "block_size"
                    | "transform"
                    | "axis"
                    | "sign_mode"
                    | "weight_names"
                    | "inverse_weight_names"
                    | "sign_widths"
                    | "sign_values"
                    | "gdn_v_grouped"
            )
        {
            return Err(invalid(format!("unsupported Hadamard metadata: {key}")));
        }
    }
    for key in ["qwen35.expert_count", "qwen35.expert_used_count"] {
        if optional_integer(metadata, key, 0)? != 0 {
            return Err(invalid("MoE graph is not supported"));
        }
    }
    for key in [
        "qwen35.rope.scaling.factor",
        "qwen35.rope.scaling.attn_factor",
        "qwen35.attention.scale",
    ] {
        if metadata.contains_key(key) {
            return Err(invalid(format!("unsupported graph override: {key}")));
        }
    }
    if let Some(scaling) = metadata.get("qwen35.rope.scaling.type")
        && scaling.as_str() != Some("none")
    {
        return Err(invalid("scaled RoPE is not supported"));
    }
    if !optional_bool(metadata, "qwen35.attention.causal", true)? {
        return Err(invalid("noncausal Qwen35 attention is not supported"));
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Keeps complete trellis validation, banded head binding, and orphan rejection together."
)]
fn load_trellis_heads_and_weights(
    model: &Model,
    metadata: &Metadata,
    embedding_width: usize,
    consumed: &mut BTreeSet<String>,
) -> Result<(EmbeddingSource, OutputHead, usize, TrellisWeights, bool)> {
    use crate::kernels::trellis::{
        SideTransform, TrellisDesc, TrellisWeight, validate_permutation_i32,
    };

    let trellis_meta_present = metadata.keys().any(|key| key.starts_with("trellis."));
    let has_coded_tensor = model
        .tensors
        .values()
        .any(|t| crate::kernels::is_trellis_kind(t.kind));
    let has_trellis_side = model
        .tensors
        .keys()
        .any(|name| name.contains(".trellis_") || name.ends_with(".vocab_gather"));

    if !trellis_meta_present && !has_coded_tensor && !has_trellis_side {
        let embedding = tensor(model, "token_embd.weight", &[embedding_width, 0])?;
        let vocabulary = embedding.dimensions[1];
        if vocabulary == 0 || vocabulary > 2_097_152 {
            return Err(invalid("vocabulary size exceeds decoder bounds"));
        }
        let output = optional_tensor(model, "output.weight", &[embedding_width, vocabulary])?
            .unwrap_or_else(|| embedding.clone());
        return Ok((
            EmbeddingSource::Plain(embedding),
            OutputHead::Plain(output),
            vocabulary,
            TrellisWeights::default(),
            false,
        ));
    }

    if integer(metadata, "trellis.version")? != 1 {
        return Err(invalid("trellis.version must equal 1"));
    }

    let mut coded_map: BTreeMap<String, TrellisWeight> = BTreeMap::new();
    for (name, w_tensor) in &model.tensors {
        if !crate::kernels::is_trellis_kind(w_tensor.kind) {
            continue;
        }
        let stem = name
            .strip_suffix(".weight")
            .ok_or_else(|| invalid(format!("coded trellis tensor {name} must end in .weight")))?;
        if w_tensor.dimensions.len() != 2 {
            return Err(invalid(format!("coded trellis tensor {name} must be 2D")));
        }
        let k = w_tensor.dimensions[0];
        let n = w_tensor.dimensions[1];
        let req_side = |suffix: &str| -> Result<(&Tensor, String)> {
            let side_name = format!("{stem}.{suffix}");
            let found = model
                .tensors
                .get(&side_name)
                .ok_or_else(|| invalid(format!("missing trellis side tensor: {side_name}")))?;
            Ok((found, side_name))
        };
        let (s16, s16_name) = req_side("trellis_s16")?;
        let (pre, pre_name) = req_side("trellis_pre")?;
        let (post, post_name) = req_side("trellis_post")?;
        let pin_name = format!("{stem}.trellis_pin");
        let out_perm_name = format!("{stem}.trellis_pout");
        let pin = model.tensors.get(&pin_name);
        let out_perm = model.tensors.get(&out_perm_name);
        let desc_key = format!("trellis.desc.{stem}");
        let desc_val = metadata
            .get(&desc_key)
            .ok_or_else(|| invalid(format!("missing trellis descriptor {desc_key}")))?;
        let desc = TrellisDesc::from_metadata(k, n, desc_val)?;
        let built = TrellisWeight::from_tensors(w_tensor, s16, pre, post, pin, out_perm, desc)?;
        consumed.insert(s16_name);
        consumed.insert(pre_name);
        consumed.insert(post_name);
        if pin.is_some() {
            consumed.insert(pin_name);
        }
        if out_perm.is_some() {
            consumed.insert(out_perm_name);
        }
        coded_map.insert(name.clone(), built);
    }

    for key in metadata.keys() {
        if let Some(rest) = key.strip_prefix("trellis.") {
            if matches!(rest, "version" | "lm_head_bands" | "embed_bands") {
                continue;
            }
            if let Some(stem) = rest.strip_prefix("desc.")
                && coded_map.contains_key(&format!("{stem}.weight"))
            {
                continue;
            }
            return Err(invalid(format!(
                "unsupported or orphan trellis metadata key: {key}"
            )));
        }
    }
    for name in model.tensors.keys() {
        if name.contains(".trellis_") && !consumed.contains(name) {
            return Err(invalid(format!("orphan trellis side tensor: {name}")));
        }
    }

    let embed_bands =
        if let Some(count) = optional_integer_present(metadata, "trellis.embed_bands")? {
            if count == 0 || count > 256 {
                return Err(invalid("trellis.embed_bands must be between 1 and 256"));
            }
            Some(count)
        } else {
            None
        };

    let (embedding, vocabulary) = if let Some(count) = embed_bands {
        if model.tensors.contains_key("token_embd.weight") {
            return Err(invalid(
                "trellis.embed_bands cannot coexist with token_embd.weight",
            ));
        }
        let mut bands = Vec::with_capacity(count);
        let mut offsets = Vec::with_capacity(count);
        let mut total_rows = 0_usize;
        for idx in 0..count {
            let name = format!("token_embd.band{idx:02}.weight");
            let tw = coded_map
                .remove(&name)
                .ok_or_else(|| invalid(format!("missing or uncoded embedding band: {name}")))?;
            if tw.k != embedding_width || tw.desc.rows != SideTransform::Identity {
                return Err(invalid(format!(
                    "embedding band {name} has mismatched width or non-identity row transform"
                )));
            }
            consumed.insert(name);
            offsets.push(total_rows);
            total_rows = total_rows
                .checked_add(tw.n)
                .ok_or_else(|| invalid("embedding band vocabulary overflow"))?;
            bands.push(tw);
        }
        if total_rows == 0 || total_rows > 2_097_152 {
            return Err(invalid("vocabulary size exceeds decoder bounds"));
        }
        let gather_tensor = model
            .tensors
            .get("token_embd.vocab_gather")
            .ok_or_else(|| invalid("missing token_embd.vocab_gather tensor"))?;
        let vocab_gather = validate_permutation_i32(gather_tensor, total_rows)?;
        consumed.insert("token_embd.vocab_gather".to_owned());
        (
            EmbeddingSource::TrellisBanded(TrellisBandedHead {
                bands,
                band_row_offsets: offsets,
                vocab_gather,
            }),
            total_rows,
        )
    } else if let Some(tw) = coded_map.remove("token_embd.weight") {
        if tw.k != embedding_width || tw.desc.rows != SideTransform::Identity {
            return Err(invalid(
                "coded token_embd.weight requires embedding width match and identity row transform",
            ));
        }
        let vocab = tw.n;
        if vocab == 0 || vocab > 2_097_152 {
            return Err(invalid("vocabulary size exceeds decoder bounds"));
        }
        (EmbeddingSource::Trellis(tw), vocab)
    } else {
        let emb = tensor(model, "token_embd.weight", &[embedding_width, 0])?;
        let vocab = emb.dimensions[1];
        if vocab == 0 || vocab > 2_097_152 {
            return Err(invalid("vocabulary size exceeds decoder bounds"));
        }
        (EmbeddingSource::Plain(emb), vocab)
    };

    let lm_head_bands =
        if let Some(count) = optional_integer_present(metadata, "trellis.lm_head_bands")? {
            if count == 0 || count > 256 {
                return Err(invalid("trellis.lm_head_bands must be between 1 and 256"));
            }
            Some(count)
        } else {
            None
        };

    let output = if let Some(count) = lm_head_bands {
        if model.tensors.contains_key("output.weight") {
            return Err(invalid(
                "trellis.lm_head_bands cannot coexist with output.weight",
            ));
        }
        let mut bands = Vec::with_capacity(count);
        let mut offsets = Vec::with_capacity(count);
        let mut total_rows = 0_usize;
        for idx in 0..count {
            let name = format!("output.band{idx:02}.weight");
            let tw = coded_map
                .remove(&name)
                .ok_or_else(|| invalid(format!("missing or uncoded output band: {name}")))?;
            if tw.k != embedding_width {
                return Err(invalid(format!("output band {name} width mismatch")));
            }
            consumed.insert(name);
            offsets.push(total_rows);
            total_rows = total_rows
                .checked_add(tw.n)
                .ok_or_else(|| invalid("output band vocabulary overflow"))?;
            bands.push(tw);
        }
        if total_rows != vocabulary {
            return Err(invalid("output bands row count does not match vocabulary"));
        }
        let gather_tensor = model
            .tensors
            .get("output.vocab_gather")
            .ok_or_else(|| invalid("missing output.vocab_gather tensor"))?;
        let vocab_gather = validate_permutation_i32(gather_tensor, vocabulary)?;
        consumed.insert("output.vocab_gather".to_owned());
        OutputHead::TrellisBanded(TrellisBandedHead {
            bands,
            band_row_offsets: offsets,
            vocab_gather,
        })
    } else if let Some(tw) = coded_map.remove("output.weight") {
        if tw.k != embedding_width || tw.n != vocabulary {
            return Err(invalid(
                "coded output.weight dimensions do not match model geometry",
            ));
        }
        OutputHead::Trellis(tw)
    } else if let Some(out_tensor) =
        optional_tensor(model, "output.weight", &[embedding_width, vocabulary])?
    {
        OutputHead::Plain(out_tensor)
    } else if let EmbeddingSource::Plain(emb) = &embedding {
        OutputHead::Plain(emb.clone())
    } else {
        return Err(invalid(
            "coded trellis models cannot tie output head to coded embeddings",
        ));
    };

    if coded_map
        .keys()
        .any(|name| name.starts_with("token_embd.band") || name.starts_with("output.band"))
    {
        return Err(invalid("unexpected extra coded embedding or output band"));
    }

    Ok((
        embedding,
        output,
        vocabulary,
        TrellisWeights { weights: coded_map },
        true,
    ))
}

fn reject_unconsumed_tensors(
    model: &Model,
    layers: &[Layer],
    block_count: usize,
    mtp: usize,
    extra_consumed: &BTreeSet<String>,
) -> Result<()> {
    let mut consumed: BTreeSet<String> =
        ["token_embd.weight", "output.weight", "output_norm.weight"]
            .into_iter()
            .map(str::to_owned)
            .collect();
    consumed.extend(extra_consumed.iter().cloned());
    for (index, layer) in layers.iter().enumerate() {
        for suffix in [
            "attn_norm.weight",
            "post_attention_norm.weight",
            "ffn_up.weight",
            "ffn_gate.weight",
            "ffn_down.weight",
        ] {
            consumed.insert(format!("blk.{index}.{suffix}"));
        }
        let attention: &[&str] = match &layer.attention {
            Attention::Full(_) => &[
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
            ],
            Attention::Recurrent(_) => &[
                "attn_qkv.weight",
                "attn_gate.weight",
                "ssm_beta.weight",
                "ssm_alpha.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_norm.weight",
                "ssm_out.weight",
            ],
        };
        for suffix in attention {
            consumed.insert(format!("blk.{index}.{suffix}"));
        }
    }
    for (name, tensor) in &model.tensors {
        let mtp_tensor = mtp != 0
            && (name.starts_with("nextn.")
                || name.contains(".nextn.")
                || name
                    .strip_prefix("blk.")
                    .and_then(|rest| rest.split_once('.'))
                    .and_then(|(index, _)| index.parse::<usize>().ok())
                    .is_some_and(|index| index >= layers.len() && index < block_count));
        if tensor.name != *name || (!consumed.contains(name) && !mtp_tensor) {
            return Err(invalid(format!("unsupported or unconsumed tensor: {name}")));
        }
    }
    Ok(())
}

fn validate_tensor(tensor: &Tensor, name: &str, shape: &[usize]) -> Result<Tensor> {
    if tensor.name != name
        || tensor.dimensions.len() != shape.len()
        || tensor
            .dimensions
            .iter()
            .zip(shape)
            .any(|(&actual, &expected)| actual == 0 || (expected != 0 && actual != expected))
    {
        return Err(invalid(format!("tensor shape mismatch: {name}")));
    }
    // This private constructor lookup checks graph geometry only. The complete
    // model pass validates every immutable payload before graph publication;
    // initial embedding/output bindings are not executed before that pass.
    Ok(tensor.clone())
}

fn tensor(model: &Model, name: &str, shape: &[usize]) -> Result<Tensor> {
    let tensor = model
        .tensors
        .get(name)
        .ok_or_else(|| invalid(format!("required tensor absent: {name}")))?;
    validate_tensor(tensor, name, shape)
}

fn optional_tensor(model: &Model, name: &str, shape: &[usize]) -> Result<Option<Tensor>> {
    model
        .tensors
        .get(name)
        .map(|tensor| validate_tensor(tensor, name, shape))
        .transpose()
}

fn vector(model: &Model, name: &str, width: usize) -> Result<Vec<f32>> {
    let tensor = tensor(model, name, &[width])?;
    if !matches!(tensor.kind, 0 | 1 | 30) {
        return Err(invalid(format!(
            "normalization/state tensor must be floating point: {name}"
        )));
    }
    let result = row(&tensor, 0)?;
    finite(&result, name)?;
    Ok(result)
}

fn flatten(tensor: &Tensor) -> Result<Vec<f32>> {
    if !matches!(tensor.kind, 0 | 1 | 30) {
        return Err(invalid("convolution weights must be floating point"));
    }
    let mut values = Vec::new();
    for index in 0..tensor.dimensions[1] {
        values.extend(row(tensor, index)?);
    }
    finite(&values, &tensor.name)?;
    Ok(values)
}

fn integer(metadata: &Metadata, key: &str) -> Result<usize> {
    metadata_usize(
        metadata
            .get(key)
            .ok_or_else(|| invalid(format!("required metadata absent: {key}")))?
            .as_ref(),
        key,
    )
}

fn optional_integer(metadata: &Metadata, key: &str, default: usize) -> Result<usize> {
    metadata
        .get(key)
        .map_or(Ok(default), |value| metadata_usize(value.as_ref(), key))
}

fn optional_integer_present(metadata: &Metadata, key: &str) -> Result<Option<usize>> {
    metadata
        .get(key)
        .map(|value| metadata_usize(value.as_ref(), key))
        .transpose()
}

fn metadata_usize(value: MetadataValueRef<'_>, name: &str) -> Result<usize> {
    usize::try_from(
        value
            .as_u64()
            .ok_or_else(|| invalid(format!("metadata must be an unsigned integer: {name}")))?,
    )
    .map_err(Into::into)
}

fn optional_bool(metadata: &Metadata, key: &str, default: bool) -> Result<bool> {
    metadata.get(key).map_or(Ok(default), |value| {
        value
            .as_bool()
            .ok_or_else(|| invalid(format!("metadata must be boolean: {key}")))
    })
}

fn string<'a>(metadata: &'a Metadata, key: &str) -> Result<&'a str> {
    metadata
        .get(key)
        .and_then(MetadataValue::as_str)
        .ok_or_else(|| invalid(format!("metadata must be a string: {key}")))
}

fn optional_array<'a>(metadata: &'a Metadata, key: &str) -> Result<Option<&'a MetadataArray>> {
    metadata
        .get(key)
        .map(|value| {
            value
                .as_array()
                .ok_or_else(|| invalid(format!("metadata must be an array: {key}")))
        })
        .transpose()
}

fn array<'a>(metadata: &'a Metadata, key: &str) -> Result<&'a MetadataArray> {
    metadata
        .get(key)
        .and_then(MetadataValue::as_array)
        .ok_or_else(|| invalid(format!("metadata must be an array: {key}")))
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::as_conversions,
    reason = "The pinned scalar numerical contract explicitly rounds this value to binary32."
)]
fn float(metadata: &Metadata, key: &str) -> Result<f32> {
    let value = metadata
        .get(key)
        .and_then(MetadataValue::as_f64)
        .ok_or_else(|| invalid(format!("metadata must be numeric: {key}")))?;
    let result = value as f32;
    if !result.is_finite() {
        return Err(invalid(format!("nonfinite metadata: {key}")));
    }
    Ok(result)
}

fn checked_product(values: &[usize]) -> Result<usize> {
    values.iter().try_fold(1_usize, |product, value| {
        product
            .checked_mul(*value)
            .ok_or_else(|| invalid("decoder allocation size overflow"))
    })
}

fn checked_sum(first: usize, second: usize) -> Result<usize> {
    first
        .checked_add(second)
        .ok_or_else(|| invalid("decoder allocation size overflow"))
}

fn zeros(count: usize) -> Result<Vec<f32>> {
    if count > MAX_STATE_BYTES / size_of::<f32>() {
        return Err(invalid("decoder allocation exceeds state budget"));
    }
    let mut result = Vec::new();
    result.try_reserve_exact(count)?;
    result.resize(count, 0.0);
    Ok(result)
}

fn prepare<T>(output: &mut Vec<T>, count: usize) -> Result<()> {
    output.clear();
    if count
        .checked_mul(size_of::<T>())
        .is_none_or(|bytes| bytes > MAX_STATE_BYTES)
    {
        return Err(invalid("decoder scratch exceeds allocation budget"));
    }
    output.try_reserve_exact(count)?;
    Ok(())
}

fn zeros_into(count: usize, output: &mut Vec<f32>) -> Result<()> {
    prepare(output, count)?;
    output.resize(count, 0.0);
    Ok(())
}

fn resize_into(count: usize, output: &mut Vec<f32>) -> Result<()> {
    if output.len() != count {
        zeros_into(count, output)?;
    }
    Ok(())
}

// Every active score is overwritten before softmax. Preserve initialized old
// storage, zero only newly exposed elements, and amortize allocation growth
// within the same full-context score reservation used by admission. Retained
// capacity from a larger tile may exceed this call's rows, but never requests
// further growth here. All history/state ownership remains with the caller.
fn resize_attention_scores(
    rows: usize,
    tokens: usize,
    context: usize,
    output: &mut Vec<f32>,
) -> Result<()> {
    resize_attention_scores_with(rows, tokens, context, output, |output, additional| {
        output.try_reserve_exact(additional)?;
        Ok(())
    })
}

fn resize_attention_scores_with(
    rows: usize,
    tokens: usize,
    context: usize,
    output: &mut Vec<f32>,
    reserve: impl FnOnce(&mut Vec<f32>, usize) -> Result<()>,
) -> Result<()> {
    resize_attention_buffer_with(rows, tokens, context, 0.0, output, reserve)
}

fn resize_attention_packed_probs(
    rows: usize,
    tokens: usize,
    context: usize,
    output: &mut Vec<u16>,
) -> Result<()> {
    resize_attention_buffer_with(rows, tokens, context, 0, output, |output, additional| {
        output.try_reserve_exact(additional)?;
        Ok(())
    })
}

fn resize_attention_buffer_with<T: Copy>(
    rows: usize,
    tokens: usize,
    context: usize,
    zero: T,
    output: &mut Vec<T>,
    reserve: impl FnOnce(&mut Vec<T>, usize) -> Result<()>,
) -> Result<()> {
    let count = checked_product(&[rows, tokens])?;
    let maximum = checked_product(&[rows, context])?.min(MAX_STATE_BYTES / size_of::<T>());
    if rows == 0 || tokens == 0 || tokens > context || count > maximum {
        return Err(invalid("invalid attention score scratch bounds"));
    }
    if count > output.capacity() {
        let target = output.capacity().saturating_mul(2).max(count).min(maximum);
        reserve(output, target - output.len())?;
    }
    output.resize(count, zero);
    Ok(())
}

// Select the largest divisor of 6 (6, 3, or 2) that minimizes the worst-case
// per-worker attention head count across any row-worker pool.
const fn decode_head_unit(
    heads: usize,
    heads_per_kv: usize,
    workers: usize,
    pinned_swift: bool,
) -> usize {
    if !pinned_swift || heads_per_kv != 6 {
        return 1;
    }
    let worker_count = if workers == 0 { 1 } else { workers };
    let mut best_unit = 6_usize;
    let mut best_work = (heads / 6).div_ceil(worker_count) * 6;
    let candidates = [3_usize, 2];
    let mut idx = 0;
    while idx < candidates.len() {
        let unit = candidates[idx];
        let work = (heads / unit).div_ceil(worker_count) * unit;
        if work < best_work {
            best_work = work;
            best_unit = unit;
        }
        idx += 1;
    }
    best_unit
}

// Full attention projects [query_head, gate_head] pairs. Queries are normalized
// into separate scratch, while each immutable gate remains directly borrowable
// until attention completes. Geometry and projection lengths are validated by
// graph construction/projection before this private view is used.
fn attention_gate(projected: &[f32], head: usize, width: usize) -> &[f32] {
    &projected[(2 * head + 1) * width..(2 * head + 2) * width]
}

fn copy_into(input: &[f32], output: &mut Vec<f32>) -> Result<()> {
    if output.len() == input.len() {
        output.copy_from_slice(input);
        return Ok(());
    }
    prepare(output, input.len())?;
    output.extend_from_slice(input);
    Ok(())
}

fn capacity<T>(count: usize) -> Result<Vec<T>> {
    if count
        .checked_mul(size_of::<T>())
        .is_none_or(|bytes| bytes > MAX_STATE_BYTES)
    {
        return Err(invalid("decoder vector exceeds allocation budget"));
    }
    let mut result = Vec::new();
    result.try_reserve_exact(count)?;
    Ok(result)
}

fn copy_values<T: Copy>(values: &[T]) -> Result<Vec<T>> {
    let mut result = capacity(values.len())?;
    result.extend_from_slice(values);
    Ok(result)
}

fn copy_string(value: &str) -> Result<String> {
    let mut result = String::new();
    result.try_reserve_exact(value.len())?;
    result.push_str(value);
    Ok(result)
}

fn copy_string_into(value: &str, target: &mut String) -> Result<()> {
    if target == value {
        return Ok(());
    }
    if value.len() > target.capacity() {
        target.try_reserve_exact(value.len() - target.len())?;
    }
    target.clear();
    target.push_str(value);
    Ok(())
}

fn copy_layer_state(state: &LayerState) -> Result<LayerState> {
    match state {
        LayerState::Full { keys, values } => Ok(LayerState::Full {
            keys: keys.copy()?,
            values: values.copy()?,
        }),
        LayerState::Recurrent {
            convolution,
            matrix,
        } => Ok(LayerState::Recurrent {
            convolution: copy_values(convolution)?,
            matrix: copy_values(matrix)?,
        }),
    }
}

#[cfg(test)]
fn copy_state(states: &[LayerState]) -> Result<Vec<LayerState>> {
    copy_state_with_parallelism(states, &RowParallelism::default())
}

fn copy_state_with_parallelism(
    states: &[LayerState],
    parallelism: &RowParallelism,
) -> Result<Vec<LayerState>> {
    let mut result = capacity(states.len())?;
    if parallelism.workers() > 1 && states.len() >= 4 {
        let mut slots = capacity(states.len())?;
        slots.resize_with(states.len(), || None);
        parallelism.update_chunks(&mut slots, 1, |base_layer, chunk| {
            for (offset, slot) in chunk.iter_mut().enumerate() {
                *slot = Some(copy_layer_state(&states[base_layer + offset])?);
            }
            Ok(())
        })?;
        for slot in slots {
            result.push(slot.ok_or_else(|| invalid("parallel checkpoint copy omitted a layer"))?);
        }
        return Ok(result);
    }
    for state in states {
        result.push(copy_layer_state(state)?);
    }
    Ok(result)
}

#[cfg(test)]
fn copy_state_into(states: &[LayerState], target: &mut Vec<LayerState>) -> Result<()> {
    copy_state_into_with_parallelism(states, target, &RowParallelism::default())
}

fn copy_layer_state_into(source: &LayerState, existing: &mut LayerState) -> Result<()> {
    match (source, existing) {
        (
            LayerState::Full { keys, values },
            LayerState::Full {
                keys: existing_keys,
                values: existing_values,
            },
        ) => {
            keys.copy_into(existing_keys)?;
            values.copy_into(existing_values)?;
        }
        (
            LayerState::Recurrent {
                convolution,
                matrix,
            },
            LayerState::Recurrent {
                convolution: existing_convolution,
                matrix: existing_matrix,
            },
        ) => {
            existing_convolution.copy_from_slice(convolution);
            existing_matrix.copy_from_slice(matrix);
        }
        _ => {}
    }
    Ok(())
}

fn copy_state_into_with_parallelism(
    states: &[LayerState],
    target: &mut Vec<LayerState>,
    parallelism: &RowParallelism,
) -> Result<()> {
    let compatible = states.len() == target.len()
        && states
            .iter()
            .zip(target.iter())
            .all(|(source, existing)| match (source, existing) {
                (
                    LayerState::Full { keys, values },
                    LayerState::Full {
                        keys: existing_keys,
                        values: existing_values,
                    },
                ) => {
                    keys.same_representation(existing_keys)
                        && values.same_representation(existing_values)
                }
                (
                    LayerState::Recurrent {
                        convolution,
                        matrix,
                    },
                    LayerState::Recurrent {
                        convolution: existing_convolution,
                        matrix: existing_matrix,
                    },
                ) => {
                    convolution.len() == existing_convolution.len()
                        && matrix.len() == existing_matrix.len()
                }
                _ => false,
            });
    if !compatible {
        *target = copy_state_with_parallelism(states, parallelism)?;
        return Ok(());
    }
    if parallelism.workers() > 1 && states.len() >= 4 {
        return parallelism.update_chunks(target.as_mut_slice(), 1, |base_layer, chunk| {
            for (offset, existing) in chunk.iter_mut().enumerate() {
                copy_layer_state_into(&states[base_layer + offset], existing)?;
            }
            Ok(())
        });
    }
    for (source, existing) in states.iter().zip(target.iter_mut()) {
        if let (
            LayerState::Full { keys, values },
            LayerState::Full {
                keys: existing_keys,
                values: existing_values,
            },
        ) = (source, existing)
        {
            keys.copy_into(existing_keys)?;
            values.copy_into(existing_values)?;
        }
    }
    for (source, existing) in states.iter().zip(target.iter_mut()) {
        if let (
            LayerState::Recurrent {
                convolution,
                matrix,
            },
            LayerState::Recurrent {
                convolution: existing_convolution,
                matrix: existing_matrix,
            },
        ) = (source, existing)
        {
            existing_convolution.copy_from_slice(convolution);
            existing_matrix.copy_from_slice(matrix);
        }
    }
    Ok(())
}

#[cfg(test)]
fn restore_state_in_place(
    states: &mut [LayerState],
    checkpoint: &[LayerState],
    expected_position: usize,
) -> Result<()> {
    restore_state_in_place_with_parallelism(
        states,
        checkpoint,
        expected_position,
        &RowParallelism::default(),
    )
}

fn apply_layer_restore_in_place(state: &mut LayerState, saved: &LayerState) {
    match (state, saved) {
        (
            LayerState::Full { keys, values },
            LayerState::Full {
                keys: saved_keys,
                values: saved_values,
            },
        ) => {
            keys.apply_restore_in_place(saved_keys);
            values.apply_restore_in_place(saved_values);
        }
        (
            LayerState::Recurrent {
                convolution,
                matrix,
            },
            LayerState::Recurrent {
                convolution: saved_convolution,
                matrix: saved_matrix,
            },
        ) => {
            convolution.copy_from_slice(saved_convolution);
            matrix.copy_from_slice(saved_matrix);
        }
        _ => {}
    }
}

fn restore_state_in_place_with_parallelism(
    states: &mut [LayerState],
    checkpoint: &[LayerState],
    expected_position: usize,
    parallelism: &RowParallelism,
) -> Result<()> {
    if states.len() != checkpoint.len() {
        return Err(invalid("checkpoint has incompatible layer state"));
    }
    for (state, saved) in states.iter().zip(checkpoint) {
        match (state, saved) {
            (
                LayerState::Full { keys, values },
                LayerState::Full {
                    keys: saved_keys,
                    values: saved_values,
                },
            ) => {
                saved_keys.validate_restore(keys, Some(expected_position))?;
                saved_values.validate_restore(values, Some(expected_position))?;
            }
            (
                LayerState::Recurrent {
                    convolution,
                    matrix,
                },
                LayerState::Recurrent {
                    convolution: saved_convolution,
                    matrix: saved_matrix,
                },
            ) if convolution.len() == saved_convolution.len()
                && matrix.len() == saved_matrix.len() => {}
            _ => return Err(invalid("checkpoint has incompatible layer state")),
        }
    }
    for (state, saved) in states.iter_mut().zip(checkpoint) {
        if let (
            LayerState::Full { keys, values },
            LayerState::Full {
                keys: saved_keys,
                values: saved_values,
            },
        ) = (state, saved)
        {
            keys.reserve_restore(saved_keys, Some(expected_position))?;
            values.reserve_restore(saved_values, Some(expected_position))?;
        }
    }
    if parallelism.workers() > 1 && states.len() >= 4 {
        return parallelism.update_chunks(states, 1, |base_layer, chunk| {
            for (offset, state) in chunk.iter_mut().enumerate() {
                apply_layer_restore_in_place(state, &checkpoint[base_layer + offset]);
            }
            Ok(())
        });
    }
    for (state, saved) in states.iter_mut().zip(checkpoint) {
        apply_layer_restore_in_place(state, saved);
    }
    Ok(())
}

/// Stage only the fallible KV copies before writing any live state. Recurrent
/// payloads have fixed geometry and restore into their existing allocations;
/// copying a complete replacement would transiently retain another full set of
/// convolution and GDN buffers while live state and checkpoints coexist.
#[cfg(test)]
fn restore_state(
    states: &mut [LayerState],
    checkpoint: &[LayerState],
    mut copy_cache: impl FnMut(&KvCache) -> Result<KvCache>,
) -> Result<()> {
    enum Restore<'a> {
        Full {
            keys: &'a mut KvCache,
            values: &'a mut KvCache,
            saved_keys: KvCache,
            saved_values: KvCache,
        },
        Recurrent {
            convolution: &'a mut [f32],
            matrix: &'a mut [f32],
            saved_convolution: &'a [f32],
            saved_matrix: &'a [f32],
        },
    }

    if states.len() != checkpoint.len() {
        return Err(invalid("checkpoint has incompatible layer state"));
    }
    let mut restores = capacity(states.len())?;
    for (state, saved) in states.iter_mut().zip(checkpoint) {
        restores.push(match (state, saved) {
            (
                LayerState::Full { keys, values },
                LayerState::Full {
                    keys: saved_keys,
                    values: saved_values,
                },
            ) => {
                saved_keys.validate_restore(keys, None)?;
                saved_values.validate_restore(values, None)?;
                if (saved_keys.len / saved_keys.width) != (saved_values.len / saved_values.width) {
                    return Err(invalid("checkpoint key and value cache lengths disagree"));
                }
                Restore::Full {
                    keys,
                    values,
                    saved_keys: copy_cache(saved_keys)?,
                    saved_values: copy_cache(saved_values)?,
                }
            }
            (
                LayerState::Recurrent {
                    convolution,
                    matrix,
                },
                LayerState::Recurrent {
                    convolution: saved_convolution,
                    matrix: saved_matrix,
                },
            ) if convolution.len() == saved_convolution.len()
                && matrix.len() == saved_matrix.len() =>
            {
                Restore::Recurrent {
                    convolution,
                    matrix,
                    saved_convolution,
                    saved_matrix,
                }
            }
            _ => return Err(invalid("checkpoint has incompatible layer state")),
        });
    }
    // All allocation, shape checks and fallible work completed above. Applying
    // the prepared writes cannot fail, so a staging error leaves live state
    // unchanged, including recurrent buffers preceding the failed KV copy.
    for restore in restores {
        match restore {
            Restore::Full {
                keys,
                values,
                saved_keys,
                saved_values,
            } => {
                *keys = saved_keys;
                *values = saved_values;
            }
            Restore::Recurrent {
                convolution,
                matrix,
                saved_convolution,
                saved_matrix,
            } => {
                convolution.copy_from_slice(saved_convolution);
                matrix.copy_from_slice(saved_matrix);
            }
        }
    }
    Ok(())
}

fn small_float(value: usize) -> Result<f32> {
    Ok(f32::from(u16::try_from(value)?))
}

fn finite(values: &[f32], operation: &str) -> Result<()> {
    if !is_finite_slice(values) {
        return Err(invalid(format!("nonfinite values in {operation}")));
    }
    Ok(())
}

fn dot(first: &[f32], second: &[f32]) -> f32 {
    float_dot(first, second)
}

fn dot_f16(first: &[f32], second: &[u16]) -> f32 {
    f16_dot(first, second)
}

fn l2_norm(input: &mut [f32], epsilon: f32) {
    l2_norm_in_place(input, epsilon);
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

#[expect(
    clippy::imprecise_flops,
    reason = "Guard exact zero ssm_a before log1p/exp product to avoid 0.0 * inf = NaN while matching pinned scalar binary32 softplus."
)]
fn recurrent_decay(alpha: f32, time_bias: f32, decay_weight: f32) -> Result<f32> {
    if !alpha.is_finite() || !time_bias.is_finite() || !decay_weight.is_finite() {
        return Err(invalid("nonfinite recurrent gate input"));
    }
    if decay_weight > 0.0 {
        return Err(invalid("recurrent decay ssm_a must be nonpositive"));
    }
    if decay_weight == 0.0 {
        return Ok(1.0);
    }
    let linear = alpha + time_bias;
    if linear >= 88.0 {
        if !linear.is_finite() {
            return Ok(0.0);
        }
        return Ok((linear * decay_weight).exp());
    }
    let softplus = if linear > 20.0 {
        linear
    } else {
        (1.0 + linear.exp()).ln()
    };
    Ok((softplus * decay_weight).exp())
}

fn add_finite(target: &mut [f32], other: &[f32], operation: &str) -> Result<()> {
    if !add_slice_in_place_all_finite(target, other) {
        return Err(invalid(format!("nonfinite values in {operation}")));
    }
    Ok(())
}

fn rope_frequencies(
    geometry: &Geometry,
    position: usize,
    frequencies: &mut Vec<(f32, f32)>,
) -> Result<()> {
    rope_frequencies_mrope(geometry, [position, position, position, 0], frequencies)
}

#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "Bounded token positions are converted to the same binary32 RoPE input as Prism."
)]
fn rope_frequencies_mrope(
    geometry: &Geometry,
    positions: [usize; 4],
    frequencies: &mut Vec<(f32, f32)>,
) -> Result<()> {
    let theta_scale = geometry.rope_base.powf(-2.0 / small_float(geometry.rope)?);
    prepare(frequencies, geometry.rope / 2)?;
    let mut thetas = [
        positions[0] as f32,
        positions[1] as f32,
        positions[2] as f32,
        positions[3] as f32,
    ];
    for index in 0..geometry.rope / 2 {
        let sector = index % 3;
        let angle = if index < 3 * geometry.rope_sections[sector] {
            thetas[sector]
        } else {
            thetas[3]
        };
        frequencies.push((angle.cos(), angle.sin()));
        for theta in &mut thetas {
            *theta *= theta_scale;
        }
    }
    Ok(())
}

#[cfg(test)]
#[expect(
    clippy::suboptimal_flops,
    reason = "Preserve separate multiply/add rounding in the scalar RoPE reference."
)]
fn rope(input: &mut [f32], geometry: &Geometry, frequencies: &[(f32, f32)]) -> Result<()> {
    for head in input.chunks_exact_mut(geometry.head) {
        for (index, &(cosine, sine)) in frequencies.iter().enumerate() {
            let first = head[index];
            let second = head[index + geometry.rope / 2];
            head[index] = first * cosine - second * sine;
            head[index + geometry.rope / 2] = first * sine + second * cosine;
        }
    }
    finite(input, "RoPE output")
}

#[cfg(test)]
pub(crate) fn test_four_layer_trellis_models(banded_embed: bool) -> Result<(Model, Model)> {
    tests::build_four_layer_trellis_test_models(banded_embed)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::{Cursor, Read};
    use std::sync::Arc;

    use super::{
        Arithmetic, Geometry, KV_PAGE_TOKENS, KvCache, LayerState, MAX_STATE_BYTES,
        ProjectionScratch, Transforms, copy_state, dot, dot_f16, half_to_float, restore_state,
        rope, rope_frequencies, rope_frequencies_mrope,
    };
    use crate::Result;
    use crate::kernels::half_bits;
    use crate::model::Tensor;

    fn read_gdn_word(input: &mut Cursor<&[u8]>) -> Result<u32> {
        let mut bytes = [0; 4];
        input.read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn read_gdn_vector(input: &mut Cursor<&[u8]>, width: usize) -> Result<Vec<f32>> {
        (0..width)
            .map(|_| read_gdn_word(input).map(f32::from_bits))
            .collect()
    }

    #[test]
    fn pinned_gdn_arithmetic_matches_independent_native_capture() -> Result<()> {
        // Expected buffers come from the pinned DLL's one-head D128 GDN graph,
        // g=0, beta=1, raw gates disabled. Keep the independent native rounding
        // oracle rather than manufacturing expected values from Rust formulas.
        let bytes = include_bytes!("../tests/fixtures/swift-gdn-parity.bin");
        let provenance: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/swift-gdn-parity.json"))?;
        let hash = hex::encode(bonsai_native_hash::hash_bytes(bytes)?);
        assert_eq!(Some(hash.as_str()), provenance["fixture_sha256"].as_str());
        assert_eq!(
            provenance["runtime_commit"].as_str(),
            Some("73bfe6cc485554822f80c473a3c0c4f25e80f41b")
        );
        assert_eq!(
            provenance["ggml_cpu_sha256"].as_str(),
            Some("701b354a38b25e5c6dc57a1559f71cd26b2d0f8d69c1576a0e77a59a4273d2ab")
        );
        let mut input = Cursor::new(bytes.as_slice());
        let mut header = [0; 8];
        input.read_exact(&mut header)?;
        assert_eq!(&header, b"PGDN001\0");
        let dots = read_gdn_word(&mut input)?;
        let rows = read_gdn_word(&mut input)?;
        assert_eq!((dots, rows), (1, 2));
        for _ in 0..dots {
            let width = usize::try_from(read_gdn_word(&mut input)?)?;
            assert_eq!(width, 128);
            let native = read_gdn_word(&mut input)?;
            let first = read_gdn_vector(&mut input, width)?;
            let second = read_gdn_vector(&mut input, width)?;
            assert_eq!(
                Arithmetic::PinnedSwift.gdn_dot(&first, &second)?.to_bits(),
                native
            );
            assert_ne!(
                Arithmetic::Source.gdn_dot(&first, &second)?.to_bits(),
                native
            );
        }
        for _ in 0..rows {
            let width = usize::try_from(read_gdn_word(&mut input)?)?;
            assert_eq!(width, 128);
            let value = f32::from_bits(read_gdn_word(&mut input)?);
            let native = read_gdn_word(&mut input)?;
            let query = read_gdn_vector(&mut input, width)?;
            let key = read_gdn_vector(&mut input, width)?;
            let mut state = read_gdn_vector(&mut input, width)?;
            let expected = read_gdn_vector(&mut input, width)?;
            let mut source = state.clone();
            let delta = value - Arithmetic::PinnedSwift.gdn_dot(&state, &key)?;
            Arithmetic::PinnedSwift.gdn_add_scaled(&mut state, &key, delta)?;
            let scale = 1.0 / 128.0_f32.sqrt();
            assert_eq!(
                (Arithmetic::PinnedSwift.gdn_dot(&state, &query)? * scale).to_bits(),
                native
            );
            assert_eq!(
                state
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            let delta = value - Arithmetic::Source.gdn_dot(&source, &key)?;
            Arithmetic::Source.gdn_add_scaled(&mut source, &key, delta)?;
            assert_ne!(
                (Arithmetic::Source.gdn_dot(&source, &query)? * scale).to_bits(),
                native
            );
        }
        assert_eq!(input.position(), u64::try_from(bytes.len())?);
        Ok(())
    }

    #[test]
    fn decayed_heads_preserve_bits_and_independent_state_across_scratch_reuse() -> Result<()> {
        let values = [
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::from_bits(3),
            -f32::from_bits(3),
            f32::MAX,
            -f32::MAX,
            f32::from_bits(0x3f80_0001),
            -f32::from_bits(0x3f80_0001),
        ];
        let previous = values.repeat(3);
        let original: Vec<_> = previous.iter().map(|value| value.to_bits()).collect();
        let key = [0.0; 12];
        let mut scratch = vec![f32::NAN; previous.len() + 7];
        let allocation = scratch.as_ptr();
        super::resize_into(previous.len(), &mut scratch)?;
        let arithmetic = Arithmetic::PinnedSwift;
        for decays in [[1.0, 0.5, 0.0], [0.0, 1.0, 0.5]] {
            // Compare the serving path with independent copy-then-scale arithmetic.
            let mut reference = previous.clone();
            for (head, decay) in reference.chunks_exact_mut(values.len()).zip(decays) {
                for element in head {
                    *element *= decay;
                }
            }
            for ((head, staged), decay) in previous
                .chunks_exact(values.len())
                .zip(scratch.chunks_exact_mut(values.len()))
                .zip(decays)
            {
                arithmetic.gdn_decay_and_dot_from(head, staged, &key, decay)?;
            }
            assert_eq!(scratch.as_ptr(), allocation);
            assert_eq!(
                scratch
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                reference
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                previous
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                original
            );
        }
        // A later state-validation error may leave provisional scratch dirty;
        // the immutable committed matrix and a subsequent retry remain exact.
        assert!(
            arithmetic
                .gdn_decay_and_dot_from(
                    &previous[..values.len()],
                    &mut scratch[..values.len()],
                    &key,
                    f32::MAX,
                )
                .is_err()
        );
        assert_eq!(
            previous
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            original
        );
        for (head, staged) in previous
            .chunks_exact(values.len())
            .zip(scratch.chunks_exact_mut(values.len()))
        {
            arithmetic.gdn_decay_and_dot_from(head, staged, &key, 1.0)?;
        }
        assert_eq!(
            scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            original
        );
        assert_eq!(scratch.as_ptr(), allocation);
        Ok(())
    }

    fn projection_geometry(width: usize) -> Geometry {
        Geometry {
            embedding: width,
            feed_forward: width,
            heads: 1,
            kv_heads: 1,
            head: width,
            rope: width,
            rope_sections: [width / 2, 0, 0, 0],
            rope_base: 10_000.0,
            epsilon: 0.000_001,
            ssm_head: width / 4,
            ssm_keys: 2,
            ssm_values: 4,
            convolution: 1,
        }
    }

    fn projection_weight(name: &str, kind: u32, width: usize) -> Tensor {
        let data: Vec<u8> = match kind {
            142 => {
                let mut block = [0x66; 34];
                block[..2].copy_from_slice(&0x3555_u16.to_le_bytes());
                block.repeat(width / 128)
            }
            143 => {
                let mut pq2_block = [0x66_u8; 34];
                pq2_block[..2].copy_from_slice(&0x3555_u16.to_le_bytes());
                let block = bonsai_ternary::pack_ptq(&pq2_block).unwrap_or([0; 28]);
                block.repeat(width / 128)
            }
            8 => {
                let mut block = [1; 34];
                block[..2].copy_from_slice(&0x3555_u16.to_le_bytes());
                block.repeat(width / 32)
            }
            _ => (0..width)
                .flat_map(|index| {
                    [0.125_f32, -0.25, 0.5, -1.0, 2.0, -4.0, 0.0, -0.0][index % 8].to_le_bytes()
                })
                .collect(),
        };
        Tensor {
            name: name.to_owned(),
            dimensions: vec![width],
            kind,
            data: Arc::<[u8]>::from(data).into(),
        }
    }

    #[test]
    fn grouped_projection_shares_only_matching_basis_permutation_and_quantizer() -> Result<()> {
        for width in [8, 256] {
            let geometry = projection_geometry(width);
            let kind = if width == 256 { 142 } else { 0 };
            let weights = [
                projection_weight("up.weight", kind, width),
                projection_weight("gate.weight", kind, width),
                projection_weight("blk.0.ssm_out.weight", kind, width),
                projection_weight("plain.weight", kind, width),
            ];
            let mut transforms = Transforms {
                block: 4,
                weights: weights[..3]
                    .iter()
                    .map(|weight| weight.name.clone())
                    .collect::<BTreeSet<_>>(),
                inverse_embedding: false,
                grouped_values: true,
                signs: BTreeMap::from([(
                    width,
                    (0..width)
                        .map(|index| if index % 3 == 0 { -1.0 } else { 1.0 })
                        .collect(),
                )]),
                ..Transforms::default()
            };
            let input: Vec<f32> = (0..width)
                .map(|index| [127.0, 0.5, 1.5, -63.5, 2.5, -0.5, 4.0, -16.0][index % 8])
                .collect();
            let mut expected = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            let mut independent = ProjectionScratch::default();
            for (weight, output) in weights.iter().zip(&mut expected) {
                transforms.project_into(weight, &input, &geometry, output, &mut independent)?;
            }
            let mut actual = [
                vec![f32::NAN],
                vec![f32::NAN],
                vec![f32::NAN],
                vec![f32::NAN],
            ];
            let mut scratch = ProjectionScratch::default();
            transforms.project_group_into(
                weights.each_ref(),
                &input,
                &geometry,
                actual.each_mut(),
                &mut scratch,
            )?;
            for (actual, expected) in actual.iter().zip(&expected) {
                assert!(
                    actual
                        .iter()
                        .map(|value| value.to_bits())
                        .eq(expected.iter().map(|value| value.to_bits()))
                );
            }
            assert_eq!(scratch.transforms, 2);
            assert_eq!(scratch.matvec.preparation_count(), 3);
            assert_eq!(independent.transforms, 3);
            assert_eq!(independent.matvec.preparation_count(), 4);

            // Same basis is still insufficient for PQ2 Q8_K vs legacy Q8_0.
            if width == 256 {
                transforms.grouped_values = false;
                let legacy = projection_weight("gate.weight", 8, width);
                let before = scratch.matvec.preparation_count();
                let transforms_before = scratch.transforms;
                let [first, second, ..] = &mut actual;
                transforms.project_group_into(
                    [&weights[0], &legacy],
                    &input,
                    &geometry,
                    [first, second],
                    &mut scratch,
                )?;
                assert_eq!(scratch.matvec.preparation_count() - before, 2);
                assert_eq!(scratch.transforms - transforms_before, 1);
                transforms.project_into(
                    &legacy,
                    &input,
                    &geometry,
                    &mut expected[1],
                    &mut independent,
                )?;
                assert!(
                    actual[1]
                        .iter()
                        .map(|value| value.to_bits())
                        .eq(expected[1].iter().map(|value| value.to_bits()))
                );
            }
        }
        Ok(())
    }

    #[test]
    fn grouped_projection_failure_clears_all_siblings_and_reprepares() -> Result<()> {
        let geometry = projection_geometry(8);
        let first = projection_weight("first", 0, 8);
        let mut second = projection_weight("second", 0, 8);
        second.data = Arc::<[u8]>::from(f32::NAN.to_le_bytes().repeat(8)).into();
        let transforms = Transforms::default();
        let mut scratch = ProjectionScratch::default();
        let mut output = [vec![1.0], vec![2.0]];
        assert!(
            transforms
                .project_group_into(
                    [&first, &second],
                    &[1.0; 8],
                    &geometry,
                    output.each_mut(),
                    &mut scratch
                )
                .is_err()
        );
        assert!(output.iter().all(Vec::is_empty));
        assert_eq!(scratch.matvec.preparation_count(), 1);
        transforms.project_group_into(
            [&first, &first],
            &[-1.0; 8],
            &geometry,
            output.each_mut(),
            &mut scratch,
        )?;
        assert_eq!(scratch.matvec.preparation_count(), 2);
        assert_eq!(output[0], output[1]);
        assert_eq!(output[0].len(), 1);
        Ok(())
    }

    struct F32OnlyExecutor {
        offloaded_names: BTreeSet<String>,
        allow_group: bool,
        f32_calls: usize,
        f32_group_calls: usize,
    }

    impl crate::kernels::Pq2ProjectionExecutor for F32OnlyExecutor {
        fn identity(&self) -> &'static str {
            "f32-only-test"
        }
        fn supports(&self, _tensor: &Tensor) -> bool {
            false
        }
        fn supports_f32(&self, tensor: &Tensor) -> bool {
            self.offloaded_names.contains(&tensor.name)
        }
        fn supports_f32_group(&self, tensors: &[&Tensor]) -> bool {
            self.allow_group
                && matches!(tensors.len(), 2 | 3)
                && tensors.iter().all(|tensor| self.supports_f32(tensor))
        }
        fn project(
            &mut self,
            _tensor: &Tensor,
            _activation: &[crate::kernels::Q8KBlock],
            _pinned_accumulation: bool,
            _output: &mut Vec<f32>,
        ) -> Result<()> {
            Err(crate::invalid("unexpected Q8_K executor call"))
        }
        fn project_f32(
            &mut self,
            tensor: &Tensor,
            activation: &[f32],
            _pinned_accumulation: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.f32_calls += 1;
            let mut cpu_scratch = crate::kernels::MatvecScratch::default();
            crate::kernels::matvec_into(tensor, activation, output, &mut cpu_scratch)
        }
        fn project_f32_group(
            &mut self,
            tensors: &[&Tensor],
            activation: &[f32],
            _pinned_accumulation: bool,
            outputs: &mut [&mut Vec<f32>],
        ) -> Result<()> {
            self.f32_group_calls += 1;
            let mut cpu_scratch = crate::kernels::MatvecScratch::default();
            for (tensor, output) in tensors.iter().zip(outputs.iter_mut()) {
                crate::kernels::matvec_into(tensor, activation, output, &mut cpu_scratch)?;
            }
            Ok(())
        }
    }

    #[test]
    fn grouped_projection_skips_cpu_q8k_quantization_when_all_pq2_siblings_use_f32_executor()
    -> Result<()> {
        let width = 256;
        let geometry = projection_geometry(width);
        let qkv = projection_weight("blk.0.attn_qkv.weight", 142, width);
        let gate = projection_weight("blk.0.attn_gate.weight", 142, width);
        let bf16 = |name: &str, bits: u16| Tensor {
            name: name.to_owned(),
            dimensions: vec![width],
            kind: 30,
            data: Arc::<[u8]>::from(bits.to_le_bytes().repeat(width)).into(),
        };
        let (beta, alpha) = (
            bf16("blk.0.ssm_beta.weight", 0x3f80),
            bf16("blk.0.ssm_alpha.weight", 0x3f00),
        );
        let transforms = Transforms {
            block: 4,
            weights: BTreeSet::from([
                qkv.name.clone(),
                gate.name.clone(),
                beta.name.clone(),
                alpha.name.clone(),
            ]),
            inverse_embedding: false,
            grouped_values: false,
            signs: BTreeMap::from([(width, vec![1.0; width])]),
            ..Transforms::default()
        };
        let input: Vec<f32> = (0..width)
            .map(|index| [1.0, -0.5, 0.25, -0.125][index % 4])
            .collect();

        // 1. All PQ2 siblings offloaded via supports_f32 + BF16 siblings on CPU:
        // Q8_K quantization is skipped completely while BF16 activations are prepared.
        let mut executor = F32OnlyExecutor {
            offloaded_names: BTreeSet::from([qkv.name.clone(), gate.name.clone()]),
            allow_group: false,
            f32_calls: 0,
            f32_group_calls: 0,
        };
        let mut outputs = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut scratch = ProjectionScratch::default();
        let mut executor_opt: Option<&mut dyn crate::kernels::Pq2ProjectionExecutor> =
            Some(&mut executor);
        transforms.project_group_into_with_executor(
            [&qkv, &gate, &beta, &alpha],
            &input,
            &geometry,
            outputs.each_mut(),
            &mut scratch,
            &mut executor_opt,
        )?;
        assert_eq!(executor.f32_calls, 2);
        assert_eq!(executor.f32_group_calls, 0);
        assert_eq!(scratch.transforms, 1);
        assert_eq!(scratch.matvec.preparation_count(), 2);
        assert_eq!(scratch.matvec.statistics().matrix_successes, 2);

        // 2. Partial PQ2 offload (qkv on f32 executor, gate on CPU):
        // Q8_K quantization is performed once so the CPU sibling succeeds.
        let mut partial_executor = F32OnlyExecutor {
            offloaded_names: BTreeSet::from([qkv.name.clone()]),
            allow_group: true,
            f32_calls: 0,
            f32_group_calls: 0,
        };
        let mut partial_outputs = [Vec::new(), Vec::new()];
        let mut partial_scratch = ProjectionScratch::default();
        let mut partial_opt: Option<&mut dyn crate::kernels::Pq2ProjectionExecutor> =
            Some(&mut partial_executor);
        transforms.project_group_into_with_executor(
            [&qkv, &gate],
            &input,
            &geometry,
            partial_outputs.each_mut(),
            &mut partial_scratch,
            &mut partial_opt,
        )?;
        assert_eq!(partial_executor.f32_calls, 1);
        assert_eq!(partial_executor.f32_group_calls, 0);
        assert_eq!(partial_scratch.matvec.preparation_count(), 1);
        assert_eq!(partial_scratch.matvec.statistics().matrix_successes, 1);
        assert_eq!(partial_outputs, [outputs[0].clone(), outputs[1].clone()]);
        Ok(())
    }

    #[test]
    fn grouped_projection_batches_compatible_pq2_prefix_with_f32_group_executor() -> Result<()> {
        let width = 256;
        let geometry = projection_geometry(width);
        let qkv = projection_weight("blk.0.attn_qkv.weight", 142, width);
        let gate = projection_weight("blk.0.attn_gate.weight", 142, width);
        let bf16 = |name: &str, bits: u16| Tensor {
            name: name.to_owned(),
            dimensions: vec![width],
            kind: 30,
            data: Arc::<[u8]>::from(bits.to_le_bytes().repeat(width)).into(),
        };
        let (beta, alpha) = (
            bf16("blk.0.ssm_beta.weight", 0x3f80),
            bf16("blk.0.ssm_alpha.weight", 0x3f00),
        );
        let transforms = Transforms {
            block: 4,
            weights: BTreeSet::from([
                qkv.name.clone(),
                gate.name.clone(),
                beta.name.clone(),
                alpha.name.clone(),
            ]),
            inverse_embedding: false,
            grouped_values: false,
            signs: BTreeMap::from([(width, vec![1.0; width])]),
            ..Transforms::default()
        };
        let input: Vec<f32> = (0..width)
            .map(|index| [1.0, -0.5, 0.25, -0.125][index % 4])
            .collect();
        let mut expected = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut cpu_scratch = ProjectionScratch::default();
        transforms.project_group_into(
            [&qkv, &gate, &beta, &alpha],
            &input,
            &geometry,
            expected.each_mut(),
            &mut cpu_scratch,
        )?;

        let mut grouped_executor = F32OnlyExecutor {
            offloaded_names: BTreeSet::from([qkv.name.clone(), gate.name.clone()]),
            allow_group: true,
            f32_calls: 0,
            f32_group_calls: 0,
        };
        let mut grouped_outputs = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut grouped_scratch = ProjectionScratch::default();
        let mut grouped_opt: Option<&mut dyn crate::kernels::Pq2ProjectionExecutor> =
            Some(&mut grouped_executor);
        transforms.project_group_into_with_executor(
            [&qkv, &gate, &beta, &alpha],
            &input,
            &geometry,
            grouped_outputs.each_mut(),
            &mut grouped_scratch,
            &mut grouped_opt,
        )?;
        assert_eq!(grouped_executor.f32_calls, 0);
        assert_eq!(grouped_executor.f32_group_calls, 1);
        assert_eq!(grouped_scratch.transforms, 1);
        assert_eq!(grouped_scratch.matvec.preparation_count(), 2);
        assert_eq!(grouped_scratch.matvec.statistics().matrix_successes, 2);
        assert_eq!(grouped_outputs, expected);
        Ok(())
    }

    #[test]
    fn grouped_projection_admits_ptq1_and_mixed_pq2_ptq1_on_f32_executor() -> Result<()> {
        let width = 256;
        let geometry = projection_geometry(width);
        let q_pq2 = projection_weight("blk.0.attn_q.weight", 142, width);
        let k_ptq1 = projection_weight("blk.0.attn_k.weight", 143, width);
        let v_ptq1 = projection_weight("blk.0.attn_v.weight", 143, width);
        let transforms = Transforms {
            block: 4,
            weights: BTreeSet::from([q_pq2.name.clone(), k_ptq1.name.clone(), v_ptq1.name.clone()]),
            signs: BTreeMap::from([(width, vec![1.0; width])]),
            ..Transforms::default()
        };
        let input: Vec<f32> = (0..width)
            .map(|index| [1.0, -0.5, 0.25, -0.125][index % 4])
            .collect();
        let mut expected = [Vec::new(), Vec::new(), Vec::new()];
        let mut cpu_scratch = ProjectionScratch::default();
        transforms.project_group_into(
            [&q_pq2, &k_ptq1, &v_ptq1],
            &input,
            &geometry,
            expected.each_mut(),
            &mut cpu_scratch,
        )?;

        // Uniform PTQ1 group batches via supports_f32_group without CPU Q8_0 quantization.
        let mut ptq1_group = F32OnlyExecutor {
            offloaded_names: BTreeSet::from([k_ptq1.name.clone(), v_ptq1.name.clone()]),
            allow_group: true,
            f32_calls: 0,
            f32_group_calls: 0,
        };
        let mut ptq1_outputs = [Vec::new(), Vec::new()];
        let mut ptq1_scratch = ProjectionScratch::default();
        let mut ptq1_opt: Option<&mut dyn crate::kernels::Pq2ProjectionExecutor> =
            Some(&mut ptq1_group);
        transforms.project_group_into_with_executor(
            [&k_ptq1, &v_ptq1],
            &input,
            &geometry,
            ptq1_outputs.each_mut(),
            &mut ptq1_scratch,
            &mut ptq1_opt,
        )?;
        assert_eq!(ptq1_group.f32_calls, 0);
        assert_eq!(ptq1_group.f32_group_calls, 1);
        assert_eq!(ptq1_scratch.matvec.statistics().matrix_successes, 0);
        assert_eq!(ptq1_outputs, [expected[1].clone(), expected[2].clone()]);

        // Mixed [PQ2, PTQ1, PTQ1] batches all three siblings in one F32 group.
        let mut mixed_group = F32OnlyExecutor {
            offloaded_names: BTreeSet::from([
                q_pq2.name.clone(),
                k_ptq1.name.clone(),
                v_ptq1.name.clone(),
            ]),
            allow_group: true,
            f32_calls: 0,
            f32_group_calls: 0,
        };
        let mut mixed_outputs = [Vec::new(), Vec::new(), Vec::new()];
        let mut mixed_scratch = ProjectionScratch::default();
        let mut mixed_opt: Option<&mut dyn crate::kernels::Pq2ProjectionExecutor> =
            Some(&mut mixed_group);
        transforms.project_group_into_with_executor(
            [&q_pq2, &k_ptq1, &v_ptq1],
            &input,
            &geometry,
            mixed_outputs.each_mut(),
            &mut mixed_scratch,
            &mut mixed_opt,
        )?;
        assert_eq!(mixed_group.f32_calls, 0);
        assert_eq!(mixed_group.f32_group_calls, 1);
        assert_eq!(mixed_scratch.matvec.statistics().matrix_successes, 0);
        assert_eq!(mixed_outputs, expected);

        // Partial PTQ1 offload falls back to CPU for unclaimed siblings.
        let mut partial_ptq1 = F32OnlyExecutor {
            offloaded_names: BTreeSet::from([k_ptq1.name.clone()]),
            allow_group: true,
            f32_calls: 0,
            f32_group_calls: 0,
        };
        let mut partial_outputs = [Vec::new(), Vec::new()];
        let mut partial_scratch = ProjectionScratch::default();
        let mut partial_opt: Option<&mut dyn crate::kernels::Pq2ProjectionExecutor> =
            Some(&mut partial_ptq1);
        transforms.project_group_into_with_executor(
            [&k_ptq1, &v_ptq1],
            &input,
            &geometry,
            partial_outputs.each_mut(),
            &mut partial_scratch,
            &mut partial_opt,
        )?;
        assert_eq!(partial_ptq1.f32_calls, 1);
        assert_eq!(partial_ptq1.f32_group_calls, 0);
        assert_eq!(partial_scratch.matvec.statistics().matrix_successes, 1);
        assert_eq!(partial_outputs, [expected[1].clone(), expected[2].clone()]);
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "End-to-end 0-ULP parity test across mixed PQ2/Q8_0/F16 contract groups."
    )]
    fn x1_mixed_contract_group_reuses_same_basis_transform_once_with_zero_ulp_parity() -> Result<()>
    {
        let width = 256_usize;
        let geometry = projection_geometry(width);
        let qkv = projection_weight("blk.0.attn_qkv.weight", 142, width);
        let gate = projection_weight("blk.0.attn_gate.weight", 142, width);
        let alpha = projection_weight("blk.0.ssm_alpha.weight", 8, width);
        let beta = Tensor {
            name: "blk.0.ssm_beta.weight".to_owned(),
            dimensions: vec![width],
            kind: 30,
            data: Arc::<[u8]>::from(
                (0..width)
                    .flat_map(|idx| [0x3f80_u16, 0xc000, 0x3e80, 0xbd00][idx % 4].to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .into(),
        };
        let ssm_out = projection_weight("blk.0.ssm_out.weight", 142, width);
        let beta_f32 = projection_weight("blk.0.post_beta.weight", 0, width);
        let transforms = Transforms {
            block: 128,
            weights: BTreeSet::from([
                qkv.name.clone(),
                gate.name.clone(),
                beta.name.clone(),
                alpha.name.clone(),
                ssm_out.name.clone(),
                beta_f32.name.clone(),
            ]),
            inverse_embedding: false,
            grouped_values: true,
            signs: BTreeMap::new(),
            ..Transforms::default()
        };
        let input: Vec<f32> = (0..width)
            .map(|idx| [1.25, -0.75, 0.5, -2.0, 0.125, -0.375][idx % 6])
            .collect();

        // 1. Four-sibling mixed-contract `[qkv, gate, beta, alpha]` transforms once.
        let mut expected4 = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut ind4 = ProjectionScratch::default();
        for (weight, out) in [&qkv, &gate, &beta, &alpha].into_iter().zip(&mut expected4) {
            transforms.project_into(weight, &input, &geometry, out, &mut ind4)?;
        }
        assert_eq!(ind4.transforms, 4);
        let mut actual4 = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut scratch4 = ProjectionScratch::default();
        transforms.project_group_into(
            [&qkv, &gate, &beta, &alpha],
            &input,
            &geometry,
            actual4.each_mut(),
            &mut scratch4,
        )?;
        assert_eq!(scratch4.transforms, 1);
        for (actual, expected) in actual4.iter().zip(&expected4) {
            assert_eq!(
                actual.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                expected
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            );
        }

        // 2. Three-sibling mixed-contract `[qkv, beta, alpha]` transforms once.
        let mut expected3 = [Vec::new(), Vec::new(), Vec::new()];
        let mut ind3 = ProjectionScratch::default();
        for (weight, out) in [&qkv, &beta, &alpha].into_iter().zip(&mut expected3) {
            transforms.project_into(weight, &input, &geometry, out, &mut ind3)?;
        }
        assert_eq!(ind3.transforms, 3);
        let mut actual3 = [Vec::new(), Vec::new(), Vec::new()];
        let mut scratch3 = ProjectionScratch::default();
        transforms.project_group_into(
            [&qkv, &beta, &alpha],
            &input,
            &geometry,
            actual3.each_mut(),
            &mut scratch3,
        )?;
        assert_eq!(scratch3.transforms, 1);
        for (actual, expected) in actual3.iter().zip(&expected3) {
            assert_eq!(
                actual.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                expected
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            );
        }

        // 3. Interleaved `basis.1 == true` (`ssm_out.weight`) invalidates shared basis cache.
        let mut expected_interleaved = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut ind_int = ProjectionScratch::default();
        for (weight, out) in [&qkv, &ssm_out, &beta_f32, &alpha]
            .into_iter()
            .zip(&mut expected_interleaved)
        {
            transforms.project_into(weight, &input, &geometry, out, &mut ind_int)?;
        }
        let mut actual_interleaved = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut scratch_int = ProjectionScratch::default();
        transforms.project_group_into(
            [&qkv, &ssm_out, &beta_f32, &alpha],
            &input,
            &geometry,
            actual_interleaved.each_mut(),
            &mut scratch_int,
        )?;
        assert_eq!(scratch_int.transforms, 3);
        for (actual, expected) in actual_interleaved.iter().zip(&expected_interleaved) {
            assert_eq!(
                actual.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                expected
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    fn assert_state_bits_eq(expected: &[LayerState], actual: &[LayerState]) {
        assert_eq!(expected.len(), actual.len());
        for (expected, actual) in expected.iter().zip(actual) {
            match (expected, actual) {
                (
                    LayerState::Full { keys, values },
                    LayerState::Full {
                        keys: actual_keys,
                        values: actual_values,
                    },
                ) => {
                    assert!(keys.tokens().eq(actual_keys.tokens()));
                    assert!(values.tokens().eq(actual_values.tokens()));
                }
                (
                    LayerState::Recurrent {
                        convolution,
                        matrix,
                    },
                    LayerState::Recurrent {
                        convolution: actual_convolution,
                        matrix: actual_matrix,
                    },
                ) => {
                    assert!(
                        convolution
                            .iter()
                            .map(|value| value.to_bits())
                            .eq(actual_convolution.iter().map(|value| value.to_bits()))
                    );
                    assert!(
                        matrix
                            .iter()
                            .map(|value| value.to_bits())
                            .eq(actual_matrix.iter().map(|value| value.to_bits()))
                    );
                }
                _ => assert_eq!(
                    std::mem::discriminant(expected),
                    std::mem::discriminant(actual)
                ),
            }
        }
    }

    #[test]
    fn packed_cache_roundtrip_preserves_every_finite_binary16_value() {
        for bits in 0..=u16::MAX {
            if bits & 0x7c00 != 0x7c00 {
                assert_eq!(half_bits(half_to_float(bits)), bits);
            }
        }
    }

    #[test]
    fn packed_cache_dot_preserves_product_rounding_and_wide_accumulation() {
        // Promoting operands before multiplication changes the first result;
        // accumulating products in f32 loses the middle unit in the second.
        assert_eq!(
            dot_f16(&[f32::from_bits(0x3f80_0001), -1.0], &[0x3c01; 2]).to_bits(),
            0x3400_0000
        );
        assert_eq!(
            dot_f16(&[16_777_216.0, 1.0, -16_777_216.0], &[0x3c00; 3]).to_bits(),
            1.0_f32.to_bits()
        );
        let bits = [0x8000, 0x0001, 0x03ff, 0x0400, 0x7bff, 0xfbff];
        let expanded = bits.map(half_to_float);
        let query = [-0.0, 0.25, -0.5, 1.0, 0.5, -0.5];
        assert_eq!(
            dot_f16(&query, &bits).to_bits(),
            dot(&query, &expanded).to_bits()
        );
    }

    fn check_original_attention_gates(
        geometry: &Geometry,
        layer: &super::FullAttention,
        projected: &[f32],
        original_values: &[f32],
        expected: &[f32],
        arithmetic: Arithmetic,
        workers: usize,
    ) -> Result<()> {
        let mut projection = ProjectionScratch::default();
        projection
            .matvec
            .set_row_parallelism(crate::kernels::RowParallelism::new(workers)?);
        let transforms = Transforms::default();
        let mut adapter = crate::model::lora::Scratch::default();
        let mut evaluation = super::Evaluation {
            geometry,
            arithmetic,
            transforms: &transforms,
            position: 0,
            mrope_positions: [0; 4],
            frequencies_ready: false,
            projection: &mut projection,
            adapters: super::ActiveAdapters::default(),
            adapter_scratch: &mut adapter,
            executor: None,
        };
        let kv_width = geometry.kv_heads * geometry.head;
        assert_eq!(original_values.len(), kv_width);
        let mut keys = KvCache::new(kv_width, 2)?;
        let mut values = KvCache::new(kv_width, 2)?;
        let mut scratch = super::AttentionScratch::default();
        let mut key = vec![0.0; kv_width];
        let mut value = original_values.to_vec();
        // A failed rounding attempt must not publish attended output
        // or append state; reuse the same scratch for the valid retry.
        value[0] = 70_000.0;
        assert!(
            evaluation
                .full_attention_state(
                    layer,
                    projected,
                    &mut key,
                    &mut value,
                    &mut keys,
                    &mut values,
                    &mut scratch.query,
                    &mut scratch.scores,
                    &mut scratch.packed_probs,
                    &mut scratch.frequencies,
                    &mut scratch.attended,
                )
                .is_err_and(|error| error.to_string() == "nonfinite values in binary16 value cache")
        );
        let empty: [f32; 0] = [];
        assert_eq!(scratch.attended, empty);
        assert_eq!(scratch.gate, empty);
        assert_eq!(keys.tokens().count(), 0);
        assert_eq!(values.tokens().count(), 0);
        let mut value = original_values.to_vec();
        evaluation.full_attention_state(
            layer,
            projected,
            &mut key,
            &mut value,
            &mut keys,
            &mut values,
            &mut scratch.query,
            &mut scratch.scores,
            &mut scratch.packed_probs,
            &mut scratch.frequencies,
            &mut scratch.attended,
        )?;
        assert_eq!(scratch.gate, empty);
        assert!(
            scratch
                .attended
                .iter()
                .map(|value| value.to_bits())
                .eq(expected.iter().map(|value| value.to_bits()))
        );
        Ok(())
    }

    #[test]
    fn full_attention_reads_original_interleaved_gates_across_worker_groups() -> Result<()> {
        // Pinned Swift RoPE admits 256-channel heads and 64 rotary channels;
        // use its real 24-query/4-KV geometry instead of a source-only tiny head.
        let mut geometry = projection_geometry(256);
        geometry.heads = 24;
        geometry.kv_heads = 4;
        geometry.rope = 64;
        geometry.rope_sections = [11, 11, 10, 0];
        geometry.rope_base = 10_000_000.0;
        let layer = super::FullAttention {
            query: projection_weight("q", 0, geometry.head),
            key: projection_weight("k", 0, geometry.head),
            value: projection_weight("v", 0, geometry.head),
            output: projection_weight("out", 0, geometry.head),
            query_norm: vec![1.0; geometry.head],
            key_norm: vec![1.0; geometry.head],
        };
        let mut projected = vec![0.0_f32; geometry.query_gate_width()];
        let mut expected_gates = Vec::new();
        for (head, pair) in projected.chunks_exact_mut(2 * geometry.head).enumerate() {
            for (channel, gate) in pair[geometry.head..].iter_mut().enumerate() {
                *gate = [-4.0, -1.0, 0.0, 1.0, 4.0][(head + channel) % 5];
                expected_gates.push(*gate);
            }
        }
        let value_pattern = [0.25, -0.5, 1.0, 2.0, -0.25, 0.5, -1.0, -2.0];
        let original_values: Vec<f32> = (0..geometry.kv_heads * geometry.head)
            .map(|index| value_pattern[(index + index / geometry.head) % value_pattern.len()])
            .collect();
        // With zero Q/K and no prior tokens, attention has exactly unit
        // probability. Independently apply each head's known gate to its KV
        // head's rounded values; this exercises complete six-head groups in
        // pinned decode and inherited grouped/tail workers in source order.
        let expected: Vec<f32> = expected_gates
            .iter()
            .enumerate()
            .map(|(index, &gate)| {
                let head = index / geometry.head;
                let kv = head / (geometry.heads / geometry.kv_heads);
                let value = half_to_float(half_bits(
                    original_values[kv * geometry.head + index % geometry.head],
                ));
                value * (1.0 / (1.0 + (-gate).exp()))
            })
            .collect();
        #[cfg(feature = "parallel-rows")]
        let worker_counts = [1, 2, 3, 4, 7, 18];
        #[cfg(not(feature = "parallel-rows"))]
        let worker_counts = [1];
        for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
            for workers in worker_counts {
                check_original_attention_gates(
                    &geometry,
                    &layer,
                    &projected,
                    &original_values,
                    &expected,
                    arithmetic,
                    workers,
                )?;
            }
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "End-to-end 0-ULP attention group and packed 4-head test across GQA ratios and workers."
    )]
    fn x1_full_attention_group_and_packed_four_head_preserve_serial_bits_across_workers()
    -> Result<()> {
        for (heads, kv_heads) in [(24_usize, 4_usize), (16_usize, 4_usize)] {
            let mut geometry = projection_geometry(256);
            geometry.heads = heads;
            geometry.kv_heads = kv_heads;
            geometry.rope = 64;
            geometry.rope_sections = [11, 11, 10, 0];
            geometry.rope_base = 10_000_000.0;
            let layer = super::FullAttention {
                query: projection_weight("q", 0, geometry.head),
                key: projection_weight("k", 0, geometry.head),
                value: projection_weight("v", 0, geometry.head),
                output: projection_weight("out", 0, geometry.head),
                query_norm: vec![1.0; geometry.head],
                key_norm: vec![1.0; geometry.head],
            };
            let kv_width = kv_heads * geometry.head;
            let history_tokens = 17_usize;
            let mut projected = vec![0.0_f32; geometry.query_gate_width()];
            for (head, pair) in projected.chunks_exact_mut(2 * geometry.head).enumerate() {
                for (ch, slot) in pair[..geometry.head].iter_mut().enumerate() {
                    *slot = [-0.5_f32, 0.25, -0.125, 0.75][(head + ch) % 4];
                }
                for (ch, gate) in pair[geometry.head..].iter_mut().enumerate() {
                    *gate = [-2.0_f32, -0.5, 0.0, 0.5, 2.0][(head + ch) % 5];
                }
            }
            let current_key: Vec<f32> = (0..kv_width)
                .map(|i| [0.25_f32, -0.5, 0.125, -0.25][i % 4])
                .collect();
            let current_value: Vec<f32> = (0..kv_width)
                .map(|i| [0.5_f32, -0.25, 1.0, -0.5][i % 4])
                .collect();
            let run_once = |workers: usize| -> Result<Vec<f32>> {
                let mut projection = ProjectionScratch::default();
                projection
                    .matvec
                    .set_row_parallelism(crate::kernels::RowParallelism::new(workers)?);
                let transforms = Transforms::default();
                let mut adapter = crate::model::lora::Scratch::default();
                let mut evaluation = super::Evaluation {
                    geometry: &geometry,
                    arithmetic: Arithmetic::PinnedSwift,
                    transforms: &transforms,
                    position: history_tokens,
                    mrope_positions: [history_tokens, history_tokens, history_tokens, 0],
                    frequencies_ready: false,
                    projection: &mut projection,
                    adapters: super::ActiveAdapters::default(),
                    adapter_scratch: &mut adapter,
                    executor: None,
                };
                let mut keys = KvCache::new(kv_width, 32)?;
                let mut values = KvCache::new(kv_width, 32)?;
                for step in 0..history_tokens {
                    keys.reserve_append()?;
                    values.reserve_append()?;
                    let row_k: Vec<f32> = (0..kv_width)
                        .map(|i| [-0.5_f32, 0.25, 0.75, -0.125][(step * 3 + i) % 4])
                        .collect();
                    let row_v: Vec<f32> = (0..kv_width)
                        .map(|i| [0.125_f32, -0.5, 0.25, -1.0][(step * 5 + i) % 4])
                        .collect();
                    keys.append(&row_k);
                    values.append(&row_v);
                }
                let mut scratch = super::AttentionScratch::default();
                let mut key = current_key.clone();
                let mut value = current_value.clone();
                evaluation.full_attention_state(
                    &layer,
                    &projected,
                    &mut key,
                    &mut value,
                    &mut keys,
                    &mut values,
                    &mut scratch.query,
                    &mut scratch.scores,
                    &mut scratch.packed_probs,
                    &mut scratch.frequencies,
                    &mut scratch.attended,
                )?;
                Ok(scratch.attended)
            };
            let serial = run_once(1)?;
            #[cfg(feature = "parallel-rows")]
            let worker_counts = [1, 4, 6, 8, 12];
            #[cfg(not(feature = "parallel-rows"))]
            let worker_counts = [1];
            for workers in worker_counts {
                let actual = run_once(workers)?;
                assert_eq!(
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    serial.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "heads={heads}, kv_heads={kv_heads}, workers={workers}",
                );
            }
        }
        // Also compare attend_group::<6>, attend_group::<3>, attend_group::<2> directly
        // against attention_six::attend on one full 6-head KV group.
        let mut geometry = projection_geometry(256);
        geometry.heads = 6;
        geometry.kv_heads = 1;
        geometry.rope = 64;
        let width = geometry.kv_heads * geometry.head;
        let mut keys = KvCache::new(width, 32)?;
        let mut values = KvCache::new(width, 32)?;
        for step in 0..17_usize {
            keys.reserve_append()?;
            values.reserve_append()?;
            let k: Vec<f32> = (0..width)
                .map(|i| [0.25_f32, -0.5, 0.5][(step + i) % 3])
                .collect();
            let v: Vec<f32> = (0..width)
                .map(|i| [-0.25_f32, 0.75, -0.5][(step + i) % 3])
                .collect();
            keys.append(&k);
            values.append(&v);
        }
        let queries: Vec<f32> = (0..geometry.heads * geometry.head)
            .map(|i| [-0.5_f32, 0.25, 0.125, -0.25][i % 4])
            .collect();
        let projected: Vec<f32> = (0..geometry.query_gate_width())
            .map(|i| [-1.0_f32, -0.25, 0.0, 0.5, 1.5][i % 5])
            .collect();
        let cur_k = vec![0.5_f32; width];
        let cur_v = vec![-0.25_f32; width];
        let scale = 1.0 / 16.0;
        let score_len = 18;
        let mut oracle = vec![0.0_f32; geometry.heads * geometry.head];
        let mut oracle_scores = vec![0.0_f32; 6 * score_len];
        super::attention_six::attend(
            &geometry,
            0,
            &queries,
            &projected,
            &keys,
            &values,
            &cur_k,
            &cur_v,
            &mut oracle,
            &mut oracle_scores,
            scale,
        )?;
        let mut out6 = vec![0.0_f32; 6 * geometry.head];
        let mut s6 = vec![0.0_f32; 6 * score_len];
        let mut p6 = vec![[0_u16; 6]; score_len];
        super::attention_six::attend_group::<6>(
            &geometry, 0, &queries, &projected, &keys, &values, &cur_k, &cur_v, &mut out6, &mut s6,
            &mut p6, scale,
        )?;
        assert_eq!(
            out6.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            oracle.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        for chunk in 0..2 {
            let mut out3 = vec![0.0_f32; 3 * geometry.head];
            let mut s3 = vec![0.0_f32; 3 * score_len];
            let mut p3 = vec![[0_u16; 3]; score_len];
            super::attention_six::attend_group::<3>(
                &geometry,
                chunk * 3,
                &queries,
                &projected,
                &keys,
                &values,
                &cur_k,
                &cur_v,
                &mut out3,
                &mut s3,
                &mut p3,
                scale,
            )?;
            let start = chunk * 3 * geometry.head;
            assert_eq!(
                out3.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                oracle[start..start + 3 * geometry.head]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
            );
        }
        for chunk in 0..3 {
            let mut out2 = vec![0.0_f32; 2 * geometry.head];
            let mut s2 = vec![0.0_f32; 2 * score_len];
            let mut p2 = vec![[0_u16; 2]; score_len];
            super::attention_six::attend_group::<2>(
                &geometry,
                chunk * 2,
                &queries,
                &projected,
                &keys,
                &values,
                &cur_k,
                &cur_v,
                &mut out2,
                &mut s2,
                &mut p2,
                scale,
            )?;
            let start = chunk * 2 * geometry.head;
            assert_eq!(
                out2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                oracle[start..start + 2 * geometry.head]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
            );
        }
        Ok(())
    }

    #[test]
    fn validate_tensor_dimensions_checks_swift_payload_bounds() -> Result<()> {
        let valid = Tensor {
            name: "dim-check".to_owned(),
            dimensions: vec![128, 2],
            kind: 142,
            data: Arc::<[u8]>::from(vec![0_u8; 2 * 34]).into(),
        };
        crate::kernels::validate_tensor_dimensions(&valid)?;

        let bad_len = Tensor {
            data: Arc::<[u8]>::from(vec![0_u8; 2 * 34 - 1]).into(),
            ..valid
        };
        assert!(crate::kernels::validate_tensor_dimensions(&bad_len).is_err());

        let bad_cols = Tensor {
            name: "bad-cols".to_owned(),
            dimensions: vec![127, 2],
            kind: 142,
            data: Arc::<[u8]>::from(vec![0_u8; 68]).into(),
        };
        assert!(crate::kernels::validate_tensor_dimensions(&bad_cols).is_err());
        Ok(())
    }

    #[test]
    fn decode_head_unit_balances_workers_across_x1_and_x2() {
        // Verified X1 (8 workers -> 3) and X2 (6 workers -> 2) Swift head_unit selection.
        assert_eq!(super::decode_head_unit(24, 6, 1, true), 6);
        assert_eq!(super::decode_head_unit(24, 6, 4, true), 6);
        assert_eq!(super::decode_head_unit(24, 6, 6, true), 2);
        assert_eq!(super::decode_head_unit(24, 6, 8, true), 3);
        assert_eq!(super::decode_head_unit(24, 6, 12, true), 2);
        assert_eq!(super::decode_head_unit(24, 6, 6, false), 1);
        assert_eq!(super::decode_head_unit(16, 4, 6, true), 1);
    }

    #[test]
    fn paged_cache_copy_shares_only_sealed_payload_and_copies_exact_recurrent_bits() -> Result<()> {
        let bits = [0x8000, 0x0001, 0x03ff, 0x0400, 0x7bff, 0xfbff];
        let values = bits.map(half_to_float);
        let mut cache = KvCache::new(bits.len(), 3 * KV_PAGE_TOKENS)?;
        for _ in 0..=KV_PAGE_TOKENS {
            cache.reserve_append()?;
            cache.append(&values);
        }
        assert_eq!(cache.pages.len(), 1);
        assert_eq!(cache.tail, bits);
        let mut states = vec![
            LayerState::Full {
                keys: cache.copy()?,
                values: cache,
            },
            LayerState::Recurrent {
                convolution: vec![-0.0, f32::from_bits(1)],
                matrix: vec![f32::MIN_POSITIVE, f32::MAX],
            },
        ];
        let checkpoint = copy_state(&states)?;
        let expected = copy_state(&states)?;
        assert_state_bits_eq(&states, &checkpoint);
        if let (
            LayerState::Full { keys, values },
            LayerState::Full {
                keys: saved_keys,
                values: saved_values,
            },
        ) = (&mut states[0], &checkpoint[0])
        {
            assert!(Arc::ptr_eq(&keys.pages[0], &saved_keys.pages[0]));
            assert!(Arc::ptr_eq(&values.pages[0], &saved_values.pages[0]));
            assert_ne!(keys.tail.as_ptr(), saved_keys.tail.as_ptr());
            assert_ne!(values.tail.as_ptr(), saved_values.tail.as_ptr());
            // Each snapshot charges all shared payloads conservatively.
            assert_eq!(keys.bytes(), saved_keys.bytes());
            assert!(keys.bytes() >= (KV_PAGE_TOKENS + 1) * bits.len() * size_of::<u16>());
            keys.tail[0] = 0;
            values.tail[1] = 0;
            keys.clear();
        }
        if let LayerState::Recurrent {
            convolution,
            matrix,
        } = &mut states[1]
        {
            convolution[0] = 1.0;
            matrix[0] = 0.0;
        }
        assert_state_bits_eq(&expected, &checkpoint);
        Ok(())
    }

    fn restore_fixture() -> Result<Vec<LayerState>> {
        let mut cache = KvCache::new(2, 3 * KV_PAGE_TOKENS)?;
        for _ in 0..=KV_PAGE_TOKENS {
            cache.reserve_append()?;
            cache.append(&[-0.0, half_to_float(1)]);
        }
        Ok(vec![
            LayerState::Recurrent {
                convolution: vec![-0.0, f32::from_bits(1)],
                matrix: vec![f32::MIN_POSITIVE, f32::MAX],
            },
            LayerState::Full {
                keys: cache.copy()?,
                values: cache,
            },
        ])
    }

    #[test]
    fn checkpoint_restore_reuses_recurrent_storage_and_preserves_independent_bits() -> Result<()> {
        let mut states = restore_fixture()?;
        let checkpoint = copy_state(&states)?;
        let expected = copy_state(&states)?;
        let mut storage = Vec::new();
        for state in &mut states {
            match state {
                LayerState::Recurrent {
                    convolution,
                    matrix,
                } => {
                    storage.push((convolution.as_ptr(), convolution.capacity()));
                    storage.push((matrix.as_ptr(), matrix.capacity()));
                    convolution.fill(1.0);
                    matrix.fill(2.0);
                }
                LayerState::Full { keys, values } => {
                    keys.clear();
                    values.clear();
                }
            }
        }
        restore_state(&mut states, &checkpoint, KvCache::copy)?;
        assert_state_bits_eq(&expected, &states);
        assert_state_bits_eq(&expected, &checkpoint);
        if let LayerState::Recurrent {
            convolution,
            matrix,
        } = &mut states[0]
        {
            assert_eq!(storage[0], (convolution.as_ptr(), convolution.capacity()));
            assert_eq!(storage[1], (matrix.as_ptr(), matrix.capacity()));
            convolution[0] = 3.0;
            matrix[0] = 4.0;
        }
        if let (
            LayerState::Full { keys, values },
            LayerState::Full {
                keys: saved_keys,
                values: saved_values,
            },
        ) = (&mut states[1], &checkpoint[1])
        {
            assert!(Arc::ptr_eq(&keys.pages[0], &saved_keys.pages[0]));
            assert!(Arc::ptr_eq(&values.pages[0], &saved_values.pages[0]));
            assert_ne!(keys.tail.as_ptr(), saved_keys.tail.as_ptr());
            assert_ne!(values.tail.as_ptr(), saved_values.tail.as_ptr());
            keys.tail[0] = 0;
            values.tail[0] = 0;
        }
        assert_state_bits_eq(&expected, &checkpoint);
        restore_state(&mut states, &checkpoint, KvCache::copy)?;
        assert_state_bits_eq(&expected, &states);
        Ok(())
    }

    #[test]
    fn checkpoint_restore_staging_failure_leaves_all_live_payloads_unchanged() -> Result<()> {
        let mut states = restore_fixture()?;
        let mut checkpoint = copy_state(&states)?;
        if let LayerState::Recurrent {
            convolution,
            matrix,
        } = &mut checkpoint[0]
        {
            convolution.fill(1.0);
            matrix.fill(2.0);
        }
        let expected = copy_state(&states)?;
        let mut copies = 0;
        let result = restore_state(&mut states, &checkpoint, |cache| {
            copies += 1;
            if copies == 2 {
                return Err(std::io::Error::other("injected KV staging allocation failure").into());
            }
            cache.copy()
        });
        assert!(result.is_err());
        assert_eq!(copies, 2);
        assert_state_bits_eq(&expected, &states);

        // A malformed later layer likewise cannot partially restore the earlier
        // recurrent payload, even though that payload needs no allocation.
        checkpoint[1] = LayerState::Recurrent {
            convolution: vec![0.0],
            matrix: vec![0.0],
        };
        assert!(restore_state(&mut states, &checkpoint, KvCache::copy).is_err());
        assert_state_bits_eq(&expected, &states);
        assert!(restore_state(&mut states, &checkpoint[..1], KvCache::copy).is_err());
        assert_state_bits_eq(&expected, &states);

        // Complete KV staging before discovering a later recurrent size
        // mismatch; neither the earlier cache nor any recurrent bits change.
        states.swap(0, 1);
        let expected = copy_state(&states)?;
        let mut checkpoint = copy_state(&states)?;
        if let LayerState::Full { keys, values } = &mut checkpoint[0] {
            keys.tail[0] = 0x3c00;
            values.tail[0] = 0x3c00;
        }
        if let LayerState::Recurrent { convolution, .. } = &mut checkpoint[1] {
            convolution.push(0.0);
        }
        assert!(restore_state(&mut states, &checkpoint, KvCache::copy).is_err());
        assert_state_bits_eq(&expected, &states);
        Ok(())
    }

    #[test]
    fn text_imrope_uses_zero_fourth_position_for_unbalanced_sections() -> Result<()> {
        let geometry = Geometry {
            embedding: 12,
            feed_forward: 12,
            heads: 1,
            kv_heads: 1,
            head: 12,
            rope: 12,
            rope_sections: [4, 1, 1, 0],
            rope_base: 10_000.0,
            epsilon: 0.000_001,
            ssm_head: 1,
            ssm_keys: 1,
            ssm_values: 1,
            convolution: 1,
        };
        let mut input = [0.0; 12];
        input[0] = 1.0;
        input[4] = 1.0;
        input[10] = 2.0;
        let mut frequencies = Vec::new();
        rope_frequencies(&geometry, 3, &mut frequencies)?;
        rope(&mut input, &geometry, &frequencies)?;
        // Sector four is outside the height section, so [p,p,p,0] selects 0.
        assert_eq!(input[4].to_bits(), 1.0_f32.to_bits());
        assert_eq!(input[10].to_bits(), 2.0_f32.to_bits());
        assert!((input[0] - 3.0_f32.cos()).abs() < 0.000_001);
        assert!((input[6] - 3.0_f32.sin()).abs() < 0.000_001);
        Ok(())
    }

    #[test]
    fn imrope_routes_temporal_height_width_sectors_and_matches_text_bits() -> Result<()> {
        let geometry = Geometry {
            embedding: 12,
            feed_forward: 12,
            heads: 1,
            kv_heads: 1,
            head: 12,
            rope: 12,
            rope_sections: [2, 1, 1, 0],
            rope_base: 10_000.0,
            epsilon: 0.000_001,
            ssm_head: 1,
            ssm_keys: 1,
            ssm_values: 1,
            convolution: 1,
        };
        let mut text_freqs = Vec::new();
        let mut mrope_text_freqs = Vec::new();
        for pos in [0, 3, 17] {
            rope_frequencies(&geometry, pos, &mut text_freqs)?;
            rope_frequencies_mrope(&geometry, [pos, pos, pos, 0], &mut mrope_text_freqs)?;
            assert_eq!(text_freqs.len(), mrope_text_freqs.len());
            for ((lc, ls), (rc, rs)) in text_freqs.iter().zip(&mrope_text_freqs) {
                assert_eq!(lc.to_bits(), rc.to_bits());
                assert_eq!(ls.to_bits(), rs.to_bits());
            }
        }

        let mut freqs = Vec::new();
        rope_frequencies_mrope(&geometry, [3, 7, 11, 0], &mut freqs)?;
        let scale = 10_000.0_f32.powf(-2.0 / 12.0);
        // Pair 0 (sector t, < 3 * 2): 3.0
        // Pair 1 (sector h, < 3 * 1): 7.0 * scale
        // Pair 2 (sector w, < 3 * 1): 11.0 * scale^2
        // Pair 3 (sector t, < 3 * 2): 3.0 * scale^3
        // Pair 4 (sector h, >= 3 * 1): fallback 0.0
        // Pair 5 (sector w, >= 3 * 1): fallback 0.0
        let expected_angles = [
            3.0_f32,
            7.0_f32 * scale,
            11.0_f32 * scale * scale,
            3.0_f32 * scale * scale * scale,
            0.0_f32,
            0.0_f32,
        ];
        assert_eq!(freqs.len(), expected_angles.len());
        for (&(cos_v, sin_v), expected_angle) in freqs.iter().zip(expected_angles) {
            assert!((cos_v - expected_angle.cos()).abs() < 1e-6);
            assert!((sin_v - expected_angle.sin()).abs() < 1e-6);
        }
        Ok(())
    }

    #[derive(serde::Deserialize)]
    struct RopeCapture {
        runtime_commit: String,
        ggml_cpu_sha256: String,
        head: usize,
        rotary_dimensions: usize,
        sections: [usize; 4],
        freq_base_bits: u32,
        input_bits: Vec<u32>,
        cases: Vec<RopeCase>,
    }

    #[derive(serde::Deserialize)]
    struct RopeCase {
        position: usize,
        native_bits: Vec<u32>,
    }

    #[derive(serde::Deserialize)]
    struct RopeCoefficients {
        runtime_commit: String,
        runtime_dll_sha256: BTreeMap<String, String>,
        cases: Vec<RopeCoefficientCase>,
    }

    #[derive(serde::Deserialize)]
    struct RopeCoefficientCase {
        position: usize,
        cosine_bits: Vec<u32>,
        sine_bits: Vec<u32>,
    }

    fn pinned_rope_captures() -> Result<(RopeCapture, RopeCoefficients)> {
        let capture: RopeCapture =
            serde_json::from_str(include_str!("../tests/fixtures/swift-attention-rope.json"))?;
        let coefficients = include_str!("../tests/fixtures/swift-rope-basis.json");
        // Git may check text fixtures out with CRLF. Pin the captured contents
        // with LF normalization while preserving every numeric oracle word.
        let normalized = coefficients.replace("\r\n", "\n");
        let hash = hex::encode(bonsai_native_hash::hash_bytes(normalized.as_bytes())?);
        assert_eq!(
            hash,
            "e58b3c96b6ce704361d7a397775817959793e2a6cbaa78598e8a07075548ae93"
        );
        let coefficients: RopeCoefficients = serde_json::from_str(coefficients)?;
        assert_eq!(
            capture.runtime_commit,
            "73bfe6cc485554822f80c473a3c0c4f25e80f41b"
        );
        assert_eq!(
            capture.ggml_cpu_sha256,
            "701b354a38b25e5c6dc57a1559f71cd26b2d0f8d69c1576a0e77a59a4273d2ab"
        );
        assert_eq!(coefficients.runtime_commit, capture.runtime_commit);
        assert_eq!(
            coefficients.runtime_dll_sha256.get("ggml-cpu.dll"),
            Some(&capture.ggml_cpu_sha256)
        );
        assert_eq!(capture.cases.len(), coefficients.cases.len());
        Ok((capture, coefficients))
    }

    fn captured_rope_geometry(capture: &RopeCapture) -> Geometry {
        let mut geometry = projection_geometry(capture.head);
        geometry.rope = capture.rotary_dimensions;
        geometry.rope_sections = capture.sections;
        geometry.rope_base = f32::from_bits(capture.freq_base_bits);
        geometry
    }

    #[test]
    fn pinned_attention_out_of_place_rope_matches_native_and_keeps_source_path() -> Result<()> {
        let (capture, coefficients) = pinned_rope_captures()?;
        let geometry = captured_rope_geometry(&capture);
        let input = capture
            .input_bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect::<Vec<_>>();
        for (case, coefficient) in capture.cases.iter().zip(&coefficients.cases) {
            assert_eq!(case.position, coefficient.position);
            assert_eq!(coefficient.cosine_bits.len(), geometry.rope / 2);
            assert_eq!(coefficient.sine_bits.len(), geometry.rope / 2);
            // These are fresh native basis-vector outputs, independent of the
            // host's powf/sin/cos implementations. The full native output oracle
            // remains bit-exact on every host that checks the FMA arithmetic.
            let frequencies = coefficient
                .cosine_bits
                .iter()
                .zip(&coefficient.sine_bits)
                .map(|(&cosine, &sine)| (f32::from_bits(cosine), f32::from_bits(sine)))
                .collect::<Vec<_>>();
            let mut pinned = input.clone();
            crate::kernels::pinned_attention::rope(
                &mut pinned,
                geometry.head,
                geometry.rope,
                &frequencies,
            )?;
            assert_eq!(
                pinned.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                case.native_bits,
                "position {}",
                case.position
            );
            let mut source = input.clone();
            Arithmetic::Source.attention_rope(&mut source, &geometry, &frequencies)?;
            let mut baseline = input.clone();
            rope(&mut baseline, &geometry, &frequencies)?;
            assert!(
                source
                    .iter()
                    .zip(&baseline)
                    .all(|(source, baseline)| source.to_bits() == baseline.to_bits())
            );
            assert_ne!(
                source.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                case.native_bits
            );
        }
        Ok(())
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_os = "windows", target_env = "msvc"))]
    fn pinned_attention_rope_target_frequencies_and_full_rotation_match_native() -> Result<()> {
        let (capture, coefficients) = pinned_rope_captures()?;
        let geometry = captured_rope_geometry(&capture);
        let input = capture
            .input_bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect::<Vec<_>>();
        for (case, coefficient) in capture.cases.iter().zip(&coefficients.cases) {
            assert_eq!(case.position, coefficient.position);
            let mut frequencies = Vec::new();
            rope_frequencies(&geometry, case.position, &mut frequencies)?;
            assert_eq!(
                frequencies
                    .iter()
                    .map(|&(cosine, _)| cosine.to_bits())
                    .collect::<Vec<_>>(),
                coefficient.cosine_bits,
                "native target cosine coefficients at position {}",
                case.position
            );
            assert_eq!(
                frequencies
                    .iter()
                    .map(|&(_, sine)| sine.to_bits())
                    .collect::<Vec<_>>(),
                coefficient.sine_bits,
                "native target sine coefficients at position {}",
                case.position
            );
            let mut pinned = input.clone();
            crate::kernels::pinned_attention::rope(
                &mut pinned,
                geometry.head,
                geometry.rope,
                &frequencies,
            )?;
            assert_eq!(
                pinned.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                case.native_bits,
                "native target full rotation at position {}",
                case.position
            );
        }
        Ok(())
    }

    fn pinned_rope_inplace_capture() -> Result<Cursor<&'static [u8]>> {
        let bytes = include_bytes!("../tests/fixtures/swift-rope-inplace.bin");
        let provenance: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/swift-rope-inplace.json"))?;
        let hash = hex::encode(bonsai_native_hash::hash_bytes(bytes)?);
        assert_eq!(Some(hash.as_str()), provenance["fixture_sha256"].as_str());
        assert_eq!(
            hash,
            "efda5a7620adad6ac1735357bb20d6ea8663092164d9a3d221afa2822226fbc1"
        );
        assert_eq!(
            provenance["runtime_commit"].as_str(),
            Some("73bfe6cc485554822f80c473a3c0c4f25e80f41b")
        );
        assert_eq!(
            provenance["runtime_dll_sha256"]["ggml-cpu.dll"].as_str(),
            Some("701b354a38b25e5c6dc57a1559f71cd26b2d0f8d69c1576a0e77a59a4273d2ab")
        );
        let mut input = Cursor::new(bytes.as_slice());
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        assert_eq!(&magic, b"SWROPIP1");
        assert_eq!(read_gdn_word(&mut input)?, 3);
        Ok(input)
    }

    #[test]
    fn pinned_attention_inplace_rope_matches_native_and_fp16_boundary() -> Result<()> {
        let (capture, coefficients) = pinned_rope_captures()?;
        let geometry = captured_rope_geometry(&capture);
        let original = capture
            .input_bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect::<Vec<_>>();
        let mut input = pinned_rope_inplace_capture()?;
        for coefficient in &coefficients.cases {
            assert_eq!(
                usize::try_from(read_gdn_word(&mut input)?)?,
                coefficient.position
            );
            let native = read_gdn_vector(&mut input, 64)?;
            let frequencies = coefficient
                .cosine_bits
                .iter()
                .zip(&coefficient.sine_bits)
                .map(|(&cosine, &sine)| (f32::from_bits(cosine), f32::from_bits(sine)))
                .collect::<Vec<_>>();
            let mut actual = original.clone();
            Arithmetic::PinnedSwift.attention_rope(&mut actual, &geometry, &frequencies)?;
            let mut expected = original.clone();
            expected[..64].copy_from_slice(&native);
            assert_eq!(
                actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                expected.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                "in-place position {}",
                coefficient.position
            );
        }
        assert_eq!(read_gdn_word(&mut input)?, 42);
        let pair = usize::try_from(read_gdn_word(&mut input)?)?;
        assert_eq!(pair, 19);
        let first = f32::from_bits(read_gdn_word(&mut input)?);
        let second = f32::from_bits(read_gdn_word(&mut input)?);
        let cosine = f32::from_bits(read_gdn_word(&mut input)?);
        let sine = f32::from_bits(read_gdn_word(&mut input)?);
        let native = [read_gdn_word(&mut input)?, read_gdn_word(&mut input)?];
        let separate = [read_gdn_word(&mut input)?, read_gdn_word(&mut input)?];
        let native_half = read_gdn_word(&mut input)?;
        let mut frequencies = vec![(1.0, 0.0); 32];
        frequencies[pair] = (cosine, sine);
        let mut actual = vec![0.0; 256];
        actual[pair] = first;
        actual[pair + 32] = second;
        let mut out_of_place = actual.clone();
        Arithmetic::PinnedSwift.attention_rope(&mut actual, &geometry, &frequencies)?;
        crate::kernels::pinned_attention::rope(&mut out_of_place, 256, 64, &frequencies)?;
        assert_eq!(
            [actual[pair].to_bits(), actual[pair + 32].to_bits()],
            native
        );
        assert_eq!(
            [
                out_of_place[pair].to_bits(),
                out_of_place[pair + 32].to_bits()
            ],
            separate
        );
        assert_eq!(
            u32::from(half_bits(actual[pair])) | (u32::from(half_bits(actual[pair + 32])) << 16),
            native_half
        );
        assert_ne!(half_bits(actual[pair]), half_bits(out_of_place[pair]));
        assert_eq!(input.position(), u64::try_from(input.get_ref().len())?);
        Ok(())
    }

    #[test]
    fn attention_value_tiles_preserve_strided_oracle_bits_across_cache_pages() -> Result<()> {
        let width = 71;
        let tile_width = crate::kernels::pinned_attention::VALUE_TILE;
        let cases = [0_u16, 0x8000, 1, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0xfbff];
        for history in [
            0, 1, 14, 15, 16, 17, 63, 64, 65, 127, 128, 129, 254, 255, 256, 257, 8191,
        ] {
            let mut cache = KvCache::new(width, history + 1)?;
            for position in 0..history {
                let values: Vec<f32> = (0..width)
                    .map(|dimension| half_to_float(cases[(position + dimension) % cases.len()]))
                    .collect();
                cache.reserve_append()?;
                cache.append(&values);
            }
            let current: Vec<f32> = (0..width)
                .map(|dimension| half_to_float(cases[(history + dimension) % cases.len()]))
                .collect();
            for weights in [[0.5_f32, -0.25, 0.125, 0.0, -0.0], [-0.0; 5]] {
                let probabilities: Vec<f32> = (0..=history)
                    .map(|position| weights[position % weights.len()])
                    .collect();
                for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
                    let mut actual = vec![f32::NAN; width];
                    for (tile, output) in actual.chunks_mut(tile_width).enumerate() {
                        let offset = tile * tile_width;
                        arithmetic.attention_value_tile(
                            &cache,
                            &current[offset..offset + output.len()],
                            offset,
                            &probabilities,
                            output,
                        )?;
                    }
                    for (dimension, actual) in actual.into_iter().enumerate() {
                        let expected = arithmetic.attention_values(
                            &cache,
                            current[dimension],
                            dimension,
                            &probabilities,
                        )?;
                        assert_eq!(
                            actual.to_bits(),
                            expected.to_bits(),
                            "history {history}, channel {dimension}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn paged_cache_iteration_keeps_flat_f16_dot_and_weighted_sum_order() -> Result<()> {
        let mut cache = KvCache::new(3, 3 * KV_PAGE_TOKENS)?;
        let mut flat = Vec::new();
        for position in 0..=2 * KV_PAGE_TOKENS {
            let values = match position % 3 {
                0 => [65_504.0, -0.0, 1.0],
                1 => [0.000_061_035_156, 0.5, -65_504.0],
                _ => [-65_504.0, -0.25, 0.000_061_035_156],
            };
            cache.reserve_append()?;
            cache.append(&values);
            flat.extend(values.map(half_bits));
        }
        let query = [1.000_000_1, -0.5, 0.25];
        assert!(
            cache
                .tokens()
                .map(|token| dot_f16(&query, token).to_bits())
                .eq(flat
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|token| dot_f16(&query, token).to_bits()))
        );
        for dimension in 0..3 {
            let weighted = |token: &[u16], index: usize| {
                let probability = [0.5, -0.25, 0.125][index % 3];
                f64::from(probability * half_to_float(token[dimension]))
            };
            let paged = cache
                .tokens()
                .enumerate()
                .map(|(index, token)| weighted(token, index))
                .sum::<f64>();
            let contiguous = flat
                .as_chunks::<3>()
                .0
                .iter()
                .enumerate()
                .map(|(index, token)| weighted(token, index))
                .sum::<f64>();
            assert_eq!(paged.to_bits(), contiguous.to_bits());
        }
        Ok(())
    }

    #[test]
    fn paged_cache_growth_seals_without_payload_copy_and_remains_context_bounded() -> Result<()> {
        let width = 3;
        let context = 2 * KV_PAGE_TOKENS + 5;
        let mut cache = KvCache::new(width, context)?;
        for position in 0..context {
            cache.reserve_append()?;
            let prepared_pointer = cache.tail.as_ptr();
            cache.append(&[1.0; 3]);
            assert_eq!(cache.len, (position + 1) * width);
            assert_eq!(cache.tokens().count(), position + 1);
            assert!(cache.tokens().all(|token| token == [0x3c00; 3]));
            assert!(cache.tail.capacity() <= width * KV_PAGE_TOKENS);
            let allocated = cache
                .pages
                .iter()
                .map(|page| page.capacity())
                .sum::<usize>()
                + cache.tail.capacity();
            assert!(allocated <= width * context);
            if cache.tail.is_empty() {
                let sealed = cache
                    .pages
                    .last()
                    .ok_or_else(|| crate::invalid("missing sealed page"))?;
                assert_eq!(sealed.as_ptr(), prepared_pointer);
            }
        }
        let saved = cache.copy()?;
        assert!(cache.reserve_append().is_err());
        assert!(cache.tokens().eq(saved.tokens()));
        assert_eq!(cache.pages.len(), 3);
        assert_eq!(cache.pages[2].len(), 5 * width);
        assert_eq!(cache.tail, Vec::<u16>::new());
        cache.clear();
        cache.reserve_append()?;
        cache.append(&[-1.0; 3]);
        assert_eq!(cache.tokens().collect::<Vec<_>>(), vec![&[0xbc00; 3][..]]);
        assert!(saved.tokens().all(|token| token == [0x3c00; 3]));
        assert!(KvCache::new(usize::MAX, 2).is_err());
        assert!(KvCache::new(1, MAX_STATE_BYTES).is_err());
        assert!(KvCache::new(0, 1).is_err());

        assert_eq!(super::kv_request_reserve_tokens(512, 128, 2048), 640);
        assert_eq!(super::kv_request_reserve_tokens(2000, 500, 2048), 2048);
        assert_eq!(super::kv_request_reserve_tokens(usize::MAX, 16, 4096), 4096);
        let mut reserved_cache = KvCache::new(width, context)?;
        reserved_cache.reserve_request_pages(context + 32, 64);
        assert!(reserved_cache.tail.capacity() <= width * KV_PAGE_TOKENS);
        assert!(reserved_cache.pages.capacity() >= 3);
        let restore_empty = reserved_cache.copy()?;
        reserved_cache.validate_restore(&restore_empty, None)?;
        Ok(())
    }

    #[test]
    fn restore_state_rejects_malformed_partition_width_and_mismatched_key_value_lengths()
    -> Result<()> {
        let mut live = restore_fixture()?;
        let baseline = copy_state(&live)?;

        if let LayerState::Recurrent {
            convolution,
            matrix,
        } = &mut live[0]
        {
            convolution.fill(9.0);
            matrix.fill(-7.0);
        }
        if let LayerState::Full { keys, values } = &mut live[1] {
            keys.clear();
            values.clear();
        }
        let mutated = copy_state(&live)?;

        assert!(super::restore_state_in_place(&mut live, &baseline, KV_PAGE_TOKENS + 2).is_err());
        assert_state_bits_eq(&mutated, &live);

        let mut malformed_tail = copy_state(&baseline)?;
        if let LayerState::Full { keys, .. } = &mut malformed_tail[1] {
            keys.tail.pop();
        }
        assert!(restore_state(&mut live, &malformed_tail, KvCache::copy).is_err());
        assert!(
            super::restore_state_in_place(&mut live, &malformed_tail, KV_PAGE_TOKENS + 1).is_err()
        );
        assert_state_bits_eq(&mutated, &live);

        let mut mismatched_kv = copy_state(&baseline)?;
        if let LayerState::Full { values, .. } = &mut mismatched_kv[1] {
            values.clear();
        }
        assert!(restore_state(&mut live, &mismatched_kv, KvCache::copy).is_err());
        assert!(
            super::restore_state_in_place(&mut live, &mismatched_kv, KV_PAGE_TOKENS + 1).is_err()
        );
        assert_state_bits_eq(&mutated, &live);

        let mut wrong_width = copy_state(&baseline)?;
        if let LayerState::Full { keys, .. } = &mut wrong_width[1] {
            keys.width += 1;
        }
        assert!(restore_state(&mut live, &wrong_width, KvCache::copy).is_err());
        assert!(
            super::restore_state_in_place(&mut live, &wrong_width, KV_PAGE_TOKENS + 1).is_err()
        );
        assert_state_bits_eq(&mutated, &live);

        let full_context = KV_PAGE_TOKENS + 5;
        let mut full_cache = KvCache::new(2, full_context)?;
        for step in 0..full_context {
            let value = f32::from(u8::try_from(step % 16)?);
            full_cache.reserve_append()?;
            full_cache.append(&[value, -value]);
        }
        let mut full_states = vec![LayerState::Full {
            keys: full_cache.copy()?,
            values: full_cache.copy()?,
        }];
        let mut live_full = vec![LayerState::Full {
            keys: KvCache::new(2, full_context)?,
            values: KvCache::new(2, full_context)?,
        }];
        super::restore_state_in_place(&mut live_full, &full_states, full_context)?;
        assert_state_bits_eq(&full_states, &live_full);

        if let LayerState::Full { keys, .. } = &mut full_states[0] {
            keys.tail.push(0);
        }
        assert!(super::restore_state_in_place(&mut live_full, &full_states, full_context).is_err());
        Ok(())
    }

    #[test]
    fn kv_cache_copy_into_and_restore_in_place_reuse_capacities() -> Result<()> {
        let mut source = KvCache::new(2, 3 * KV_PAGE_TOKENS)?;
        for step in 0..(KV_PAGE_TOKENS + 3) {
            let value = f32::from(u8::try_from(step % 64)?);
            source.reserve_append()?;
            source.append(&[value, value + 0.5]);
        }
        let mut recycled = source.copy()?;
        for step in 0..5 {
            let value = f32::from(u8::try_from(step + 10)?);
            source.reserve_append()?;
            source.append(&[value, -value]);
        }
        let prev_tail_cap = recycled.tail.capacity();
        source.copy_into(&mut recycled)?;
        assert_eq!(recycled.len, source.len);
        assert!(recycled.tail.capacity() >= prev_tail_cap);
        assert!(Arc::ptr_eq(&source.pages[0], &recycled.pages[0]));
        assert!(
            source
                .tokens()
                .map(<[u16]>::to_vec)
                .eq(recycled.tokens().map(<[u16]>::to_vec))
        );

        let mut live = KvCache::new(2, 3 * KV_PAGE_TOKENS)?;
        live.reserve_append()?;
        live.append(&[-1.0, -2.0]);
        live.restore_in_place(&recycled)?;
        assert!(Arc::ptr_eq(&live.pages[0], &recycled.pages[0]));
        assert!(
            live.tokens()
                .map(<[u16]>::to_vec)
                .eq(source.tokens().map(<[u16]>::to_vec))
        );

        let live_states = restore_fixture()?;
        let mut scratch_states = copy_state(&live_states)?;
        let (conv_ptr, conv_cap, mat_ptr, mat_cap) = match &scratch_states[0] {
            LayerState::Recurrent {
                convolution,
                matrix,
            } => (
                convolution.as_ptr(),
                convolution.capacity(),
                matrix.as_ptr(),
                matrix.capacity(),
            ),
            LayerState::Full { .. } => return Err(crate::invalid("expected recurrent test state")),
        };
        if let LayerState::Recurrent {
            convolution,
            matrix,
        } = &mut scratch_states[0]
        {
            convolution.fill(-4.0);
            matrix.fill(5.0);
        }
        super::copy_state_into(&live_states, &mut scratch_states)?;
        assert_state_bits_eq(&live_states, &scratch_states);
        if let LayerState::Recurrent {
            convolution,
            matrix,
        } = &scratch_states[0]
        {
            assert_eq!(convolution.as_ptr(), conv_ptr);
            assert_eq!(convolution.capacity(), conv_cap);
            assert_eq!(matrix.as_ptr(), mat_ptr);
            assert_eq!(matrix.capacity(), mat_cap);
        }
        Ok(())
    }

    mod state_consistency_and_gate_tests {
        use std::cell::Cell;
        use std::collections::BTreeMap;
        use std::sync::Arc;

        use bonsai_gguf::MetadataValue;

        use super::super::{
            KV_PAGE_TOKENS, KvCache, KvCachePolicy, LayerState, Qwen35, recurrent_decay,
        };
        use crate::kv_quant::HEAD_DIM;
        use crate::model::{Model, Tensor};
        use crate::{Decoder, Result, invalid};

        fn weight(name: &str, dimensions: &[usize], values: &[f32]) -> Tensor {
            Tensor {
                name: name.to_owned(),
                dimensions: dimensions.to_vec(),
                kind: 0,
                data: Arc::<[u8]>::from(
                    values
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .into(),
            }
        }

        fn recurrent_metadata() -> BTreeMap<String, MetadataValue> {
            BTreeMap::from([
                (
                    "general.architecture".to_owned(),
                    MetadataValue::from("qwen35"),
                ),
                ("qwen35.block_count".to_owned(), MetadataValue::from(1_u32)),
                (
                    "qwen35.context_length".to_owned(),
                    MetadataValue::from(16_u32),
                ),
                (
                    "qwen35.embedding_length".to_owned(),
                    MetadataValue::from(2_u32),
                ),
                (
                    "qwen35.feed_forward_length".to_owned(),
                    MetadataValue::from(2_u32),
                ),
                (
                    "qwen35.attention.head_count".to_owned(),
                    MetadataValue::from(1_u32),
                ),
                (
                    "qwen35.attention.head_count_kv".to_owned(),
                    MetadataValue::from(1_u32),
                ),
                (
                    "qwen35.attention.key_length".to_owned(),
                    MetadataValue::from(2_u32),
                ),
                (
                    "qwen35.attention.value_length".to_owned(),
                    MetadataValue::from(2_u32),
                ),
                (
                    "qwen35.attention.layer_norm_rms_epsilon".to_owned(),
                    MetadataValue::from(1e-6_f32),
                ),
                (
                    "qwen35.rope.dimension_count".to_owned(),
                    MetadataValue::from(2_u32),
                ),
                (
                    "qwen35.rope.dimension_sections".to_owned(),
                    MetadataValue::from(vec![1_u32, 0, 0, 0]),
                ),
                (
                    "qwen35.rope.freq_base".to_owned(),
                    MetadataValue::from(10_000.0_f32),
                ),
                (
                    "qwen35.ssm.state_size".to_owned(),
                    MetadataValue::from(2_u32),
                ),
                (
                    "qwen35.ssm.group_count".to_owned(),
                    MetadataValue::from(1_u32),
                ),
                (
                    "qwen35.ssm.time_step_rank".to_owned(),
                    MetadataValue::from(1_u32),
                ),
                (
                    "qwen35.ssm.inner_size".to_owned(),
                    MetadataValue::from(2_u32),
                ),
                (
                    "qwen35.ssm.conv_kernel".to_owned(),
                    MetadataValue::from(2_u32),
                ),
                (
                    "qwen35.full_attention_interval".to_owned(),
                    MetadataValue::from(1_u32),
                ),
                (
                    "qwen35.attention.recurrent_layers".to_owned(),
                    MetadataValue::from(vec![true]),
                ),
            ])
        }

        fn recurrent_fixture(ssm_a: f32) -> Model {
            let metadata = recurrent_metadata();
            let mut tensors = BTreeMap::new();
            let mut insert = |name: &str, dimensions: &[usize], values: &[f32]| {
                tensors.insert(name.to_owned(), weight(name, dimensions, values));
            };
            insert("token_embd.weight", &[2, 2], &[0.75, -0.5, -0.25, 1.0]);
            insert("output.weight", &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
            insert("output_norm.weight", &[2], &[1.0, 1.0]);
            insert("blk.0.attn_norm.weight", &[2], &[1.0, 1.0]);
            insert("blk.0.post_attention_norm.weight", &[2], &[1.0, 1.0]);
            insert("blk.0.ffn_up.weight", &[2, 2], &[0.5, -0.25, 0.25, 0.5]);
            insert("blk.0.ffn_gate.weight", &[2, 2], &[0.25, 0.5, -0.5, 0.25]);
            insert("blk.0.ffn_down.weight", &[2, 2], &[0.5, 0.0, 0.0, 0.5]);
            insert(
                "blk.0.attn_qkv.weight",
                &[2, 6],
                &[
                    0.5, -0.25, 0.25, 0.75, -0.5, 0.25, -0.25, 0.5, 0.75, -0.5, 0.25, 0.5,
                ],
            );
            insert("blk.0.attn_gate.weight", &[2, 2], &[1.0, 0.25, -0.25, 1.0]);
            insert(
                "blk.0.ssm_conv1d.weight",
                &[2, 6],
                &[
                    0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0,
                ],
            );
            insert("blk.0.ssm_dt.bias", &[1], &[0.25]);
            insert("blk.0.ssm_a", &[1], &[ssm_a]);
            insert("blk.0.ssm_beta.weight", &[2, 1], &[0.5, -0.25]);
            insert("blk.0.ssm_alpha.weight", &[2, 1], &[-0.25, 0.5]);
            insert("blk.0.ssm_norm.weight", &[2], &[1.0, 1.0]);
            insert("blk.0.ssm_out.weight", &[2, 2], &[1.0, -0.25, 0.25, 1.0]);
            Model {
                metadata,
                tensors,
                identity: "graph-state-consistency-fixture".to_owned(),
            }
        }

        fn assert_recurrent_states_bit_eq(left: &[LayerState], right: &[LayerState]) -> Result<()> {
            assert_eq!(left.len(), right.len());
            for (l, r) in left.iter().zip(right) {
                let (
                    LayerState::Recurrent {
                        convolution: lc,
                        matrix: lm,
                    },
                    LayerState::Recurrent {
                        convolution: rc,
                        matrix: rm,
                    },
                ) = (l, r)
                else {
                    return Err(invalid("expected recurrent state"));
                };
                assert_eq!(lc.len(), rc.len());
                assert_eq!(lm.len(), rm.len());
                assert!(lc.iter().zip(rc).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(lm.iter().zip(rm).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            Ok(())
        }

        #[test]
        fn rejects_positive_ssm_a_and_guards_gate_overflow() -> Result<()> {
            assert!(Qwen35::new(recurrent_fixture(0.5), 8).is_err());
            assert!(Qwen35::new(recurrent_fixture(1e-6), 8).is_err());
            assert!(Qwen35::new(recurrent_fixture(-1.0), 8).is_ok());
            assert!(Qwen35::new(recurrent_fixture(0.0), 8).is_ok());

            assert!(recurrent_decay(0.0, 0.0, 0.1).is_err());
            assert!(recurrent_decay(f32::NAN, 0.0, -1.0).is_err());

            let zero_decay = recurrent_decay(90.0, 10.0, 0.0)?;
            assert_eq!(zero_decay.to_bits(), 1.0_f32.to_bits());
            let zero_decay_inf = recurrent_decay(f32::MAX, f32::MAX, 0.0)?;
            assert_eq!(zero_decay_inf.to_bits(), 1.0_f32.to_bits());

            let large_linear = recurrent_decay(88.0, 4.0, -0.5)?;
            assert!(large_linear.is_finite() && (0.0..=1.0).contains(&large_linear));
            let overflow_linear = recurrent_decay(f32::MAX, f32::MAX, -1.0)?;
            assert_eq!(overflow_linear.to_bits(), 0.0_f32.to_bits());
            Ok(())
        }

        #[test]
        fn failed_tile_marks_decoder_inconsistent_until_restore() -> Result<()> {
            let base = Qwen35::new(recurrent_fixture(-0.5), 8)?;
            let scratch = base.tiled_prefill_scratch_bytes(8)?;
            let mut decoder = base.with_tiled_prefill(8, scratch)?;
            let clean_base = Qwen35::new(recurrent_fixture(-0.5), 8)?;
            let clean_scratch = clean_base.tiled_prefill_scratch_bytes(8)?;
            let mut clean = clean_base.with_tiled_prefill(8, clean_scratch)?;

            // 1. Fail mid-tile on the very first tile (`position == 0`).
            let checks = Cell::new(0_usize);
            let fail_mid_tile = || {
                let count = checks.get() + 1;
                checks.set(count);
                if count >= 6 {
                    return Err(invalid("injected mid-tile failure"));
                }
                Ok(())
            };
            assert!(decoder.ingest_block(&[0, 1], &fail_mid_tile).is_err());
            assert!(!decoder.state_consistent);
            assert_eq!(decoder.position, 0);
            assert!(decoder.evaluate(0).is_err());
            assert!(decoder.ingest_block(&[0], &|| Ok(())).is_err());
            assert!(decoder.checkpoint().is_err());
            let mut recycled = clean.checkpoint()?;
            assert!(decoder.checkpoint_into(&mut recycled).is_err());

            // Explicit reset must clear layer state even though position remained 0.
            decoder.reset()?;
            assert!(decoder.state_consistent);
            assert_eq!(decoder.position, 0);
            assert_eq!(decoder.evaluate(0)?, clean.evaluate(0)?);

            // 2. Fail mid-tile after committed token `[0]`, then restore checkpoint.
            let saved = decoder.checkpoint()?;
            checks.set(0);
            assert!(decoder.ingest_block(&[0, 1], &fail_mid_tile).is_err());
            assert!(!decoder.state_consistent);
            assert_eq!(decoder.position, 1);
            assert!(decoder.evaluate(1).is_err());
            assert!(decoder.checkpoint().is_err());

            decoder.restore(&saved)?;
            assert!(decoder.state_consistent);
            assert_eq!(decoder.position, 1);
            assert_eq!(decoder.evaluate(1)?, clean.evaluate(1)?);
            Ok(())
        }

        #[test]
        fn recurrent_state_only_and_narrow_final_match_full_state_and_skip_gate() -> Result<()> {
            let mut full = Qwen35::new(recurrent_fixture(-0.5), 8)?;
            let mut state_only = Qwen35::new(recurrent_fixture(-0.5), 8)?;
            state_only.narrow_last_layer = true;
            // Poison stale `scratch.gate`; state-only mode must neither read nor rely on it.
            state_only.workspace.attention_scratch.gate = vec![f32::NAN; 2];

            for token in [0_u32, 1_u32] {
                let _ = full.evaluate(token)?;
                state_only.ingest(token)?;
            }
            assert_recurrent_states_bit_eq(&full.state, &state_only.state)?;

            let tiled_base = Qwen35::new(recurrent_fixture(-0.5), 8)?;
            let scratch = tiled_base.tiled_prefill_scratch_bytes(8)?;
            let mut tiled_narrow = tiled_base.with_tiled_prefill(8, scratch)?;
            tiled_narrow.narrow_last_layer = true;
            if let Some(tile) = tiled_narrow.tiled_prefill.as_mut() {
                tile.poison_gate_and_attended(2);
            }
            tiled_narrow.ingest_block(&[0, 1], &|| Ok(()))?;
            assert_recurrent_states_bit_eq(&full.state, &tiled_narrow.state)?;
            Ok(())
        }

        #[test]
        fn kv_cache_truncate_to_restores_exact_page_and_tail_boundaries() -> Result<()> {
            let width = HEAD_DIM;
            let context = KV_PAGE_TOKENS * 2 + 5;
            let mut f16_cache = KvCache::new(width, context)?;
            let mut packed_cache =
                KvCache::with_policy(width, context, KvCachePolicy::Rotated4, true, true)?;
            let total_tokens = KV_PAGE_TOKENS + 3;
            let mut expected_rows = Vec::new();
            for step in 0..total_tokens {
                let row: Vec<f32> = (0..width)
                    .map(|idx| {
                        #[expect(
                            clippy::as_conversions,
                            clippy::cast_precision_loss,
                            reason = "Bounded test fixture indices convert cleanly to f32."
                        )]
                        let value = ((step * 17 + idx) as f32) * 0.01;
                        value
                    })
                    .collect();
                f16_cache.prepare_append(&row)?;
                f16_cache.append(&row);
                let encoded = f16_cache
                    .tokens()
                    .last()
                    .ok_or_else(|| invalid("missing appended KV row"))?
                    .to_vec();
                expected_rows.push(encoded);
                packed_cache.prepare_append(&row)?;
                packed_cache.append(&row);
            }

            // Out-of-bounds truncation rejects without mutating cached length.
            assert!(f16_cache.truncate_to(total_tokens + 1).is_err());
            assert!(packed_cache.truncate_to(total_tokens + 1).is_err());
            assert_eq!(f16_cache.len / width, total_tokens);
            assert_eq!(packed_cache.len / width, total_tokens);

            // Truncating across the page boundary (67 -> 64 -> 63 -> 0) restores valid partitions.
            for target in [KV_PAGE_TOKENS, KV_PAGE_TOKENS - 1, 0] {
                f16_cache.truncate_to(target)?;
                packed_cache.truncate_to(target)?;
                assert_eq!(f16_cache.len / width, target);
                assert_eq!(packed_cache.len / width, target);
                assert_eq!(f16_cache.tokens().count(), target);
                for (actual, expected) in f16_cache.tokens().zip(&expected_rows[..target]) {
                    assert_eq!(actual, expected.as_slice());
                }
                assert!(f16_cache.validate_restore(&f16_cache, Some(target)).is_ok());
                assert!(
                    packed_cache
                        .validate_restore(&packed_cache, Some(target))
                        .is_ok()
                );
            }
            Ok(())
        }

        fn full_attention_fixture() -> Model {
            let mut metadata = recurrent_metadata();
            metadata.insert(
                "qwen35.context_length".to_owned(),
                MetadataValue::from(32_u32),
            );
            metadata.insert(
                "qwen35.embedding_length".to_owned(),
                MetadataValue::from(4_u32),
            );
            metadata.insert(
                "qwen35.feed_forward_length".to_owned(),
                MetadataValue::from(4_u32),
            );
            metadata.insert(
                "qwen35.attention.key_length".to_owned(),
                MetadataValue::from(6_u32),
            );
            metadata.insert(
                "qwen35.attention.value_length".to_owned(),
                MetadataValue::from(6_u32),
            );
            metadata.insert(
                "qwen35.rope.dimension_count".to_owned(),
                MetadataValue::from(6_u32),
            );
            metadata.insert(
                "qwen35.rope.dimension_sections".to_owned(),
                MetadataValue::from(vec![1_u32, 1, 1, 0]),
            );
            metadata.insert(
                "qwen35.attention.recurrent_layers".to_owned(),
                MetadataValue::from(vec![false]),
            );
            let mut tensors = BTreeMap::new();
            let fill = |len: usize, seed: f32| -> Vec<f32> {
                (0..len)
                    .map(|idx| {
                        let pat = [0.25_f32, -0.125, 0.5, -0.25, 0.375, -0.5][idx % 6];
                        seed.mul_add(0.0625, pat)
                    })
                    .collect()
            };
            let mut insert = |name: &str, dimensions: &[usize], values: Vec<f32>| {
                tensors.insert(name.to_owned(), weight(name, dimensions, &values));
            };
            insert("token_embd.weight", &[4, 2], fill(8, 1.0));
            insert("output.weight", &[4, 2], fill(8, -1.0));
            insert("output_norm.weight", &[4], vec![1.0; 4]);
            insert("blk.0.attn_norm.weight", &[4], vec![1.0; 4]);
            insert("blk.0.post_attention_norm.weight", &[4], vec![1.0; 4]);
            insert("blk.0.attn_q.weight", &[4, 12], fill(48, 0.5));
            insert("blk.0.attn_k.weight", &[4, 6], fill(24, -0.5));
            insert("blk.0.attn_v.weight", &[4, 6], fill(24, 0.25));
            insert("blk.0.attn_output.weight", &[6, 4], fill(24, -0.25));
            insert("blk.0.attn_q_norm.weight", &[6], vec![1.0; 6]);
            insert("blk.0.attn_k_norm.weight", &[6], vec![1.0; 6]);
            insert("blk.0.ffn_up.weight", &[4, 4], fill(16, 0.5));
            insert("blk.0.ffn_gate.weight", &[4, 4], fill(16, -0.5));
            insert("blk.0.ffn_down.weight", &[4, 4], fill(16, 0.25));
            Model {
                metadata,
                tensors,
                identity: "graph-full-attention-image-fixture".to_owned(),
            }
        }

        #[test]
        fn evaluate_image_chunk_tracks_positions_checkpoint_and_tiled_text_tail() -> Result<()> {
            let mut decoder = Qwen35::new(full_attention_fixture(), 32)?;
            let tiled_base = Qwen35::new(full_attention_fixture(), 32)?;
            let tiled_scratch = tiled_base.tiled_prefill_scratch_bytes(8)?;
            let mut tiled = tiled_base.with_tiled_prefill(8, tiled_scratch)?;

            for model in [&mut decoder, &mut tiled] {
                model.ingest(0)?;
                model.ingest(1)?;
                assert_eq!(model.position, 2);
                assert_eq!(model.mrope_position(), 2);
            }

            // Ingest a 2x3 patch grid (6 KV tokens, MRoPE advances by max(2, 3) = 3).
            let embeddings: Vec<f32> = (0..(6 * 4))
                .map(|idx| [0.5_f32, -0.25, 0.75, -0.125][idx % 4])
                .collect();
            let mut image_logits = Vec::new();
            decoder.evaluate_image_chunk(&embeddings, 2, 3, Some(&mut image_logits), &|| Ok(()))?;
            assert_eq!(image_logits.len(), decoder.vocab_size());
            assert!(image_logits.iter().all(|value| value.is_finite()));
            assert_eq!(decoder.position, 8);
            assert_eq!(decoder.mrope_position(), 5);

            tiled.evaluate_image_chunk(&embeddings, 2, 3, None, &|| Ok(()))?;
            assert_eq!(tiled.position, 8);
            assert_eq!(tiled.mrope_position(), 5);

            let saved = decoder.checkpoint()?;
            let mut recycled = decoder.checkpoint()?;

            // Subsequent text advances both `position` and `mrope_position` from distinct bases.
            decoder.ingest_block(&[0, 1], &|| Ok(()))?;
            tiled.ingest_block(&[0, 1], &|| Ok(()))?;
            assert_eq!(decoder.position, 10);
            assert_eq!(decoder.mrope_position(), 7);
            assert_eq!(tiled.position, 10);
            assert_eq!(tiled.mrope_position(), 7);

            let mut untiled_after = Vec::new();
            let mut tiled_after = Vec::new();
            decoder.evaluate_into(0, &mut untiled_after)?;
            tiled.evaluate_into(0, &mut tiled_after)?;
            assert!(
                untiled_after
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(tiled_after.iter().map(|value| value.to_bits()))
            );

            // Checkpoint / checkpoint_into / restore preserve mismatched (position, mrope_position).
            decoder.checkpoint_into(&mut recycled)?;
            let mut third_step = Vec::new();
            decoder.evaluate_into(1, &mut third_step)?;
            decoder.restore(&recycled)?;
            assert_eq!(decoder.position, 11);
            assert_eq!(decoder.mrope_position(), 8);
            let mut replayed = Vec::new();
            decoder.evaluate_into(1, &mut replayed)?;
            assert!(
                third_step
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(replayed.iter().map(|value| value.to_bits()))
            );

            decoder.restore(&saved)?;
            assert_eq!(decoder.position, 8);
            assert_eq!(decoder.mrope_position(), 5);

            decoder.reset()?;
            assert_eq!(decoder.position, 0);
            assert_eq!(decoder.mrope_position(), 0);
            Ok(())
        }

        #[test]
        fn evaluate_image_chunk_rolls_back_on_cancellation_and_invalid_inputs() -> Result<()> {
            let mut decoder = Qwen35::new(recurrent_fixture(-0.5), 16)?;
            let mut clean = Qwen35::new(recurrent_fixture(-0.5), 16)?;
            decoder.ingest(0)?;
            clean.ingest(0)?;

            // Invalid inputs must reject before mutating position, mrope_position or state.
            let mut logits = vec![1.0_f32; 2];
            assert!(
                decoder
                    .evaluate_image_chunk(&[0.5, -0.5], 0, 1, Some(&mut logits), &|| Ok(()))
                    .is_err()
            );
            let empty: &[f32] = &[];
            assert_eq!(logits, empty);
            assert!(
                decoder
                    .evaluate_image_chunk(&[0.5], 1, 1, None, &|| Ok(()))
                    .is_err()
            );
            assert!(
                decoder
                    .evaluate_image_chunk(&[f32::NAN, 0.5], 1, 1, None, &|| Ok(()))
                    .is_err()
            );
            let oversized = vec![0.25_f32; 16 * 2];
            assert!(
                decoder
                    .evaluate_image_chunk(&oversized, 4, 4, None, &|| Ok(()))
                    .is_err()
            );
            assert_eq!(decoder.position, 1);
            assert_eq!(decoder.mrope_position(), 1);
            assert!(decoder.state_consistent);

            // Cancel partway through a 2x2 image chunk and verify full rollback.
            let patches = vec![0.25_f32, -0.5, 0.75, -0.25, -0.5, 0.25, 0.125, 0.5];
            let checks = Cell::new(0_usize);
            let cancel_mid_chunk = || {
                let count = checks.get() + 1;
                checks.set(count);
                if count >= 4 {
                    return Err(invalid("injected mid-chunk cancellation"));
                }
                Ok(())
            };
            let mut partial_logits = vec![0.0_f32; 2];
            assert!(
                decoder
                    .evaluate_image_chunk(
                        &patches,
                        2,
                        2,
                        Some(&mut partial_logits),
                        &cancel_mid_chunk
                    )
                    .is_err()
            );
            assert_eq!(partial_logits, empty);
            assert!(decoder.state_consistent);
            assert_eq!(decoder.position, 1);
            assert_eq!(decoder.mrope_position(), 1);
            assert_recurrent_states_bit_eq(&decoder.state, &clean.state)?;
            assert_eq!(decoder.evaluate(1)?, clean.evaluate(1)?);
            Ok(())
        }
    }

    #[derive(Default)]
    struct ClaimFfnOnlyExecutor {
        released: Vec<crate::model::TensorBytes>,
        released_f32_calls: Option<Arc<std::sync::atomic::AtomicUsize>>,
    }

    impl crate::kernels::Pq2ProjectionExecutor for ClaimFfnOnlyExecutor {
        fn identity(&self) -> &'static str {
            "claim-ffn-only-test"
        }

        fn supports(&self, _tensor: &Tensor) -> bool {
            false
        }

        fn supports_f32(&self, tensor: &Tensor) -> bool {
            matches!(tensor.kind, crate::kernels::PQ2 | crate::kernels::PTQ1)
                && tensor.name.contains(".ffn_")
        }

        fn project(
            &mut self,
            _tensor: &Tensor,
            _activation: &[crate::kernels::Q8KBlock],
            _fused: bool,
            _output: &mut Vec<f32>,
        ) -> Result<()> {
            Err(crate::invalid("not invoked in host-weight release test"))
        }

        fn project_f32(
            &mut self,
            tensor: &Tensor,
            _activation: &[f32],
            _pinned: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            let &[_, rows] = tensor.dimensions.as_slice() else {
                return Err(crate::invalid("expected rank-2 tensor"));
            };
            if tensor.data.is_empty()
                && self.has_released_host_weight(tensor)
                && let Some(counter) = &self.released_f32_calls
            {
                counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            output.clear();
            output.resize(rows, 0.25);
            Ok(())
        }

        fn release_host_weight_binding(
            &mut self,
            previous_tensor: &Tensor,
            released_data: &crate::model::TensorBytes,
        ) -> bool {
            if self.supports_f32(previous_tensor)
                && released_data.is_empty()
                && !released_data.is_mapped()
            {
                self.released.push(released_data.clone());
                true
            } else {
                false
            }
        }

        fn has_released_host_weight(&self, tensor: &Tensor) -> bool {
            tensor.data.is_empty()
                && self.supports_f32(tensor)
                && self
                    .released
                    .iter()
                    .any(|token| crate::model::TensorBytes::ptr_eq(token, &tensor.data))
        }
    }

    struct NoReleaseExecutor;

    impl crate::kernels::Pq2ProjectionExecutor for NoReleaseExecutor {
        fn identity(&self) -> &'static str {
            "no-host-release-test"
        }

        fn supports(&self, _tensor: &Tensor) -> bool {
            false
        }

        fn supports_f32(&self, tensor: &Tensor) -> bool {
            matches!(tensor.kind, crate::kernels::PQ2 | crate::kernels::PTQ1)
                && tensor.name.contains(".ffn_")
        }

        fn project(
            &mut self,
            _tensor: &Tensor,
            _activation: &[crate::kernels::Q8KBlock],
            _fused: bool,
            _output: &mut Vec<f32>,
        ) -> Result<()> {
            Err(crate::invalid("not invoked"))
        }
    }

    struct MappedWeightBinGuard {
        path: std::path::PathBuf,
    }

    impl Drop for MappedWeightBinGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Build a complete 128-wide file-mapped PQ2 attention+FFN model fixture"
    )]
    fn build_mapped_pq2_release_fixture()
    -> Result<(super::Model, Option<MappedWeightBinGuard>, usize)> {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let mut metadata = BTreeMap::new();
        for (key, value) in [
            ("general.architecture", super::MetadataValue::from("qwen35")),
            ("qwen35.block_count", super::MetadataValue::from(1_u32)),
            ("qwen35.context_length", super::MetadataValue::from(32_u32)),
            (
                "qwen35.embedding_length",
                super::MetadataValue::from(128_u32),
            ),
            (
                "qwen35.feed_forward_length",
                super::MetadataValue::from(128_u32),
            ),
            (
                "qwen35.attention.head_count",
                super::MetadataValue::from(1_u32),
            ),
            (
                "qwen35.attention.head_count_kv",
                super::MetadataValue::from(1_u32),
            ),
            (
                "qwen35.attention.key_length",
                super::MetadataValue::from(128_u32),
            ),
            (
                "qwen35.attention.value_length",
                super::MetadataValue::from(128_u32),
            ),
            (
                "qwen35.rope.dimension_count",
                super::MetadataValue::from(64_u32),
            ),
            (
                "qwen35.rope.freq_base",
                super::MetadataValue::from(10_000.0_f32),
            ),
            (
                "qwen35.attention.layer_norm_rms_epsilon",
                super::MetadataValue::from(1e-6_f32),
            ),
            (
                "qwen35.full_attention_interval",
                super::MetadataValue::from(1_u32),
            ),
            ("qwen35.ssm.state_size", super::MetadataValue::from(1_u32)),
            ("qwen35.ssm.group_count", super::MetadataValue::from(1_u32)),
            (
                "qwen35.ssm.time_step_rank",
                super::MetadataValue::from(1_u32),
            ),
            ("qwen35.ssm.inner_size", super::MetadataValue::from(1_u32)),
            ("qwen35.ssm.conv_kernel", super::MetadataValue::from(2_u32)),
        ] {
            metadata.insert(key.to_owned(), value);
        }
        metadata.insert(
            "qwen35.rope.dimension_sections".to_owned(),
            super::MetadataValue::from(vec![32_u32, 0, 0, 0]),
        );
        metadata.insert(
            "qwen35.attention.recurrent_layers".to_owned(),
            super::MetadataValue::from(vec![false]),
        );
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "SwiftBonsai-GraphReleaseMapped-{}-{id}.bin",
            std::process::id()
        ));
        let mut block = [0x55_u8; 34];
        block[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
        let pq2_128x128 = block.repeat(128);
        let pq2_128x256 = block.repeat(256);
        let mut blob = Vec::with_capacity(pq2_128x256.len() + pq2_128x128.len() * 6);
        blob.extend_from_slice(&pq2_128x256);
        for _ in 0..6 {
            blob.extend_from_slice(&pq2_128x128);
        }
        std::fs::write(&path, &blob)?;
        let file = std::fs::File::open(&path)?;
        let mapped = bonsai_native_hash::mmap::MappedReadOnlyFile::try_map(
            &file,
            u64::try_from(blob.len())?,
        )?;
        drop(file);
        let guard = Some(MappedWeightBinGuard { path });
        let mut offset = 0_usize;
        let mut pq2_tensor = |name: &str, dims: &[usize]| -> Result<Tensor> {
            let cols = dims[0];
            let rows = dims[1];
            let len = (cols / 128) * rows * 34;
            let data = if let Some(file_map) = &mapped {
                crate::model::TensorBytes::from(file_map.slice(offset, len)?)
            } else {
                crate::model::TensorBytes::from(Arc::<[u8]>::from(&blob[offset..offset + len]))
            };
            offset += len;
            Ok(Tensor {
                name: name.to_owned(),
                dimensions: dims.to_vec(),
                kind: crate::kernels::PQ2,
                data,
            })
        };
        let f32_vec = |name: &str, dims: &[usize], val: f32| -> Tensor {
            let len: usize = dims.iter().product();
            let bytes: Vec<u8> = vec![val; len]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            Tensor {
                name: name.to_owned(),
                dimensions: dims.to_vec(),
                kind: 0,
                data: Arc::<[u8]>::from(bytes).into(),
            }
        };
        let tensors = BTreeMap::from([
            (
                "token_embd.weight".to_owned(),
                f32_vec("token_embd.weight", &[128, 2], 0.25),
            ),
            (
                "output.weight".to_owned(),
                f32_vec("output.weight", &[128, 2], -0.25),
            ),
            (
                "output_norm.weight".to_owned(),
                f32_vec("output_norm.weight", &[128], 1.0),
            ),
            (
                "blk.0.attn_norm.weight".to_owned(),
                f32_vec("blk.0.attn_norm.weight", &[128], 1.0),
            ),
            (
                "blk.0.post_attention_norm.weight".to_owned(),
                f32_vec("blk.0.post_attention_norm.weight", &[128], 1.0),
            ),
            (
                "blk.0.attn_q_norm.weight".to_owned(),
                f32_vec("blk.0.attn_q_norm.weight", &[128], 1.0),
            ),
            (
                "blk.0.attn_k_norm.weight".to_owned(),
                f32_vec("blk.0.attn_k_norm.weight", &[128], 1.0),
            ),
            (
                "blk.0.attn_q.weight".to_owned(),
                pq2_tensor("blk.0.attn_q.weight", &[128, 256])?,
            ),
            (
                "blk.0.attn_k.weight".to_owned(),
                pq2_tensor("blk.0.attn_k.weight", &[128, 128])?,
            ),
            (
                "blk.0.attn_v.weight".to_owned(),
                pq2_tensor("blk.0.attn_v.weight", &[128, 128])?,
            ),
            (
                "blk.0.attn_output.weight".to_owned(),
                pq2_tensor("blk.0.attn_output.weight", &[128, 128])?,
            ),
            (
                "blk.0.ffn_up.weight".to_owned(),
                pq2_tensor("blk.0.ffn_up.weight", &[128, 128])?,
            ),
            (
                "blk.0.ffn_gate.weight".to_owned(),
                pq2_tensor("blk.0.ffn_gate.weight", &[128, 128])?,
            ),
            (
                "blk.0.ffn_down.weight".to_owned(),
                pq2_tensor("blk.0.ffn_down.weight", &[128, 128])?,
            ),
        ]);
        let expected_ffn_bytes = if mapped.is_some() {
            3 * pq2_128x128.len()
        } else {
            0
        };
        Ok((
            super::Model {
                metadata,
                tensors,
                identity: "graph-mapped-release-fixture".to_owned(),
            },
            guard,
            expected_ffn_bytes,
        ))
    }

    #[test]
    fn release_executor_resident_host_weights_deduplicates_mapped_and_refuses_tiled_or_absent()
    -> Result<()> {
        let (model, guard, expected_ffn_bytes) = build_mapped_pq2_release_fixture()?;
        let mut decoder = super::Qwen35::new(model, 32)?;
        // Drop order: decoder must drop before guard removes the backing file on Windows.
        let _guard = guard;

        // 1. Refuses without an installed projection executor.
        assert!(decoder.release_executor_resident_host_weights().is_err());

        // 2. Refuses when CPU tiled prefill is enabled, leaving mapped slices untouched.
        let (tiled_model, tiled_guard, _) = build_mapped_pq2_release_fixture()?;
        let _tiled_guard = tiled_guard;
        let mut tiled = super::Qwen35::new(tiled_model, 32)?;
        let scratch = tiled.tiled_prefill_scratch_bytes(8)?;
        tiled = tiled.with_tiled_prefill(8, scratch)?;
        tiled.set_projection_executor(Some(Box::new(ClaimFfnOnlyExecutor::default())));
        assert!(tiled.release_executor_resident_host_weights().is_err());
        assert_eq!(tiled.layers[0].up.data.is_mapped(), cfg!(windows));
        drop(tiled);

        // 3. Releases only mapped weights claimed by the installed executor.
        decoder.set_projection_executor(Some(Box::new(ClaimFfnOnlyExecutor::default())));
        let released = decoder.release_executor_resident_host_weights()?;
        assert_eq!(released, expected_ffn_bytes);
        assert!(!decoder.layers[0].up.data.is_mapped());
        assert!(decoder.layers[0].up.data.is_empty());
        assert!(!decoder.layers[0].gate.data.is_mapped());
        assert!(!decoder.layers[0].down.data.is_mapped());
        if let super::Attention::Full(full) = &decoder.layers[0].attention {
            assert_eq!(full.query.data.is_mapped(), cfg!(windows));
            assert!(!full.query.data.is_empty());
        } else {
            return Err(crate::invalid("expected full attention layer"));
        }
        assert_eq!(decoder.release_executor_resident_host_weights()?, 0);
        drop(decoder);
        Ok(())
    }

    #[cfg(feature = "parallel-rows")]
    #[test]
    fn qwen35_set_row_parallelism_propagates_to_adapter_scratch() -> Result<()> {
        let (model, guard, _) = build_mapped_pq2_release_fixture()?;
        let _guard = guard;
        let mut decoder = super::Qwen35::new(model, 32)?;
        assert_eq!(decoder.row_workers(), 1);
        assert_eq!(decoder.workspace.adapter.row_workers(), 1);

        decoder.set_row_parallelism(crate::kernels::RowParallelism::new(4)?);
        assert_eq!(decoder.row_workers(), 4);
        assert_eq!(decoder.workspace.adapter.row_workers(), 4);

        crate::Decoder::reset(&mut decoder)?;
        assert_eq!(decoder.row_workers(), 4);
        assert_eq!(decoder.workspace.adapter.row_workers(), 4);
        drop(decoder);
        Ok(())
    }

    #[test]
    fn release_executor_resident_host_weights_releases_mapped_ptq1_and_pq2_weights() -> Result<()> {
        let (mut model, guard, _) = build_mapped_pq2_release_fixture()?;
        let _guard = guard;
        let ptq1_block = bonsai_ternary::pack_ptq(&{
            let mut blk = [0x55_u8; 34];
            blk[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
            blk
        })?;
        let ptq1_128x128 = ptq1_block.repeat(128);
        let path = std::env::temp_dir().join(format!(
            "SwiftBonsai-GraphReleasePtq1-{}.bin",
            std::process::id()
        ));
        let mut blob = Vec::with_capacity(ptq1_128x128.len() * 3);
        for _ in 0..3 {
            blob.extend_from_slice(&ptq1_128x128);
        }
        std::fs::write(&path, &blob)?;
        let file = std::fs::File::open(&path)?;
        let mapped = bonsai_native_hash::mmap::MappedReadOnlyFile::try_map(
            &file,
            u64::try_from(blob.len())?,
        )?;
        drop(file);
        let _ptq1_guard = MappedWeightBinGuard { path };
        let mut expected_ffn_bytes = 0_usize;
        for (idx, name) in [
            "blk.0.attn_k.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ]
        .into_iter()
        .enumerate()
        {
            let offset = idx * ptq1_128x128.len();
            let data = if let Some(file_map) = &mapped {
                crate::model::TensorBytes::from(file_map.slice(offset, ptq1_128x128.len())?)
            } else {
                crate::model::TensorBytes::from(Arc::<[u8]>::from(
                    &blob[offset..offset + ptq1_128x128.len()],
                ))
            };
            model.tensors.insert(
                name.to_owned(),
                Tensor {
                    name: name.to_owned(),
                    dimensions: vec![128, 128],
                    kind: crate::kernels::PTQ1,
                    data,
                },
            );
        }
        if let Some(gate) = model.tensors.get("blk.0.ffn_gate.weight")
            && gate.data.is_mapped()
        {
            expected_ffn_bytes += gate.data.len();
        }
        if mapped.is_some() {
            expected_ffn_bytes += 2 * ptq1_128x128.len();
        }
        let mut decoder = super::Qwen35::new(model, 32)?;
        decoder.set_projection_executor(Some(Box::new(ClaimFfnOnlyExecutor::default())));
        let released = decoder.release_executor_resident_host_weights()?;
        assert_eq!(released, expected_ffn_bytes);
        assert!(!decoder.layers[0].gate.data.is_mapped());
        assert!(!decoder.layers[0].up.data.is_mapped());
        assert!(!decoder.layers[0].down.data.is_mapped());
        if let super::Attention::Full(full) = &decoder.layers[0].attention {
            assert_eq!(full.key.data.is_mapped(), cfg!(windows));
            assert!(!full.key.data.is_empty());
        } else {
            return Err(crate::invalid("expected full attention layer"));
        }
        assert_eq!(decoder.release_executor_resident_host_weights()?, 0);
        drop(decoder);
        Ok(())
    }

    #[test]
    fn release_executor_resident_host_weights_keeps_mapped_slices_for_non_opting_executor()
    -> Result<()> {
        let (model, guard, _) = build_mapped_pq2_release_fixture()?;
        let _guard = guard;
        let mut decoder = super::Qwen35::new(model, 32)?;
        decoder.set_projection_executor(Some(Box::new(NoReleaseExecutor)));
        assert_eq!(decoder.release_executor_resident_host_weights()?, 0);
        assert_eq!(decoder.layers[0].gate.data.is_mapped(), cfg!(windows));
        assert!(!decoder.layers[0].gate.data.is_empty());
        assert_eq!(decoder.layers[0].up.data.is_mapped(), cfg!(windows));
        assert!(!decoder.layers[0].up.data.is_empty());
        drop(decoder);
        Ok(())
    }

    #[test]
    fn release_executor_resident_host_weights_evaluates_after_releasing_mapped_weights()
    -> Result<()> {
        let (baseline_model, baseline_guard, _) = build_mapped_pq2_release_fixture()?;
        let _baseline_guard = baseline_guard;
        let mut baseline = super::Qwen35::new(baseline_model, 32)?;
        baseline.set_projection_executor(Some(Box::new(ClaimFfnOnlyExecutor::default())));
        let baseline_logits = crate::Decoder::evaluate(&mut baseline, 1)?;
        drop(baseline);

        let (model, guard, expected_ffn_bytes) = build_mapped_pq2_release_fixture()?;
        let _guard = guard;
        let mut decoder = super::Qwen35::new(model, 32)?;
        let released_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        decoder.set_projection_executor(Some(Box::new(ClaimFfnOnlyExecutor {
            released: Vec::new(),
            released_f32_calls: Some(Arc::clone(&released_calls)),
        })));
        let released = decoder.release_executor_resident_host_weights()?;
        assert_eq!(released, expected_ffn_bytes);
        if cfg!(windows) {
            assert!(decoder.layers[0].gate.data.is_empty());
            assert!(decoder.layers[0].up.data.is_empty());
            assert!(decoder.layers[0].down.data.is_empty());
        }
        let actual_logits = crate::Decoder::evaluate(&mut decoder, 1)?;
        assert_eq!(actual_logits, baseline_logits);
        if cfg!(windows) {
            assert_eq!(released_calls.load(std::sync::atomic::Ordering::Relaxed), 3);
        }
        drop(decoder);
        Ok(())
    }

    fn trellis_test_prng_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            out.push(u8::try_from((s >> 24) & 0xff).unwrap_or(0));
        }
        out
    }

    fn trellis_test_f32_tensor(name: &str, dims: Vec<usize>, values: &[f32]) -> Tensor {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Tensor {
            name: name.to_owned(),
            dimensions: dims,
            kind: 0,
            data: crate::model::TensorBytes::Shared(Arc::from(bytes)),
        }
    }

    fn trellis_test_f16_tensor(name: &str, len: usize) -> Tensor {
        let mut bytes = Vec::with_capacity(len * 2);
        for i in 0..len {
            let bits: u16 = if i % 2 == 0 { 0x3800 } else { 0x2c00 };
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        Tensor {
            name: name.to_owned(),
            dimensions: vec![len],
            kind: 1,
            data: crate::model::TensorBytes::Shared(Arc::from(bytes)),
        }
    }

    fn trellis_test_i32_tensor(name: &str, values: &[i32]) -> Tensor {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Tensor {
            name: name.to_owned(),
            dimensions: vec![values.len()],
            kind: crate::kernels::I32,
            data: crate::model::TensorBytes::Shared(Arc::from(bytes)),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Builds matching 4-layer trellis and dequantized F32 Qwen35 test models with banded/unbanded heads."
    )]
    pub(super) fn build_four_layer_trellis_test_models(
        banded_embed: bool,
    ) -> Result<(super::Model, super::Model)> {
        use crate::kernels::trellis::{TrellisDesc, TrellisWeight, tests::dequantize_reference};
        use crate::model::Model;
        use bonsai_gguf::{Metadata, MetadataArray, MetadataValue};

        let emb = 32_usize;
        let ffn = 64_usize;
        let head_dim = 256_usize;
        let heads = 1_usize;
        let kv_heads = 1_usize;
        let ssm_groups = 1_usize;
        let ssm_heads = 2_usize;
        let ssm_head_dim = 16_usize;
        let ssm_inner = ssm_heads * ssm_head_dim; // 32
        let conv_kernel = 4_usize;
        let conv_width = ssm_inner + 2 * ssm_groups * ssm_head_dim; // 64
        let vocab = 64_usize;

        let add_coded_matrix = |tensors: &mut BTreeMap<String, Tensor>,
                                metadata: &mut Metadata,
                                dequant_tensors: &mut BTreeMap<String, Tensor>,
                                stem: &str,
                                target_name: &str,
                                bits: usize,
                                k: usize,
                                n: usize,
                                desc_raw: &[i32],
                                with_perms: bool,
                                seed: u64|
         -> Result<()> {
            let weight_name = format!("{stem}.weight");
            let byte_len = (k / 16) * (n / 16) * 32 * bits;
            let w_tensor = Tensor {
                name: weight_name.clone(),
                dimensions: vec![k, n],
                kind: u32::try_from(43 + bits)?,
                data: crate::model::TensorBytes::Shared(Arc::from(trellis_test_prng_bytes(
                    byte_len, seed,
                ))),
            };
            let s16_tensor = trellis_test_f16_tensor(&format!("{stem}.trellis_s16"), k / 16);
            let pre_vals: Vec<f32> = (0..k)
                .map(|i| if i % 3 == 0 { 0.0625 } else { -0.03125 })
                .collect();
            let post_vals: Vec<f32> = (0..n)
                .map(|i| if i % 2 == 0 { 0.0625 } else { -0.03125 })
                .collect();
            let pre_tensor =
                trellis_test_f32_tensor(&format!("{stem}.trellis_pre"), vec![k], &pre_vals);
            let post_tensor =
                trellis_test_f32_tensor(&format!("{stem}.trellis_post"), vec![n], &post_vals);

            let pin_perm: Vec<i32> = (0..k)
                .rev()
                .map(|i| i32::try_from(i).unwrap_or(0))
                .collect();
            let pout_perm: Vec<i32> = (0..n)
                .map(|i| i32::try_from((i * 3 + 1) % n).unwrap_or(0))
                .collect();
            let pin_opt = with_perms
                .then(|| trellis_test_i32_tensor(&format!("{stem}.trellis_pin"), &pin_perm));
            let pout_opt = (with_perms && !n.is_multiple_of(3))
                .then(|| trellis_test_i32_tensor(&format!("{stem}.trellis_pout"), &pout_perm));

            let desc = TrellisDesc::from_i32_slice(k, n, desc_raw)?;
            let built = TrellisWeight::from_tensors(
                &w_tensor,
                &s16_tensor,
                &pre_tensor,
                &post_tensor,
                pin_opt.as_ref(),
                pout_opt.as_ref(),
                desc,
            )?;
            let dense = dequantize_reference(&built)?;
            dequant_tensors.insert(
                target_name.to_owned(),
                trellis_test_f32_tensor(target_name, vec![k, n], &dense),
            );

            metadata.insert(
                format!("trellis.desc.{stem}"),
                MetadataValue::Array(MetadataArray::I32(desc_raw.to_vec())),
            );
            tensors.insert(weight_name, w_tensor);
            tensors.insert(s16_tensor.name.clone(), s16_tensor);
            tensors.insert(pre_tensor.name.clone(), pre_tensor);
            tensors.insert(post_tensor.name.clone(), post_tensor);
            if let Some(pin) = pin_opt {
                tensors.insert(pin.name.clone(), pin);
            }
            if let Some(pout) = pout_opt {
                tensors.insert(pout.name.clone(), pout);
            }
            Ok(())
        };

        let mut trl_meta = Metadata::new();
        let mut f32_meta = Metadata::new();
        for (k, v) in [
            ("general.architecture", MetadataValue::from("qwen35")),
            ("qwen35.block_count", MetadataValue::from(4_u32)),
            ("qwen35.context_length", MetadataValue::from(64_u32)),
            (
                "qwen35.embedding_length",
                MetadataValue::from(u32::try_from(emb).unwrap_or(0)),
            ),
            (
                "qwen35.feed_forward_length",
                MetadataValue::from(u32::try_from(ffn).unwrap_or(0)),
            ),
            (
                "qwen35.attention.head_count",
                MetadataValue::from(u32::try_from(heads).unwrap_or(0)),
            ),
            (
                "qwen35.attention.head_count_kv",
                MetadataValue::from(u32::try_from(kv_heads).unwrap_or(0)),
            ),
            (
                "qwen35.attention.key_length",
                MetadataValue::from(u32::try_from(head_dim).unwrap_or(0)),
            ),
            (
                "qwen35.attention.value_length",
                MetadataValue::from(u32::try_from(head_dim).unwrap_or(0)),
            ),
            ("qwen35.rope.dimension_count", MetadataValue::from(64_u32)),
            ("qwen35.rope.freq_base", MetadataValue::from(10_000.0_f32)),
            (
                "qwen35.attention.layer_norm_rms_epsilon",
                MetadataValue::from(1e-6_f32),
            ),
            ("qwen35.full_attention_interval", MetadataValue::from(4_u32)),
            (
                "qwen35.ssm.state_size",
                MetadataValue::from(u32::try_from(ssm_head_dim).unwrap_or(0)),
            ),
            (
                "qwen35.ssm.group_count",
                MetadataValue::from(u32::try_from(ssm_groups).unwrap_or(0)),
            ),
            (
                "qwen35.ssm.time_step_rank",
                MetadataValue::from(u32::try_from(ssm_heads).unwrap_or(0)),
            ),
            (
                "qwen35.ssm.inner_size",
                MetadataValue::from(u32::try_from(ssm_inner).unwrap_or(0)),
            ),
            (
                "qwen35.ssm.conv_kernel",
                MetadataValue::from(u32::try_from(conv_kernel).unwrap_or(0)),
            ),
            (
                "qwen35.rope.dimension_sections",
                MetadataValue::Array(MetadataArray::U32(vec![11, 11, 10, 0])),
            ),
        ] {
            trl_meta.insert(k.to_owned(), v.clone());
            f32_meta.insert(k.to_owned(), v);
        }
        trl_meta.insert("trellis.version".to_owned(), MetadataValue::from(1_u32));
        trl_meta.insert(
            "trellis.lm_head_bands".to_owned(),
            MetadataValue::from(2_u32),
        );
        if banded_embed {
            trl_meta.insert("trellis.embed_bands".to_owned(), MetadataValue::from(2_u32));
        }

        let mut trl_tensors = BTreeMap::new();
        let mut f32_tensors = BTreeMap::new();

        if banded_embed {
            let mut e0 = BTreeMap::new();
            let mut e1 = BTreeMap::new();
            add_coded_matrix(
                &mut trl_tensors,
                &mut trl_meta,
                &mut e0,
                "token_embd.band00",
                "band00",
                2,
                emb,
                32,
                &[0, 0, 1, 1, 16, 1, 0],
                false,
                11,
            )?;
            add_coded_matrix(
                &mut trl_tensors,
                &mut trl_meta,
                &mut e1,
                "token_embd.band01",
                "band01",
                3,
                emb,
                32,
                &[0, 0, 1, 2, 1, 1, 0],
                false,
                12,
            )?;
            let gather: Vec<i32> = (0..vocab)
                .map(|i| i32::try_from((vocab - 1) - i).unwrap_or(0))
                .collect();
            trl_tensors.insert(
                "token_embd.vocab_gather".to_owned(),
                trellis_test_i32_tensor("token_embd.vocab_gather", &gather),
            );
            let read_f32 = |t: &Tensor| -> Vec<f32> {
                t.data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            };
            let b0f = read_f32(&e0["band00"]);
            let b1f = read_f32(&e1["band01"]);
            let mut dense_emb = vec![0.0_f32; emb * vocab];
            for (tok, &src) in gather.iter().enumerate() {
                let s = usize::try_from(src)?;
                let row = if s < 32 {
                    &b0f[s * emb..(s + 1) * emb]
                } else {
                    &b1f[(s - 32) * emb..(s - 31) * emb]
                };
                dense_emb[tok * emb..(tok + 1) * emb].copy_from_slice(row);
            }
            f32_tensors.insert(
                "token_embd.weight".to_owned(),
                trellis_test_f32_tensor("token_embd.weight", vec![emb, vocab], &dense_emb),
            );
        } else {
            add_coded_matrix(
                &mut trl_tensors,
                &mut trl_meta,
                &mut f32_tensors,
                "token_embd",
                "token_embd.weight",
                3,
                emb,
                vocab,
                &[0, 0, 1, 1, 16, 1, 0],
                true,
                13,
            )?;
        }

        let mut o0 = BTreeMap::new();
        let mut o1 = BTreeMap::new();
        add_coded_matrix(
            &mut trl_tensors,
            &mut trl_meta,
            &mut o0,
            "output.band00",
            "band00",
            4,
            emb,
            32,
            &[1, 16, 1, 1, 16, 1, 0],
            true,
            21,
        )?;
        add_coded_matrix(
            &mut trl_tensors,
            &mut trl_meta,
            &mut o1,
            "output.band01",
            "band01",
            5,
            emb,
            32,
            &[2, 1, 1, 2, 1, 1, 0],
            true,
            22,
        )?;
        let out_gather: Vec<i32> = (0..vocab)
            .map(|i| i32::try_from((i * 7 + 5) % vocab).unwrap_or(0))
            .collect();
        trl_tensors.insert(
            "output.vocab_gather".to_owned(),
            trellis_test_i32_tensor("output.vocab_gather", &out_gather),
        );
        let read_f32 = |t: &Tensor| -> Vec<f32> {
            t.data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let o0f = read_f32(&o0["band00"]);
        let o1f = read_f32(&o1["band01"]);
        let mut dense_out = vec![0.0_f32; emb * vocab];
        for (tok, &src) in out_gather.iter().enumerate() {
            let s = usize::try_from(src)?;
            let row = if s < 32 {
                &o0f[s * emb..(s + 1) * emb]
            } else {
                &o1f[(s - 32) * emb..(s - 31) * emb]
            };
            dense_out[tok * emb..(tok + 1) * emb].copy_from_slice(row);
        }
        f32_tensors.insert(
            "output.weight".to_owned(),
            trellis_test_f32_tensor("output.weight", vec![emb, vocab], &dense_out),
        );

        let norm_ones = vec![1.0_f32; emb];
        let out_norm = trellis_test_f32_tensor("output_norm.weight", vec![emb], &norm_ones);
        trl_tensors.insert(out_norm.name.clone(), out_norm.clone());
        f32_tensors.insert(out_norm.name.clone(), out_norm);

        for layer in 0..4_usize {
            let p = format!("blk.{layer}");
            for nname in ["attn_norm.weight", "post_attention_norm.weight"] {
                let full = format!("{p}.{nname}");
                let t = trellis_test_f32_tensor(&full, vec![emb], &norm_ones);
                trl_tensors.insert(full.clone(), t.clone());
                f32_tensors.insert(full, t);
            }
            let bits_ffn = 2 + (layer % 5);
            add_coded_matrix(
                &mut trl_tensors,
                &mut trl_meta,
                &mut f32_tensors,
                &format!("{p}.ffn_up"),
                &format!("{p}.ffn_up.weight"),
                bits_ffn,
                emb,
                ffn,
                &[1, 16, 1, 2, 1, 1, 0],
                true,
                100 + u64::try_from(layer)?,
            )?;
            add_coded_matrix(
                &mut trl_tensors,
                &mut trl_meta,
                &mut f32_tensors,
                &format!("{p}.ffn_gate"),
                &format!("{p}.ffn_gate.weight"),
                3,
                emb,
                ffn,
                &[2, 1, 1, 1, 16, 1, 0],
                false,
                200 + u64::try_from(layer)?,
            )?;
            add_coded_matrix(
                &mut trl_tensors,
                &mut trl_meta,
                &mut f32_tensors,
                &format!("{p}.ffn_down"),
                &format!("{p}.ffn_down.weight"),
                6,
                ffn,
                emb,
                &[0, 0, 1, 2, 1, 1, 0],
                true,
                300 + u64::try_from(layer)?,
            )?;

            if layer < 3 {
                add_coded_matrix(
                    &mut trl_tensors,
                    &mut trl_meta,
                    &mut f32_tensors,
                    &format!("{p}.attn_qkv"),
                    &format!("{p}.attn_qkv.weight"),
                    4,
                    emb,
                    conv_width,
                    &[1, 16, 1, 1, 16, 1, 0],
                    false,
                    400 + u64::try_from(layer)?,
                )?;
                add_coded_matrix(
                    &mut trl_tensors,
                    &mut trl_meta,
                    &mut f32_tensors,
                    &format!("{p}.attn_gate"),
                    &format!("{p}.attn_gate.weight"),
                    5,
                    emb,
                    ssm_inner,
                    &[0, 0, 1, 1, 16, 1, 0],
                    true,
                    500 + u64::try_from(layer)?,
                )?;
                add_coded_matrix(
                    &mut trl_tensors,
                    &mut trl_meta,
                    &mut f32_tensors,
                    &format!("{p}.ssm_out"),
                    &format!("{p}.ssm_out.weight"),
                    4,
                    ssm_inner,
                    emb,
                    &[2, 1, 1, 1, 16, 1, 0],
                    true,
                    600 + u64::try_from(layer)?,
                )?;
                let tiny = trellis_test_f32_tensor(
                    &format!("{p}.ssm_beta.weight"),
                    vec![emb, ssm_heads],
                    &vec![0.05; emb * ssm_heads],
                );
                let alpha_w = trellis_test_f32_tensor(
                    &format!("{p}.ssm_alpha.weight"),
                    vec![emb, ssm_heads],
                    &vec![-0.03; emb * ssm_heads],
                );
                let conv = trellis_test_f32_tensor(
                    &format!("{p}.ssm_conv1d.weight"),
                    vec![conv_kernel, conv_width],
                    &vec![0.125; conv_kernel * conv_width],
                );
                let dt = trellis_test_f32_tensor(
                    &format!("{p}.ssm_dt.bias"),
                    vec![ssm_heads],
                    &vec![0.0; ssm_heads],
                );
                let a_dec = trellis_test_f32_tensor(
                    &format!("{p}.ssm_a"),
                    vec![ssm_heads],
                    &vec![-0.5; ssm_heads],
                );
                let snorm = trellis_test_f32_tensor(
                    &format!("{p}.ssm_norm.weight"),
                    vec![ssm_head_dim],
                    &vec![1.0; ssm_head_dim],
                );
                for t in [tiny, alpha_w, conv, dt, a_dec, snorm] {
                    trl_tensors.insert(t.name.clone(), t.clone());
                    f32_tensors.insert(t.name.clone(), t);
                }
            } else {
                add_coded_matrix(
                    &mut trl_tensors,
                    &mut trl_meta,
                    &mut f32_tensors,
                    &format!("{p}.attn_q"),
                    &format!("{p}.attn_q.weight"),
                    5,
                    emb,
                    heads * head_dim * 2,
                    &[2, 1, 1, 1, 16, 1, 0],
                    true,
                    701,
                )?;
                add_coded_matrix(
                    &mut trl_tensors,
                    &mut trl_meta,
                    &mut f32_tensors,
                    &format!("{p}.attn_k"),
                    &format!("{p}.attn_k.weight"),
                    4,
                    emb,
                    kv_heads * head_dim,
                    &[1, 16, 1, 2, 1, 1, 0],
                    false,
                    702,
                )?;
                add_coded_matrix(
                    &mut trl_tensors,
                    &mut trl_meta,
                    &mut f32_tensors,
                    &format!("{p}.attn_v"),
                    &format!("{p}.attn_v.weight"),
                    3,
                    emb,
                    kv_heads * head_dim,
                    &[0, 0, 1, 0, 0, 1, 0],
                    true,
                    703,
                )?;
                add_coded_matrix(
                    &mut trl_tensors,
                    &mut trl_meta,
                    &mut f32_tensors,
                    &format!("{p}.attn_output"),
                    &format!("{p}.attn_output.weight"),
                    6,
                    heads * head_dim,
                    emb,
                    &[1, 16, 1, 2, 1, 1, 0],
                    true,
                    704,
                )?;
                let qn = trellis_test_f32_tensor(
                    &format!("{p}.attn_q_norm.weight"),
                    vec![head_dim],
                    &vec![1.0; head_dim],
                );
                let kn = trellis_test_f32_tensor(
                    &format!("{p}.attn_k_norm.weight"),
                    vec![head_dim],
                    &vec![1.0; head_dim],
                );
                for t in [qn, kn] {
                    trl_tensors.insert(t.name.clone(), t.clone());
                    f32_tensors.insert(t.name.clone(), t);
                }
            }
        }

        let trl_model = Model {
            identity: "synthetic-trellis-qwen35-model".to_owned(),
            metadata: trl_meta,
            tensors: trl_tensors,
        };
        let f32_model = Model {
            identity: "synthetic-trellis-qwen35-model".to_owned(),
            metadata: f32_meta,
            tensors: f32_tensors,
        };
        Ok((trl_model, f32_model))
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "End-to-end 4-layer trellis graph test covers decode, prefill, rollback, banded/unbanded heads, and stacked MultiRankAdapter."
    )]
    fn qwen35_four_layer_trellis_graph_matches_dequantized_f32_with_rotated4_prefill_and_daisyrose()
    -> Result<()> {
        use crate::Decoder as _;
        use crate::model::{
            Model,
            lora::{MultiRankAdapter, MultiRankPolicy},
        };
        use bonsai_gguf::{Metadata, MetadataArray, MetadataValue};

        let emb = 32_usize;
        let ffn = 64_usize;
        let head_dim = 256_usize;
        let heads = 1_usize;
        let vocab = 64_usize;

        for banded_embed in [false, true] {
            let (trl_model, f32_model) = build_four_layer_trellis_test_models(banded_embed)?;
            let mut lora_meta = Metadata::new();
            lora_meta.insert(
                "general.architecture".to_owned(),
                MetadataValue::from("qwen35"),
            );
            lora_meta.insert("general.type".to_owned(), MetadataValue::from("adapter"));
            lora_meta.insert("adapter.type".to_owned(), MetadataValue::from("lora"));
            lora_meta.insert(
                "adapter.lora.alpha".to_owned(),
                MetadataValue::from(16.0_f32),
            );
            let mut lora_tensors = BTreeMap::new();
            let a_ffn = trellis_test_f32_tensor(
                "blk.0.ffn_down.weight.lora_a",
                vec![ffn, 4],
                &vec![0.02_f32; ffn * 4],
            );
            let b_ffn = trellis_test_f32_tensor(
                "blk.0.ffn_down.weight.lora_b",
                vec![4, emb],
                &vec![0.03_f32; 4 * emb],
            );
            let a_q = trellis_test_f32_tensor(
                "blk.3.attn_q.weight.lora_a",
                vec![emb, 4],
                &vec![-0.015_f32; emb * 4],
            );
            let b_q = trellis_test_f32_tensor(
                "blk.3.attn_q.weight.lora_b",
                vec![4, heads * head_dim * 2],
                &vec![0.025_f32; 4 * heads * head_dim * 2],
            );
            for t in [a_ffn, b_ffn, a_q, b_q] {
                lora_tensors.insert(t.name.clone(), t);
            }
            let mr_trl = MultiRankAdapter::from_model(
                &trl_model,
                &Model {
                    identity: "synthetic-daisyrose-mr".to_owned(),
                    metadata: lora_meta.clone(),
                    tensors: lora_tensors.clone(),
                },
                MultiRankPolicy::NpuFriendly,
            )?;
            let mr_f32 = MultiRankAdapter::from_model(
                &f32_model,
                &Model {
                    identity: "synthetic-daisyrose-mr".to_owned(),
                    metadata: lora_meta,
                    tensors: lora_tensors,
                },
                MultiRankPolicy::NpuFriendly,
            )?;

            let mut trl_dec = super::Qwen35::with_adapters_and_kv(
                trl_model,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                Some((mr_trl, 1.0)),
                super::KvCachePolicy::Rotated4,
            )?;
            let mut f32_dec = super::Qwen35::with_adapters_and_kv(
                f32_model,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                Some((mr_f32, 1.0)),
                super::KvCachePolicy::Rotated4,
            )?;

            assert!(
                trl_dec
                    .identity()
                    .contains(":trellis-v1:multi-rank-lora-v1:")
            );
            trl_dec.reset_with_adapter_scales(Some(0.5))?;
            assert!(
                trl_dec
                    .identity()
                    .contains(":trellis-v1:multi-rank-lora-v1:")
            );
            trl_dec.reset_with_adapter_scales(Some(1.0))?;

            for tok in [3_u32, 17, 45] {
                let got = crate::Decoder::evaluate(&mut trl_dec, tok)?;
                let exp = crate::Decoder::evaluate(&mut f32_dec, tok)?;
                assert_eq!(got.len(), vocab);
                assert_eq!(exp.len(), vocab);
                for (i, (&g, &e)) in got.iter().zip(&exp).enumerate() {
                    assert!(
                        (g - e).abs() <= 1e-3,
                        "banded_embed={banded_embed} tok={tok} logit={i}: got={g} vs exp={e}"
                    );
                }
            }

            // Checkpoint & rollback invariance
            let cp = trl_dec.checkpoint()?;
            let step_a = crate::Decoder::evaluate(&mut trl_dec, 9)?;
            trl_dec.restore(&cp)?;
            let step_b = crate::Decoder::evaluate(&mut trl_dec, 9)?;
            assert_eq!(step_a, step_b);

            // Tiled prefill state + logits vs sequential decode
            let (trl_model2, _) = build_four_layer_trellis_test_models(banded_embed)?;
            let (trl_model3, _) = build_four_layer_trellis_test_models(banded_embed)?;
            let mut seq_dec = super::Qwen35::with_adapters_and_kv(
                trl_model2,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                None,
                super::KvCachePolicy::Rotated4,
            )?;
            let scratch = seq_dec.tiled_prefill_scratch_bytes(8)?;
            let tiled_dec = super::Qwen35::with_adapters_and_kv(
                trl_model3,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                None,
                super::KvCachePolicy::Rotated4,
            )?
            .with_tiled_prefill(8, scratch)?;
            let vscratch = tiled_dec.tiled_verification_scratch_bytes()?;
            let mut tiled_dec = tiled_dec.with_tiled_verification(vscratch)?;
            let prompt = [1_u32, 5, 19, 31, 42, 60];
            let mut seq_logits = Vec::new();
            for &tok in &prompt[..prompt.len() - 1] {
                crate::Decoder::ingest(&mut seq_dec, tok)?;
            }
            seq_dec.evaluate_into(prompt[prompt.len() - 1], &mut seq_logits)?;
            let mut tiled_logits = vec![Vec::new(); prompt.len()];
            tiled_dec.evaluate_verification_block(&prompt, &mut tiled_logits, &|| Ok(()))?;
            assert_eq!(seq_logits.len(), vocab);
            assert_eq!(tiled_logits[prompt.len() - 1].len(), vocab);
            for (i, (&t, &s)) in tiled_logits[prompt.len() - 1]
                .iter()
                .zip(&seq_logits)
                .enumerate()
            {
                assert!(
                    (t - s).abs() <= 1e-3,
                    "tiled vs seq banded_embed={banded_embed} logit={i}: {t} vs {s}"
                );
            }
        }

        // Negative checks: wrong trellis.version, orphan side tensor, extra band
        let (mut bad_ver, _) = build_four_layer_trellis_test_models(false)?;
        bad_ver
            .metadata
            .insert("trellis.version".to_owned(), MetadataValue::from(2_u32));
        assert!(super::Qwen35::new(bad_ver, 32).is_err());

        let (mut bad_orphan, _) = build_four_layer_trellis_test_models(false)?;
        bad_orphan.tensors.insert(
            "rogue.trellis_s16".to_owned(),
            trellis_test_f16_tensor("rogue.trellis_s16", 2),
        );
        assert!(super::Qwen35::new(bad_orphan, 32).is_err());

        let (mut extra_band, _) = build_four_layer_trellis_test_models(false)?;
        extra_band.tensors.insert(
            "output.band99.weight".to_owned(),
            Tensor {
                name: "output.band99.weight".to_owned(),
                dimensions: vec![emb, 16],
                kind: 45,
                data: crate::model::TensorBytes::Shared(Arc::from(trellis_test_prng_bytes(
                    (emb / 16) * 64,
                    999,
                ))),
            },
        );
        extra_band.tensors.insert(
            "output.band99.trellis_s16".to_owned(),
            trellis_test_f16_tensor("output.band99.trellis_s16", emb / 16),
        );
        extra_band.tensors.insert(
            "output.band99.trellis_pre".to_owned(),
            trellis_test_f32_tensor("output.band99.trellis_pre", vec![emb], &vec![1.0; emb]),
        );
        extra_band.tensors.insert(
            "output.band99.trellis_post".to_owned(),
            trellis_test_f32_tensor("output.band99.trellis_post", vec![16], &[1.0; 16]),
        );
        extra_band.metadata.insert(
            "trellis.desc.output.band99".to_owned(),
            MetadataValue::Array(MetadataArray::I32(vec![0, 0, 1, 0, 0, 1, 0])),
        );
        assert!(super::Qwen35::new(extra_band, 32).is_err());

        Ok(())
    }

    fn build_trellis_heterogeneous_multi_rank_model() -> super::Model {
        use bonsai_gguf::{Metadata, MetadataValue};

        let emb = 32_usize;
        let ffn = 64_usize;
        let head_dim = 256_usize;
        let conv_width = 64_usize;
        let mut lora_meta = Metadata::new();
        lora_meta.insert(
            "general.architecture".to_owned(),
            MetadataValue::from("qwen35"),
        );
        lora_meta.insert("general.type".to_owned(), MetadataValue::from("adapter"));
        lora_meta.insert("adapter.type".to_owned(), MetadataValue::from("lora"));
        lora_meta.insert(
            "adapter.lora.alpha".to_owned(),
            MetadataValue::from(12.0_f32),
        );

        let mut lora_tensors = BTreeMap::new();
        // Sparse heterogeneous ranks: blk.0 rank 2, blk.1 omitted, blk.2 rank 3, blk.3 rank 4.
        let specs = [
            ("blk.0.ffn_down.weight", ffn, emb, 2_usize, 0.025_f32),
            ("blk.2.attn_qkv.weight", emb, conv_width, 3, -0.02),
            ("blk.3.ffn_down.weight", ffn, emb, 4, 0.03),
            ("blk.3.attn_q.weight", emb, head_dim * 2, 4, -0.015),
            ("blk.3.attn_k.weight", emb, head_dim, 4, 0.02),
            ("blk.3.attn_v.weight", emb, head_dim, 4, -0.025),
            ("blk.3.attn_output.weight", head_dim, emb, 4, 0.035),
        ];
        for (idx, (target, in_f, out_f, rank, mag)) in specs.into_iter().enumerate() {
            let a_vals: Vec<f32> = (0..in_f * rank)
                .map(|i| if (i + idx) % 2 == 0 { mag } else { -mag * 0.5 })
                .collect();
            let b_vals: Vec<f32> = (0..rank * out_f)
                .map(|i| if (i + idx) % 3 == 0 { mag * 1.2 } else { -mag })
                .collect();
            lora_tensors.insert(
                format!("{target}.lora_a"),
                trellis_test_f32_tensor(&format!("{target}.lora_a"), vec![in_f, rank], &a_vals),
            );
            lora_tensors.insert(
                format!("{target}.lora_b"),
                trellis_test_f32_tensor(&format!("{target}.lora_b"), vec![rank, out_f], &b_vals),
            );
        }
        super::Model {
            identity: "synthetic-trellis-heterogeneous-mr".to_owned(),
            metadata: lora_meta,
            tensors: lora_tensors,
        }
    }

    fn verify_trellis_heterogeneous_folded_rsq4kvf(
        banded_embed: bool,
        mr_trl: crate::model::lora::MultiRankAdapter,
        vocab: usize,
    ) -> Result<()> {
        let (trl_seq_m, _) = build_four_layer_trellis_test_models(banded_embed)?;
        let (trl_fold_m, _) = build_four_layer_trellis_test_models(banded_embed)?;
        let mut seq_dec = super::Qwen35::with_adapters_and_kv(
            trl_seq_m,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            Some((mr_trl.clone(), 1.0)),
            super::KvCachePolicy::Rotated4FittedKv,
        )?;
        let scratch = seq_dec.tiled_prefill_scratch_bytes(8)?;
        let fold_base = super::Qwen35::with_adapters_and_kv(
            trl_fold_m,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            Some((mr_trl, 1.0)),
            super::KvCachePolicy::Rotated4FittedKv,
        )?
        .with_tiled_prefill(8, scratch)?;
        let vscratch = fold_base.tiled_verification_scratch_bytes()?;
        let mut fold_dec = fold_base.with_tiled_verification(vscratch)?;

        let mut rows = Vec::new();
        fold_dec.evaluate_verification_block_folded(&[], &[1, 5, 19], &mut rows, &|| Ok(()))?;
        let s1 = crate::Decoder::evaluate(&mut seq_dec, 1)?;
        let s5 = crate::Decoder::evaluate(&mut seq_dec, 5)?;
        for (i, (&g, &s)) in rows[0].iter().zip(&s1).enumerate() {
            assert!(
                (g - s).abs() <= 1e-3,
                "folded r1 tok1 banded={banded_embed} logit={i}: {g} vs {s}"
            );
        }
        for (i, (&g, &s)) in rows[1].iter().zip(&s5).enumerate() {
            assert!(
                (g - s).abs() <= 1e-3,
                "folded r1 tok5 banded={banded_embed} logit={i}: {g} vs {s}"
            );
        }
        fold_dec.commit_folded_verification(2)?;
        fold_dec.evaluate_verification_block_folded(&[1, 5], &[31, 42], &mut rows, &|| Ok(()))?;
        let s31 = crate::Decoder::evaluate(&mut seq_dec, 31)?;
        let s42 = crate::Decoder::evaluate(&mut seq_dec, 42)?;
        assert_eq!(rows[1].len(), vocab);
        for (i, (&g, &s)) in rows[0].iter().zip(&s31).enumerate() {
            assert!(
                (g - s).abs() <= 1e-3,
                "folded r2 tok31 banded={banded_embed} logit={i}: {g} vs {s}"
            );
        }
        for (i, (&g, &s)) in rows[1].iter().zip(&s42).enumerate() {
            assert!(
                (g - s).abs() <= 1e-3,
                "folded r2 tok42 banded={banded_embed} logit={i}: {g} vs {s}"
            );
        }
        fold_dec.commit_folded_verification(2)?;
        fold_dec.flush_folded_verification(&|| Ok(()))?;
        let tail_seq = crate::Decoder::evaluate(&mut seq_dec, 60)?;
        let tail_fold = crate::Decoder::evaluate(&mut fold_dec, 60)?;
        for (i, (&g, &s)) in tail_fold.iter().zip(&tail_seq).enumerate() {
            assert!(
                (g - s).abs() <= 1e-3,
                "post-flush tail banded={banded_embed} logit={i}: {g} vs {s}"
            );
        }
        Ok(())
    }

    #[test]
    fn qwen35_four_layer_trellis_heterogeneous_multi_rank_and_rsq4kvf_parity() -> Result<()> {
        use crate::model::lora::{MultiRankAdapter, MultiRankPolicy};

        let vocab = 64_usize;
        let raw_mr = build_trellis_heterogeneous_multi_rank_model();

        for banded_embed in [false, true] {
            let (trl_model, f32_model) = build_four_layer_trellis_test_models(banded_embed)?;
            let mr_trl =
                MultiRankAdapter::from_model(&trl_model, &raw_mr, MultiRankPolicy::NpuFriendly)?;
            let mr_f32 =
                MultiRankAdapter::from_model(&f32_model, &raw_mr, MultiRankPolicy::NpuFriendly)?;
            assert_eq!(mr_trl.max_rank(), 4);
            assert!(!mr_trl.has_target("blk.1.ffn_down.weight"));

            let (trl_unadapted_model, _) = build_four_layer_trellis_test_models(banded_embed)?;
            let mut trl_unadapted = super::Qwen35::with_adapters_and_kv(
                trl_unadapted_model,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                None,
                super::KvCachePolicy::Rotated4FittedKv,
            )?;
            let mut trl_dec = super::Qwen35::with_adapters_and_kv(
                trl_model,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                Some((mr_trl.clone(), 0.0)),
                super::KvCachePolicy::Rotated4FittedKv,
            )?;
            let mut f32_dec = super::Qwen35::with_adapters_and_kv(
                f32_model,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                Some((mr_f32, 1.0)),
                super::KvCachePolicy::Rotated4FittedKv,
            )?;

            // Scale 0.0 matches unadapted trellis + rsq4kvf bit-for-bit.
            let trl_zero = crate::Decoder::evaluate(&mut trl_dec, 3)?;
            let trl_base = crate::Decoder::evaluate(&mut trl_unadapted, 3)?;
            assert_eq!(
                trl_zero
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                trl_base
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            );

            // Scale 1.0 matches dequantized F32 reference + rsq4kvf across multiple tokens.
            trl_dec.reset_with_adapter_scales(Some(1.0))?;
            for tok in [3_u32, 17, 45] {
                let got = crate::Decoder::evaluate(&mut trl_dec, tok)?;
                let exp = crate::Decoder::evaluate(&mut f32_dec, tok)?;
                if tok == 3 {
                    assert_ne!(
                        got.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                        trl_zero
                            .iter()
                            .copied()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>()
                    );
                }
                for (i, (&g, &e)) in got.iter().zip(&exp).enumerate() {
                    assert!(
                        (g - e).abs() <= 1e-3,
                        "rsq4kvf banded_embed={banded_embed} tok={tok} logit={i}: {g} vs {e}"
                    );
                }
            }

            verify_trellis_heterogeneous_folded_rsq4kvf(banded_embed, mr_trl, vocab)?;
        }
        Ok(())
    }

    #[test]
    fn hadamard_metadata_skips_only_deliberately_unloaded_mtp_tensors() -> Result<()> {
        use crate::model::{Model, Tensor, TensorBytes};
        use bonsai_gguf::{Metadata, MetadataArray, MetadataValue};

        let geometry = Geometry {
            embedding: 32,
            feed_forward: 64,
            heads: 1,
            kv_heads: 1,
            head: 256,
            rope: 64,
            rope_sections: [16, 16, 0, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head: 16,
            ssm_keys: 1,
            ssm_values: 2,
            convolution: 4,
        };
        let make_weight = |name: &str, cols: usize, rows: usize| -> (String, Tensor) {
            let bytes = vec![0_u8; cols * rows * size_of::<f32>()];
            (
                name.to_owned(),
                Tensor {
                    name: name.to_owned(),
                    dimensions: vec![cols, rows],
                    kind: 0,
                    data: TensorBytes::Shared(Arc::from(bytes)),
                },
            )
        };
        let base_metadata = |weight_names: Vec<String>| -> Metadata {
            [
                ("prism.hadamard.version", MetadataValue::U64(1)),
                ("prism.hadamard.block_size", MetadataValue::U64(16)),
                (
                    "prism.hadamard.transform",
                    MetadataValue::String("normalized-sylvester-walsh-hadamard".to_owned()),
                ),
                (
                    "prism.hadamard.axis",
                    MetadataValue::String("input-last-dimension".to_owned()),
                ),
                (
                    "prism.hadamard.sign_mode",
                    MetadataValue::String("identity".to_owned()),
                ),
                (
                    "prism.hadamard.weight_names",
                    MetadataValue::Array(MetadataArray::String(weight_names)),
                ),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect()
        };

        let mut tensors = BTreeMap::new();
        let (name0, t0) = make_weight("blk.0.ffn_gate.weight", 32, 64);
        tensors.insert(name0, t0);

        // Unloaded MTP block 1 (layer_count = 1, block_count = 2) is skipped cleanly.
        let model_ok = Model {
            identity: "hadamard-mtp-skip-ok".to_owned(),
            metadata: base_metadata(vec![
                "blk.0.ffn_gate.weight".to_owned(),
                "blk.1.nextn.draft_head.weight".to_owned(),
                "blk.1.ffn_gate.weight".to_owned(),
            ]),
            tensors: tensors.clone(),
        };
        let transforms = Transforms::read(&model_ok, &geometry, 1, 2)?;
        assert_eq!(transforms.weights.len(), 1);
        assert!(transforms.weights.contains("blk.0.ffn_gate.weight"));

        // With MTP enabled/absent (layer_count == block_count == 2), missing blk.1 weight fails.
        assert!(Transforms::read(&model_ok, &geometry, 2, 2).is_err());

        // Missing active-layer weight still fails.
        let model_missing_active = Model {
            identity: "hadamard-missing-active".to_owned(),
            metadata: base_metadata(vec![
                "blk.0.ffn_gate.weight".to_owned(),
                "blk.0.ffn_up.weight".to_owned(),
            ]),
            tensors: tensors.clone(),
        };
        assert!(Transforms::read(&model_missing_active, &geometry, 1, 2).is_err());

        // Out-of-range block index fails even when MTP block exists.
        let model_oob = Model {
            identity: "hadamard-oob".to_owned(),
            metadata: base_metadata(vec![
                "blk.0.ffn_gate.weight".to_owned(),
                "blk.2.nextn.draft_head.weight".to_owned(),
            ]),
            tensors: tensors.clone(),
        };
        assert!(Transforms::read(&model_oob, &geometry, 1, 2).is_err());

        // Duplicate skipped MTP entry still fails.
        let model_dup = Model {
            identity: "hadamard-dup-mtp".to_owned(),
            metadata: base_metadata(vec![
                "blk.0.ffn_gate.weight".to_owned(),
                "blk.1.nextn.draft_head.weight".to_owned(),
                "blk.1.nextn.draft_head.weight".to_owned(),
            ]),
            tensors,
        };
        assert!(Transforms::read(&model_dup, &geometry, 1, 2).is_err());
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Comprehensive parity sweep across zero/vanilla/norm-preserving/mid-band decode, tiled prefill, folded verification, alignment trace, and stacked DaisyRose."
    )]
    fn qwen35_residual_projection_decode_prefill_folded_trellis_and_daisyrose_parity() -> Result<()>
    {
        use crate::model::lora::{
            MultiRankAdapter, MultiRankPolicy, ResidualProjection, ResidualProjectionConfig,
            ResidualProjectionSites,
        };

        let emb = 32_usize;
        let vocab = 64_usize;
        let raw_vec: Vec<f32> = (0..emb)
            .map(|idx| if idx % 3 == 0 { 1.0 } else { -0.5 })
            .collect();
        let norm = raw_vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        let unit_bytes: Vec<u8> = raw_vec
            .iter()
            .flat_map(|&v| (v / norm).to_le_bytes())
            .collect();
        let residual_dir = ResidualProjection::from_bytes(&unit_bytes, emb)?;

        let raw_mr = build_trellis_heterogeneous_multi_rank_model();

        for banded_embed in [false, true] {
            let (m_base, _) = build_four_layer_trellis_test_models(banded_embed)?;
            let (m_rp, _) = build_four_layer_trellis_test_models(banded_embed)?;
            let (m_tiled, _) = build_four_layer_trellis_test_models(banded_embed)?;
            let (m_fold, _) = build_four_layer_trellis_test_models(banded_embed)?;
            let (m_stacked_seq, _) = build_four_layer_trellis_test_models(banded_embed)?;
            let (m_stacked_tiled, _) = build_four_layer_trellis_test_models(banded_embed)?;

            let mr = MultiRankAdapter::from_model(
                &m_stacked_seq,
                &raw_mr,
                MultiRankPolicy::NpuFriendly,
            )?;

            let mut base_dec = super::Qwen35::with_adapters_and_kv(
                m_base,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                None,
                super::KvCachePolicy::Rotated4,
            )?;
            let mut rp_dec = super::Qwen35::with_adapters_and_kv(
                m_rp,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                None,
                super::KvCachePolicy::Rotated4,
            )?
            .with_residual_projection(residual_dir.clone(), ResidualProjectionConfig::disabled())?;

            // 1. alpha = 0.0 matches unadapted model bit-for-bit on sequential decode and tiled verify.
            let base_logits = crate::Decoder::evaluate(&mut base_dec, 5)?;
            let rp_zero_logits = crate::Decoder::evaluate(&mut rp_dec, 5)?;
            assert_eq!(
                base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                rp_zero_logits
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );

            // 2. Compare sequential decode vs tiled verification & folded verification for:
            //    vanilla alpha=1.0, norm-preserving alpha=1.0, and mid-band layer 1..=2.
            let configs = [
                ResidualProjectionConfig {
                    alpha: 1.0,
                    norm_preserving: false,
                    layer_min: None,
                    layer_max: None,
                    sites: ResidualProjectionSites::ALL,
                    threshold: None,
                },
                ResidualProjectionConfig {
                    alpha: 1.0,
                    norm_preserving: true,
                    layer_min: None,
                    layer_max: None,
                    sites: ResidualProjectionSites::ALL,
                    threshold: None,
                },
                ResidualProjectionConfig {
                    alpha: 1.0,
                    norm_preserving: true,
                    layer_min: Some(1),
                    layer_max: Some(2),
                    sites: ResidualProjectionSites::ALL,
                    threshold: None,
                },
            ];

            let mut tiled_base = super::Qwen35::with_adapters_and_kv(
                m_tiled,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                None,
                super::KvCachePolicy::Rotated4,
            )?
            .with_residual_projection(residual_dir.clone(), ResidualProjectionConfig::disabled())?;
            let scratch = tiled_base.tiled_prefill_scratch_bytes(8)?;
            tiled_base = tiled_base.with_tiled_prefill(8, scratch)?;
            let vscratch = tiled_base.tiled_verification_scratch_bytes()?;
            let mut tiled_dec = tiled_base.with_tiled_verification(vscratch)?;

            let mut fold_base = super::Qwen35::with_adapters_and_kv(
                m_fold,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                None,
                super::KvCachePolicy::Rotated4,
            )?
            .with_residual_projection(residual_dir.clone(), ResidualProjectionConfig::disabled())?;
            let fscratch = fold_base.tiled_prefill_scratch_bytes(8)?;
            fold_base = fold_base.with_tiled_prefill(8, fscratch)?;
            let fold_verify_scratch = fold_base.tiled_verification_scratch_bytes()?;
            let mut fold_dec = fold_base.with_tiled_verification(fold_verify_scratch)?;

            let prompt = [1_u32, 5, 19, 31, 42];
            for cfg in configs {
                rp_dec.reset_with_residual_projection(cfg)?;
                tiled_dec.reset_with_residual_projection(cfg)?;
                fold_dec.reset_with_residual_projection(cfg)?;

                let mut seq_all = Vec::with_capacity(prompt.len());
                for &tok in &prompt {
                    seq_all.push(crate::Decoder::evaluate(&mut rp_dec, tok)?);
                }

                let mut tiled_rows = vec![Vec::new(); prompt.len()];
                tiled_dec.evaluate_verification_block(&prompt, &mut tiled_rows, &|| Ok(()))?;

                let mut fold_rows = Vec::new();
                fold_dec.evaluate_verification_block_folded(
                    &[],
                    &prompt[..3],
                    &mut fold_rows,
                    &|| Ok(()),
                )?;
                fold_dec.commit_folded_verification(3)?;
                fold_dec.flush_folded_verification(&|| Ok(()))?;
                let fold_tail = crate::Decoder::evaluate(&mut fold_dec, prompt[3])?;

                assert_eq!(seq_all[4].len(), vocab);
                for (tok_idx, (seq_row, tiled_row)) in
                    seq_all.iter().zip(tiled_rows.iter()).enumerate()
                {
                    for (i, (&s, &t)) in seq_row.iter().zip(tiled_row.iter()).enumerate() {
                        assert!(
                            (s - t).abs() <= 1e-3,
                            "banded={banded_embed} tok_idx={tok_idx} logit={i}: seq={s} vs tiled={t}"
                        );
                    }
                }
                for (i, (&s, &f)) in seq_all[3].iter().zip(fold_tail.iter()).enumerate() {
                    assert!(
                        (s - f).abs() <= 1e-3,
                        "banded={banded_embed} folded tail logit={i}: seq={s} vs fold={f}"
                    );
                }
            }

            // 3. Checkpoint isolation & stacked MultiRankAdapter + ResidualProjection parity.
            rp_dec.reset_with_residual_projection(configs[0])?;
            let cp_cfg0 = crate::Decoder::checkpoint(&rp_dec)?;
            rp_dec.reset_with_residual_projection(configs[1])?;
            assert!(crate::Decoder::restore(&mut rp_dec, &cp_cfg0).is_err());

            let stacked_cfg = configs[1];
            let mut stacked_seq = super::Qwen35::with_adapters_and_kv(
                m_stacked_seq,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                Some((mr.clone(), 1.0)),
                super::KvCachePolicy::Rotated4,
            )?
            .with_residual_projection(residual_dir.clone(), stacked_cfg)?;
            let mut stacked_tiled = super::Qwen35::with_adapters_and_kv(
                m_stacked_tiled,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                Some((mr, 1.0)),
                super::KvCachePolicy::Rotated4,
            )?
            .with_residual_projection(residual_dir.clone(), stacked_cfg)?;
            let stacked_scratch = stacked_tiled.tiled_prefill_scratch_bytes(8)?;
            stacked_tiled = stacked_tiled.with_tiled_prefill(8, stacked_scratch)?;
            let svscratch = stacked_tiled.tiled_verification_scratch_bytes()?;
            let mut stacked_tiled = stacked_tiled.with_tiled_verification(svscratch)?;

            for &tok in &prompt[..prompt.len() - 1] {
                crate::Decoder::ingest(&mut stacked_seq, tok)?;
            }
            let seq_last = crate::Decoder::evaluate(&mut stacked_seq, prompt[prompt.len() - 1])?;
            let mut tiled_last = vec![Vec::new(); prompt.len()];
            stacked_tiled.evaluate_verification_block(&prompt, &mut tiled_last, &|| Ok(()))?;
            for (i, (&s, &t)) in seq_last
                .iter()
                .zip(tiled_last[prompt.len() - 1].iter())
                .enumerate()
            {
                assert!(
                    (s - t).abs() <= 1e-3,
                    "stacked MR+RP banded={banded_embed} logit={i}: seq={s} vs tiled={t}"
                );
            }

            // 4. Alignment probe records embedding and all 4 layer alignments cleanly.
            crate::Decoder::reset(&mut stacked_seq)?;
            let mut probe_logits = Vec::new();
            let trace = stacked_seq.evaluate_with_residual_alignment(
                7,
                &residual_dir,
                Some(&mut probe_logits),
            )?;
            assert_eq!(trace.layers.len(), 4);
            assert!(trace.embedding.is_finite());
            assert!(trace.layers.iter().all(|v| v.is_finite() && *v <= 1.0001));
            assert!(
                trace.layers[3] < 1e-4,
                "final projected residual should be ~orthogonal"
            );
        }
        Ok(())
    }

    #[test]
    fn qwen35_residual_projection_threshold_identity_and_bypass() -> Result<()> {
        use crate::model::lora::{
            ResidualProjection, ResidualProjectionConfig, ResidualProjectionSites,
        };

        let emb = 32_usize;
        let mut dir = vec![0.0_f32; emb];
        dir[0] = 1.0;
        let dir_bytes: Vec<u8> = dir.iter().flat_map(|v| v.to_le_bytes()).collect();
        let residual_dir = ResidualProjection::from_bytes(&dir_bytes, emb)?;

        let (m_base, _) = build_four_layer_trellis_test_models(false)?;
        let (m_none, _) = build_four_layer_trellis_test_models(false)?;
        let (m_tau_high, _) = build_four_layer_trellis_test_models(false)?;
        let (m_tau_zero, _) = build_four_layer_trellis_test_models(false)?;

        let base_cfg = ResidualProjectionConfig {
            alpha: 1.0,
            norm_preserving: false,
            layer_min: None,
            layer_max: None,
            sites: ResidualProjectionSites::ALL,
            threshold: None,
        };
        let high_tau_cfg = ResidualProjectionConfig {
            threshold: Some(1000.0),
            ..base_cfg
        };
        let zero_tau_cfg = ResidualProjectionConfig {
            threshold: Some(0.0),
            ..base_cfg
        };

        let mut base_dec = super::Qwen35::with_adapters_and_kv(
            m_base,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?;
        let mut none_dec = super::Qwen35::with_adapters_and_kv(
            m_none,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(residual_dir.clone(), base_cfg)?;
        let mut high_dec = super::Qwen35::with_adapters_and_kv(
            m_tau_high,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(residual_dir.clone(), high_tau_cfg)?;
        let mut zero_dec = super::Qwen35::with_adapters_and_kv(
            m_tau_zero,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(residual_dir, zero_tau_cfg)?;

        // threshold: None preserves exact :residual-proj-v1: identity without :tau:
        assert!(none_dec.identity.contains(":residual-proj-v1:"));
        assert!(!none_dec.identity.contains(":tau:"));
        assert!(high_dec.identity.contains(":tau:"));
        assert_ne!(none_dec.identity, zero_dec.identity);

        // Checkpoint isolation between threshold=None and threshold=Some(0.0)
        let cp_none = crate::Decoder::checkpoint(&none_dec)?;
        assert!(crate::Decoder::restore(&mut zero_dec, &cp_none).is_err());

        // Very high threshold (1000.0) keeps hidden states below tau -> bit-exact match with base model
        let base_logits = crate::Decoder::evaluate(&mut base_dec, 5)?;
        let high_logits = crate::Decoder::evaluate(&mut high_dec, 5)?;
        assert_eq!(
            base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            high_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let _none_logits = crate::Decoder::evaluate(&mut none_dec, 5)?;
        Ok(())
    }

    #[test]
    fn qwen35_residual_projection_v2_bundle_decode_prefill_and_rollback_parity() -> Result<()> {
        use crate::model::lora::{
            ResidualProjection, ResidualProjectionConfig, ResidualProjectionSites,
            ResidualSteeringBundle, ResidualSteeringEntry,
        };

        let emb = 32_usize;
        let mut d0 = vec![0.0_f32; emb];
        d0[0] = 1.0;
        let mut d1 = vec![0.0_f32; emb];
        d1[1] = 1.0;
        let mut gate = vec![0.0_f32; emb];
        gate[2] = 1.0;
        let sites = ResidualProjectionSites {
            token_embd: false,
            attn_output: true,
            ssm_out: false,
            ffn_down: true,
        };
        let e1 = ResidualSteeringEntry::new(
            1,
            sites,
            true,
            vec![1.0, 0.5],
            vec![0.0, 0.0],
            vec![d0.clone(), d1],
            Some((-100.0, gate)),
        )?;
        let e3 = ResidualSteeringEntry::new(3, sites, false, vec![1.0], vec![0.0], vec![d0], None)?;
        let bundle = ResidualSteeringBundle::from_entries(emb, 4, true, 0, vec![e1, e3])?;
        let v2_proj = ResidualProjection::from_bytes_auto(&bundle.to_bytes()?, emb, 4)?;
        assert!(v2_proj.is_bundle_v2());

        let (m_seq, _) = build_four_layer_trellis_test_models(false)?;
        let (m_tiled, _) = build_four_layer_trellis_test_models(false)?;
        let cfg = ResidualProjectionConfig {
            alpha: 1.0,
            norm_preserving: true,
            ..ResidualProjectionConfig::disabled()
        };
        let mut seq_dec = super::Qwen35::with_adapters_and_kv(
            m_seq,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(v2_proj.clone(), cfg)?;
        assert!(seq_dec.residual_projection_is_v2());
        assert!(seq_dec.identity.contains(":residual-proj-v2:"));
        let bad_tau = ResidualProjectionConfig {
            threshold: Some(0.5),
            ..cfg
        };
        assert!(seq_dec.reset_with_residual_projection(bad_tau).is_err());

        let mut tiled_base = super::Qwen35::with_adapters_and_kv(
            m_tiled,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(v2_proj, cfg)?;
        let scratch = tiled_base.tiled_prefill_scratch_bytes(8)?;
        tiled_base = tiled_base.with_tiled_prefill(8, scratch)?;
        let vscratch = tiled_base.tiled_verification_scratch_bytes()?;
        let mut tiled_dec = tiled_base.with_tiled_verification(vscratch)?;

        let prompt = [1_u32, 5, 19, 31];
        let mut seq_all = Vec::with_capacity(prompt.len());
        for &tok in &prompt {
            seq_all.push(crate::Decoder::evaluate(&mut seq_dec, tok)?);
        }
        let mut tiled_rows = vec![Vec::new(); prompt.len()];
        tiled_dec.evaluate_verification_block(&prompt, &mut tiled_rows, &|| Ok(()))?;
        for (tok_idx, (seq_row, tiled_row)) in seq_all.iter().zip(tiled_rows.iter()).enumerate() {
            for (i, (&s, &t)) in seq_row.iter().zip(tiled_row.iter()).enumerate() {
                assert!(
                    (s - t).abs() <= 1e-3,
                    "v2 bundle tok_idx={tok_idx} logit={i}: seq={s} vs tiled={t}"
                );
            }
        }

        let cp = crate::Decoder::checkpoint(&seq_dec)?;
        let after = crate::Decoder::evaluate(&mut seq_dec, 9)?;
        crate::Decoder::restore(&mut seq_dec, &cp)?;
        let resumed = crate::Decoder::evaluate(&mut seq_dec, 9)?;
        assert_eq!(
            after.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            resumed.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies adaptive withdrawal across prefill, decode steps, tiled verification, and checkpoint rollback."
    )]
    fn qwen35_residual_projection_v2_adaptive_withdrawal_and_rollback() -> Result<()> {
        use crate::model::lora::{
            ResidualProjection, ResidualProjectionConfig, ResidualProjectionSites,
            ResidualSteeringBundle, ResidualSteeringEntry,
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

        let withdraw_proj = make_proj(2)?;
        let always_proj = make_proj(0)?;
        let cfg = ResidualProjectionConfig {
            alpha: 1.0,
            norm_preserving: false,
            ..ResidualProjectionConfig::disabled()
        };

        let (m_base, _) = build_four_layer_trellis_test_models(false)?;
        let (m_withdraw, _) = build_four_layer_trellis_test_models(false)?;
        let (m_always, _) = build_four_layer_trellis_test_models(false)?;
        let (m_tiled, _) = build_four_layer_trellis_test_models(false)?;

        let mut base_dec = super::Qwen35::with_adapters_and_kv(
            m_base,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?;
        let mut withdraw_dec = super::Qwen35::with_adapters_and_kv(
            m_withdraw,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(withdraw_proj.clone(), cfg)?;
        let mut always_dec = super::Qwen35::with_adapters_and_kv(
            m_always,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(always_proj, cfg)?;
        let mut tiled_base = super::Qwen35::with_adapters_and_kv(
            m_tiled,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(withdraw_proj, cfg)?;
        let scratch = tiled_base.tiled_prefill_scratch_bytes(8)?;
        tiled_base = tiled_base.with_tiled_prefill(8, scratch)?;
        let vscratch = tiled_base.tiled_verification_scratch_bytes()?;
        let mut tiled_dec = tiled_base.with_tiled_verification(vscratch)?;

        // 1. Direct boundary check: decode_step = Some(2) >= withdrawal_tokens(2) matches unadapted base bit-exactly.
        withdraw_dec.set_decode_step(Some(2));
        let base_direct = crate::Decoder::evaluate(&mut base_dec, 5)?;
        let withdrawn_direct = crate::Decoder::evaluate(&mut withdraw_dec, 5)?;
        assert_eq!(withdraw_dec.decode_step(), Some(3));
        assert_eq!(
            base_direct.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            withdrawn_direct
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        crate::Decoder::reset(&mut base_dec)?;
        crate::Decoder::reset(&mut withdraw_dec)?;
        assert_eq!(withdraw_dec.decode_step(), None);

        // 2. Full turn: 3-token prefill (decode_step=None -> steers even though prompt_len=3 > 2),
        //    then decode steps 0, 1 (steer) and 2, 3 (withdraw).
        let prompt = [1_u32, 5, 19];
        withdraw_dec.begin_decode_turn(prompt.len());
        tiled_dec.begin_decode_turn(prompt.len());
        for &tok in &prompt {
            assert_eq!(withdraw_dec.decode_step(), None);
            let w = crate::Decoder::evaluate(&mut withdraw_dec, tok)?;
            let a = crate::Decoder::evaluate(&mut always_dec, tok)?;
            let b = crate::Decoder::evaluate(&mut base_dec, tok)?;
            assert_eq!(
                w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_ne!(
                w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
        let mut tiled_prefill_logits = Vec::new();
        tiled_dec.ingest_prefill_block_and_evaluate_last_into(
            &prompt,
            &mut tiled_prefill_logits,
            &|| Ok(()),
        )?;
        assert_eq!(withdraw_dec.decode_step(), Some(0));
        assert_eq!(tiled_dec.decode_step(), Some(0));

        // Decode step 0 and 1: steered (matches always_dec bit-exactly).
        let step0_w = crate::Decoder::evaluate(&mut withdraw_dec, 7)?;
        let step0_a = crate::Decoder::evaluate(&mut always_dec, 7)?;
        assert_eq!(withdraw_dec.decode_step(), Some(1));
        assert_eq!(
            step0_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            step0_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let cp_step1 = crate::Decoder::checkpoint(&withdraw_dec)?;
        let step1_w = crate::Decoder::evaluate(&mut withdraw_dec, 11)?;
        let step1_a = crate::Decoder::evaluate(&mut always_dec, 11)?;
        assert_eq!(withdraw_dec.decode_step(), Some(2));
        assert_eq!(
            step1_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            step1_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Decode step 2 and 3: withdrawn (diverges from always_dec).
        let cp_step2 = crate::Decoder::checkpoint(&withdraw_dec)?;
        let step2_w = crate::Decoder::evaluate(&mut withdraw_dec, 13)?;
        let step2_a = crate::Decoder::evaluate(&mut always_dec, 13)?;
        assert_eq!(withdraw_dec.decode_step(), Some(3));
        assert_ne!(
            step2_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            step2_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let step3_w = crate::Decoder::evaluate(&mut withdraw_dec, 17)?;
        assert_eq!(withdraw_dec.decode_step(), Some(4));

        // Tiled verification across [7, 11, 13, 17] matches sequential steering (steps 0..2) and withdrawal (steps 2..4).
        let mut tiled_rows = vec![Vec::new(); 4];
        tiled_dec.evaluate_verification_block(&[7, 11, 13, 17], &mut tiled_rows, &|| Ok(()))?;
        assert_eq!(tiled_dec.decode_step(), Some(4));
        for (idx, (seq_row, tiled_row)) in [step0_w, step1_w.clone(), step2_w.clone(), step3_w]
            .iter()
            .zip(tiled_rows.iter())
            .enumerate()
        {
            for (i, (&s, &t)) in seq_row.iter().zip(tiled_row.iter()).enumerate() {
                assert!(
                    (s - t).abs() <= 1e-3,
                    "adaptive withdrawal tiled parity step={idx} logit={i}: seq={s} vs tiled={t}"
                );
            }
        }

        // 3. Rollback restoration: restoring cp_step1 re-enables steering at step 1, and restoring cp_step2 withdraws at step 2.
        crate::Decoder::restore(&mut withdraw_dec, &cp_step1)?;
        assert_eq!(withdraw_dec.decode_step(), Some(1));
        let resumed_step1 = crate::Decoder::evaluate(&mut withdraw_dec, 11)?;
        assert_eq!(
            resumed_step1
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            step1_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        crate::Decoder::restore(&mut withdraw_dec, &cp_step2)?;
        assert_eq!(withdraw_dec.decode_step(), Some(2));
        let resumed_step2 = crate::Decoder::evaluate(&mut withdraw_dec, 13)?;
        assert_eq!(
            resumed_step2
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            step2_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies v2 TokenEmbd site bit application, bit-exact bypass when unset, adaptive withdrawal, and default_norm_preserving."
    )]
    fn qwen35_residual_projection_v2_token_embd_site_bit_and_norm_preserving_default() -> Result<()>
    {
        use crate::model::lora::{
            ResidualProjection, ResidualProjectionConfig, ResidualProjectionSites,
            ResidualSteeringBundle, ResidualSteeringEntry,
        };

        let emb = 32_usize;
        let mut d0 = vec![0.0_f32; emb];
        d0[0] = 1.0;

        let embd_sites = ResidualProjectionSites {
            token_embd: true,
            attn_output: false,
            ssm_out: false,
            ffn_down: false,
        };
        let ffn_only_sites = ResidualProjectionSites {
            token_embd: false,
            attn_output: false,
            ssm_out: false,
            ffn_down: true,
        };

        let make_proj = |sites: ResidualProjectionSites,
                         default_np: bool,
                         withdrawal_tokens: u32|
         -> Result<ResidualProjection> {
            let entry = ResidualSteeringEntry::new(
                0,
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
                default_np,
                withdrawal_tokens,
                vec![entry],
            )?;
            ResidualProjection::from_bytes_auto(&bundle.to_bytes()?, emb, 4)
        };

        let embd_proj = make_proj(embd_sites, true, 2)?;
        let ffn_proj = make_proj(ffn_only_sites, false, 0)?;
        let cfg = ResidualProjectionConfig {
            alpha: 1.0,
            norm_preserving: true,
            ..ResidualProjectionConfig::disabled()
        };

        let (m_base, _) = build_four_layer_trellis_test_models(false)?;
        let (m_embd, _) = build_four_layer_trellis_test_models(false)?;
        let (m_tiled, _) = build_four_layer_trellis_test_models(false)?;
        let (m_ffn, _) = build_four_layer_trellis_test_models(false)?;

        let mut base_dec = super::Qwen35::with_adapters_and_kv(
            m_base,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?;
        let mut embd_dec = super::Qwen35::with_adapters_and_kv(
            m_embd,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(embd_proj.clone(), cfg)?;
        let mut ffn_dec = super::Qwen35::with_adapters_and_kv(
            m_ffn,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(
            ffn_proj,
            ResidualProjectionConfig {
                norm_preserving: false,
                ..cfg
            },
        )?;

        assert!(!base_dec.residual_projection_default_norm_preserving());
        assert!(embd_dec.residual_projection_default_norm_preserving());
        assert!(!ffn_dec.residual_projection_default_norm_preserving());

        // 1. Embedding lookup with TokenEmbd bit 0 unset bypasses embedding residual bit-exactly;
        //    with TokenEmbd bit 0 set steers embedding residual and matches tiled prefill.
        base_dec.embed_token_hidden(5)?;
        ffn_dec.embed_token_hidden(5)?;
        embd_dec.embed_token_hidden(5)?;
        assert_eq!(
            base_dec
                .workspace
                .hidden
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            ffn_dec
                .workspace
                .hidden
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_ne!(
            base_dec
                .workspace
                .hidden
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            embd_dec
                .workspace
                .hidden
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );

        let mut tiled_base = super::Qwen35::with_adapters_and_kv(
            m_tiled,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(embd_proj, cfg)?;
        let scratch = tiled_base.tiled_prefill_scratch_bytes(8)?;
        tiled_base = tiled_base.with_tiled_prefill(8, scratch)?;
        let vscratch = tiled_base.tiled_verification_scratch_bytes()?;
        let mut tiled_dec = tiled_base.with_tiled_verification(vscratch)?;

        let prompt = [1_u32, 5, 19];
        let mut seq_rows = Vec::with_capacity(prompt.len());
        for &tok in &prompt {
            seq_rows.push(crate::Decoder::evaluate(&mut embd_dec, tok)?);
        }
        let mut tiled_rows = vec![Vec::new(); prompt.len()];
        tiled_dec.evaluate_verification_block(&prompt, &mut tiled_rows, &|| Ok(()))?;
        for (tok_idx, (seq_row, tiled_row)) in seq_rows.iter().zip(tiled_rows.iter()).enumerate() {
            for (i, (&s, &t)) in seq_row.iter().zip(tiled_row.iter()).enumerate() {
                assert!(
                    (s - t).abs() <= 1e-3,
                    "v2 TokenEmbd tok_idx={tok_idx} logit={i}: seq={s} vs tiled={t}"
                );
            }
        }

        // 2. Adaptive withdrawal also gates TokenEmbd bit 0 when decode_step >= withdrawal_tokens.
        crate::Decoder::reset(&mut base_dec)?;
        crate::Decoder::reset(&mut embd_dec)?;
        embd_dec.set_decode_step(Some(2));
        let base_withdrawn = crate::Decoder::evaluate(&mut base_dec, 5)?;
        let embd_withdrawn = crate::Decoder::evaluate(&mut embd_dec, 5)?;
        assert_eq!(
            base_withdrawn
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            embd_withdrawn
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn qwen35_residual_projection_v2_metadata_and_threshold_rejection() -> Result<()> {
        use crate::model::lora::{
            ResidualProjection, ResidualProjectionConfig, ResidualProjectionSites,
            ResidualSteeringBundle, ResidualSteeringEntry,
        };

        let emb = 32_usize;
        let mut d0 = vec![0.0_f32; emb];
        d0[0] = 1.0;
        let v1_bytes: Vec<u8> = d0.iter().flat_map(|v| v.to_le_bytes()).collect();
        let v1_proj = ResidualProjection::from_bytes(&v1_bytes, emb)?;

        let entry = ResidualSteeringEntry::new(
            0,
            ResidualProjectionSites::ALL,
            false,
            vec![1.0],
            vec![0.0],
            vec![d0],
            None,
        )?;
        let bundle = ResidualSteeringBundle::from_entries(emb, 4, true, 0, vec![entry])?;
        let v2_proj = ResidualProjection::from_bytes_auto(&bundle.to_bytes()?, emb, 4)?;

        let (m_base, _) = build_four_layer_trellis_test_models(false)?;
        let (m_v1, _) = build_four_layer_trellis_test_models(false)?;
        let (m_v2, _) = build_four_layer_trellis_test_models(false)?;
        let (m_v2_bad, _) = build_four_layer_trellis_test_models(false)?;

        let base_dec = super::Qwen35::with_adapters_and_kv(
            m_base,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?;
        assert!(!base_dec.residual_projection_is_v2());
        assert!(!base_dec.residual_projection_default_norm_preserving());

        let tau_cfg = ResidualProjectionConfig {
            alpha: 1.0,
            norm_preserving: false,
            threshold: Some(0.25),
            ..ResidualProjectionConfig::disabled()
        };
        let v1_dec = super::Qwen35::with_adapters_and_kv(
            m_v1,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(v1_proj, tau_cfg)?;
        assert!(!v1_dec.residual_projection_is_v2());
        assert!(!v1_dec.residual_projection_default_norm_preserving());

        // v2 rejects global threshold at attachment and reset_with_residual_projection.
        assert!(
            super::Qwen35::with_adapters_and_kv(
                m_v2_bad,
                32,
                MAX_STATE_BYTES,
                super::MatvecBackend::Auto,
                None,
                super::KvCachePolicy::Rotated4,
            )?
            .with_residual_projection(v2_proj.clone(), tau_cfg)
            .is_err()
        );
        let mut v2_dec = super::Qwen35::with_adapters_and_kv(
            m_v2,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(v2_proj, ResidualProjectionConfig::disabled())?;
        assert!(v2_dec.residual_projection_is_v2());
        assert!(v2_dec.residual_projection_default_norm_preserving());
        assert!(v2_dec.reset_with_residual_projection(tau_cfg).is_err());
        Ok(())
    }

    #[test]
    fn qwen35_residual_projection_forward_capture_sb2cap01_roundtrip() -> Result<()> {
        let (model, _) = build_four_layer_trellis_test_models(false)?;
        let mut dec = super::Qwen35::with_adapters_and_kv(
            model,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?;
        let tokens = [2_u32, 7, 13];
        let layers = [0_usize, 2, 3];
        let positions = [1_usize, 2];

        let capture = dec.forward_with_residual_capture(&tokens, &layers, &positions)?;
        assert_eq!(capture.dim(), 32);
        assert_eq!(capture.num_layers(), 4);
        assert_eq!(capture.layer_indices(), &layers);
        assert_eq!(capture.token_count(), 2);
        assert_eq!(capture.vectors().len(), 2 * 3 * 32);
        for tok_slot in 0..2 {
            for layer_slot in 0..3 {
                let vec = capture
                    .vector(tok_slot, layer_slot)
                    .ok_or_else(|| crate::invalid("missing captured vector"))?;
                assert_eq!(vec.len(), 32);
                assert!(vec.iter().all(|v| v.is_finite()));
                assert!(vec.iter().any(|&v| v != 0.0));
            }
        }

        let bytes = capture.to_bytes()?;
        assert_eq!(&bytes[0..8], b"SB2CAP01");
        let parsed = super::ResidualCapture::from_bytes(&bytes)?;
        assert_eq!(parsed, capture);

        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(super::ResidualCapture::from_bytes(&trailing).is_err());
        assert!(super::ResidualCapture::from_bytes(&bytes[..bytes.len() - 1]).is_err());

        // Reject invalid capture arguments without mutating decoder position
        let pos_before = dec.position;
        assert!(
            dec.forward_with_residual_capture(&tokens, &[2, 1], &[2])
                .is_err()
        );
        assert!(
            dec.forward_with_residual_capture(&tokens, &[0], &[3])
                .is_err()
        );
        assert_eq!(dec.position, pos_before);
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies decode 48-head fused post-GDN grouped Hadamard matches unfused path bit-for-bit, reuses transform buffer, and clears state on nonfinite input."
    )]
    fn fused_decode_gdn_grouped_hadamard_matches_unfused_and_rejects_nonfinite() -> Result<()> {
        use super::{
            ActiveAdapters, AdapterScratch, AttentionScratch, Evaluation, LayerDelta,
            RecurrentAttention, invalid,
        };
        use crate::kernels::RowParallelism;

        #[cfg(feature = "parallel-rows")]
        let worker_counts = [1_usize, 4];
        #[cfg(not(feature = "parallel-rows"))]
        let worker_counts = [1_usize];

        let embedding = 32_usize;
        let ssm_keys = 16_usize;
        let ssm_values = 48_usize;
        let ssm_head = 128_usize;
        let geometry = Geometry {
            embedding,
            feed_forward: 32,
            heads: 1,
            kv_heads: 1,
            head: 32,
            rope: 4,
            rope_sections: [2, 0, 0, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head,
            ssm_keys,
            ssm_values,
            convolution: 4,
        };
        let f32_mat = |name: &str, cols: usize, rows: usize, salt: usize| -> Tensor {
            let mut data = Vec::with_capacity(rows * cols * 4);
            for r in 0..rows {
                for c in 0..cols {
                    let v = (f32::from(i8::try_from((r * 7 + c * 11 + salt) % 13).unwrap_or(0))
                        - 6.0)
                        * 0.03125;
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
            Tensor {
                name: name.to_owned(),
                dimensions: vec![cols, rows],
                kind: 0,
                data: Arc::<[u8]>::from(data).into(),
            }
        };
        let conv_width = geometry.convolution_width();
        let value_width = geometry.value_width();
        let coeffs: Vec<f32> = (0..conv_width * geometry.convolution)
            .map(|i| (f32::from(i8::try_from(i % 11).unwrap_or(0)) - 5.0) * 0.0625)
            .collect();
        let layer = RecurrentAttention {
            qkv: f32_mat("blk.0.attn_qkv.weight", embedding, conv_width, 1),
            gate: f32_mat("blk.0.attn_gate.weight", embedding, value_width, 2),
            beta: f32_mat("blk.0.ssm_beta.weight", embedding, ssm_values, 3),
            alpha: f32_mat("blk.0.ssm_alpha.weight", embedding, ssm_values, 4),
            convolution: crate::kernels::pinned_convolution::Coefficients::new(
                coeffs,
                geometry.convolution,
                true,
            ),
            time_bias: (0..ssm_values)
                .map(|i| (f32::from(u8::try_from(i % 5).unwrap_or(0)) - 2.0) * 0.125)
                .collect(),
            decay: (0..ssm_values)
                .map(|i| f32::mul_add(f32::from(u8::try_from(i % 4).unwrap_or(0)), -0.0625, -0.25))
                .collect(),
            norm: vec![1.125; ssm_head],
            output: f32_mat("blk.0.ssm_out.weight", value_width, embedding, 5),
        };
        let signs: Vec<f32> = (0..value_width)
            .map(|i| if (i * 5 + 1) % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let transforms = Transforms {
            block: 1024,
            weights: BTreeSet::from(["blk.0.ssm_out.weight".to_owned()]),
            grouped_values: true,
            signs: BTreeMap::from([(value_width, signs)]),
            ..Transforms::default()
        };
        let input: Vec<f32> = (0..embedding)
            .map(|i| (f32::from(i8::try_from(i % 9).unwrap_or(0)) - 4.0) * 0.0625)
            .collect();
        let history: Vec<f32> = (0..conv_width * (geometry.convolution - 1))
            .map(|i| (f32::from(i8::try_from(i % 7).unwrap_or(0)) - 3.0) * 0.0625)
            .collect();
        let previous: Vec<f32> = (0..ssm_values * ssm_head * ssm_head)
            .map(|i| (f32::from(i8::try_from((i * 3) % 11).unwrap_or(0)) - 5.0) * 0.015_625)
            .collect();

        // Baseline unfused reference (1 worker): run `recurrent_attention_state` then `project_into`.
        let mut ref_proj = ProjectionScratch::default();
        ref_proj.matvec.set_row_parallelism(RowParallelism::new(1)?);
        let mut ref_adapter_scratch = AdapterScratch::default();
        let mut ref_eval = Evaluation {
            geometry: &geometry,
            arithmetic: Arithmetic::PinnedSwift,
            transforms: &transforms,
            position: 0,
            mrope_positions: [0; 4],
            frequencies_ready: false,
            projection: &mut ref_proj,
            adapters: ActiveAdapters::default(),
            adapter_scratch: &mut ref_adapter_scratch,
            executor: None,
        };
        let mut ref_scratch = AttentionScratch::default();
        let mut ref_delta = LayerDelta::Recurrent {
            convolution: Vec::new(),
            matrix: Vec::new(),
        };
        ref_eval.project_group_into(
            [&layer.qkv, &layer.gate, &layer.beta, &layer.alpha],
            &input,
            [
                &mut ref_scratch.projected,
                &mut ref_scratch.gate,
                &mut ref_scratch.beta,
                &mut ref_scratch.alpha,
            ],
        )?;
        ref_eval.recurrent_attention_state(
            &layer,
            &mut ref_scratch.projected,
            Some(&ref_scratch.gate),
            &ref_scratch.beta,
            &ref_scratch.alpha,
            &history,
            &previous,
            &mut ref_delta,
            Some(&mut ref_scratch.attended),
        )?;
        let mut ref_output = Vec::new();
        ref_eval.project_into(&layer.output, &ref_scratch.attended, &mut ref_output)?;
        assert_eq!(ref_eval.projection.transforms, 1);

        for &workers in &worker_counts {
            let mut fused_proj = ProjectionScratch::default();
            fused_proj
                .matvec
                .set_row_parallelism(RowParallelism::new(workers)?);
            let mut fused_adapter_scratch = AdapterScratch::default();
            let mut fused_eval = Evaluation {
                geometry: &geometry,
                arithmetic: Arithmetic::PinnedSwift,
                transforms: &transforms,
                position: 0,
                mrope_positions: [0; 4],
                frequencies_ready: false,
                projection: &mut fused_proj,
                adapters: ActiveAdapters::default(),
                adapter_scratch: &mut fused_adapter_scratch,
                executor: None,
            };
            let mut fused_scratch = AttentionScratch::default();
            let mut fused_delta = LayerDelta::Recurrent {
                convolution: Vec::new(),
                matrix: Vec::new(),
            };
            let mut fused_output = Vec::new();
            fused_eval.recurrent_attention(
                &layer,
                &input,
                &history,
                &previous,
                &mut fused_scratch,
                &mut fused_delta,
                &mut fused_output,
            )?;
            assert_eq!(
                fused_eval.projection.transforms, 0,
                "workers={workers} should reuse fused grouped Hadamard without running Transforms::transform_into"
            );
            assert_eq!(
                fused_output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "decode output mismatch workers={workers}"
            );
            let (
                LayerDelta::Recurrent {
                    convolution: fc,
                    matrix: fm,
                },
                LayerDelta::Recurrent {
                    convolution: rc,
                    matrix: rm,
                },
            ) = (&fused_delta, &ref_delta)
            else {
                return Err(invalid("expected recurrent delta"));
            };
            assert_eq!(
                fc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                rc.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                fm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                rm.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            // Nonfinite input must abort without publishing pre_transformed state.
            let mut bad_previous = previous.clone();
            bad_previous[ssm_values * ssm_head * ssm_head - 1] = f32::NAN;
            let err = fused_eval.recurrent_attention(
                &layer,
                &input,
                &history,
                &bad_previous,
                &mut fused_scratch,
                &mut fused_delta,
                &mut fused_output,
            );
            assert!(err.is_err());
            assert_eq!(fused_eval.projection.pre_transformed_len, None);
            assert!(!fused_eval.projection.pre_transformed_grouped);
        }
        Ok(())
    }
}
