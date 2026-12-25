//! Native single-layer MTP (`blk.64` / `nextn_predict_layers = 1`) draft block.
//!
//! Mirrors [`super::Qwen35`]'s exact `Arithmetic`, `RMSNorm`, `RoPE`, gated GQA,
//! F16 KV cache, and `SwiGLU` conventions while owning a lightweight single-layer
//! KV cache with exact checkpoint, truncation, rollback, and reset support.
//! Vocabulary embedding and output head projection reuse the trunk tensors.

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::kernels::{
    F32, MatvecBackend, PQ2, Q4_0, RowParallelism, mul_sigmoid_in_place, round_f16_slice,
};
use crate::model::{Model, Tensor};
use crate::{Result, invalid};

use super::{
    Arithmetic, BlockHadamard, EmbeddingSource, Geometry, KvCache, OutputHead, ProjectionScratch,
    Transforms, add_finite, attention_gate, attention_six, checked_sum, copy_into,
    decode_head_unit, finite, prepare, resize_attention_packed_probs, resize_attention_scores,
    resize_into, rope_frequencies_mrope, small_float, validate_tensor,
};

const MATRIX_SUFFIXES: [&str; 8] = [
    "nextn.eh_proj.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

const NORM_SUFFIXES: [&str; 7] = [
    "nextn.enorm.weight",
    "nextn.hnorm.weight",
    "nextn.shared_head_norm.weight",
    "attn_norm.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "post_attention_norm.weight",
];

/// Complete snapshot of an [`MtpDraftBlock`]'s single-layer KV cache and position.
pub struct MtpDraftCheckpoint {
    provenance: Arc<()>,
    position: usize,
    context_limit: usize,
    keys: KvCache,
    values: KvCache,
}

impl MtpDraftCheckpoint {
    /// Committed draft KV entry count captured in this snapshot.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }
}

struct MtpScratch {
    embedding: Vec<f32>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    concat: Vec<f32>,
    hidden: Vec<f32>,
    normalized: Vec<f32>,
    projected: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    query: Vec<f32>,
    scores: Vec<f32>,
    packed_probs: Vec<u16>,
    frequencies: Vec<(f32, f32)>,
    attended: Vec<f32>,
    attn_out: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_out: Vec<f32>,
    draft_logits: Vec<f32>,
    trellis_tmp: Vec<f32>,
    projection: ProjectionScratch,
}

impl MtpScratch {
    fn new(arithmetic: Arithmetic, backend: MatvecBackend) -> Self {
        Self {
            embedding: Vec::new(),
            enorm: Vec::new(),
            hnorm: Vec::new(),
            concat: Vec::new(),
            hidden: Vec::new(),
            normalized: Vec::new(),
            projected: Vec::new(),
            key: Vec::new(),
            value: Vec::new(),
            query: Vec::new(),
            scores: Vec::new(),
            packed_probs: Vec::new(),
            frequencies: Vec::new(),
            attended: Vec::new(),
            attn_out: Vec::new(),
            ffn_gate: Vec::new(),
            ffn_up: Vec::new(),
            ffn_out: Vec::new(),
            draft_logits: Vec::new(),
            trellis_tmp: Vec::new(),
            projection: ProjectionScratch {
                matvec: arithmetic.scratch(backend),
                ..ProjectionScratch::default()
            },
        }
    }
}

/// Native single-layer MTP draft block (`blk.{layer_count}.*`).
pub struct MtpDraftBlock {
    provenance: Arc<()>,
    block_index: usize,
    geometry: Geometry,
    arithmetic: Arithmetic,
    context_limit: usize,
    vocabulary: usize,
    position: usize,
    state_consistent: bool,
    eh_proj: Tensor,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    shared_head_norm: Vec<f32>,
    attn_norm: Vec<f32>,
    attn_q: Tensor,
    attn_k: Tensor,
    attn_v: Tensor,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    attn_output: Tensor,
    post_attention_norm: Vec<f32>,
    ffn_gate: Tensor,
    ffn_up: Tensor,
    ffn_down: Tensor,
    keys: KvCache,
    values: KvCache,
    scratch: MtpScratch,
}

impl MtpDraftBlock {
    /// Load all 15 `blk.{block_index}.*` MTP tensors if any are present in `model`.
    ///
    /// Returns `Ok(None)` when none of the 15 tensors exist (preserving full
    /// backward compatibility for trunk-only models). If any of the 15 tensors
    /// exist, all 15 must be present with matching shapes and approved types
    /// (`Q4_0`, `F32`, or `PQ2` for the 8 matrices; `F32` for the 7 norms).
    ///
    /// # Errors
    /// Rejects partial MTP blocks, shape mismatches, unsupported tensor kinds,
    /// nonfinite norm values, or KV-cache budget overflow.
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep trunk geometry, arithmetic contract, backend, and consumed-tensor set explicit."
    )]
    pub(super) fn try_load(
        model: &Model,
        geometry: &Geometry,
        block_index: usize,
        context_limit: usize,
        vocabulary: usize,
        arithmetic: Arithmetic,
        backend: MatvecBackend,
        consumed: &mut BTreeSet<String>,
    ) -> Result<Option<Self>> {
        let prefix = format!("blk.{block_index}.");
        let any_present = MATRIX_SUFFIXES
            .iter()
            .chain(NORM_SUFFIXES.iter())
            .any(|suffix| model.tensors.contains_key(&format!("{prefix}{suffix}")));
        if !any_present {
            return Ok(None);
        }

        let emb = geometry.embedding;
        let ffn = geometry.feed_forward;
        let q_gate = geometry.query_gate_width();
        let kv = geometry.kv_width();
        let attn_in = geometry.heads * geometry.head;
        let eh_in = checked_sum(emb, emb)?;

        let eh_proj = load_matrix(
            model,
            &prefix,
            "nextn.eh_proj.weight",
            &[eh_in, emb],
            consumed,
        )?;
        let attn_q = load_matrix(model, &prefix, "attn_q.weight", &[emb, q_gate], consumed)?;
        let attn_k = load_matrix(model, &prefix, "attn_k.weight", &[emb, kv], consumed)?;
        let attn_v = load_matrix(model, &prefix, "attn_v.weight", &[emb, kv], consumed)?;
        let attn_output = load_matrix(
            model,
            &prefix,
            "attn_output.weight",
            &[attn_in, emb],
            consumed,
        )?;
        let ffn_gate = load_matrix(model, &prefix, "ffn_gate.weight", &[emb, ffn], consumed)?;
        let ffn_up = load_matrix(model, &prefix, "ffn_up.weight", &[emb, ffn], consumed)?;
        let ffn_down = load_matrix(model, &prefix, "ffn_down.weight", &[ffn, emb], consumed)?;

        let enorm = load_f32_norm(model, &prefix, "nextn.enorm.weight", emb, consumed)?;
        let hnorm = load_f32_norm(model, &prefix, "nextn.hnorm.weight", emb, consumed)?;
        let shared_head_norm = load_f32_norm(
            model,
            &prefix,
            "nextn.shared_head_norm.weight",
            emb,
            consumed,
        )?;
        let attn_norm = load_f32_norm(model, &prefix, "attn_norm.weight", emb, consumed)?;
        let query_norm = load_f32_norm(
            model,
            &prefix,
            "attn_q_norm.weight",
            geometry.head,
            consumed,
        )?;
        let key_norm = load_f32_norm(
            model,
            &prefix,
            "attn_k_norm.weight",
            geometry.head,
            consumed,
        )?;
        let post_attention_norm =
            load_f32_norm(model, &prefix, "post_attention_norm.weight", emb, consumed)?;

        let keys = KvCache::new(kv, context_limit)?;
        let values = KvCache::new(kv, context_limit)?;

        Ok(Some(Self {
            provenance: Arc::new(()),
            block_index,
            geometry: geometry.clone(),
            arithmetic,
            context_limit,
            vocabulary,
            position: 0,
            state_consistent: true,
            eh_proj,
            enorm,
            hnorm,
            shared_head_norm,
            attn_norm,
            attn_q,
            attn_k,
            attn_v,
            attn_q_norm: query_norm,
            attn_k_norm: key_norm,
            attn_output,
            post_attention_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            keys,
            values,
            scratch: MtpScratch::new(arithmetic, backend),
        }))
    }

    /// Block index in the GGUF (e.g. `64` for a 64-layer trunk with `nextn_predict_layers = 1`).
    #[must_use]
    pub const fn block_index(&self) -> usize {
        self.block_index
    }

    /// Current committed entry count in the MTP block's single-layer KV cache.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// Maximum cached draft KV entries supported by this block.
    #[must_use]
    pub const fn context_limit(&self) -> usize {
        self.context_limit
    }

    /// Forward the trunk's row-parallel worker pool into the MTP draft block.
    pub fn set_row_parallelism(&mut self, parallelism: RowParallelism) {
        self.scratch
            .projection
            .matvec
            .set_row_parallelism(parallelism);
    }

    /// Conservative byte charge for capturing an [`MtpDraftCheckpoint`].
    #[must_use]
    pub fn checkpoint_bytes(&self) -> usize {
        size_of::<MtpDraftCheckpoint>()
            + if self.position == 0 {
                0
            } else {
                self.keys.bytes().saturating_add(self.values.bytes())
            }
    }

    /// Capture the current MTP KV cache and position into an owned snapshot.
    ///
    /// # Errors
    /// Rejects inconsistent state or snapshot allocation failure.
    pub fn checkpoint(&self) -> Result<MtpDraftCheckpoint> {
        if !self.state_consistent {
            return Err(invalid(
                "cannot capture MTP checkpoint from inconsistent state",
            ));
        }
        Ok(MtpDraftCheckpoint {
            provenance: self.provenance.clone(),
            position: self.position,
            context_limit: self.context_limit,
            keys: if self.position == 0 {
                KvCache::new(self.keys.width, self.context_limit)?
            } else {
                self.keys.copy()?
            },
            values: if self.position == 0 {
                KvCache::new(self.values.width, self.context_limit)?
            } else {
                self.values.copy()?
            },
        })
    }

    /// Capture the current MTP KV cache into an existing reusable snapshot.
    ///
    /// # Errors
    /// Rejects inconsistent state or snapshot allocation failure.
    pub fn checkpoint_into(&self, target: &mut MtpDraftCheckpoint) -> Result<()> {
        if !self.state_consistent {
            return Err(invalid(
                "cannot capture MTP checkpoint from inconsistent state",
            ));
        }
        target.provenance = self.provenance.clone();
        target.position = self.position;
        target.context_limit = self.context_limit;
        if self.position == 0 {
            target.keys.clear();
            target.values.clear();
        } else {
            self.keys.copy_into(&mut target.keys)?;
            self.values.copy_into(&mut target.values)?;
        }
        Ok(())
    }

    /// Restore the MTP KV cache and position atomically from `checkpoint`.
    ///
    /// # Errors
    /// Rejects foreign, malformed, or out-of-range checkpoints.
    pub fn restore(&mut self, checkpoint: &MtpDraftCheckpoint) -> Result<()> {
        if !Arc::ptr_eq(&checkpoint.provenance, &self.provenance)
            || checkpoint.context_limit != self.context_limit
            || checkpoint.position > self.context_limit
        {
            return Err(invalid("MTP checkpoint belongs to a different draft block"));
        }
        if checkpoint.position == 0 {
            self.reset();
            return Ok(());
        }
        self.keys
            .reserve_restore(&checkpoint.keys, Some(checkpoint.position))?;
        self.values
            .reserve_restore(&checkpoint.values, Some(checkpoint.position))?;
        self.keys.apply_restore_in_place(&checkpoint.keys);
        self.values.apply_restore_in_place(&checkpoint.values);
        self.position = checkpoint.position;
        self.state_consistent = true;
        Ok(())
    }

    /// Truncate the MTP KV cache back to `position` entries (`position <= self.position`).
    ///
    /// Used after partial draft rejection or early stop so rejected draft KV
    /// entries are discarded without restoring a full snapshot.
    ///
    /// # Errors
    /// Rejects inconsistent state, positions beyond [`Self::position`], or
    /// page-boundary reservation failure.
    pub fn truncate_to(&mut self, position: usize) -> Result<()> {
        if !self.state_consistent {
            return Err(invalid("cannot truncate inconsistent MTP KV cache"));
        }
        if position > self.position {
            return Err(invalid("MTP KV truncation position exceeds cache length"));
        }
        if position == self.position {
            return Ok(());
        }
        self.keys.truncate_to(position)?;
        if let Err(error) = self.values.truncate_to(position) {
            self.state_consistent = false;
            return Err(error);
        }
        self.position = position;
        Ok(())
    }

    /// Clear all cached MTP draft KV entries and restore position to zero.
    pub fn reset(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.position = 0;
        self.state_consistent = true;
    }

    /// Execute one single-layer MTP forward step, writing `out_hidden` (post
    /// `nextn.shared_head_norm`) and optionally `out_logits` via the trunk's
    /// shared `OutputHead`.
    ///
    /// Atomic on failure: `keys`, `values`, and `position` advance only after
    /// all norms, attention, FFN, `out_hidden`, optional `out_logits`, and KV
    /// append reservations succeed.
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep borrowed trunk embedding/output/transforms separate from owned MTP state."
    )]
    pub(super) fn step_into(
        &mut self,
        embedding: &EmbeddingSource,
        output: &OutputHead,
        transforms: &Transforms,
        token_id: u32,
        pre_head_hidden: &[f32],
        rope_position: usize,
        out_hidden: &mut Vec<f32>,
        out_logits: Option<&mut Vec<f32>>,
    ) -> Result<()> {
        let mut draft_logits = out_logits;
        let result = self.step_layer_into(
            embedding,
            transforms,
            token_id,
            pre_head_hidden,
            rope_position,
            out_hidden,
        );
        let result = result.and_then(|()| {
            let mut no_executor: Option<&mut (dyn crate::kernels::Pq2ProjectionExecutor + '_)> =
                None;
            if let Some(logits) = draft_logits.as_deref_mut() {
                project_shared_head(
                    output,
                    transforms,
                    &self.geometry,
                    out_hidden,
                    logits,
                    &mut self.scratch.projection,
                    &mut no_executor,
                )?;
                finite(logits, "MTP draft logits")?;
            }
            self.commit_kv_append()
        });
        if result.is_err() {
            out_hidden.clear();
            if let Some(logits) = draft_logits {
                logits.clear();
            }
        }
        result
    }

    /// Execute one single-layer MTP forward step and return the greedy argmax
    /// draft token ID without exposing or retaining a vocabulary logits vector.
    ///
    /// Ties break toward the lowest token ID and any nonfinite weight or logit
    /// fails atomically before the MTP KV cache advances.
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep borrowed trunk embedding/output/transforms separate from owned MTP state."
    )]
    pub(super) fn step_greedy_into(
        &mut self,
        embedding: &EmbeddingSource,
        output: &OutputHead,
        transforms: &Transforms,
        token_id: u32,
        pre_head_hidden: &[f32],
        rope_position: usize,
        out_hidden: &mut Vec<f32>,
    ) -> Result<u32> {
        let result = self
            .step_layer_into(
                embedding,
                transforms,
                token_id,
                pre_head_hidden,
                rope_position,
                out_hidden,
            )
            .and_then(|()| {
                let mut logits = std::mem::take(&mut self.scratch.draft_logits);
                let token_res = project_shared_head_argmax(
                    output,
                    transforms,
                    &self.geometry,
                    self.arithmetic,
                    out_hidden,
                    &mut logits,
                    &mut self.scratch.projection,
                );
                self.scratch.draft_logits = logits;
                let drafted = token_res?;
                self.commit_kv_append()?;
                Ok(drafted)
            });
        if result.is_err() {
            out_hidden.clear();
        }
        result
    }

    fn commit_kv_append(&mut self) -> Result<()> {
        // Atomically reserve and commit KV cache entries only after all math succeeded.
        self.keys.reserve_append()?;
        self.values.reserve_append()?;
        self.keys.append(&self.scratch.key);
        self.values.append(&self.scratch.value);
        self.position += 1;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep single-layer MTP forward math shared between step_into and step_greedy_into."
    )]
    fn step_layer_into(
        &mut self,
        embedding: &EmbeddingSource,
        transforms: &Transforms,
        token_id: u32,
        pre_head_hidden: &[f32],
        rope_position: usize,
        out_hidden: &mut Vec<f32>,
    ) -> Result<()> {
        out_hidden.clear();
        if !self.state_consistent {
            return Err(invalid(
                "MTP draft state is inconsistent and requires reset or restore",
            ));
        }
        let token_idx = usize::try_from(token_id)?;
        if token_idx >= self.vocabulary {
            return Err(invalid("MTP draft token is outside the vocabulary"));
        }
        let g = &self.geometry;
        if pre_head_hidden.len() != g.embedding {
            return Err(invalid(
                "MTP pre-head hidden width does not match embedding dimension",
            ));
        }
        finite(pre_head_hidden, "MTP pre-head hidden input")?;
        if self.position >= self.context_limit {
            return Err(invalid("MTP draft KV cache context is exhausted"));
        }

        let arithmetic = self.arithmetic;
        let scratch = &mut self.scratch;

        // 1. e = rms_norm(embed(token_id), nextn.enorm)
        embedding.row_into(token_idx, &mut scratch.embedding, &mut scratch.trellis_tmp)?;
        if transforms.inverse_embedding {
            transforms.rotate_with_parallelism(
                &mut scratch.embedding,
                scratch.projection.matvec.row_parallelism(),
            )?;
            transforms.sign(&mut scratch.embedding);
        }
        arithmetic.normalize(
            &scratch.embedding,
            &self.enorm,
            g.epsilon,
            &mut scratch.enorm,
        )?;

        // 2. h = rms_norm(pre_head_hidden, nextn.hnorm)
        arithmetic.normalize(pre_head_hidden, &self.hnorm, g.epsilon, &mut scratch.hnorm)?;

        // 3. x = eh_proj(concat(e, h))
        prepare(&mut scratch.concat, g.embedding * 2)?;
        scratch.concat.extend_from_slice(&scratch.enorm);
        scratch.concat.extend_from_slice(&scratch.hnorm);
        let mut no_executor: Option<&mut (dyn crate::kernels::Pq2ProjectionExecutor + '_)> = None;
        transforms.project_group_into_with_executor(
            [&self.eh_proj],
            &scratch.concat,
            g,
            [&mut scratch.hidden],
            &mut scratch.projection,
            &mut no_executor,
        )?;
        finite(&scratch.hidden, "MTP eh_proj output")?;

        // 4. Full gated GQA attention layer
        arithmetic.normalize(
            &scratch.hidden,
            &self.attn_norm,
            g.epsilon,
            &mut scratch.normalized,
        )?;
        transforms.project_group_into_with_executor(
            [&self.attn_q, &self.attn_k, &self.attn_v],
            &scratch.normalized,
            g,
            [&mut scratch.projected, &mut scratch.key, &mut scratch.value],
            &mut scratch.projection,
            &mut no_executor,
        )?;

        rope_frequencies_mrope(
            g,
            [rope_position, rope_position, rope_position, 0],
            &mut scratch.frequencies,
        )?;
        resize_into(g.head * g.heads, &mut scratch.query)?;
        let query_norm = &self.attn_q_norm;
        let key_norm = &self.attn_k_norm;
        let frequencies = &scratch.frequencies;
        let projected = &scratch.projected;
        let parallelism = scratch.projection.matvec.row_parallelism();

        parallelism.update_chunks(&mut scratch.query, g.head, |base_head, query_chunk| {
            let heads = query_chunk.len() / g.head;
            let src = &projected[base_head * 2 * g.head..(base_head + heads) * 2 * g.head];
            let ok = arithmetic.normalize_rope_round_f16_heads_into(
                src,
                query_norm,
                g.epsilon,
                2 * g.head,
                g,
                frequencies,
                query_chunk,
            )?;
            if !ok {
                return Err(invalid("nonfinite values in MTP attention query"));
            }
            Ok(())
        })?;
        parallelism.update_paired_chunks(
            &mut scratch.key,
            g.head,
            &mut scratch.value,
            g.head,
            |_, key_chunk, value_chunk| {
                let key_ok = arithmetic.normalize_rope_round_f16_heads_in_place(
                    key_chunk,
                    key_norm,
                    g.epsilon,
                    g,
                    frequencies,
                )?;
                let mut value_ok = true;
                for value_head in value_chunk.chunks_exact_mut(g.head) {
                    value_ok &= round_f16_slice(value_head);
                }
                if !key_ok {
                    return Err(invalid("nonfinite values in MTP binary16 key cache"));
                }
                if !value_ok {
                    return Err(invalid("nonfinite values in MTP binary16 value cache"));
                }
                Ok(())
            },
        )?;

        attend_mtp_step(
            g,
            arithmetic,
            self.position,
            &self.keys,
            &self.values,
            &scratch.query,
            &scratch.projected,
            &scratch.key,
            &scratch.value,
            &mut scratch.attended,
            &mut scratch.scores,
            &mut scratch.packed_probs,
            parallelism,
        )?;

        transforms.project_group_into_with_executor(
            [&self.attn_output],
            &scratch.attended,
            g,
            [&mut scratch.attn_out],
            &mut scratch.projection,
            &mut no_executor,
        )?;

        // 5. Residual + post_attention_norm + SwiGLU FFN + residual
        arithmetic.add_normalize(
            &mut scratch.hidden,
            &scratch.attn_out,
            &self.post_attention_norm,
            g.epsilon,
            &mut scratch.normalized,
        )?;
        transforms.project_group_into_with_executor(
            [&self.ffn_up, &self.ffn_gate],
            &scratch.normalized,
            g,
            [&mut scratch.ffn_up, &mut scratch.ffn_gate],
            &mut scratch.projection,
            &mut no_executor,
        )?;
        let fused_swiglu_hadamard = if transforms.basis(&self.ffn_down) == (true, false)
            && self.ffn_down.dimensions.first().copied() == Some(scratch.ffn_up.len())
            && let BlockHadamard::Eligible(signs) =
                transforms.block_hadamard_for(&self.ffn_down, scratch.ffn_up.len())
            && arithmetic
                .swiglu_hadamard_read_into_with_parallelism(
                    &scratch.ffn_gate,
                    &scratch.ffn_up,
                    transforms.block,
                    signs,
                    scratch.projection.matvec.row_parallelism(),
                    &mut scratch.projection.transformed,
                )
                .is_ok()
        {
            scratch.projection.pre_transformed_len = Some(scratch.ffn_up.len());
            scratch.projection.pre_transformed_grouped = false;
            true
        } else {
            false
        };
        if !fused_swiglu_hadamard {
            arithmetic.swiglu_in_place_with_parallelism(
                &scratch.ffn_gate,
                &mut scratch.ffn_up,
                scratch.projection.matvec.row_parallelism(),
            )?;
        }
        transforms.project_group_into_with_executor(
            [&self.ffn_down],
            &scratch.ffn_up,
            g,
            [&mut scratch.ffn_out],
            &mut scratch.projection,
            &mut no_executor,
        )?;
        add_finite(&mut scratch.hidden, &scratch.ffn_out, "MTP layer output")?;

        // 6. out_hidden = rms_norm(x, nextn.shared_head_norm)
        arithmetic.normalize(
            &scratch.hidden,
            &self.shared_head_norm,
            g.epsilon,
            out_hidden,
        )?;
        finite(out_hidden, "MTP shared head hidden")?;
        Ok(())
    }

    /// Draft up to `max_draft` greedy tokens by chaining the MTP block from
    /// `(first_token_id, first_pre_head_hidden)` starting at `start_rope_position`.
    ///
    /// Stops early if a token in `stop_tokens` is drafted (including that stop
    /// token in `out_tokens` so callers can avoid drafting past EOS).
    /// On error, restores the MTP KV cache to its pre-chain position and clears
    /// `out_tokens` and `out_last_hidden`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep borrowed trunk weights separate from MTP state and reusable output buffers."
    )]
    pub(super) fn draft_chain_into(
        &mut self,
        embedding: &EmbeddingSource,
        output: &OutputHead,
        transforms: &Transforms,
        first_token_id: u32,
        first_pre_head_hidden: &[f32],
        start_rope_position: usize,
        max_draft: usize,
        stop_tokens: &[u32],
        out_tokens: &mut Vec<u32>,
        out_last_hidden: &mut Vec<f32>,
    ) -> Result<()> {
        out_tokens.clear();
        out_last_hidden.clear();
        if max_draft == 0 {
            return Ok(());
        }
        let start_position = self.position;
        let mut cur_token = first_token_id;
        let mut cur_hidden = Vec::new();
        let mut next_hidden = Vec::new();

        let result = (|| -> Result<()> {
            out_tokens.try_reserve(max_draft)?;
            for step in 0..max_draft {
                let hidden_in = if step == 0 {
                    first_pre_head_hidden
                } else {
                    cur_hidden.as_slice()
                };
                let rope_pos = start_rope_position
                    .checked_add(step)
                    .ok_or_else(|| invalid("MTP RoPE position overflow"))?;
                let drafted = self.step_greedy_into(
                    embedding,
                    output,
                    transforms,
                    cur_token,
                    hidden_in,
                    rope_pos,
                    &mut next_hidden,
                )?;
                out_tokens.push(drafted);
                std::mem::swap(&mut cur_hidden, &mut next_hidden);
                cur_token = drafted;
                if stop_tokens.contains(&drafted) {
                    break;
                }
            }
            copy_into(&cur_hidden, out_last_hidden)?;
            Ok(())
        })();
        if result.is_err() {
            out_tokens.clear();
            out_last_hidden.clear();
            let _ = self.truncate_to(start_position);
        }
        result
    }
}

fn load_matrix(
    model: &Model,
    prefix: &str,
    suffix: &str,
    shape: &[usize],
    consumed: &mut BTreeSet<String>,
) -> Result<Tensor> {
    let name = format!("{prefix}{suffix}");
    let raw = model
        .tensors
        .get(&name)
        .ok_or_else(|| invalid(format!("required MTP tensor absent: {name}")))?;
    let tensor = validate_tensor(raw, &name, shape)?;
    if !matches!(tensor.kind, F32 | Q4_0 | PQ2) {
        return Err(invalid(format!(
            "unsupported MTP matrix tensor kind ({}) for {name}",
            tensor.kind
        )));
    }
    consumed.insert(name);
    Ok(tensor)
}

fn load_f32_norm(
    model: &Model,
    prefix: &str,
    suffix: &str,
    width: usize,
    consumed: &mut BTreeSet<String>,
) -> Result<Vec<f32>> {
    let name = format!("{prefix}{suffix}");
    let raw = model
        .tensors
        .get(&name)
        .ok_or_else(|| invalid(format!("required MTP norm tensor absent: {name}")))?;
    let tensor = validate_tensor(raw, &name, &[width])?;
    if tensor.kind != F32 {
        return Err(invalid(format!(
            "MTP norm tensor must be F32 (kind 0): {name}"
        )));
    }
    let values = crate::kernels::row(&tensor, 0)?;
    finite(&values, &name)?;
    consumed.insert(name);
    Ok(values)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep borrowed KV caches, projections, and reusable attention scratch disjoint."
)]
fn attend_mtp_step(
    g: &Geometry,
    arithmetic: Arithmetic,
    position: usize,
    keys: &KvCache,
    values: &KvCache,
    query: &[f32],
    projected: &[f32],
    key: &[f32],
    value: &[f32],
    attended: &mut Vec<f32>,
    scores: &mut Vec<f32>,
    packed_probs: &mut Vec<u16>,
    parallelism: &RowParallelism,
) -> Result<()> {
    let score_len = position + 1;
    resize_into(g.head * g.heads, attended)?;
    resize_attention_scores(g.heads, score_len, keys.maximum / keys.width, scores)?;
    let scale = 1.0 / small_float(g.head)?.sqrt();
    let heads_per_kv = g.heads / g.kv_heads;
    let use_six = matches!(arithmetic, Arithmetic::PinnedSwift) && g.heads == g.kv_heads * 6;
    let head_unit = decode_head_unit(g.heads, heads_per_kv, parallelism.workers(), use_six);
    if matches!(head_unit, 2 | 3 | 6) {
        resize_attention_packed_probs(g.heads, score_len, keys.maximum / keys.width, packed_probs)?;
        return parallelism.update_triple_chunks(
            attended,
            head_unit * g.head,
            scores,
            head_unit * score_len,
            packed_probs,
            head_unit * score_len,
            |base_unit, attended_chunk, scores_chunk, packed_chunk| {
                let base_head = base_unit * head_unit;
                let chunk_heads = attended_chunk.len() / g.head;
                let mut head_offset = 0;
                while head_offset < chunk_heads {
                    let head = base_head + head_offset;
                    let att_slice = &mut attended_chunk
                        [head_offset * g.head..(head_offset + head_unit) * g.head];
                    let score_slice = &mut scores_chunk
                        [head_offset * score_len..(head_offset + head_unit) * score_len];
                    let packed_slice = &mut packed_chunk
                        [head_offset * score_len..(head_offset + head_unit) * score_len];
                    match head_unit {
                        6 => attend_mtp_group::<6>(
                            g,
                            head,
                            query,
                            projected,
                            keys,
                            values,
                            key,
                            value,
                            att_slice,
                            score_slice,
                            packed_slice,
                            scale,
                        )?,
                        3 => attend_mtp_group::<3>(
                            g,
                            head,
                            query,
                            projected,
                            keys,
                            values,
                            key,
                            value,
                            att_slice,
                            score_slice,
                            packed_slice,
                            scale,
                        )?,
                        _ => attend_mtp_group::<2>(
                            g,
                            head,
                            query,
                            projected,
                            keys,
                            values,
                            key,
                            value,
                            att_slice,
                            score_slice,
                            packed_slice,
                            scale,
                        )?,
                    }
                    head_offset += head_unit;
                }
                Ok(())
            },
        );
    }
    attend_mtp_scalar(
        g,
        arithmetic,
        score_len,
        scale,
        heads_per_kv,
        keys,
        values,
        query,
        projected,
        key,
        value,
        attended,
        scores,
        parallelism,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Dispatches const-HEADS packed probabilities to attention_six::attend_group."
)]
fn attend_mtp_group<const HEADS: usize>(
    g: &Geometry,
    head: usize,
    query: &[f32],
    projected: &[f32],
    keys: &KvCache,
    values: &KvCache,
    key: &[f32],
    value: &[f32],
    att_slice: &mut [f32],
    score_slice: &mut [f32],
    packed_slice: &mut [u16],
    scale: f32,
) -> Result<()> {
    let (packed_group, rem) = packed_slice.as_chunks_mut::<HEADS>();
    if !rem.is_empty() {
        return Err(invalid("unaligned MTP packed probability slice"));
    }
    attention_six::attend_group::<HEADS>(
        g,
        head,
        query,
        projected,
        keys,
        values,
        key,
        value,
        att_slice,
        score_slice,
        packed_group,
        scale,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Fallback scalar per-head attention mirrors the exact trunk non-grouped geometry path."
)]
fn attend_mtp_scalar(
    g: &Geometry,
    arithmetic: Arithmetic,
    score_len: usize,
    scale: f32,
    heads_per_kv: usize,
    keys: &KvCache,
    values: &KvCache,
    query: &[f32],
    projected: &[f32],
    key: &[f32],
    value: &[f32],
    attended: &mut [f32],
    scores: &mut [f32],
    parallelism: &RowParallelism,
) -> Result<()> {
    parallelism.update_paired_chunks(
        attended,
        g.head,
        scores,
        score_len,
        |base_head, attended_chunk, scores_chunk| {
            let chunk_heads = attended_chunk.len() / g.head;
            for local_head in 0..chunk_heads {
                let head = base_head + local_head;
                let kv_head = head / heads_per_kv;
                let offset = kv_head * g.head;
                let q = &query[head * g.head..(head + 1) * g.head];
                let attended_head =
                    &mut attended_chunk[local_head * g.head..(local_head + 1) * g.head];
                let scores =
                    &mut scores_chunk[local_head * score_len..(local_head + 1) * score_len];
                for (pos, past) in keys.tokens().enumerate() {
                    scores[pos] =
                        arithmetic.attention_dot(q, &past[offset..offset + g.head])? * scale;
                }
                scores[score_len - 1] =
                    arithmetic.attention_current_dot(q, &key[offset..offset + g.head])? * scale;
                arithmetic.attention_softmax_round_f16(scores)?;
                let g_head = attention_gate(projected, head, g.head);
                for (tile, out) in attended_head
                    .chunks_mut(crate::kernels::pinned_attention::VALUE_TILE)
                    .enumerate()
                {
                    let dimension = tile * crate::kernels::pinned_attention::VALUE_TILE;
                    let len = out.len();
                    arithmetic.attention_value_tile(
                        values,
                        &value[offset + dimension..offset + dimension + len],
                        offset + dimension,
                        scores,
                        out,
                    )?;
                    mul_sigmoid_in_place(out, &g_head[dimension..dimension + len]);
                }
            }
            Ok(())
        },
    )
}

fn project_shared_head_argmax(
    output: &OutputHead,
    transforms: &Transforms,
    geometry: &Geometry,
    arithmetic: Arithmetic,
    hidden: &[f32],
    logits: &mut Vec<f32>,
    projection: &mut ProjectionScratch,
) -> Result<u32> {
    // Plain unrotated F32 heads with non-pinned accumulation stream row chunks
    // directly without materializing a full vocabulary logits buffer.
    if let OutputHead::Plain(tensor) = output
        && tensor.kind == F32
        && !transforms.basis(tensor).0
        && (!matches!(arithmetic, Arithmetic::PinnedSwift)
            || tensor
                .dimensions
                .first()
                .copied()
                .is_some_and(|cols| cols < 16))
    {
        return argmax_f32_plain_chunked(tensor, hidden, projection.matvec.row_parallelism());
    }
    let mut no_executor: Option<&mut (dyn crate::kernels::Pq2ProjectionExecutor + '_)> = None;
    project_shared_head(
        output,
        transforms,
        geometry,
        hidden,
        logits,
        projection,
        &mut no_executor,
    )?;
    argmax_lowest_id_parallel(logits, projection.matvec.row_parallelism())
}

fn argmax_f32_plain_chunked(
    tensor: &Tensor,
    hidden: &[f32],
    parallelism: &RowParallelism,
) -> Result<u32> {
    let (cols, rows, row_bytes) = crate::kernels::dimensions_geometry(tensor)?;
    if rows == 0 {
        return Err(invalid("MTP draft output head has zero rows"));
    }
    if cols != hidden.len() {
        return Err(invalid("MTP draft output head column width mismatch"));
    }
    let expected = cols
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| invalid("MTP draft output head byte overflow"))?;
    if row_bytes != expected {
        return Err(invalid("MTP draft output head row stride mismatch"));
    }
    let total_bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| invalid("MTP draft output head byte overflow"))?;
    let data = &*tensor.data;
    if data.len() < total_bytes {
        return Err(invalid("MTP draft output head data truncated"));
    }
    let chunk_rows = if parallelism.workers() <= 1 || rows < 64 {
        rows
    } else {
        rows.div_ceil(parallelism.workers()).max(1)
    };
    let chunk_count = rows.div_ceil(chunk_rows);
    let mut winners: Vec<Option<(u32, f32)>> = vec![None; chunk_count];
    parallelism.update_chunks(&mut winners, 1, |base_chunk, slot| {
        let start_row = base_chunk * chunk_rows;
        let end_row = start_row.saturating_add(chunk_rows).min(rows);
        let mut row_buf = Vec::new();
        row_buf.try_reserve_exact(cols)?;
        let mut best: Option<(u32, f32)> = None;
        for row_idx in start_row..end_row {
            let off = row_idx * row_bytes;
            let row_slice = &data[off..off + row_bytes];
            row_buf.clear();
            for chunk in row_slice.as_chunks::<4>().0 {
                let weight = f32::from_le_bytes(*chunk);
                if !weight.is_finite() {
                    return Err(invalid("nonfinite MTP output head weight"));
                }
                row_buf.push(weight);
            }
            let logit = crate::kernels::float_dot(&row_buf, hidden);
            if !logit.is_finite() {
                return Err(invalid("nonfinite MTP draft logit"));
            }
            let id = u32::try_from(row_idx)?;
            if best.is_none_or(|(_, best_val)| logit > best_val) {
                best = Some((id, logit));
            }
        }
        slot[0] = best;
        Ok(())
    })?;
    reduce_argmax_winners(&winners)
}

fn argmax_lowest_id_parallel(logits: &[f32], parallelism: &RowParallelism) -> Result<u32> {
    if logits.is_empty() {
        return Err(invalid("MTP draft logits are empty"));
    }
    if logits.len() < 4096 || parallelism.workers() <= 1 {
        return argmax_lowest_id(logits);
    }
    let chunk_len = logits.len().div_ceil(parallelism.workers()).max(1024);
    let chunk_count = logits.len().div_ceil(chunk_len);
    let mut winners: Vec<Option<(u32, f32)>> = vec![None; chunk_count];
    parallelism.update_chunks(&mut winners, 1, |base_chunk, slot| {
        let start = base_chunk * chunk_len;
        let end = start.saturating_add(chunk_len).min(logits.len());
        let mut best: Option<(u32, f32)> = None;
        for (offset, &val) in logits[start..end].iter().enumerate() {
            if !val.is_finite() {
                return Err(invalid("nonfinite MTP draft logit"));
            }
            let id = u32::try_from(start + offset)?;
            if best.is_none_or(|(_, best_val)| val > best_val) {
                best = Some((id, val));
            }
        }
        slot[0] = best;
        Ok(())
    })?;
    reduce_argmax_winners(&winners)
}

fn reduce_argmax_winners(winners: &[Option<(u32, f32)>]) -> Result<u32> {
    let mut best: Option<(u32, f32)> = None;
    for &(id, val) in winners.iter().flatten() {
        if best.is_none_or(|(_, best_val)| val > best_val) {
            best = Some((id, val));
        }
    }
    best.map(|(id, _)| id)
        .ok_or_else(|| invalid("MTP draft logits are empty"))
}

fn project_shared_head(
    output: &OutputHead,
    transforms: &Transforms,
    geometry: &Geometry,
    hidden: &[f32],
    logits: &mut Vec<f32>,
    projection: &mut ProjectionScratch,
    executor: &mut Option<&mut (dyn crate::kernels::Pq2ProjectionExecutor + '_)>,
) -> Result<()> {
    match output {
        OutputHead::Plain(tensor) => transforms.project_group_into_with_executor(
            [tensor],
            hidden,
            geometry,
            [logits],
            projection,
            executor,
        ),
        OutputHead::Trellis(weight) => crate::kernels::trellis::trellis_matvec_into(
            weight,
            hidden,
            logits,
            projection.matvec.requested_backend(),
            projection.matvec.row_parallelism(),
            &mut projection.trellis,
        ),
        OutputHead::TrellisBanded(head) => head.matvec_into(
            hidden,
            logits,
            projection.matvec.requested_backend(),
            projection.matvec.row_parallelism(),
            &mut projection.trellis,
        ),
    }
}

fn argmax_lowest_id(logits: &[f32]) -> Result<u32> {
    if logits.is_empty() {
        return Err(invalid("MTP draft logits are empty"));
    }
    let mut best_id = 0_usize;
    let mut best_val = logits[0];
    if !best_val.is_finite() {
        return Err(invalid("nonfinite MTP draft logit"));
    }
    for (idx, &val) in logits.iter().enumerate().skip(1) {
        if !val.is_finite() {
            return Err(invalid("nonfinite MTP draft logit"));
        }
        if val > best_val {
            best_val = val;
            best_id = idx;
        }
    }
    Ok(u32::try_from(best_id)?)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use bonsai_gguf::MetadataValue;

    use super::*;
    use crate::Decoder;
    use crate::graph::Qwen35;

    fn f32_tensor(name: &str, dimensions: &[usize], values: &[f32]) -> Tensor {
        Tensor {
            name: name.to_owned(),
            dimensions: dimensions.to_vec(),
            kind: F32,
            data: Arc::<[u8]>::from(
                values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .into(),
        }
    }

    fn q4_0_tensor(name: &str, cols: usize, rows: usize, scale_f16: u16, nibble: u8) -> Tensor {
        assert!(cols.is_multiple_of(32));
        let blocks_per_row = cols / 32;
        let mut block = [0_u8; 18];
        block[..2].copy_from_slice(&scale_f16.to_le_bytes());
        block[2..].fill(nibble);
        let data = block.repeat(blocks_per_row * rows);
        Tensor {
            name: name.to_owned(),
            dimensions: vec![cols, rows],
            kind: Q4_0,
            data: Arc::<[u8]>::from(data).into(),
        }
    }

    fn pq2_tensor(name: &str, cols: usize, rows: usize, scale_f16: u16, byte: u8) -> Tensor {
        assert!(cols.is_multiple_of(128));
        let blocks_per_row = cols / 128;
        let mut block = [byte; 34];
        block[..2].copy_from_slice(&scale_f16.to_le_bytes());
        let data = block.repeat(blocks_per_row * rows);
        Tensor {
            name: name.to_owned(),
            dimensions: vec![cols, rows],
            kind: PQ2,
            data: Arc::<[u8]>::from(data).into(),
        }
    }

    fn pattern(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        const TABLE: [f32; 8] = [0.25, -0.375, 0.5, -0.125, 0.3125, -0.25, 0.1875, -0.5];
        (0..len)
            .map(|i| TABLE[(i.wrapping_mul(5).wrapping_add(seed)) % TABLE.len()] * scale)
            .collect()
    }

    fn insert_mtp_f32(
        tensors: &mut BTreeMap<String, Tensor>,
        block_index: usize,
        emb: usize,
        ffn: usize,
        heads: usize,
        kv_heads: usize,
        head: usize,
    ) {
        let p = format!("blk.{block_index}.");
        let q_gate = heads * head * 2;
        let kv = kv_heads * head;
        let attn_in = heads * head;
        let mut insert = |suffix: &str, dims: &[usize], vals: Vec<f32>| {
            let name = format!("{p}{suffix}");
            tensors.insert(name.clone(), f32_tensor(&name, dims, &vals));
        };
        insert(
            "nextn.eh_proj.weight",
            &[2 * emb, emb],
            pattern(2 * emb * emb, 1, 0.5),
        );
        insert(
            "attn_q.weight",
            &[emb, q_gate],
            pattern(emb * q_gate, 2, 0.5),
        );
        insert("attn_k.weight", &[emb, kv], pattern(emb * kv, 3, 0.5));
        insert("attn_v.weight", &[emb, kv], pattern(emb * kv, 4, 0.5));
        insert(
            "attn_output.weight",
            &[attn_in, emb],
            pattern(attn_in * emb, 5, 0.5),
        );
        insert("ffn_gate.weight", &[emb, ffn], pattern(emb * ffn, 6, 0.5));
        insert("ffn_up.weight", &[emb, ffn], pattern(emb * ffn, 7, 0.5));
        insert("ffn_down.weight", &[ffn, emb], pattern(ffn * emb, 8, 0.5));
        insert("nextn.enorm.weight", &[emb], vec![1.0; emb]);
        insert("nextn.hnorm.weight", &[emb], vec![1.0; emb]);
        insert("nextn.shared_head_norm.weight", &[emb], vec![1.0; emb]);
        insert("attn_norm.weight", &[emb], vec![1.0; emb]);
        insert("attn_q_norm.weight", &[head], vec![1.0; head]);
        insert("attn_k_norm.weight", &[head], vec![1.0; head]);
        insert("post_attention_norm.weight", &[emb], vec![1.0; emb]);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Synthetic test builder populates all trunk and blk.64 MTP tensors explicitly."
    )]
    fn base_model_with_mtp(
        emb: usize,
        ffn: usize,
        heads: usize,
        kv_heads: usize,
        head: usize,
        vocab: usize,
        with_mtp_tensors: bool,
    ) -> Model {
        let metadata = BTreeMap::from([
            (
                "general.architecture".to_owned(),
                MetadataValue::from("qwen35"),
            ),
            ("qwen35.block_count".to_owned(), MetadataValue::from(2_u32)),
            (
                "qwen35.nextn_predict_layers".to_owned(),
                MetadataValue::from(1_u32),
            ),
            (
                "qwen35.context_length".to_owned(),
                MetadataValue::from(32_u32),
            ),
            (
                "qwen35.embedding_length".to_owned(),
                MetadataValue::from(u32::try_from(emb).unwrap_or(0)),
            ),
            (
                "qwen35.feed_forward_length".to_owned(),
                MetadataValue::from(u32::try_from(ffn).unwrap_or(0)),
            ),
            (
                "qwen35.attention.head_count".to_owned(),
                MetadataValue::from(u32::try_from(heads).unwrap_or(0)),
            ),
            (
                "qwen35.attention.head_count_kv".to_owned(),
                MetadataValue::from(u32::try_from(kv_heads).unwrap_or(0)),
            ),
            (
                "qwen35.attention.key_length".to_owned(),
                MetadataValue::from(u32::try_from(head).unwrap_or(0)),
            ),
            (
                "qwen35.attention.value_length".to_owned(),
                MetadataValue::from(u32::try_from(head).unwrap_or(0)),
            ),
            (
                "qwen35.attention.layer_norm_rms_epsilon".to_owned(),
                MetadataValue::from(1e-6_f32),
            ),
            (
                "qwen35.rope.dimension_count".to_owned(),
                MetadataValue::from(u32::try_from(head).unwrap_or(0)),
            ),
            (
                "qwen35.rope.dimension_sections".to_owned(),
                MetadataValue::from(vec![
                    u32::try_from(head / 2).unwrap_or(0),
                    0_u32,
                    0_u32,
                    0_u32,
                ]),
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
                "qwen35.attention.recurrent_layers".to_owned(),
                MetadataValue::from(vec![false, false]),
            ),
        ]);
        let q_gate = heads * head * 2;
        let kv = kv_heads * head;
        let attn_in = heads * head;
        let mut tensors = BTreeMap::new();
        let mut insert = |name: &str, dims: &[usize], vals: Vec<f32>| {
            tensors.insert(name.to_owned(), f32_tensor(name, dims, &vals));
        };
        insert(
            "token_embd.weight",
            &[emb, vocab],
            pattern(emb * vocab, 10, 0.5),
        );
        insert(
            "output.weight",
            &[emb, vocab],
            pattern(emb * vocab, 11, 0.5),
        );
        insert("output_norm.weight", &[emb], vec![1.0; emb]);
        insert("blk.0.attn_norm.weight", &[emb], vec![1.0; emb]);
        insert("blk.0.post_attention_norm.weight", &[emb], vec![1.0; emb]);
        insert(
            "blk.0.attn_q.weight",
            &[emb, q_gate],
            pattern(emb * q_gate, 12, 0.5),
        );
        insert(
            "blk.0.attn_k.weight",
            &[emb, kv],
            pattern(emb * kv, 13, 0.5),
        );
        insert(
            "blk.0.attn_v.weight",
            &[emb, kv],
            pattern(emb * kv, 14, 0.5),
        );
        insert(
            "blk.0.attn_output.weight",
            &[attn_in, emb],
            pattern(attn_in * emb, 15, 0.5),
        );
        insert("blk.0.attn_q_norm.weight", &[head], vec![1.0; head]);
        insert("blk.0.attn_k_norm.weight", &[head], vec![1.0; head]);
        insert(
            "blk.0.ffn_up.weight",
            &[emb, ffn],
            pattern(emb * ffn, 16, 0.5),
        );
        insert(
            "blk.0.ffn_gate.weight",
            &[emb, ffn],
            pattern(emb * ffn, 17, 0.5),
        );
        insert(
            "blk.0.ffn_down.weight",
            &[ffn, emb],
            pattern(ffn * emb, 18, 0.5),
        );
        if with_mtp_tensors {
            insert_mtp_f32(&mut tensors, 1, emb, ffn, heads, kv_heads, head);
        }
        Model {
            metadata,
            tensors,
            identity: "mtp-unit-fixture".to_owned(),
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Covers absent, partial, invalid-norm, F32, Q4_0, and PQ2 MTP loading paths in one fixture test."
    )]
    fn loads_f32_q4_0_and_pq2_mtp_blocks_and_handles_absent_and_partial() -> Result<()> {
        // Absent MTP tensors keep mtp_draft() == None and block_count untouched (trunk has 1 layer).
        let absent = Qwen35::new(base_model_with_mtp(4, 4, 2, 1, 4, 6, false), 16)?;
        assert!(absent.mtp_draft().is_none());
        assert_eq!(absent.layers.len(), 1);

        // Present F32 MTP block loads all 15 tensors cleanly.
        let mut f32_decoder = Qwen35::new(base_model_with_mtp(4, 4, 2, 1, 4, 6, true), 16)?;
        assert_eq!(f32_decoder.layers.len(), 1);
        assert_eq!(
            f32_decoder.mtp_draft().map(MtpDraftBlock::block_index),
            Some(1)
        );
        let mut pre_head = Vec::new();
        let mut trunk_logits = Vec::new();
        f32_decoder.evaluate_with_pre_head_into(1, &mut pre_head, Some(&mut trunk_logits))?;
        let mut draft_tokens = Vec::new();
        let mut last_hidden = Vec::new();
        f32_decoder.draft_mtp_chain_into(
            2,
            &pre_head,
            0,
            3,
            &[],
            &mut draft_tokens,
            &mut last_hidden,
        )?;
        assert_eq!(draft_tokens.len(), 3);
        assert_eq!(last_hidden.len(), 4);
        assert_eq!(
            f32_decoder.mtp_draft().map(MtpDraftBlock::position),
            Some(3)
        );

        // Checkpoint, truncate, restore, and reset preserve exact KV length.
        let cp = f32_decoder
            .mtp_draft()
            .ok_or_else(|| invalid("missing MTP draft"))?
            .checkpoint()?;
        assert_eq!(cp.position(), 3);
        f32_decoder
            .mtp_draft_mut()
            .ok_or_else(|| invalid("missing MTP draft"))?
            .truncate_to(1)?;
        assert_eq!(
            f32_decoder.mtp_draft().map(MtpDraftBlock::position),
            Some(1)
        );
        f32_decoder
            .mtp_draft_mut()
            .ok_or_else(|| invalid("missing MTP draft"))?
            .restore(&cp)?;
        assert_eq!(
            f32_decoder.mtp_draft().map(MtpDraftBlock::position),
            Some(3)
        );
        f32_decoder
            .mtp_draft_mut()
            .ok_or_else(|| invalid("missing MTP draft"))?
            .reset();
        assert_eq!(
            f32_decoder.mtp_draft().map(MtpDraftBlock::position),
            Some(0)
        );

        // Partial MTP block must fail closed.
        let mut partial = base_model_with_mtp(4, 4, 2, 1, 4, 6, true);
        partial.tensors.remove("blk.1.nextn.hnorm.weight");
        assert!(Qwen35::new(partial, 16).is_err());

        // Non-F32 norm must fail closed.
        let mut bad_norm = base_model_with_mtp(4, 4, 2, 1, 4, 6, true);
        bad_norm.tensors.insert(
            "blk.1.attn_norm.weight".to_owned(),
            Tensor {
                name: "blk.1.attn_norm.weight".to_owned(),
                dimensions: vec![4],
                kind: 1, // F16 rejected for MTP norms
                data: Arc::<[u8]>::from(vec![0_u8; 8]).into(),
            },
        );
        assert!(Qwen35::new(bad_norm, 16).is_err());

        // Q4_0 MTP matrices (matching real Bonsai 2.5 blk.64 format) load and execute.
        let mut q4_model = base_model_with_mtp(32, 32, 2, 1, 32, 6, true);
        let scale_half = 0x3400_u16; // 0.25 in F16
        for (suffix, cols, rows) in [
            ("nextn.eh_proj.weight", 64, 32),
            ("attn_q.weight", 32, 128),
            ("attn_k.weight", 32, 32),
            ("attn_v.weight", 32, 32),
            ("attn_output.weight", 64, 32),
            ("ffn_gate.weight", 32, 32),
            ("ffn_up.weight", 32, 32),
            ("ffn_down.weight", 32, 32),
        ] {
            let name = format!("blk.1.{suffix}");
            q4_model.tensors.insert(
                name.clone(),
                q4_0_tensor(&name, cols, rows, scale_half, 0x97),
            );
        }
        let mut q4_decoder = Qwen35::new(q4_model, 16)?;
        q4_decoder.evaluate_with_pre_head_into(0, &mut pre_head, None)?;
        q4_decoder.draft_mtp_chain_into(
            1,
            &pre_head,
            0,
            2,
            &[],
            &mut draft_tokens,
            &mut last_hidden,
        )?;
        assert_eq!(draft_tokens.len(), 2);
        assert!(last_hidden.iter().all(|v| v.is_finite()));

        // PQ2 MTP matrices also load and execute cleanly.
        let mut pq2_model = base_model_with_mtp(128, 128, 2, 1, 128, 6, true);
        for (suffix, cols, rows) in [
            ("nextn.eh_proj.weight", 256, 128),
            ("attn_q.weight", 128, 512),
            ("attn_k.weight", 128, 128),
            ("attn_v.weight", 128, 128),
            ("attn_output.weight", 256, 128),
            ("ffn_gate.weight", 128, 128),
            ("ffn_up.weight", 128, 128),
            ("ffn_down.weight", 128, 128),
        ] {
            let name = format!("blk.1.{suffix}");
            pq2_model.tensors.insert(
                name.clone(),
                pq2_tensor(&name, cols, rows, scale_half, 0x66),
            );
        }
        let mut pq2_decoder = Qwen35::new(pq2_model, 16)?;
        pq2_decoder.evaluate_with_pre_head_into(0, &mut pre_head, None)?;
        pq2_decoder.draft_mtp_chain_into(
            1,
            &pre_head,
            0,
            2,
            &[],
            &mut draft_tokens,
            &mut last_hidden,
        )?;
        assert_eq!(draft_tokens.len(), 2);
        assert!(last_hidden.iter().all(|v| v.is_finite()));

        // Trunk reset does not touch the standalone MTP block until caller resets it.
        q4_decoder.reset()?;
        assert_eq!(q4_decoder.mtp_draft().map(MtpDraftBlock::position), Some(2));
        q4_decoder
            .mtp_draft_mut()
            .ok_or_else(|| invalid("missing MTP draft"))?
            .reset();
        assert_eq!(q4_decoder.mtp_draft().map(MtpDraftBlock::position), Some(0));
        Ok(())
    }

    #[test]
    fn step_greedy_into_matches_full_logit_argmax_and_rejects_nonfinite() -> Result<()> {
        // Tied output rows (1, 3, and 5 share the exact maximum logit); lowest ID (1) must win.
        let emb = 4_usize;
        let vocab = 6_usize;
        let mut tied_out = vec![0.0_f32; emb * vocab];
        for r in [1_usize, 3, 5] {
            for c in 0..emb {
                tied_out[r * emb + c] = 2.0;
            }
        }
        let build_tied = || {
            let mut m = base_model_with_mtp(emb, 4, 2, 1, 4, vocab, true);
            m.tensors.insert(
                "token_embd.weight".to_owned(),
                f32_tensor("token_embd.weight", &[emb, vocab], &vec![1.0; emb * vocab]),
            );
            m.tensors.insert(
                "output.weight".to_owned(),
                f32_tensor("output.weight", &[emb, vocab], &tied_out),
            );
            m.tensors.insert(
                "blk.1.nextn.eh_proj.weight".to_owned(),
                f32_tensor(
                    "blk.1.nextn.eh_proj.weight",
                    &[2 * emb, emb],
                    &vec![0.5; 2 * emb * emb],
                ),
            );
            m
        };
        let mut dec_full = Qwen35::new(build_tied(), 16)?;
        let mut dec_greedy = Qwen35::new(build_tied(), 16)?;
        let pre_head = vec![0.5_f32; emb];
        let mut h_full = Vec::new();
        let mut h_greedy = Vec::new();
        let mut logits = Vec::new();
        dec_full.step_mtp_draft_into(0, &pre_head, 0, &mut h_full, Some(&mut logits))?;
        let expected_id = argmax_lowest_id(&logits)?;
        assert_eq!(expected_id, 1);

        let mtp = dec_greedy
            .mtp_draft
            .as_mut()
            .ok_or_else(|| invalid("missing MTP draft"))?;
        let greedy_id = mtp.step_greedy_into(
            &dec_greedy.embedding,
            &dec_greedy.output,
            &dec_greedy.transforms,
            0,
            &pre_head,
            0,
            &mut h_greedy,
        )?;
        assert_eq!(greedy_id, expected_id);
        assert_eq!(h_greedy, h_full);

        // Nonfinite output weight is rejected at model load before any MTP step executes.
        let mut bad_model = base_model_with_mtp(emb, 4, 2, 1, 4, vocab, true);
        let mut bad_out = vec![0.25_f32; emb * vocab];
        bad_out[2 * emb] = f32::NAN;
        bad_model.tensors.insert(
            "output.weight".to_owned(),
            f32_tensor("output.weight", &[emb, vocab], &bad_out),
        );
        assert!(Qwen35::new(bad_model, 16).is_err());

        // Nonfinite pre-head activation must return Err atomically without advancing MTP KV position.
        let bad_pre_head = vec![f32::NAN; emb];
        let mut dec_bad = Qwen35::new(build_tied(), 16)?;
        let mtp_bad = dec_bad
            .mtp_draft
            .as_mut()
            .ok_or_else(|| invalid("missing MTP draft"))?;
        let err = mtp_bad.step_greedy_into(
            &dec_bad.embedding,
            &dec_bad.output,
            &dec_bad.transforms,
            0,
            &bad_pre_head,
            0,
            &mut h_greedy,
        );
        assert!(err.is_err());
        assert_eq!(mtp_bad.position(), 0);
        assert_eq!(h_greedy, Vec::<f32>::new());

        // Infinity logit on large parallel-argmax path also fails and ties break on lowest ID.
        let mut vec_logits = vec![1.0_f32; 5000];
        vec_logits[123] = 9.0;
        vec_logits[4000] = 9.0;
        assert_eq!(
            argmax_lowest_id_parallel(&vec_logits, &RowParallelism::default())?,
            123
        );
        vec_logits[4999] = f32::INFINITY;
        assert!(argmax_lowest_id_parallel(&vec_logits, &RowParallelism::default()).is_err());
        Ok(())
    }

    #[test]
    fn grouped_six_head_mtp_attention_matches_scalar_reference_zero_ulp() -> Result<()> {
        let heads = 6_usize;
        let kv_heads = 1_usize;
        let head = 64_usize;
        let g = Geometry {
            embedding: 64,
            feed_forward: 64,
            heads,
            kv_heads,
            head,
            rope: head,
            rope_sections: [head / 2, 0, 0, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head: 2,
            ssm_keys: 1,
            ssm_values: 1,
            convolution: 2,
        };
        let mut keys = KvCache::new(kv_heads * head, 16)?;
        let mut values = KvCache::new(kv_heads * head, 16)?;
        for step in 0..4_usize {
            keys.reserve_append()?;
            values.reserve_append()?;
            let mut k = pattern(kv_heads * head, 10 + step, 0.5);
            let mut v = pattern(kv_heads * head, 20 + step, 0.5);
            assert!(round_f16_slice(&mut k));
            assert!(round_f16_slice(&mut v));
            keys.append(&k);
            values.append(&v);
        }
        let query = pattern(heads * head, 31, 0.5);
        let projected = pattern(2 * heads * head, 41, 0.5);
        let mut cur_k = pattern(kv_heads * head, 51, 0.5);
        let mut cur_v = pattern(kv_heads * head, 61, 0.5);
        assert!(round_f16_slice(&mut cur_k));
        assert!(round_f16_slice(&mut cur_v));

        let score_len = 5_usize;
        let scale = 1.0 / small_float(head)?.sqrt();
        let parallelism = RowParallelism::default();

        let mut scalar_out = vec![0.0_f32; heads * head];
        let mut scalar_scores = vec![0.0_f32; heads * score_len];
        attend_mtp_scalar(
            &g,
            Arithmetic::PinnedSwift,
            score_len,
            scale,
            heads / kv_heads,
            &keys,
            &values,
            &query,
            &projected,
            &cur_k,
            &cur_v,
            &mut scalar_out,
            &mut scalar_scores,
            &parallelism,
        )?;

        let mut grouped_out = vec![0.0_f32; heads * head];
        let mut grouped_scores = vec![0.0_f32; heads * score_len];
        let mut packed = vec![[0_u16; 6]; score_len];
        attention_six::attend_group::<6>(
            &g,
            0,
            &query,
            &projected,
            &keys,
            &values,
            &cur_k,
            &cur_v,
            &mut grouped_out,
            &mut grouped_scores,
            &mut packed,
            scale,
        )?;

        for (i, (&actual, &expected)) in grouped_out.iter().zip(&scalar_out).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "0-ULP mismatch at element {i}: grouped={actual} scalar={expected}"
            );
        }
        Ok(())
    }
}
