//! Deterministic suffix proposals coupled to the caller's actual target draws.

use super::{
    Arc, Cancellation, Completion, Decoder, Finish, FiniteLogits, Generation, GenerationPhase,
    GenerationTimings, Instant, MAX_SPECULATIVE_DRAFT_TOKENS, MediaSpan, MultimodalChunk, Prefill,
    PromptEndCapture, Result, Runtime, Sampler, SpeculativeStats, SuffixDraftConfig, VerifiedRound,
    check_deadline, invalid, measure,
};
use crate::speculative::{
    AdaptiveGateConfig, AdaptiveGateDecision, AdaptiveSpeculationGate, AdaptiveWidthController,
    MovingSourceCursor,
};
use std::time::Duration;

struct SampledSuffixEffects<'a, S: ?Sized, E> {
    sampler: &'a mut S,
    emit: E,
    timings: Option<&'a mut GenerationTimings>,
}

impl<S: ?Sized, E: FnMut(u32) -> Result<()>> SampledSuffixEffects<'_, S, E> {
    fn deliver(&mut self, token: u32, check: &(impl Fn() -> Result<()> + ?Sized)) -> Result<()> {
        check()?;
        measure(&mut self.timings, GenerationPhase::Callback, 1, || {
            (self.emit)(token)
        })?;
        check()
    }
}

struct SampledRound {
    emitted: usize,
    stopped: bool,
    eager_replay: Duration,
    batched: bool,
}

struct SuffixRoundSnapshot<C> {
    state: C,
    token_count: usize,
    logits: Arc<Vec<f32>>,
}

struct CarriedTokens {
    tokens: [u32; MAX_SPECULATIVE_DRAFT_TOKENS],
    len: usize,
}

impl CarriedTokens {
    const fn new() -> Self {
        Self {
            tokens: [0; MAX_SPECULATIVE_DRAFT_TOKENS],
            len: 0,
        }
    }

    fn as_slice(&self) -> &[u32] {
        &self.tokens[..self.len]
    }

    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    const fn clear(&mut self) {
        self.len = 0;
    }

    fn copy_from_slice(&mut self, src: &[u32]) -> Result<()> {
        if src.len() > self.tokens.len() {
            return Err(invalid("folded carried token count exceeds draft capacity"));
        }
        self.tokens[..src.len()].copy_from_slice(src);
        self.len = src.len();
        Ok(())
    }
}

impl<D: Decoder> Runtime<D> {
    /// Generate sampled tokens with deterministic prompt/history suffix proposals.
    ///
    /// The caller's actual sampler draws once from each target distribution. A
    /// proposal is accepted exactly when that draw equals the proposed token;
    /// otherwise the draw is already a sample from the conditional residual of
    /// the point-mass proposal. This needs neither a second sampler nor additional
    /// acceptance draws. It preserves the caller's filtering, penalties and RNG
    /// order when the opted-in batch decoder produces identical per-position
    /// logits. This contract does not apply to probabilistic learned drafters.
    ///
    /// Eligible two-through-eight-token blocks use the decoder's explicit batched
    /// capability. When the first target distribution is already available, a
    /// leading rejection or stop skips the batch. Rejection or a stop inside an
    /// evaluated block restores complete KV/recurrent/convolution state and
    /// replays only the accepted prefix.
    /// Simultaneous request and block checkpoints retain their full byte charge.
    /// Other decoders retain sequential target evaluation. No mode is selected
    /// automatically and this method establishes no measured speed benefit.
    ///
    /// Sampling, provisional callbacks, cancellation, deadlines, stop tokens and
    /// failed-request RNG recovery follow [`Self::generate_sampled_until`].
    /// A failed complete-state restore closes admission without retrying it.
    ///
    /// # Errors
    /// Returns the errors of [`Self::generate_sampled_until`], invalid suffix
    /// configuration, insufficient simultaneous checkpoint capacity or invalid
    /// batched decoder output.
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit suffix selection extends the established sampled deadline API."
    )]
    pub fn generate_sampled_speculative_until<S: Sampler + Clone>(
        &mut self,
        prompt: &[u32],
        options: &Generation,
        prefill: Prefill,
        suffix_config: SuffixDraftConfig,
        cancellation: &Cancellation,
        deadline: impl Into<Option<Instant>>,
        sampler: &mut S,
        emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<(Completion, SpeculativeStats)> {
        self.generate_sampled_speculative_with_gate_until(
            prompt,
            options,
            prefill,
            suffix_config,
            AdaptiveGateConfig::default(),
            cancellation,
            deadline,
            sampler,
            emit,
        )
    }

    /// Generate with sampled suffix verification and operation attribution.
    /// Batched evaluation counts include all submitted proposal rows, including rejects.
    ///
    /// # Errors
    /// Returns the errors of [`Self::generate_sampled_speculative_until`].
    #[expect(
        clippy::too_many_arguments,
        reason = "Optional attribution preserves explicit suffix, timing and callback ownership."
    )]
    pub fn generate_sampled_speculative_until_with_timings<S: Sampler + Clone>(
        &mut self,
        prompt: &[u32],
        options: &Generation,
        prefill: Prefill,
        suffix_config: SuffixDraftConfig,
        cancellation: &Cancellation,
        deadline: impl Into<Option<Instant>>,
        sampler: &mut S,
        timings: &mut GenerationTimings,
        emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<(Completion, SpeculativeStats)> {
        self.generate_sampled_speculative_with_chunks_until(
            prompt,
            &[],
            options,
            prefill,
            suffix_config,
            AdaptiveGateConfig::default(),
            cancellation,
            deadline,
            sampler,
            Some(timings),
            emit,
        )
    }

    /// Generate sampled tokens with bounded moving-cursor suffix proposals and an explicit
    /// [`AdaptiveGateConfig`].
    ///
    /// # Errors
    /// Returns the errors of [`Self::generate_sampled_speculative_until`] or an invalid
    /// [`AdaptiveGateConfig`].
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit adaptive gate selection extends the established sampled speculation API."
    )]
    pub fn generate_sampled_speculative_with_gate_until<S: Sampler + Clone>(
        &mut self,
        prompt: &[u32],
        options: &Generation,
        prefill: Prefill,
        suffix_config: SuffixDraftConfig,
        gate_config: AdaptiveGateConfig,
        cancellation: &Cancellation,
        deadline: impl Into<Option<Instant>>,
        sampler: &mut S,
        emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<(Completion, SpeculativeStats)> {
        self.generate_sampled_speculative_with_chunks_until(
            prompt,
            &[],
            options,
            prefill,
            suffix_config,
            gate_config,
            cancellation,
            deadline,
            sampler,
            None,
            emit,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Multimodal sampled speculation adds chunk payloads to the explicit deadline API."
    )]
    pub(crate) fn generate_sampled_speculative_with_chunks_until<S: Sampler + Clone>(
        &mut self,
        prompt: &[u32],
        chunks: &[MultimodalChunk<'_>],
        options: &Generation,
        prefill: Prefill,
        suffix_config: SuffixDraftConfig,
        gate_config: AdaptiveGateConfig,
        cancellation: &Cancellation,
        deadline: impl Into<Option<Instant>>,
        sampler: &mut S,
        timings: Option<&mut GenerationTimings>,
        emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<(Completion, SpeculativeStats)> {
        let deadline = deadline.into();
        self.generate_sampled_speculative_checked(
            prompt,
            chunks,
            options,
            prefill,
            suffix_config,
            gate_config,
            &|| check_deadline(cancellation, deadline, Instant::now()),
            SampledSuffixEffects {
                sampler,
                emit,
                timings,
            },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "The checked entry retains explicit suffix, gate, sampler and callback ownership."
    )]
    fn generate_sampled_speculative_checked<S: Sampler + Clone>(
        &mut self,
        prompt: &[u32],
        chunks: &[MultimodalChunk<'_>],
        options: &Generation,
        prefill: Prefill,
        suffix_config: SuffixDraftConfig,
        gate_config: AdaptiveGateConfig,
        check: &(impl Fn() -> Result<()> + ?Sized),
        mut effects: SampledSuffixEffects<'_, S, impl FnMut(u32) -> Result<()>>,
    ) -> Result<(Completion, SpeculativeStats)> {
        let started = effects.timings.as_deref_mut().map(|timings| {
            *timings = GenerationTimings::started(prompt.len());
            Instant::now()
        });
        let sampler_rollback = measure(
            &mut effects.timings,
            GenerationPhase::SamplerSnapshot,
            0,
            || Ok(effects.sampler.clone()),
        )?;
        let result = self.sampled_suffix_transaction(
            prompt,
            chunks,
            options,
            prefill,
            suffix_config,
            gate_config,
            check,
            &mut effects,
        );
        if result.is_err() {
            measure(
                &mut effects.timings,
                GenerationPhase::SamplerRestore,
                0,
                || {
                    *effects.sampler = sampler_rollback;
                    Ok(())
                },
            )?;
        }
        if let (Some(timings), Some(started)) = (effects.timings, started) {
            timings.total = started.elapsed();
            timings.succeeded = result.is_ok();
            timings.committed_generated_tokens = result
                .as_ref()
                .ok()
                .map(|(completion, _)| completion.generated_tokens);
        }
        result
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Keep transactional rollback explicit around suffix, gate, and folded decoder state."
    )]
    fn sampled_suffix_transaction(
        &mut self,
        prompt: &[u32],
        chunks: &[MultimodalChunk<'_>],
        options: &Generation,
        prefill: Prefill,
        suffix_config: SuffixDraftConfig,
        gate_config: AdaptiveGateConfig,
        check: &(impl Fn() -> Result<()> + ?Sized),
        effects: &mut SampledSuffixEffects<
            '_,
            impl Sampler + ?Sized,
            impl FnMut(u32) -> Result<()>,
        >,
    ) -> Result<(Completion, SpeculativeStats)> {
        if self.faulted {
            return Err(invalid(
                "native runtime requires reset after failed restoration",
            ));
        }
        suffix_config.validate()?;
        gate_config.validate()?;
        check()?;
        self.validate_request(prompt, options, prefill)?;
        super::validate_multimodal_chunks(prompt, chunks)?;
        check()?;
        let rollback = measure(
            &mut effects.timings,
            GenerationPhase::RollbackSnapshot,
            0,
            || self.capture_rollback_handle(check),
        )?;
        let rollback_bytes = rollback.extra_bytes();
        let mut prompt_end = None;
        let result = (|| {
            let mut prompt_end_capture = PromptEndCapture {
                reserved: rollback_bytes,
                slot: &mut prompt_end,
            };
            let (completion, stats) = self.generate_sampled_suffix_from_prompt(
                prompt,
                chunks,
                options,
                prefill,
                suffix_config,
                gate_config,
                check,
                effects,
                &mut prompt_end_capture,
            )?;
            check()?;
            let snapshot = if self.limits.checkpoints == 0 {
                None
            } else {
                let snapshot_reserved = rollback
                    .extra_bytes()
                    .saturating_add(prompt_end.as_ref().map_or(0, |s| s.bytes));
                let snapshot = measure(
                    &mut effects.timings,
                    GenerationPhase::CompletionSnapshot,
                    0,
                    || self.capture_reusable(snapshot_reserved, check),
                )
                .ok();
                check()?;
                snapshot
            };
            Ok((completion, stats, snapshot))
        })();
        match result {
            Ok((completion, stats, snapshot)) => {
                self.commit_prompt_end(prompt_end);
                self.commit_reusable_snapshot_as_clean(snapshot);
                self.recycle_rollback_handle(rollback);
                Ok((completion, stats))
            }
            Err(error) => {
                // A failed round restore is terminal. In particular, do not
                // retry another restoration on the same provisional decoder.
                self.clean_state = super::CleanState::Dirty;
                self.decoder.discard_folded_verification();
                let already_faulted = self.faulted;
                let restored = if already_faulted {
                    self.apply_rollback_history(rollback);
                    Ok(())
                } else {
                    self.faulted = true;
                    measure(
                        &mut effects.timings,
                        GenerationPhase::RollbackRestore,
                        0,
                        || self.restore_rollback_handle_inner(rollback),
                    )
                };
                restored?;
                if !already_faulted {
                    self.faulted = false;
                }
                self.recycle_optional_snapshot(prompt_end);
                Err(error)
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "The request checkpoint reservation accompanies explicit generation effects."
    )]
    fn generate_sampled_suffix_from_prompt(
        &mut self,
        prompt: &[u32],
        chunks: &[MultimodalChunk<'_>],
        options: &Generation,
        prefill: Prefill,
        suffix_config: SuffixDraftConfig,
        gate_config: AdaptiveGateConfig,
        check: &(impl Fn() -> Result<()> + ?Sized),
        effects: &mut SampledSuffixEffects<
            '_,
            impl Sampler + ?Sized,
            impl FnMut(u32) -> Result<()>,
        >,
        prompt_end: &mut PromptEndCapture<'_, D::Checkpoint>,
    ) -> Result<(Completion, SpeculativeStats)> {
        check()?;
        let incoming_spans: Vec<MediaSpan> = chunks.iter().map(|chunk| chunk.span).collect();
        let (reused, _) = measure(
            &mut effects.timings,
            GenerationPhase::PrefixPreparation,
            0,
            || self.prepare_prompt_prefix_with_media(prompt, &incoming_spans, true, None, check),
        )?;
        if let Some(timings) = effects.timings.as_deref_mut() {
            timings.reused_tokens = Some(reused);
        }
        check()?;
        let remaining = prompt.len() - reused;
        let capacity = self
            .decoder
            .batched_evaluation_capacity()
            .min(MAX_SPECULATIVE_DRAFT_TOKENS)
            .min(suffix_config.max_draft_tokens);
        // A folded correction anchor can hide the first target distribution
        // until its tile is evaluated. Reserve the worst case of a rejected tile
        // and a correction for the whole output cap, including a stop draw.
        let factor = if capacity >= 2 { capacity + 1 } else { 1 };
        let evaluations = options
            .max_tokens
            .checked_mul(factor)
            .and_then(|tokens| tokens.checked_add(usize::from(remaining > 0)))
            .ok_or_else(|| invalid("sampled speculative forward work overflow"))?;
        self.decoder
            .admit_work(remaining.saturating_sub(1), evaluations)?;
        self.decoder
            .reserve_request(prompt.len(), options.max_tokens);
        check()?;
        self.prefill_slice(
            prompt,
            reused,
            prompt.len(),
            true,
            chunks,
            prefill,
            &mut effects.timings,
            check,
        )?;
        self.maybe_capture_prompt_end_with_spans(
            prompt,
            &incoming_spans,
            prompt_end,
            &mut effects.timings,
            check,
        )?;
        let reserved = prompt_end
            .reserved
            .saturating_add(prompt_end.slot.as_ref().map_or(0, |s| s.bytes));
        let mut completion = Completion {
            prompt_tokens: prompt.len(),
            reused_tokens: reused,
            generated_tokens: 0,
            finish: Finish::Length,
        };
        let mut stats = SpeculativeStats::default();
        let mut storage = [0; MAX_SPECULATIVE_DRAFT_TOKENS];
        let mut cursor = MovingSourceCursor::new();
        let mut gate = AdaptiveSpeculationGate::new(gate_config)?;
        let mut width_ctrl = AdaptiveWidthController::new(
            gate_config.adaptive_width,
            capacity.max(1),
            gate_config.smoothing,
        )?;
        let folded_enabled = self.decoder.supports_folded_verification() && capacity >= 2;
        let mut pending_anchor: Option<u32> = None;
        let mut carried_tokens = CarriedTokens::new();
        let mut suffix_tree_synced = false;
        self.reserve_sampled_suffix_tokens(options.max_tokens)?;
        let mut batch_rows = Vec::new();
        if capacity >= 2 {
            batch_rows.try_reserve_exact(capacity)?;
        }

        while completion.generated_tokens < options.max_tokens {
            check()?;
            let remaining = options.max_tokens - completion.generated_tokens;

            if capacity >= 2 && gate.decide() == AdaptiveGateDecision::SerialBurst {
                self.flush_folded_and_anchor(
                    &mut pending_anchor,
                    &mut carried_tokens,
                    &mut batch_rows,
                    check,
                    &mut stats,
                    &mut gate,
                    &mut effects.timings,
                )?;
                let serial_start = Instant::now();
                let stopped = self.sampled_suffix_single(options, check, effects, &mut stats)?;
                let elapsed = serial_start.elapsed();
                gate.record_serial_step(elapsed);
                stats.sampled_suffix_costs.record_serial_step(elapsed);
                stats.record_adaptive_serial_burst(true);
                self.sync_suffix_tree_text_tokens(&mut suffix_tree_synced)?;
                cursor.observe_round(self.suffix_tree.history(), 0, 0, false);
                if stopped {
                    completion.finish = Finish::Stop;
                    break;
                }
                completion.generated_tokens += 1;
                continue;
            }

            let proposal_start = Instant::now();
            // A rejected tile restores at most to its already indexed round start.
            self.sync_suffix_tree_text_tokens(&mut suffix_tree_synced)?;
            let anchor_len = usize::from(pending_anchor.is_some());
            let active_cap = if gate_config.adaptive_width {
                capacity.min(width_ctrl.active_width())
            } else {
                capacity
            };
            let draft_limit = if folded_enabled {
                remaining.min(active_cap.saturating_sub(anchor_len))
            } else {
                remaining.min(active_cap.max(1))
            };
            let cursor_draft = if draft_limit > 0 {
                cursor.propose_with_tree(
                    &self.suffix_tree,
                    suffix_config,
                    draft_limit,
                    &mut storage,
                )?
            } else {
                crate::speculative::CursorDraft::default()
            };
            let proposal = proposal_start.elapsed();
            if cursor_draft.cursor_tokens > 0 {
                stats.record_cursor_draft(cursor_draft.cursor_tokens);
            }

            let block_len = anchor_len + cursor_draft.len;
            if folded_enabled && cursor_draft.len > 0 && block_len >= 2 {
                let mut block = [0_u32; MAX_SPECULATIVE_DRAFT_TOKENS];
                if let Some(anchor) = pending_anchor.take() {
                    block[0] = anchor;
                }
                block[anchor_len..block_len].copy_from_slice(&storage[..cursor_draft.len]);
                let verify_start = Instant::now();
                let (round, accepted_draft) = self.sampled_folded_round(
                    &mut carried_tokens,
                    &mut pending_anchor,
                    &mut batch_rows,
                    &block[..block_len],
                    anchor_len,
                    options,
                    check,
                    effects,
                    &mut stats,
                    &mut gate,
                )?;
                stats.sampled_suffix_costs.by_draft_width[cursor_draft.len - 1].record_round(
                    accepted_draft,
                    round.emitted,
                    proposal,
                    verify_start.elapsed(),
                    round.eager_replay,
                );
                if gate_config.adaptive_width {
                    let used_width = width_ctrl.active_width();
                    let next_width = width_ctrl.observe_round(cursor_draft.len, accepted_draft);
                    stats.record_adaptive_width_step(used_width, next_width);
                }
                self.sync_suffix_tree_text_tokens(&mut suffix_tree_synced)?;
                cursor.observe_round(
                    self.suffix_tree.history(),
                    cursor_draft.len,
                    accepted_draft,
                    false,
                );
                completion.generated_tokens += round.emitted;
                if round.stopped {
                    self.flush_folded_and_anchor(
                        &mut pending_anchor,
                        &mut carried_tokens,
                        &mut batch_rows,
                        check,
                        &mut stats,
                        &mut gate,
                        &mut effects.timings,
                    )?;
                    completion.finish = Finish::Stop;
                    break;
                }
                continue;
            }

            self.flush_folded_and_anchor(
                &mut pending_anchor,
                &mut carried_tokens,
                &mut batch_rows,
                check,
                &mut stats,
                &mut gate,
                &mut effects.timings,
            )?;

            if cursor_draft.len == 0 {
                let costs = &mut stats.sampled_suffix_costs;
                costs.unmatched_proposal = costs.unmatched_proposal.saturating_add(proposal);
                let serial_start = Instant::now();
                let stopped = self.sampled_suffix_single(options, check, effects, &mut stats)?;
                let elapsed = serial_start.elapsed();
                gate.record_serial_step(elapsed);
                stats.sampled_suffix_costs.record_serial_step(elapsed);
                self.sync_suffix_tree_text_tokens(&mut suffix_tree_synced)?;
                cursor.observe_round(self.suffix_tree.history(), 0, 0, false);
                if stopped {
                    completion.finish = Finish::Stop;
                    break;
                }
                completion.generated_tokens += 1;
                continue;
            }

            let verify_start = Instant::now();
            let draft_slice = &storage[..cursor_draft.len];
            let (round, accepted_draft) = self.sampled_suffix_round_with_outcome(
                draft_slice,
                &mut batch_rows,
                options,
                check,
                effects,
                &mut stats,
                reserved,
            )?;
            let verify = verify_start.elapsed();
            let verify_duration = if round.batched {
                verify
            } else {
                if !round.stopped {
                    gate.record_serial_step(verify);
                }
                Duration::ZERO
            };
            gate.record_verify_round(
                cursor_draft.len,
                accepted_draft,
                round.emitted,
                verify_duration,
                Duration::ZERO,
            );
            stats.sampled_suffix_costs.by_draft_width[cursor_draft.len - 1].record_round(
                accepted_draft,
                round.emitted,
                proposal,
                verify,
                round.eager_replay,
            );
            if gate_config.adaptive_width {
                let used_width = width_ctrl.active_width();
                let next_width = width_ctrl.observe_round(cursor_draft.len, accepted_draft);
                stats.record_adaptive_width_step(used_width, next_width);
            }
            self.sync_suffix_tree_text_tokens(&mut suffix_tree_synced)?;
            cursor.observe_round(
                self.suffix_tree.history(),
                cursor_draft.len,
                accepted_draft,
                false,
            );
            completion.generated_tokens += round.emitted;
            if round.stopped {
                completion.finish = Finish::Stop;
                break;
            }
            // The last accepted row is already the next target distribution.
            // Let the next suffix absorb that next draw into another shared
            // tile instead of forcing an ordinary one-token weight pass.
        }
        if gate_config.adaptive_width {
            stats.final_adaptive_draft_width = width_ctrl.active_width();
        }
        self.flush_folded_and_anchor(
            &mut pending_anchor,
            &mut carried_tokens,
            &mut batch_rows,
            check,
            &mut stats,
            &mut gate,
            &mut effects.timings,
        )?;
        Ok((completion, stats))
    }

    fn populate_batch_rows(&mut self, rows: &mut Vec<Vec<f32>>, count: usize) -> Result<()> {
        rows.clear();
        if rows.capacity() < count {
            rows.try_reserve_exact(count)?;
        }
        let available = self.batch_logits.len().min(count);
        let start = self.batch_logits.len() - available;
        rows.extend(self.batch_logits.drain(start..));
        Ok(())
    }

    fn recycle_batch_rows_in_place(&mut self, rows: &mut Vec<Vec<f32>>) {
        for row in rows.drain(..) {
            self.recycle_logits_row(row);
        }
    }

    fn evaluate_committed_anchor(
        &mut self,
        token: u32,
        check: &(impl Fn() -> Result<()> + ?Sized),
    ) -> Result<()> {
        check()?;
        let mut row = self.batch_logits.pop().unwrap_or_default();
        let row_cap_before = row.capacity();
        row.clear();
        if let Err(error) = check() {
            self.recycle_logits_row(row);
            return Err(error);
        }
        let evaluation = self
            .decoder
            .evaluate_finite_into(token, &mut row)
            .map(|logits| (logits.as_slice().as_ptr(), logits.as_slice().len()));
        self.reallocation_witness
            .record_logits(row_cap_before, row.capacity(), None);
        match evaluation {
            Ok((pointer, length)) => {
                if length != self.decoder.vocab_size()
                    || length != row.len()
                    || !std::ptr::eq(pointer, row.as_ptr())
                {
                    self.recycle_logits_row(row);
                    return Err(invalid("native decoder returned invalid anchor logits"));
                }
                if let Err(error) = check() {
                    self.recycle_logits_row(row);
                    return Err(error);
                }
                self.publish_logits_row(row);
                Ok(())
            }
            Err(error) => {
                self.recycle_logits_row(row);
                Err(error)
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Flushes carried tokens and any pending anchor with reusable batch row storage."
    )]
    fn flush_folded_and_anchor(
        &mut self,
        pending_anchor: &mut Option<u32>,
        carried_tokens: &mut CarriedTokens,
        rows: &mut Vec<Vec<f32>>,
        check: &(impl Fn() -> Result<()> + ?Sized),
        stats: &mut SpeculativeStats,
        gate: &mut AdaptiveSpeculationGate,
        timings: &mut Option<&mut GenerationTimings>,
    ) -> Result<()> {
        if let Some(anchor) = *pending_anchor
            && !carried_tokens.is_empty()
            && self.decoder.supports_folded_correction()
        {
            let start = Instant::now();
            self.evaluate_folded_rows(carried_tokens.as_slice(), &[anchor], rows, check, timings)?;
            if let Err(error) = self
                .decoder
                .commit_full_folded_verification(1)
                .and_then(|()| {
                    if self.decoder.has_pending_folded_verification() {
                        Err(invalid("folded correction left pending verification state"))
                    } else {
                        check()
                    }
                })
            {
                self.recycle_batch_rows_in_place(rows);
                return Err(error);
            }
            let Some(row) = rows.pop() else {
                self.recycle_batch_rows_in_place(rows);
                return Err(invalid("missing folded correction logits"));
            };
            self.recycle_batch_rows_in_place(rows);
            self.publish_logits_row(row);
            *pending_anchor = None;
            carried_tokens.clear();
            let elapsed = start.elapsed();
            let costs = &mut stats.sampled_suffix_costs;
            costs.correction_anchor = costs.correction_anchor.saturating_add(elapsed);
            stats.target_evaluations = stats.target_evaluations.saturating_add(1);
            // A combined carry and correction is not a serial decode sample.
            gate.charge_flush_overhead(elapsed);
            return Ok(());
        }
        if self.decoder.has_pending_folded_verification() {
            let flush_start = Instant::now();
            self.clean_state = super::CleanState::Dirty;
            self.decoder.flush_folded_verification(check)?;
            let elapsed = flush_start.elapsed();
            let costs = &mut stats.sampled_suffix_costs;
            costs.folded_flush = costs.folded_flush.saturating_add(elapsed);
            if !carried_tokens.is_empty() {
                stats.record_folded_flush();
                gate.charge_flush_overhead(elapsed);
            }
        }
        carried_tokens.clear();
        if let Some(anchor) = pending_anchor.take() {
            let serial_start = Instant::now();
            measure(timings, GenerationPhase::DecodeEvaluation, 1, || {
                self.evaluate_committed_anchor(anchor, check)
            })?;
            let elapsed = serial_start.elapsed();
            let costs = &mut stats.sampled_suffix_costs;
            costs.correction_anchor = costs.correction_anchor.saturating_add(elapsed);
            stats.target_evaluations = stats.target_evaluations.saturating_add(1);
            gate.record_serial_step(elapsed);
        }
        Ok(())
    }

    fn evaluate_folded_rows(
        &mut self,
        carried_tokens: &[u32],
        block: &[u32],
        rows: &mut Vec<Vec<f32>>,
        check: &(impl Fn() -> Result<()> + ?Sized),
        timings: &mut Option<&mut GenerationTimings>,
    ) -> Result<()> {
        check()?;
        self.populate_batch_rows(rows, block.len())?;
        let mut row_caps_before = [0_usize; MAX_SPECULATIVE_DRAFT_TOKENS];
        for (dst, row) in row_caps_before.iter_mut().zip(rows.iter()) {
            *dst = row.capacity();
        }
        let result = measure(
            timings,
            GenerationPhase::DecodeEvaluation,
            block.len(),
            || {
                self.clean_state = super::CleanState::Dirty;
                self.decoder.evaluate_verification_block_folded(
                    carried_tokens,
                    block,
                    rows,
                    check,
                )?;
                self.record_batch_row_witness(&row_caps_before, rows);
                check()?;
                if super::verification::has_invalid_batch_logits(&self.decoder, rows, block.len()) {
                    return Err(invalid("folded batched decoder returned invalid logits"));
                }
                Ok(())
            },
        );
        if let Err(error) = result {
            self.recycle_batch_rows_in_place(rows);
            return Err(error);
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Folded verification round preserves exact token, sampler, carry, and gate invariants."
    )]
    fn sampled_folded_round(
        &mut self,
        carried_tokens: &mut CarriedTokens,
        pending_anchor: &mut Option<u32>,
        rows: &mut Vec<Vec<f32>>,
        block: &[u32],
        anchor_len: usize,
        options: &Generation,
        check: &(impl Fn() -> Result<()> + ?Sized),
        effects: &mut SampledSuffixEffects<
            '_,
            impl Sampler + ?Sized,
            impl FnMut(u32) -> Result<()>,
        >,
        stats: &mut SpeculativeStats,
        gate: &mut AdaptiveSpeculationGate,
    ) -> Result<(SampledRound, usize)> {
        let verify_start = Instant::now();
        let draft = &block[anchor_len..];
        // With no unevaluated correction anchor, the first draw is already
        // available even when the recurrent state still has a carried prefix.
        let mut first_target = if anchor_len == 0 {
            Some(self.sampled_suffix_token(check, effects.sampler, &mut effects.timings)?)
        } else {
            None
        };
        if let Some(target) = first_target {
            let stopped = options.stop_tokens.contains(&target);
            if stopped || target != draft[0] {
                if !stopped {
                    self.reserve_sampled_suffix_tokens(1)?;
                    // Leave the existing carry intact for the next tile or flush.
                    self.tokens.push(target);
                    *pending_anchor = Some(target);
                    effects.deliver(target, check)?;
                }
                let emitted = usize::from(!stopped);
                stats.record_verified_round(VerifiedRound {
                    proposed: draft.len(),
                    accepted: 0,
                    verified: 1,
                    target_evaluations: 0,
                    rolled_back: false,
                    bonus_tokens: 0,
                    correction_tokens: u64::from(!stopped),
                    fallback_tokens: 0,
                    replay_tokens: 0,
                });
                gate.record_verify_round(draft.len(), 0, emitted, Duration::ZERO, Duration::ZERO);
                return Ok((
                    SampledRound {
                        emitted,
                        stopped,
                        eager_replay: Duration::ZERO,
                        batched: false,
                    },
                    0,
                ));
            }
        }
        self.reserve_sampled_suffix_tokens(block.len())?;
        self.evaluate_folded_rows(
            carried_tokens.as_slice(),
            block,
            rows,
            check,
            &mut effects.timings,
        )?;

        if anchor_len == 1 {
            self.publish_logits_row(std::mem::take(&mut rows[0]));
        }

        let mut accepted = 0_usize;
        for (index, &candidate) in draft.iter().enumerate() {
            let target = match first_target.take() {
                Some(target) => target,
                None => self.sampled_suffix_token(check, effects.sampler, &mut effects.timings)?,
            };
            let stopped = options.stop_tokens.contains(&target);
            if stopped || target != candidate {
                let kept = anchor_len + accepted;
                self.clean_state = super::CleanState::Dirty;
                self.decoder.commit_folded_verification(kept)?;
                carried_tokens.copy_from_slice(&block[..kept])?;
                if kept > 0 {
                    stats.record_folded_carry(kept);
                }
                self.recycle_batch_rows_in_place(rows);
                if !stopped {
                    self.tokens.push(target);
                    *pending_anchor = Some(target);
                    effects.deliver(target, check)?;
                }
                let emitted = accepted + usize::from(!stopped);
                stats.record_verified_round(VerifiedRound {
                    proposed: draft.len(),
                    accepted,
                    verified: draft.len(),
                    target_evaluations: block.len(),
                    rolled_back: false,
                    bonus_tokens: 0,
                    correction_tokens: u64::from(!stopped),
                    fallback_tokens: 0,
                    replay_tokens: 0,
                });
                gate.record_verify_round(
                    draft.len(),
                    accepted,
                    emitted,
                    verify_start.elapsed(),
                    Duration::ZERO,
                );
                return Ok((
                    SampledRound {
                        emitted,
                        stopped,
                        eager_replay: Duration::ZERO,
                        batched: true,
                    },
                    accepted,
                ));
            }
            self.tokens.push(candidate);
            self.publish_logits_row(std::mem::take(&mut rows[anchor_len + index]));
            accepted += 1;
            effects.deliver(candidate, check)?;
        }

        let kept = block.len();
        self.clean_state = super::CleanState::Dirty;
        self.decoder.commit_full_folded_verification(kept)?;
        carried_tokens.clear();
        if self.decoder.has_pending_folded_verification() {
            carried_tokens.copy_from_slice(block)?;
        }
        self.recycle_batch_rows_in_place(rows);
        stats.record_verified_round(VerifiedRound {
            proposed: draft.len(),
            accepted,
            verified: draft.len(),
            target_evaluations: block.len(),
            rolled_back: false,
            bonus_tokens: 0,
            correction_tokens: 0,
            fallback_tokens: 0,
            replay_tokens: 0,
        });
        gate.record_verify_round(
            draft.len(),
            accepted,
            draft.len(),
            verify_start.elapsed(),
            Duration::ZERO,
        );
        Ok((
            SampledRound {
                emitted: draft.len(),
                stopped: false,
                eager_replay: Duration::ZERO,
                batched: true,
            },
            accepted,
        ))
    }

    fn sampled_suffix_token(
        &self,
        check: &(impl Fn() -> Result<()> + ?Sized),
        sampler: &mut (impl Sampler + ?Sized),
        timings: &mut Option<&mut GenerationTimings>,
    ) -> Result<u32> {
        check()?;
        let token = measure(timings, GenerationPhase::Sampling, 1, || {
            sampler.sample_finite(FiniteLogits::from_validated(&self.logits)?)
        })?;
        check()?;
        if !usize::try_from(token).is_ok_and(|value| value < self.decoder.vocab_size()) {
            return Err(invalid(
                "native sampler returned an out-of-vocabulary token",
            ));
        }
        Ok(token)
    }

    fn sampled_suffix_single(
        &mut self,
        options: &Generation,
        check: &(impl Fn() -> Result<()> + ?Sized),
        effects: &mut SampledSuffixEffects<
            '_,
            impl Sampler + ?Sized,
            impl FnMut(u32) -> Result<()>,
        >,
        stats: &mut SpeculativeStats,
    ) -> Result<bool> {
        let token = self.sampled_suffix_token(check, effects.sampler, &mut effects.timings)?;
        if options.stop_tokens.contains(&token) {
            return Ok(true);
        }
        self.evaluate_sampled_suffix_token(token, check, &mut effects.timings)?;
        stats.record_verified_round(VerifiedRound {
            proposed: 0,
            accepted: 0,
            verified: 0,
            target_evaluations: 1,
            rolled_back: false,
            bonus_tokens: 0,
            correction_tokens: 0,
            fallback_tokens: 1,
            replay_tokens: 0,
        });
        effects.deliver(token, check)?;
        Ok(false)
    }

    fn evaluate_sampled_suffix_token(
        &mut self,
        token: u32,
        check: &(impl Fn() -> Result<()> + ?Sized),
        timings: &mut Option<&mut GenerationTimings>,
    ) -> Result<()> {
        measure(timings, GenerationPhase::DecodeEvaluation, 1, || {
            self.evaluate(token, check)
        })
    }

    fn reserve_sampled_suffix_tokens(&mut self, count: usize) -> Result<()> {
        let cap_before = self.tokens.capacity();
        self.tokens.try_reserve(count)?;
        if self.tokens.capacity() > cap_before {
            self.reallocation_witness.growth_reallocations = self
                .reallocation_witness
                .growth_reallocations
                .saturating_add(1);
        }
        Ok(())
    }

    fn prepare_sampled_suffix_batch(
        &mut self,
        draft: &[u32],
        rows: &mut Vec<Vec<f32>>,
        check: &(impl Fn() -> Result<()> + ?Sized),
        reserved: usize,
        timings: &mut Option<&mut GenerationTimings>,
    ) -> Result<Option<SuffixRoundSnapshot<D::Checkpoint>>> {
        if draft.len() < 2 || draft.len() > self.decoder.batched_evaluation_capacity() {
            return Ok(None);
        }
        self.reserve_sampled_suffix_tokens(draft.len())?;
        // A verifier round only appends token IDs and cannot change media spans.
        // The outer request checkpoint still owns the history and media copies.
        let bytes = self
            .logits_snapshot_bytes()?
            .checked_add(self.decoder.checkpoint_bytes())
            .and_then(|bytes| bytes.checked_add(size_of::<SuffixRoundSnapshot<D::Checkpoint>>()))
            .ok_or_else(|| invalid("native checkpoint byte count overflow"))?;
        self.check_transient_checkpoint_budget(reserved, bytes)?;
        let checkpoint = SuffixRoundSnapshot {
            state: measure(timings, GenerationPhase::RollbackSnapshot, 0, || {
                self.capture_decoder_checkpoint(check)
            })?,
            token_count: self.tokens.len(),
            logits: Arc::clone(&self.logits),
        };
        self.populate_batch_rows(rows, draft.len())?;
        let mut row_caps_before = [0_usize; MAX_SPECULATIVE_DRAFT_TOKENS];
        for (dst, row) in row_caps_before.iter_mut().zip(rows.iter()) {
            *dst = row.capacity();
        }
        let evaluation = measure(
            timings,
            GenerationPhase::DecodeEvaluation,
            draft.len(),
            || {
                check()?;
                self.clean_state = super::CleanState::Dirty;
                self.decoder.evaluate_batch_into(draft, rows, check)?;
                self.record_batch_row_witness(&row_caps_before, rows);
                check()?;
                if super::verification::has_invalid_batch_logits(&self.decoder, rows, draft.len()) {
                    return Err(invalid("batched decoder returned invalid logits"));
                }
                Ok(())
            },
        );
        if let Err(error) = evaluation {
            self.recycle_sampled_suffix_snapshot(checkpoint);
            self.recycle_batch_rows_in_place(rows);
            return Err(error);
        }
        Ok(Some(checkpoint))
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Keeps acceptance, target replay, provisional delivery and work accounting together."
    )]
    fn sampled_suffix_round_with_outcome(
        &mut self,
        draft: &[u32],
        rows: &mut Vec<Vec<f32>>,
        options: &Generation,
        check: &(impl Fn() -> Result<()> + ?Sized),
        effects: &mut SampledSuffixEffects<
            '_,
            impl Sampler + ?Sized,
            impl FnMut(u32) -> Result<()>,
        >,
        stats: &mut SpeculativeStats,
        reserved: usize,
    ) -> Result<(SampledRound, usize)> {
        let first_target =
            self.sampled_suffix_token(check, effects.sampler, &mut effects.timings)?;
        let batch = if first_target == draft[0] && !options.stop_tokens.contains(&first_target) {
            self.prepare_sampled_suffix_batch(draft, rows, check, reserved, &mut effects.timings)?
        } else {
            None
        };
        let batched = batch.is_some();
        let batch_evals = usize::from(batched) * draft.len();
        let mut sequential_evals = 0_usize;
        let mut accepted = 0_usize;
        for (index, &candidate) in draft.iter().enumerate() {
            let target = if index == 0 {
                first_target
            } else {
                self.sampled_suffix_token(check, effects.sampler, &mut effects.timings)?
            };
            let stopped = options.stop_tokens.contains(&target);
            if stopped || target != candidate {
                let replay_start = Instant::now();
                let (rolled_back, mut replay_tokens) = if let Some(checkpoint) = batch {
                    self.recycle_batch_rows_in_place(rows);
                    self.sampled_suffix_restore(
                        checkpoint,
                        &draft[..index],
                        check,
                        &mut effects.timings,
                    )?;
                    sequential_evals += index;
                    (true, index)
                } else {
                    (false, 0_usize)
                };
                if !stopped {
                    self.evaluate_sampled_suffix_token(target, check, &mut effects.timings)?;
                    sequential_evals += 1;
                    if rolled_back {
                        replay_tokens += 1;
                    }
                }
                let eager_replay = if rolled_back {
                    replay_start.elapsed()
                } else {
                    Duration::ZERO
                };
                if !stopped {
                    effects.deliver(target, check)?;
                }
                stats.record_verified_round(VerifiedRound {
                    proposed: draft.len(),
                    accepted,
                    verified: batch_evals.max(index + 1),
                    target_evaluations: batch_evals + sequential_evals,
                    rolled_back,
                    bonus_tokens: 0,
                    correction_tokens: u64::from(!stopped),
                    fallback_tokens: 0,
                    replay_tokens,
                });
                return Ok((
                    SampledRound {
                        emitted: index + usize::from(!stopped),
                        stopped,
                        eager_replay,
                        batched,
                    },
                    accepted,
                ));
            }
            if batched {
                self.tokens.push(candidate);
                self.publish_logits_row(std::mem::take(&mut rows[index]));
            } else {
                self.evaluate_sampled_suffix_token(candidate, check, &mut effects.timings)?;
                sequential_evals += 1;
            }
            accepted += 1;
            effects.deliver(candidate, check)?;
        }
        if let Some(checkpoint) = batch {
            self.recycle_sampled_suffix_snapshot(checkpoint);
            self.recycle_batch_rows_in_place(rows);
        }
        stats.record_verified_round(VerifiedRound {
            proposed: draft.len(),
            accepted,
            verified: draft.len(),
            target_evaluations: batch_evals + sequential_evals,
            rolled_back: false,
            bonus_tokens: 0,
            correction_tokens: 0,
            fallback_tokens: 0,
            replay_tokens: 0,
        });
        Ok((
            SampledRound {
                emitted: draft.len(),
                stopped: false,
                eager_replay: Duration::ZERO,
                batched,
            },
            accepted,
        ))
    }

    fn sampled_suffix_restore(
        &mut self,
        checkpoint: SuffixRoundSnapshot<D::Checkpoint>,
        accepted: &[u32],
        check: &(impl Fn() -> Result<()> + ?Sized),
        timings: &mut Option<&mut GenerationTimings>,
    ) -> Result<()> {
        let SuffixRoundSnapshot {
            state,
            token_count,
            logits,
        } = checkpoint;
        self.faulted = true;
        self.clean_state = super::CleanState::Dirty;
        let restored = measure(timings, GenerationPhase::RollbackRestore, 0, || {
            self.decoder.restore(&state)
        });
        self.tokens.truncate(token_count);
        let previous_logits = std::mem::replace(&mut self.logits, logits);
        restored?;
        self.faulted = false;
        self.recycle_checkpoint(state);
        self.recycle_logits(previous_logits);
        check()?;
        for &token in accepted {
            self.evaluate_sampled_suffix_token(token, check, timings)?;
        }
        Ok(())
    }

    fn recycle_sampled_suffix_snapshot(&mut self, checkpoint: SuffixRoundSnapshot<D::Checkpoint>) {
        self.recycle_checkpoint(checkpoint.state);
        self.recycle_logits(checkpoint.logits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::Limits;
    use crate::speculative::SuffixDrafter;
    use std::cell::Cell;
    use std::rc::Rc;

    const PROMPT: [u32; 12] = [0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0];
    const MATCHED: [u32; 6] = [0, 1, 2, 0, 0, 1];

    #[derive(Clone, Debug, Default, Eq, PartialEq)]
    struct HybridState {
        tokens: Vec<u32>,
        recurrent: u64,
        convolution: [u32; 3],
    }

    #[derive(Default)]
    struct BatchControl {
        state: HybridState,
        capacity: usize,
        batches: usize,
        restores: usize,
        malformed: bool,
        fail_restore: bool,
        fail_replay: bool,
        cancel_replay: Option<Cancellation>,
        admitted: Cell<Option<(usize, usize)>>,
    }

    impl Decoder for BatchControl {
        type Checkpoint = HybridState;

        fn identity(&self) -> &'static str {
            "sampled-suffix-hybrid-control"
        }
        fn vocab_size(&self) -> usize {
            4
        }
        fn checkpoint_bytes(&self) -> usize {
            256
        }
        fn admit_work(&self, ingest: usize, evaluate: usize) -> Result<()> {
            self.admitted.set(Some((ingest, evaluate)));
            Ok(())
        }
        fn reset(&mut self) -> Result<()> {
            self.state = HybridState::default();
            Ok(())
        }
        fn evaluate(&mut self, token: u32) -> Result<Vec<f32>> {
            if self.fail_replay && self.restores == 1 {
                return Err(invalid("injected accepted-prefix replay failure"));
            }
            if self.restores == 1
                && let Some(cancellation) = &self.cancel_replay
            {
                cancellation.cancel();
            }
            self.state.tokens.push(token);
            self.state.recurrent = self
                .state
                .recurrent
                .wrapping_mul(17)
                .wrapping_add(u64::from(token) + 1);
            self.state.convolution.rotate_left(1);
            self.state.convolution[2] = token;
            let value = f32::from(u8::try_from(self.state.recurrent & 255)?);
            Ok(vec![value, value * 0.5, -value, value * -0.5])
        }
        fn batched_evaluation_capacity(&self) -> usize {
            self.capacity
        }
        fn evaluate_batch_into(
            &mut self,
            tokens: &[u32],
            rows: &mut Vec<Vec<f32>>,
            check: &(impl Fn() -> Result<()> + ?Sized),
        ) -> Result<()> {
            self.batches += 1;
            rows.clear();
            for &token in tokens {
                check()?;
                rows.push(self.evaluate(token)?);
                check()?;
            }
            if self.malformed {
                let last = rows.len() - 1;
                rows[last][0] = f32::NAN;
            }
            Ok(())
        }
        fn checkpoint(&self) -> Result<Self::Checkpoint> {
            Ok(self.state.clone())
        }
        fn restore(&mut self, checkpoint: &Self::Checkpoint) -> Result<()> {
            self.restores += 1;
            if self.fail_restore {
                return Err(invalid("injected complete-state restore failure"));
            }
            self.state = checkpoint.clone();
            Ok(())
        }
    }

    #[derive(Clone, Default)]
    struct ScriptSampler {
        script: Vec<u32>,
        draws: usize,
        observed: Vec<Vec<u32>>,
        signal: Option<Rc<Cell<usize>>>,
        cancel: Option<Cancellation>,
    }

    impl Sampler for ScriptSampler {
        fn sample(&mut self, logits: &[f32]) -> Result<u32> {
            self.observed
                .push(logits.iter().map(|value| value.to_bits()).collect());
            let token = self.script[self.draws];
            self.draws += 1;
            if let Some(signal) = &self.signal {
                signal.set(self.draws);
            }
            if let Some(cancellation) = &self.cancel {
                cancellation.cancel();
            }
            Ok(token)
        }
    }

    fn runtime(capacity: usize) -> Result<Runtime<BatchControl>> {
        Runtime::new(
            BatchControl {
                capacity,
                ..BatchControl::default()
            },
            Limits {
                context_tokens: 64,
                checkpoints: 0,
                checkpoint_bytes: 65_536,
            },
        )
    }

    fn suffix() -> Result<SuffixDraftConfig> {
        let config = SuffixDraftConfig::new(1, 8, 4)?;
        // Repeated single tokens select a more recent one-token overlapping
        // continuation. This period-four history really proposes four tokens.
        assert_eq!(SuffixDrafter::propose(&PROMPT, config, 4)?, MATCHED[..4]);
        Ok(config)
    }

    fn assert_width_accounting(stats: &SpeculativeStats, emitted: usize) {
        let by_width = &stats.sampled_suffix_costs.by_draft_width;
        assert_eq!(
            by_width.iter().map(|width| width.rounds).sum::<usize>(),
            stats.draft_rounds
        );
        assert_eq!(
            by_width
                .iter()
                .map(|width| width.emitted_tokens)
                .sum::<usize>()
                + usize::try_from(stats.fallback_tokens).unwrap_or(0),
            emitted
        );
        for (position, &total) in stats.position_accepted.iter().enumerate() {
            let through_position = by_width
                .iter()
                .map(|width| width.accepted_through[position])
                .sum::<usize>();
            assert_eq!(u64::try_from(through_position), Ok(total));
        }
    }

    #[test]
    fn timed_sampled_suffix_attributes_proposal_rows_and_failed_delivery() -> Result<()> {
        for fail_delivery in [false, true] {
            let mut runtime = runtime(8)?;
            let mut script = MATCHED[..4].to_vec();
            script[1] = 3;
            let mut sampler = ScriptSampler {
                script,
                ..ScriptSampler::default()
            };
            let mut timings = GenerationTimings::default();
            let result = runtime.generate_sampled_speculative_until_with_timings(
                &PROMPT,
                &Generation {
                    max_tokens: 4,
                    stop_tokens: Vec::new(),
                },
                Prefill::default(),
                suffix()?,
                &Cancellation::default(),
                None,
                &mut sampler,
                &mut timings,
                |_| {
                    if fail_delivery {
                        Err(invalid("injected delivery failure"))
                    } else {
                        Ok(())
                    }
                },
            );
            assert!(timings.entered);
            assert_eq!(timings.prompt_tokens, PROMPT.len());
            assert_eq!(timings.reused_tokens, Some(0));
            assert_eq!(timings.succeeded, !fail_delivery);
            assert_eq!(
                timings
                    .phase(GenerationPhase::PrefillEvaluation)
                    .completed_calls,
                1
            );
            let decode = timings.phase(GenerationPhase::DecodeEvaluation);
            if fail_delivery {
                assert!(result.is_err());
                assert_eq!(timings.committed_generated_tokens, None);
                assert_eq!(decode.completed_tokens_lower_bound, 4);
                assert!(
                    timings
                        .phase(GenerationPhase::Callback)
                        .partial_progress_unknown
                );
                assert_eq!(
                    timings
                        .phase(GenerationPhase::RollbackRestore)
                        .completed_calls,
                    1
                );
                assert_eq!(
                    timings
                        .phase(GenerationPhase::SamplerRestore)
                        .completed_calls,
                    1
                );
                assert_eq!(sampler.draws, 0);
                assert_eq!(runtime.decoder.state, HybridState::default());
            } else {
                let (completion, stats) = result?;
                assert_eq!(
                    timings.committed_generated_tokens,
                    Some(completion.generated_tokens)
                );
                assert_eq!(
                    decode.completed_tokens_lower_bound,
                    stats.target_evaluations
                );
                assert_eq!(timings.phase(GenerationPhase::Sampling).completed_calls, 4);
                assert_eq!(timings.phase(GenerationPhase::Callback).completed_calls, 4);
            }
        }
        Ok(())
    }

    #[test]
    fn sampled_suffix_matches_target_draws_logits_and_full_state_at_every_rejection() -> Result<()>
    {
        for capacity in [0, 8] {
            for rejected in 0..=4 {
                let mut ordinary = runtime(capacity)?;
                let mut speculative = runtime(capacity)?;
                // Simulate the retained index after an edited or rolled-back request.
                // The first verification must find PROMPT's actual continuation.
                speculative.suffix_tree.sync(&[3; PROMPT.len() + 2])?;
                let mut script = (0..16).map(|index| MATCHED[index % 4]).collect::<Vec<_>>();
                if rejected < 4 {
                    script[rejected] = 3;
                }
                let mut expected_sampler = ScriptSampler {
                    script,
                    ..ScriptSampler::default()
                };
                let mut actual_sampler = expected_sampler.clone();
                let mut expected = Vec::new();
                let mut actual = Vec::new();
                let options = Generation {
                    max_tokens: 16,
                    stop_tokens: Vec::new(),
                };
                let deadline = Instant::now() + Duration::from_secs(60);
                let expected_completion = ordinary.generate_sampled_until(
                    &PROMPT,
                    &options,
                    Prefill::default(),
                    &Cancellation::default(),
                    deadline,
                    &mut expected_sampler,
                    |token| {
                        expected.push(token);
                        Ok(())
                    },
                )?;
                let (actual_completion, stats) = speculative.generate_sampled_speculative_until(
                    &PROMPT,
                    &options,
                    Prefill::default(),
                    suffix()?,
                    &Cancellation::default(),
                    deadline,
                    &mut actual_sampler,
                    |token| {
                        actual.push(token);
                        Ok(())
                    },
                )?;
                assert_eq!(actual_completion, expected_completion);
                assert_eq!(actual, expected);
                assert_eq!(actual_sampler.draws, expected_sampler.draws);
                assert_eq!(actual_sampler.observed, expected_sampler.observed);
                assert_eq!(speculative.tokens, ordinary.tokens);
                assert_eq!(speculative.logits, ordinary.logits);
                assert_eq!(speculative.decoder.state, ordinary.decoder.state);
                assert!(stats.target_evaluations >= actual.len());
                assert_width_accounting(&stats, actual.len());
                assert_eq!(speculative.decoder.batches > 0, capacity > 0);
                if capacity > 0 && rejected == 4 {
                    assert_eq!(speculative.decoder.batches, 4);
                    assert_eq!(stats.target_evaluations, 16);
                    assert_eq!(stats.rollback_restores, 0);
                    assert_eq!(stats.sampled_suffix_costs.by_draft_width[3].rounds, 4);
                }
                if capacity > 0 && (1..4).contains(&rejected) {
                    assert!(stats.rollback_restores > 0);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sampled_suffix_stop_inside_each_tile_excludes_stop_from_complete_state() -> Result<()> {
        for stop_at in 0..=4 {
            let mut ordinary = runtime(8)?;
            let mut speculative = runtime(8)?;
            let mut script = MATCHED.to_vec();
            script[stop_at] = 3;
            let mut expected_sampler = ScriptSampler {
                script,
                ..ScriptSampler::default()
            };
            let mut actual_sampler = expected_sampler.clone();
            let mut expected = Vec::new();
            let mut actual = Vec::new();
            let options = Generation {
                max_tokens: 6,
                stop_tokens: vec![3],
            };
            let deadline = Instant::now() + Duration::from_secs(60);
            let expected_completion = ordinary.generate_sampled_until(
                &PROMPT,
                &options,
                Prefill::default(),
                &Cancellation::default(),
                deadline,
                &mut expected_sampler,
                |token| {
                    expected.push(token);
                    Ok(())
                },
            )?;
            let (actual_completion, _) = speculative.generate_sampled_speculative_until(
                &PROMPT,
                &options,
                Prefill::default(),
                suffix()?,
                &Cancellation::default(),
                deadline,
                &mut actual_sampler,
                |token| {
                    actual.push(token);
                    Ok(())
                },
            )?;
            assert_eq!(actual_completion, expected_completion);
            assert_eq!(actual_completion.finish, Finish::Stop);
            assert_eq!(actual_completion.generated_tokens, stop_at);
            assert_eq!(actual, expected);
            assert_eq!(actual_sampler.draws, stop_at + 1);
            assert_eq!(actual_sampler.observed, expected_sampler.observed);
            assert_eq!(speculative.tokens, ordinary.tokens);
            assert_eq!(speculative.logits, ordinary.logits);
            assert_eq!(speculative.decoder.state, ordinary.decoder.state);
        }
        Ok(())
    }

    #[test]
    fn sampled_suffix_matching_stop_skips_the_entire_proposed_suffix() -> Result<()> {
        let mut speculative = runtime(8)?;
        let mut sampler = ScriptSampler {
            script: vec![0],
            ..ScriptSampler::default()
        };
        let (completion, stats) = speculative.generate_sampled_speculative_until(
            &PROMPT,
            &Generation {
                max_tokens: 4,
                stop_tokens: vec![0],
            },
            Prefill::default(),
            suffix()?,
            &Cancellation::default(),
            Instant::now() + Duration::from_secs(60),
            &mut sampler,
            |_| Err(invalid("a sampled stop must never be delivered")),
        )?;
        assert_eq!(completion.generated_tokens, 0);
        assert_eq!(completion.finish, Finish::Stop);
        assert_eq!(speculative.tokens, PROMPT);
        assert_eq!(speculative.decoder.state.tokens, PROMPT);
        assert_eq!(speculative.decoder.batches, 0);
        assert_eq!(stats.draft_tokens_proposed, 4);
        assert_eq!(stats.draft_tokens_accepted, 0);
        assert_eq!(stats.draft_tokens_verified, 1);
        assert_eq!(stats.target_evaluations, 0);
        assert_eq!(stats.rollback_restores, 0);
        assert_eq!(sampler.draws, 1);
        Ok(())
    }

    #[test]
    fn sampled_suffix_leading_mismatch_evaluates_only_the_correction() -> Result<()> {
        let mut speculative = runtime(8)?;
        let mut sampler = ScriptSampler {
            script: vec![3, 1],
            ..ScriptSampler::default()
        };
        let (completion, stats) = speculative.generate_sampled_speculative_with_gate_until(
            &PROMPT,
            &Generation {
                max_tokens: 4,
                stop_tokens: vec![1],
            },
            Prefill::default(),
            suffix()?,
            AdaptiveGateConfig {
                warmup_rounds: 1,
                ..AdaptiveGateConfig::default()
            },
            &Cancellation::default(),
            None,
            &mut sampler,
            |token| {
                assert_eq!(token, 3);
                Ok(())
            },
        )?;
        assert_eq!(completion.finish, Finish::Stop);
        assert_eq!(completion.generated_tokens, 1);
        assert_eq!(speculative.decoder.batches, 0);
        assert_eq!(stats.draft_tokens_proposed, 4);
        assert_eq!(stats.draft_tokens_verified, 1);
        assert_eq!(stats.target_evaluations, 1);
        assert_eq!(stats.correction_tokens, 1);
        assert_eq!(stats.rollback_restores, 0);
        assert_eq!(stats.replay_steps, 0);
        assert_eq!(sampler.draws, 2);
        assert_eq!(speculative.decoder.state.tokens, speculative.tokens);
        assert_eq!(speculative.tokens.last(), Some(&3));
        Ok(())
    }

    #[test]
    fn sampled_suffix_preserves_seeded_reference_sampler_continuation() -> Result<()> {
        use crate::sampling::{ReferenceSampler, Sampling};

        for seed in [0, 17, 99, 999] {
            let mut ordinary = runtime(8)?;
            let mut speculative = runtime(8)?;
            let mut expected_sampler = ReferenceSampler::new(
                Sampling {
                    temperature: 80.0,
                    top_k: 4,
                    top_p: 1.0,
                },
                seed,
            )?;
            let mut actual_sampler = expected_sampler.clone();
            let mut expected = Vec::new();
            let mut actual = Vec::new();
            let options = Generation {
                max_tokens: 6,
                stop_tokens: Vec::new(),
            };
            let deadline = Instant::now() + Duration::from_secs(60);
            let expected_completion = ordinary.generate_sampled_until(
                &PROMPT,
                &options,
                Prefill::default(),
                &Cancellation::default(),
                deadline,
                &mut expected_sampler,
                |token| {
                    expected.push(token);
                    Ok(())
                },
            )?;
            let (actual_completion, _) = speculative.generate_sampled_speculative_until(
                &PROMPT,
                &options,
                Prefill::default(),
                suffix()?,
                &Cancellation::default(),
                deadline,
                &mut actual_sampler,
                |token| {
                    actual.push(token);
                    Ok(())
                },
            )?;
            assert_eq!(actual, expected);
            assert_eq!(actual_completion, expected_completion);
            assert_eq!(speculative.decoder.state, ordinary.decoder.state);
            assert_eq!(speculative.logits, ordinary.logits);
            for _ in 0..10 {
                assert_eq!(
                    actual_sampler.sample(&[0.0; 4])?,
                    expected_sampler.sample(&[0.0; 4])?
                );
            }
        }
        Ok(())
    }

    #[test]
    fn sampled_suffix_failures_restore_caller_rng_and_request_or_latch_failed_restore() -> Result<()>
    {
        for failure in 0..7 {
            let mut speculative = runtime(8)?;
            let cancellation = Cancellation::default();
            let mut sampler = ScriptSampler {
                script: vec![0, 3, 2, 0],
                cancel: (failure == 2).then(|| cancellation.clone()),
                ..ScriptSampler::default()
            };
            speculative.decoder.malformed = failure == 3;
            speculative.decoder.fail_restore = failure == 4;
            speculative.decoder.fail_replay = failure == 5;
            speculative.decoder.cancel_replay = (failure == 6).then(|| cancellation.clone());
            let options = Generation {
                max_tokens: 4,
                stop_tokens: Vec::new(),
            };
            let mut delivered = 0;
            let result = speculative.generate_sampled_speculative_until(
                &PROMPT,
                &options,
                Prefill::default(),
                suffix()?,
                &cancellation,
                Instant::now() + Duration::from_secs(60),
                &mut sampler,
                |_| {
                    delivered += 1;
                    if failure == 0 {
                        return Err(invalid("injected callback failure"));
                    }
                    if failure == 1 {
                        cancellation.cancel();
                    }
                    Ok(())
                },
            );
            assert!(result.is_err());
            assert_eq!(sampler.draws, 0);
            assert_eq!(sampler.observed, Vec::<Vec<u32>>::new());
            assert_eq!(speculative.tokens, Vec::<u32>::new());
            assert!(speculative.logits.is_empty());
            assert_eq!(speculative.is_faulted(), failure == 4);
            if failure == 4 {
                assert_eq!(speculative.decoder.restores, 1);
            } else {
                assert_eq!(speculative.decoder.state, HybridState::default());
            }
            if failure == 3 {
                assert_eq!(delivered, 0);
            }
            if failure == 5 || failure == 6 {
                // Round rollback calls restore once; the outer empty-state
                // request rollback resets directly without capturing or restoring a checkpoint.
                assert_eq!(speculative.decoder.restores, 1);
            }
            if failure != 4 {
                speculative.decoder.malformed = false;
                speculative.decoder.fail_replay = false;
                speculative.decoder.cancel_replay = None;
                sampler.cancel = None;
                let _ = speculative.generate_sampled_speculative_until(
                    &PROMPT,
                    &options,
                    Prefill::default(),
                    suffix()?,
                    &Cancellation::default(),
                    Instant::now() + Duration::from_secs(60),
                    &mut sampler,
                    |_| Ok(()),
                )?;
                assert_eq!(sampler.draws, 4);
                assert!(!speculative.is_faulted());
            }
        }
        Ok(())
    }

    #[test]
    fn sampled_suffix_charges_both_snapshots_before_batch_and_all_rejected_work() -> Result<()> {
        let mut speculative = runtime(8)?;
        let request = speculative.capture(0, &|| Ok(()))?;
        speculative.limits.checkpoint_bytes = request.bytes + 1;
        drop(request);
        let mut sampler = ScriptSampler {
            script: vec![0; 4],
            ..ScriptSampler::default()
        };
        let mut delivered = 0;
        let result = speculative.generate_sampled_speculative_until(
            &PROMPT,
            &Generation {
                max_tokens: 4,
                stop_tokens: Vec::new(),
            },
            Prefill::default(),
            suffix()?,
            &Cancellation::default(),
            Instant::now() + Duration::from_secs(60),
            &mut sampler,
            |_| {
                delivered += 1;
                Ok(())
            },
        );
        assert!(result.is_err());
        assert_eq!(speculative.decoder.batches, 0);
        assert_eq!(speculative.decoder.admitted.get(), Some((11, 21)));
        assert_eq!(sampler.draws, 0);
        assert_eq!(delivered, 0);
        assert_eq!(speculative.decoder.state, HybridState::default());
        assert!(!speculative.is_faulted());
        Ok(())
    }

    #[test]
    fn sampled_suffix_deadline_after_draw_restores_rng_before_any_callback() -> Result<()> {
        let mut speculative = runtime(8)?;
        let draws = Rc::new(Cell::new(0));
        let mut sampler = ScriptSampler {
            script: vec![0; 4],
            signal: Some(draws.clone()),
            ..ScriptSampler::default()
        };
        let mut delivered = 0;
        let result = speculative.generate_sampled_speculative_checked(
            &PROMPT,
            &[],
            &Generation {
                max_tokens: 4,
                stop_tokens: Vec::new(),
            },
            Prefill::default(),
            suffix()?,
            AdaptiveGateConfig::default(),
            &|| {
                if draws.get() == 0 {
                    Ok(())
                } else {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "injected post-draw deadline",
                    )
                    .into())
                }
            },
            SampledSuffixEffects {
                sampler: &mut sampler,
                emit: |_| {
                    delivered += 1;
                    Ok(())
                },
                timings: None,
            },
        );
        assert!(result.is_err());
        assert_eq!(sampler.draws, 0);
        assert_eq!(delivered, 0);
        assert_eq!(speculative.decoder.state, HybridState::default());
        assert!(!speculative.is_faulted());
        Ok(())
    }

    fn advance_hybrid(state: &mut HybridState, token: u32) -> Result<Vec<f32>> {
        state.tokens.push(token);
        state.recurrent = state
            .recurrent
            .wrapping_mul(17)
            .wrapping_add(u64::from(token) + 1);
        state.convolution.rotate_left(1);
        state.convolution[2] = token;
        let value = f32::from(u8::try_from(state.recurrent & 255)?);
        Ok(vec![value, value * 0.5, -value, value * -0.5])
    }

    #[derive(Clone, Debug)]
    struct FoldedBatchControl {
        kv_state: HybridState,
        recurrent_state: HybridState,
        pending: Vec<u32>,
        carried: Vec<u32>,
        capacity: usize,
        folded_blocks: usize,
        flushes: usize,
        serial_evals: usize,
        fold_corrections: bool,
        block_delay: Duration,
        serial_delay: Duration,
    }

    impl FoldedBatchControl {
        fn new(capacity: usize) -> Self {
            Self {
                kv_state: HybridState::default(),
                recurrent_state: HybridState::default(),
                pending: Vec::new(),
                carried: Vec::new(),
                capacity,
                folded_blocks: 0,
                flushes: 0,
                serial_evals: 0,
                fold_corrections: false,
                block_delay: Duration::ZERO,
                serial_delay: Duration::ZERO,
            }
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    struct FoldedCheckpoint {
        kv_state: HybridState,
        recurrent_state: HybridState,
    }

    impl Decoder for FoldedBatchControl {
        type Checkpoint = FoldedCheckpoint;

        fn identity(&self) -> &'static str {
            "sampled-suffix-folded-control"
        }

        fn vocab_size(&self) -> usize {
            4
        }

        fn reset(&mut self) -> Result<()> {
            self.discard_folded_verification();
            self.kv_state = HybridState::default();
            self.recurrent_state = HybridState::default();
            Ok(())
        }

        fn evaluate(&mut self, token: u32) -> Result<Vec<f32>> {
            if self.has_pending_folded_verification() {
                return Err(invalid("pending folded verification forbids evaluate"));
            }
            if !self.serial_delay.is_zero() {
                std::thread::sleep(self.serial_delay);
            }
            self.serial_evals += 1;
            let _ = advance_hybrid(&mut self.recurrent_state, token)?;
            advance_hybrid(&mut self.kv_state, token)
        }

        fn evaluate_into(&mut self, token: u32, output: &mut Vec<f32>) -> Result<()> {
            let logits = self.evaluate(token)?;
            output.clear();
            output.extend_from_slice(&logits);
            Ok(())
        }

        fn batched_evaluation_capacity(&self) -> usize {
            self.capacity
        }

        fn supports_folded_verification(&self) -> bool {
            true
        }

        fn supports_folded_correction(&self) -> bool {
            self.fold_corrections
        }

        fn has_pending_folded_verification(&self) -> bool {
            !self.pending.is_empty() || !self.carried.is_empty()
        }

        fn evaluate_verification_block_folded(
            &mut self,
            carried_tokens: &[u32],
            tokens: &[u32],
            output: &mut Vec<Vec<f32>>,
            _check: &(impl Fn() -> Result<()> + ?Sized),
        ) -> Result<()> {
            if !self.pending.is_empty() {
                return Err(invalid("folded block already pending commit"));
            }
            if self.carried.as_slice() != carried_tokens {
                return Err(invalid("folded carry mismatch"));
            }
            if !self.block_delay.is_zero() {
                std::thread::sleep(self.block_delay);
            }
            self.folded_blocks += 1;
            for &tok in &self.carried {
                let _ = advance_hybrid(&mut self.recurrent_state, tok)?;
            }
            self.carried.clear();
            output.truncate(tokens.len());
            while output.len() < tokens.len() {
                output.push(Vec::new());
            }
            for (slot, &tok) in output.iter_mut().zip(tokens) {
                let logits = advance_hybrid(&mut self.kv_state, tok)?;
                slot.clear();
                slot.extend_from_slice(&logits);
            }
            self.pending.extend_from_slice(tokens);
            Ok(())
        }

        fn commit_folded_verification(&mut self, kept: usize) -> Result<()> {
            let pending_len = self.pending.len();
            if pending_len == 0 || kept > pending_len {
                return Err(invalid("invalid folded commit count"));
            }
            let trim = pending_len - kept;
            if trim > 0 {
                let keep_total = self.kv_state.tokens.len() - trim;
                let kept_tokens = self.kv_state.tokens[..keep_total].to_vec();
                self.kv_state = HybridState::default();
                for tok in kept_tokens {
                    let _ = advance_hybrid(&mut self.kv_state, tok)?;
                }
            }
            self.carried.clear();
            self.carried.extend_from_slice(&self.pending[..kept]);
            self.pending.clear();
            Ok(())
        }

        fn commit_full_folded_verification(&mut self, tokens: usize) -> Result<()> {
            self.commit_folded_verification(tokens)?;
            if self.fold_corrections && tokens == 1 {
                let _ = advance_hybrid(&mut self.recurrent_state, self.carried[0])?;
                self.carried.clear();
            }
            Ok(())
        }

        fn flush_folded_verification(
            &mut self,
            _check: &(impl Fn() -> Result<()> + ?Sized),
        ) -> Result<()> {
            if !self.pending.is_empty() {
                return Err(invalid("cannot flush uncommitted folded block"));
            }
            if self.carried.is_empty() {
                return Ok(());
            }
            self.flushes += 1;
            for &tok in &self.carried {
                let _ = advance_hybrid(&mut self.recurrent_state, tok)?;
            }
            self.carried.clear();
            Ok(())
        }

        fn discard_folded_verification(&mut self) {
            self.pending.clear();
            self.carried.clear();
        }

        fn checkpoint_bytes(&self) -> usize {
            64
        }

        fn checkpoint(&self) -> Result<Self::Checkpoint> {
            if self.has_pending_folded_verification() {
                return Err(invalid("cannot checkpoint with pending folded state"));
            }
            Ok(FoldedCheckpoint {
                kv_state: self.kv_state.clone(),
                recurrent_state: self.recurrent_state.clone(),
            })
        }

        fn checkpoint_into(&self, target: &mut Self::Checkpoint) -> Result<()> {
            *target = self.checkpoint()?;
            Ok(())
        }

        fn restore(&mut self, checkpoint: &Self::Checkpoint) -> Result<()> {
            self.discard_folded_verification();
            self.kv_state = checkpoint.kv_state.clone();
            self.recurrent_state = checkpoint.recurrent_state.clone();
            Ok(())
        }
    }

    #[test]
    fn folded_speculation_preserves_exact_draws_logits_state_and_bridges_cursor() -> Result<()> {
        for rejected in 0..=4 {
            let limits = Limits {
                context_tokens: 128,
                checkpoints: 4,
                checkpoint_bytes: 1024,
            };
            let mut ordinary = Runtime::new(FoldedBatchControl::new(0), limits)?;
            let mut folded = Runtime::new(FoldedBatchControl::new(8), limits)?;
            let mut script = (0..16).map(|index| MATCHED[index % 4]).collect::<Vec<_>>();
            if rejected < 4 {
                script[rejected] = 3;
            }
            let mut expected_sampler = ScriptSampler {
                script,
                ..ScriptSampler::default()
            };
            let mut actual_sampler = expected_sampler.clone();
            let mut expected = Vec::new();
            let mut actual = Vec::new();
            let options = Generation {
                max_tokens: 16,
                stop_tokens: Vec::new(),
            };
            let gate_cfg = AdaptiveGateConfig {
                enabled: false,
                ..AdaptiveGateConfig::default()
            };
            let deadline = Instant::now() + Duration::from_secs(60);
            let exp_comp = ordinary.generate_sampled_until(
                &PROMPT,
                &options,
                Prefill::default(),
                &Cancellation::default(),
                deadline,
                &mut expected_sampler,
                |t| {
                    expected.push(t);
                    Ok(())
                },
            )?;
            let (act_comp, stats) = folded.generate_sampled_speculative_with_gate_until(
                &PROMPT,
                &options,
                Prefill::default(),
                suffix()?,
                gate_cfg,
                &Cancellation::default(),
                deadline,
                &mut actual_sampler,
                |t| {
                    actual.push(t);
                    Ok(())
                },
            )?;
            assert_eq!(act_comp, exp_comp);
            assert_eq!(actual, expected);
            assert_eq!(actual_sampler.draws, expected_sampler.draws);
            assert_eq!(actual_sampler.observed, expected_sampler.observed);
            assert_eq!(folded.tokens, ordinary.tokens);
            assert_eq!(folded.logits, ordinary.logits);
            assert_eq!(folded.decoder.kv_state, ordinary.decoder.kv_state);
            assert_eq!(
                folded.decoder.recurrent_state,
                ordinary.decoder.recurrent_state
            );
            assert!(!folded.decoder.has_pending_folded_verification());
            assert_eq!(stats.replay_steps, 0);
            assert_eq!(stats.rollback_restores, 0);
            assert_width_accounting(&stats, actual.len());
            assert!(
                stats
                    .sampled_suffix_costs
                    .by_draft_width
                    .iter()
                    .all(|width| width.eager_replay.is_zero())
            );
            assert!(folded.decoder.folded_blocks > 0);
            if rejected < 4 {
                assert!(stats.cursor_draft_tokens > 0);
                if rejected > 0 {
                    assert!(stats.folded_replay_steps > 0);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn folded_leading_draw_skips_the_tile_after_an_accepted_prefix() -> Result<()> {
        for stopped in [false, true] {
            let limits = Limits {
                context_tokens: 64,
                checkpoints: 0,
                checkpoint_bytes: 1024,
            };
            let mut ordinary = Runtime::new(FoldedBatchControl::new(0), limits)?;
            let mut folded = Runtime::new(FoldedBatchControl::new(8), limits)?;
            let mut expected_sampler = ScriptSampler {
                script: vec![0, 1, 2, 0, 3, 2],
                ..ScriptSampler::default()
            };
            let mut actual_sampler = expected_sampler.clone();
            let options = Generation {
                max_tokens: 6,
                stop_tokens: if stopped { vec![3] } else { Vec::new() },
            };
            let mut expected = Vec::new();
            let mut actual = Vec::new();
            let expected_completion = ordinary.generate_sampled_until(
                &PROMPT,
                &options,
                Prefill::default(),
                &Cancellation::default(),
                None,
                &mut expected_sampler,
                |token| {
                    expected.push(token);
                    Ok(())
                },
            )?;
            let (completion, stats) = folded.generate_sampled_speculative_with_gate_until(
                &PROMPT,
                &options,
                Prefill::default(),
                suffix()?,
                AdaptiveGateConfig {
                    warmup_rounds: 2,
                    initial_verify_to_serial_ratio: 4.5,
                    ..AdaptiveGateConfig::default()
                },
                &Cancellation::default(),
                None,
                &mut actual_sampler,
                |token| {
                    actual.push(token);
                    Ok(())
                },
            )?;
            assert_eq!(completion, expected_completion);
            assert_eq!(actual, expected);
            assert_eq!(actual_sampler.draws, expected_sampler.draws);
            assert_eq!(actual_sampler.observed, expected_sampler.observed);
            assert_eq!(folded.logits, ordinary.logits);
            assert_eq!(folded.decoder.kv_state, ordinary.decoder.kv_state);
            assert_eq!(
                folded.decoder.recurrent_state,
                ordinary.decoder.recurrent_state
            );
            assert_eq!(folded.decoder.folded_blocks, 1);
            assert_eq!(folded.decoder.flushes, 1);
            assert_eq!(stats.draft_tokens_proposed, 6);
            assert_eq!(stats.draft_tokens_verified, 5);
            assert_eq!(stats.target_evaluations, completion.generated_tokens);
            assert_eq!(stats.correction_tokens, u64::from(!stopped));
            assert!(!folded.decoder.has_pending_folded_verification());
            assert_width_accounting(&stats, actual.len());
        }
        Ok(())
    }

    #[test]
    fn folded_terminal_correction_commits_with_carry_in_one_pass() -> Result<()> {
        let limits = Limits {
            context_tokens: 64,
            checkpoints: 2,
            checkpoint_bytes: 1024,
        };
        let options = Generation {
            max_tokens: 3,
            stop_tokens: Vec::new(),
        };
        let gate = AdaptiveGateConfig {
            enabled: false,
            ..AdaptiveGateConfig::default()
        };
        let mut baseline = Runtime::new(FoldedBatchControl::new(8), limits)?;
        let mut control = FoldedBatchControl::new(8);
        control.fold_corrections = true;
        let mut folded = Runtime::new(control, limits)?;
        let mut baseline_sampler = ScriptSampler {
            script: vec![0, 1, 3],
            ..ScriptSampler::default()
        };
        let mut folded_sampler = baseline_sampler.clone();
        let mut baseline_tokens = Vec::new();
        let mut folded_tokens = Vec::new();
        let generate = |runtime: &mut Runtime<FoldedBatchControl>,
                        sampler: &mut ScriptSampler,
                        tokens: &mut Vec<u32>| {
            runtime.generate_sampled_speculative_with_gate_until(
                &PROMPT,
                &options,
                Prefill::default(),
                suffix()?,
                gate,
                &Cancellation::default(),
                None,
                sampler,
                |token| {
                    tokens.push(token);
                    Ok(())
                },
            )
        };
        let (baseline_completion, baseline_stats) =
            generate(&mut baseline, &mut baseline_sampler, &mut baseline_tokens)?;
        let (folded_completion, folded_stats) =
            generate(&mut folded, &mut folded_sampler, &mut folded_tokens)?;

        assert_eq!(folded_completion, baseline_completion);
        assert_eq!(folded_tokens, [0, 1, 3]);
        assert_eq!(folded_tokens, baseline_tokens);
        assert_eq!(folded_sampler.draws, baseline_sampler.draws);
        assert_eq!(folded_sampler.observed, baseline_sampler.observed);
        assert_eq!(folded.tokens, baseline.tokens);
        assert_eq!(folded.logits, baseline.logits);
        assert_eq!(folded.decoder.checkpoint()?, baseline.decoder.checkpoint()?);
        assert_eq!(
            folded_stats.target_evaluations,
            baseline_stats.target_evaluations
        );
        assert_eq!(folded_stats.correction_tokens, 1);
        assert_eq!(
            folded.decoder.folded_blocks,
            baseline.decoder.folded_blocks + 1
        );
        assert_eq!(
            folded.decoder.serial_evals + 1,
            baseline.decoder.serial_evals
        );
        assert_eq!(baseline_stats.folded_flushes, 1);
        assert_eq!(folded_stats.folded_flushes, 0);
        assert_eq!(folded.decoder.flushes, 0);
        assert!(!folded.decoder.has_pending_folded_verification());
        Ok(())
    }

    #[test]
    fn folded_adaptive_gate_pauses_low_acceptance_prose_into_serial_burst() -> Result<()> {
        let limits = Limits {
            context_tokens: 128,
            checkpoints: 4,
            checkpoint_bytes: 1024,
        };
        let mut seq = FoldedBatchControl::new(0);
        seq.serial_delay = Duration::from_micros(200);
        let mut ordinary = Runtime::new(seq, limits)?;

        let mut spec = FoldedBatchControl::new(8);
        spec.serial_delay = Duration::from_micros(200);
        spec.block_delay = Duration::from_micros(900);
        let mut gated = Runtime::new(spec, limits)?;

        let script = vec![0, 3, 2, 3, 2, 1, 3, 2, 1, 0, 3, 2, 1, 0, 2, 3, 1, 2, 0, 1];
        let mut exp_sampler = ScriptSampler {
            script,
            ..ScriptSampler::default()
        };
        let mut act_sampler = exp_sampler.clone();
        let options = Generation {
            max_tokens: 20,
            stop_tokens: Vec::new(),
        };
        let gate_cfg = AdaptiveGateConfig {
            enabled: true,
            warmup_rounds: 1,
            smoothing: 0.5,
            initial_verify_to_serial_ratio: 2.5,
            break_even_margin: 1.0,
            min_burst_tokens: 4,
            max_burst_tokens: 8,
            adaptive_width: false,
        };
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut expected = Vec::new();
        let mut actual = Vec::new();
        let _ = ordinary.generate_sampled_until(
            &PROMPT,
            &options,
            Prefill::default(),
            &Cancellation::default(),
            deadline,
            &mut exp_sampler,
            |t| {
                expected.push(t);
                Ok(())
            },
        )?;
        let (_, stats) = gated.generate_sampled_speculative_with_gate_until(
            &PROMPT,
            &options,
            Prefill::default(),
            suffix()?,
            gate_cfg,
            &Cancellation::default(),
            deadline,
            &mut act_sampler,
            |t| {
                actual.push(t);
                Ok(())
            },
        )?;
        assert_eq!(actual, expected);
        assert_eq!(act_sampler.observed, exp_sampler.observed);
        assert_eq!(gated.decoder.kv_state, ordinary.decoder.kv_state);
        assert_eq!(
            gated.decoder.recurrent_state,
            ordinary.decoder.recurrent_state
        );
        assert!(stats.adaptive_gate_skips > 0);
        assert!(stats.serial_burst_tokens > 0);
        Ok(())
    }

    fn assert_fresh_folded_round1_case(
        limits: Limits,
        script: Vec<u32>,
        gate_cfg: AdaptiveGateConfig,
        expect_zero_blocks: bool,
        expect_burst: bool,
    ) -> Result<()> {
        let options = Generation {
            max_tokens: script.len(),
            stop_tokens: Vec::new(),
        };
        let mut ordinary = Runtime::new(FoldedBatchControl::new(0), limits)?;
        let mut folded = Runtime::new(FoldedBatchControl::new(8), limits)?;
        assert_eq!(folded.batch_logits, Vec::<Vec<f32>>::new());

        let mut exp_sampler = ScriptSampler {
            script,
            ..ScriptSampler::default()
        };
        let mut act_sampler = exp_sampler.clone();
        let mut expected = Vec::new();
        let mut actual = Vec::new();
        let exp_comp = ordinary.generate_sampled_until(
            &PROMPT,
            &options,
            Prefill::default(),
            &Cancellation::default(),
            None,
            &mut exp_sampler,
            |token| {
                expected.push(token);
                Ok(())
            },
        )?;
        let (act_comp, stats) = folded.generate_sampled_speculative_with_gate_until(
            &PROMPT,
            &options,
            Prefill::default(),
            suffix()?,
            gate_cfg,
            &Cancellation::default(),
            None,
            &mut act_sampler,
            |token| {
                actual.push(token);
                Ok(())
            },
        )?;
        assert_eq!(act_comp, exp_comp);
        assert_eq!(actual, expected);
        assert_eq!(act_sampler.draws, exp_sampler.draws);
        assert_eq!(act_sampler.observed, exp_sampler.observed);
        assert_eq!(folded.logits, ordinary.logits);
        assert_eq!(folded.decoder.kv_state, ordinary.decoder.kv_state);
        assert_eq!(
            folded.decoder.recurrent_state,
            ordinary.decoder.recurrent_state
        );
        assert!(!folded.decoder.has_pending_folded_verification());
        if expect_zero_blocks {
            assert_eq!(folded.decoder.folded_blocks, 0);
        }
        if expect_burst {
            assert!(stats.adaptive_gate_skips > 0);
            assert!(stats.serial_burst_tokens > 0);
        } else {
            assert_eq!(stats.adaptive_gate_skips, 0);
            assert_eq!(stats.serial_burst_tokens, 0);
        }
        Ok(())
    }

    #[test]
    fn fresh_folded_round1_leading_rejection_flushes_anchor_via_unmatched_and_serial_burst()
    -> Result<()> {
        let limits = Limits {
            context_tokens: 64,
            checkpoints: 0,
            checkpoint_bytes: 1024,
        };
        // Round 1 proposes [0, 1, 2, 0] from PROMPT, rejects with 3 (unmatched in PROMPT),
        // triggering immediate flush_folded_and_anchor while batch_logits is still empty via:
        // - loop-exit flush (max_tokens = 1, gate disabled),
        // - SerialBurst on Round 2 (max_tokens = 2, gate enabled with warmup_rounds = 1), and
        // - cursor_draft.len == 0 after cursor reset (max_tokens = 6, gate disabled).
        for (script, gate_cfg, expect_zero_blocks, expect_burst) in [
            (
                vec![3],
                AdaptiveGateConfig {
                    enabled: false,
                    ..AdaptiveGateConfig::default()
                },
                true,
                false,
            ),
            (
                vec![3, 1],
                AdaptiveGateConfig {
                    enabled: true,
                    warmup_rounds: 1,
                    initial_verify_to_serial_ratio: 2.5,
                    break_even_margin: 1.0,
                    min_burst_tokens: 2,
                    max_burst_tokens: 4,
                    ..AdaptiveGateConfig::default()
                },
                true,
                true,
            ),
            (
                vec![3, 3, 3, 2, 0, 1],
                AdaptiveGateConfig {
                    enabled: false,
                    ..AdaptiveGateConfig::default()
                },
                false,
                false,
            ),
        ] {
            assert_fresh_folded_round1_case(
                limits,
                script,
                gate_cfg,
                expect_zero_blocks,
                expect_burst,
            )?;
        }
        Ok(())
    }

    fn assert_folded_leading_rejection_preserves_ratio(
        limits: Limits,
        gate_cfg: AdaptiveGateConfig,
        options: &Generation,
    ) -> Result<()> {
        let mut folded = Runtime::new(FoldedBatchControl::new(8), limits)?;
        folded.prefill_slice(
            &PROMPT,
            0,
            PROMPT.len(),
            true,
            &[],
            Prefill::default(),
            &mut None,
            &|| Ok(()),
        )?;
        let mut gate = AdaptiveSpeculationGate::new(gate_cfg)?;
        gate.record_serial_step(Duration::from_micros(200));
        let mut carried = CarriedTokens::new();
        let mut batch_rows = Vec::new();
        let mut pending_anchor = None;
        let mut sampler = ScriptSampler {
            script: vec![3],
            ..ScriptSampler::default()
        };
        let mut emitted = Vec::new();
        let mut effects = SampledSuffixEffects {
            sampler: &mut sampler,
            emit: |t| {
                emitted.push(t);
                Ok(())
            },
            timings: None,
        };
        let mut stats = SpeculativeStats::default();
        let (round, accepted) = folded.sampled_folded_round(
            &mut carried,
            &mut pending_anchor,
            &mut batch_rows,
            &MATCHED[..4],
            0,
            options,
            &|| Ok(()),
            &mut effects,
            &mut stats,
            &mut gate,
        )?;
        assert_eq!(accepted, 0);
        assert_eq!(round.emitted, 1);
        assert_eq!(emitted, vec![3]);
        assert!(!round.batched);
        assert!(
            (gate.verify_to_serial_ratio() - 4.5).abs() < 1e-9,
            "folded leading rejection collapsed ratio to {}",
            gate.verify_to_serial_ratio()
        );
        assert_eq!(gate.decide(), AdaptiveGateDecision::SerialBurst);
        Ok(())
    }

    fn assert_eager_leading_rejection_preserves_ratio(
        limits: Limits,
        gate_cfg: AdaptiveGateConfig,
        options: &Generation,
    ) -> Result<()> {
        let mut eager = Runtime::new(
            BatchControl {
                capacity: 8,
                ..BatchControl::default()
            },
            limits,
        )?;
        eager.prefill_slice(
            &PROMPT,
            0,
            PROMPT.len(),
            true,
            &[],
            Prefill::default(),
            &mut None,
            &|| Ok(()),
        )?;
        let mut eager_gate = AdaptiveSpeculationGate::new(gate_cfg)?;
        eager_gate.record_serial_step(Duration::from_micros(200));
        let mut eager_sampler = ScriptSampler {
            script: vec![3],
            ..ScriptSampler::default()
        };
        let mut eager_emitted = Vec::new();
        let mut eager_effects = SampledSuffixEffects {
            sampler: &mut eager_sampler,
            emit: |t| {
                eager_emitted.push(t);
                Ok(())
            },
            timings: None,
        };
        let mut eager_stats = SpeculativeStats::default();
        let mut batch_rows = Vec::new();
        let (eager_round, eager_accepted) = eager.sampled_suffix_round_with_outcome(
            &MATCHED[..4],
            &mut batch_rows,
            options,
            &|| Ok(()),
            &mut eager_effects,
            &mut eager_stats,
            0,
        )?;
        assert_eq!(eager_accepted, 0);
        assert_eq!(eager_emitted, vec![3]);
        assert!(!eager_round.batched);
        assert_eq!(eager.decoder.batches, 0);
        if !eager_round.stopped {
            eager_gate.record_serial_step(Duration::from_micros(200));
        }
        eager_gate.record_verify_round(
            MATCHED[..4].len(),
            eager_accepted,
            eager_round.emitted,
            Duration::ZERO,
            Duration::ZERO,
        );
        assert!(
            (eager_gate.verify_to_serial_ratio() - 4.5).abs() < 1e-9,
            "eager leading rejection collapsed ratio to {}",
            eager_gate.verify_to_serial_ratio()
        );
        assert_eq!(eager_gate.decide(), AdaptiveGateDecision::SerialBurst);
        Ok(())
    }

    #[test]
    fn skipped_leading_rejection_does_not_collapse_verify_to_serial_ratio_to_one() -> Result<()> {
        let limits = Limits {
            context_tokens: 64,
            checkpoints: 0,
            checkpoint_bytes: 1024,
        };
        let gate_cfg = AdaptiveGateConfig {
            enabled: true,
            warmup_rounds: 1,
            smoothing: 0.5,
            initial_verify_to_serial_ratio: 4.5,
            break_even_margin: 1.0,
            min_burst_tokens: 2,
            max_burst_tokens: 4,
            adaptive_width: false,
        };
        let options = Generation {
            max_tokens: 8,
            stop_tokens: Vec::new(),
        };

        assert_folded_leading_rejection_preserves_ratio(limits, gate_cfg, &options)?;
        assert_eager_leading_rejection_preserves_ratio(limits, gate_cfg, &options)?;
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Constructs an inline hybrid SB2STR02 model and checks fresh and multi-turn speculative parity."
    )]
    fn fresh_and_multiturn_speculative_parity_with_sb2str02_adaptive_withdrawal() -> Result<()> {
        use crate::graph::{KvCachePolicy, Qwen35};
        use crate::kernels::MatvecBackend;
        use crate::model::{
            Model, Tensor,
            lora::{
                ResidualProjection, ResidualProjectionConfig, ResidualProjectionSites,
                ResidualSteeringBundle, ResidualSteeringEntry,
            },
        };
        use crate::sampling::{ReferenceSampler, Sampling};
        use bonsai_gguf::MetadataValue;
        use std::collections::BTreeMap;

        #[derive(Clone)]
        struct ObservedSampler {
            inner: ReferenceSampler,
            observed: Vec<Vec<u32>>,
        }
        impl Sampler for ObservedSampler {
            fn sample(&mut self, logits: &[f32]) -> Result<u32> {
                self.sample_finite(FiniteLogits::new(logits)?)
            }
            fn sample_finite(&mut self, logits: FiniteLogits<'_>) -> Result<u32> {
                self.observed
                    .push(logits.as_slice().iter().map(|v| v.to_bits()).collect());
                self.inner.sample_finite(logits)
            }
        }

        let f32_tensor = |name: &str, dims: &[usize], vals: &[f32]| -> Tensor {
            Tensor {
                name: name.to_owned(),
                dimensions: dims.to_vec(),
                kind: 0,
                data: Arc::<[u8]>::from(
                    vals.iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .into(),
            }
        };

        let emb = 4_usize;
        let vocab = 4_usize;
        let make_model = || -> Model {
            let mut tensors = BTreeMap::new();
            let mut insert = |name: &str, dims: &[usize], vals: &[f32]| {
                tensors.insert(name.to_owned(), f32_tensor(name, dims, vals));
            };
            insert(
                "token_embd.weight",
                &[emb, vocab],
                &[
                    1.0, 0.2, -0.3, 0.1, 0.1, 1.0, 0.2, -0.2, -0.2, 0.1, 1.0, 0.3, 0.2, -0.3, 0.1,
                    1.0,
                ],
            );
            insert(
                "output.weight",
                &[emb, vocab],
                &[
                    1.2, -0.4, 0.3, -0.1, -0.2, 1.1, -0.3, 0.4, 0.3, -0.2, 1.0, -0.5, -0.1, 0.3,
                    -0.4, 1.3,
                ],
            );
            insert("output_norm.weight", &[emb], &[1.0; 4]);
            // Layer 0: recurrent GDN
            insert("blk.0.attn_norm.weight", &[emb], &[1.0; 4]);
            insert("blk.0.post_attention_norm.weight", &[emb], &[1.0; 4]);
            insert("blk.0.ffn_up.weight", &[emb, emb], &[0.1; 16]);
            insert("blk.0.ffn_gate.weight", &[emb, emb], &[0.2; 16]);
            insert("blk.0.ffn_down.weight", &[emb, emb], &[0.05; 16]);
            insert("blk.0.attn_qkv.weight", &[emb, 12], &[0.125; 48]);
            insert("blk.0.attn_gate.weight", &[emb, emb], &[0.25; 16]);
            insert("blk.0.ssm_conv1d.weight", &[2, 12], &[0.25; 24]);
            insert("blk.0.ssm_dt.bias", &[1], &[0.0]);
            insert("blk.0.ssm_a", &[1], &[-1.0]);
            insert("blk.0.ssm_beta.weight", &[emb, 1], &[0.1; 4]);
            insert("blk.0.ssm_alpha.weight", &[emb, 1], &[0.1; 4]);
            insert("blk.0.ssm_norm.weight", &[emb], &[1.0; 4]);
            insert("blk.0.ssm_out.weight", &[emb, emb], &[0.25; 16]);
            // Layer 1: full attention
            insert("blk.1.attn_norm.weight", &[emb], &[1.0; 4]);
            insert("blk.1.post_attention_norm.weight", &[emb], &[1.0; 4]);
            insert("blk.1.ffn_up.weight", &[emb, emb], &[0.1; 16]);
            insert("blk.1.ffn_gate.weight", &[emb, emb], &[0.2; 16]);
            insert("blk.1.ffn_down.weight", &[emb, emb], &[0.05; 16]);
            insert("blk.1.attn_q.weight", &[emb, 8], &[0.1; 32]);
            insert("blk.1.attn_k.weight", &[emb, 4], &[0.1; 16]);
            insert("blk.1.attn_v.weight", &[emb, 4], &[0.2; 16]);
            insert("blk.1.attn_output.weight", &[emb, emb], &[0.2; 16]);
            insert("blk.1.attn_q_norm.weight", &[emb], &[1.0; 4]);
            insert("blk.1.attn_k_norm.weight", &[emb], &[1.0; 4]);

            Model {
                identity: "sb2str02-sampled-spec-parity".to_owned(),
                metadata: BTreeMap::from([
                    (
                        "general.architecture".to_owned(),
                        MetadataValue::from("qwen35"),
                    ),
                    ("qwen35.block_count".to_owned(), MetadataValue::from(2_u64)),
                    (
                        "qwen35.context_length".to_owned(),
                        MetadataValue::from(64_u64),
                    ),
                    (
                        "qwen35.embedding_length".to_owned(),
                        MetadataValue::from(4_u64),
                    ),
                    (
                        "qwen35.feed_forward_length".to_owned(),
                        MetadataValue::from(4_u64),
                    ),
                    (
                        "qwen35.attention.head_count".to_owned(),
                        MetadataValue::from(1_u64),
                    ),
                    (
                        "qwen35.attention.head_count_kv".to_owned(),
                        MetadataValue::from(1_u64),
                    ),
                    (
                        "qwen35.attention.key_length".to_owned(),
                        MetadataValue::from(4_u64),
                    ),
                    (
                        "qwen35.attention.value_length".to_owned(),
                        MetadataValue::from(4_u64),
                    ),
                    (
                        "qwen35.attention.layer_norm_rms_epsilon".to_owned(),
                        MetadataValue::from(1e-6_f32),
                    ),
                    (
                        "qwen35.rope.dimension_count".to_owned(),
                        MetadataValue::from(4_u64),
                    ),
                    (
                        "qwen35.rope.dimension_sections".to_owned(),
                        MetadataValue::from(vec![2_i64, 0, 0, 0]),
                    ),
                    (
                        "qwen35.rope.freq_base".to_owned(),
                        MetadataValue::from(10_000.0_f32),
                    ),
                    (
                        "qwen35.ssm.state_size".to_owned(),
                        MetadataValue::from(4_u64),
                    ),
                    (
                        "qwen35.ssm.group_count".to_owned(),
                        MetadataValue::from(1_u64),
                    ),
                    (
                        "qwen35.ssm.time_step_rank".to_owned(),
                        MetadataValue::from(1_u64),
                    ),
                    (
                        "qwen35.ssm.inner_size".to_owned(),
                        MetadataValue::from(4_u64),
                    ),
                    (
                        "qwen35.ssm.conv_kernel".to_owned(),
                        MetadataValue::from(2_u64),
                    ),
                    (
                        "qwen35.full_attention_interval".to_owned(),
                        MetadataValue::from(2_u64),
                    ),
                    (
                        "qwen35.attention.recurrent_layers".to_owned(),
                        MetadataValue::from(vec![true, false]),
                    ),
                ]),
                tensors,
            }
        };

        let sites = ResidualProjectionSites {
            token_embd: true,
            attn_output: true,
            ssm_out: true,
            ffn_down: true,
        };
        let entry0 = ResidualSteeringEntry::new(
            0,
            sites,
            false,
            vec![1.5],
            vec![0.0],
            vec![vec![0.6, 0.8, 0.0, 0.0]],
            None,
        )?;
        let entry1 = ResidualSteeringEntry::new(
            1,
            sites,
            false,
            vec![1.5],
            vec![0.0],
            vec![vec![0.8, -0.6, 0.0, 0.0]],
            None,
        )?;
        let bundle = ResidualSteeringBundle::from_entries(emb, 2, false, 2, vec![entry0, entry1])?;
        let proj = ResidualProjection::from_bytes_auto(&bundle.to_bytes()?, emb, 2)?;
        let proj_cfg = ResidualProjectionConfig {
            alpha: 1.0,
            norm_preserving: false,
            ..ResidualProjectionConfig::disabled()
        };

        let make_decoder = |tiled: bool| -> Result<Qwen35> {
            let dec = Qwen35::with_adapters_and_kv(
                make_model(),
                64,
                1_048_576,
                MatvecBackend::Auto,
                None,
                KvCachePolicy::F16,
            )?
            .with_residual_projection(proj.clone(), proj_cfg)?;
            if !tiled {
                return Ok(dec);
            }
            let prefill_bytes = dec.tiled_prefill_scratch_bytes(8)?;
            let dec = dec.with_tiled_prefill(8, prefill_bytes)?;
            let ver_bytes = dec.tiled_verification_scratch_bytes()?;
            dec.with_tiled_verification(ver_bytes)
        };

        let limits = Limits {
            context_tokens: 64,
            checkpoints: 2,
            checkpoint_bytes: 1_048_576,
        };
        let mut ordinary = Runtime::new(make_decoder(false)?, limits)?;
        let mut speculative = Runtime::new(make_decoder(true)?, limits)?;

        let sampling = Sampling {
            temperature: 0.9,
            top_k: 0,
            top_p: 1.0,
        };
        let mut ord_sampler = ObservedSampler {
            inner: ReferenceSampler::new(sampling, 99)?,
            observed: Vec::new(),
        };
        let mut spec_sampler = ord_sampler.clone();

        let mut prompt = vec![0_u32, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0];
        let options = Generation {
            max_tokens: 8,
            stop_tokens: Vec::new(),
        };
        let suffix_cfg = SuffixDraftConfig::new(1, 8, 4)?;
        let cancellation = Cancellation::default();

        for turn in 0..2 {
            let mut ord_out = Vec::new();
            let mut spec_out = Vec::new();
            let ord_comp = ordinary.generate_sampled_until(
                &prompt,
                &options,
                Prefill { block_tokens: 8 },
                &cancellation,
                None,
                &mut ord_sampler,
                |t| {
                    ord_out.push(t);
                    Ok(())
                },
            )?;
            let (spec_comp, stats) = speculative.generate_sampled_speculative_until(
                &prompt,
                &options,
                Prefill { block_tokens: 8 },
                suffix_cfg,
                &cancellation,
                None,
                &mut spec_sampler,
                |t| {
                    spec_out.push(t);
                    Ok(())
                },
            )?;
            assert_eq!(spec_comp, ord_comp, "turn={turn}");
            assert_eq!(spec_out, ord_out, "turn={turn}");
            assert_eq!(spec_sampler.observed, ord_sampler.observed, "turn={turn}");
            assert_eq!(speculative.tokens(), ordinary.tokens(), "turn={turn}");
            assert!(stats.draft_rounds > 0, "turn={turn}");

            // Multi-turn continuation: extend history with a new user suffix that
            // triggers both suffix speculation and a fresh withdrawal window.
            prompt = speculative.tokens().to_vec();
            prompt.extend_from_slice(&[0, 1, 2, 0]);
        }
        Ok(())
    }

    #[test]
    fn sampled_speculation_warm_zero_reallocation_and_folded_parity() -> Result<()> {
        let limits = Limits {
            context_tokens: 128,
            checkpoints: 2,
            checkpoint_bytes: 1024,
        };
        let options = Generation {
            max_tokens: 12,
            stop_tokens: Vec::new(),
        };
        let gate = AdaptiveGateConfig {
            enabled: false,
            ..AdaptiveGateConfig::default()
        };
        let script = vec![0, 1, 3, 1, 2, 0, 0, 1, 2, 0, 0, 1];
        let mut ordinary = Runtime::new(FoldedBatchControl::new(0), limits)?;
        let mut control = FoldedBatchControl::new(8);
        control.fold_corrections = true;
        let mut folded = Runtime::new(control, limits)?;

        let run_turn = |ord: &mut Runtime<FoldedBatchControl>,
                        spec: &mut Runtime<FoldedBatchControl>|
         -> Result<()> {
            let mut ord_sampler = ScriptSampler {
                script: script.clone(),
                ..ScriptSampler::default()
            };
            let mut spec_sampler = ord_sampler.clone();
            let mut ord_out = Vec::new();
            let mut spec_out = Vec::new();
            let ord_comp = ord.generate_sampled_until(
                &PROMPT,
                &options,
                Prefill::default(),
                &Cancellation::default(),
                None,
                &mut ord_sampler,
                |token| {
                    ord_out.push(token);
                    Ok(())
                },
            )?;
            let (spec_comp, stats) = spec.generate_sampled_speculative_with_gate_until(
                &PROMPT,
                &options,
                Prefill::default(),
                suffix()?,
                gate,
                &Cancellation::default(),
                None,
                &mut spec_sampler,
                |token| {
                    spec_out.push(token);
                    Ok(())
                },
            )?;
            assert_eq!(spec_comp, ord_comp);
            assert_eq!(spec_out, ord_out);
            assert_eq!(spec_sampler.draws, ord_sampler.draws);
            assert_eq!(spec_sampler.observed, ord_sampler.observed);
            assert_eq!(spec.tokens, ord.tokens);
            assert_eq!(spec.logits, ord.logits);
            assert_eq!(spec.decoder.kv_state, ord.decoder.kv_state);
            assert_eq!(spec.decoder.recurrent_state, ord.decoder.recurrent_state);
            assert!(!spec.decoder.has_pending_folded_verification());
            assert!(stats.draft_rounds > 0);
            assert!(stats.folded_replay_steps > 0);
            assert_eq!(stats.rollback_restores, 0);
            Ok(())
        };

        // Turn 1: warms up token, checkpoint, and recycled batch logit pools.
        run_turn(&mut ordinary, &mut folded)?;
        let warmup = folded.reallocation_witness();
        assert!(warmup.growth_reallocations > 0);

        // Turn 2..3: reset retains pooled buffers; warm rounds incur zero reallocations.
        for _ in 0..2 {
            ordinary.reset()?;
            folded.reset()?;
            run_turn(&mut ordinary, &mut folded)?;
        }
        let steady = folded.reallocation_witness();
        assert_eq!(steady.growth_reallocations, warmup.growth_reallocations);
        assert_eq!(
            steady.same_size_reallocations,
            warmup.same_size_reallocations
        );
        assert!(steady.reused_preparations > warmup.reused_preparations);
        Ok(())
    }

    #[test]
    fn adaptive_width_preserves_target_distribution_and_tracks_transitions() -> Result<()> {
        // Phase 1: low acceptance (all mismatches) shrinks draft width toward 1.
        // Phase 2: high acceptance (exact MATCHED cycle) expands draft width back up.
        let mut script = vec![3_u32; 8];
        script.extend((0..16).map(|i| MATCHED[i % 4]));
        let options = Generation {
            max_tokens: script.len(),
            stop_tokens: Vec::new(),
        };
        let gate_cfg = AdaptiveGateConfig {
            enabled: false,
            smoothing: 0.5,
            adaptive_width: true,
            ..AdaptiveGateConfig::default()
        };
        for capacity in [0_usize, 8] {
            let mut ordinary = runtime(capacity)?;
            let mut adaptive = runtime(capacity)?;
            let mut ord_sampler = ScriptSampler {
                script: script.clone(),
                ..ScriptSampler::default()
            };
            let mut adapt_sampler = ord_sampler.clone();
            let mut ord_out = Vec::new();
            let mut adapt_out = Vec::new();

            let ord_comp = ordinary.generate_sampled_until(
                &PROMPT,
                &options,
                Prefill::default(),
                &Cancellation::default(),
                None,
                &mut ord_sampler,
                |t| {
                    ord_out.push(t);
                    Ok(())
                },
            )?;
            let (adapt_comp, stats) = adaptive.generate_sampled_speculative_with_gate_until(
                &PROMPT,
                &options,
                Prefill::default(),
                suffix()?,
                gate_cfg,
                &Cancellation::default(),
                None,
                &mut adapt_sampler,
                |t| {
                    adapt_out.push(t);
                    Ok(())
                },
            )?;
            assert_eq!(adapt_comp, ord_comp);
            assert_eq!(adapt_out, ord_out);
            assert_eq!(adapt_sampler.draws, ord_sampler.draws);
            assert_eq!(adapt_sampler.observed, ord_sampler.observed);
            assert_eq!(adaptive.tokens(), ordinary.tokens());
            assert_eq!(adaptive.decoder.state, ordinary.decoder.state);
            assert!(stats.adaptive_width_rounds > 0);
            if capacity >= 2 {
                assert!(stats.adaptive_width_shrinks > 0);
                assert!(stats.adaptive_width_expands > 0);
                assert!((1..=4).contains(&stats.final_adaptive_draft_width));
            } else {
                assert_eq!(stats.adaptive_width_shrinks, 0);
                assert_eq!(stats.adaptive_width_expands, 0);
                assert_eq!(stats.final_adaptive_draft_width, 1);
            }
            assert_width_accounting(&stats, adapt_out.len());
        }
        Ok(())
    }
}
