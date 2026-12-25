//! Exact-distribution native MTP (`blk.64` / `nextn`) draft-and-verify runtime loop.
//!
//! Uses [`crate::graph::Qwen35`]'s attached [`crate::graph::MtpDraftBlock`] to draft
//! short chains of `1..=draft_max` tokens, verifies them against the target trunk
//! in a single tiled block (folded or non-folded) or sequentially when tiling is
//! unconfigured, and accepts only the exact prefix matching the caller's target
//! draws. Rejected draft KV entries are truncated immediately; errors and
//! cancellation atomically restore both trunk and MTP state plus caller sampler state.

use std::time::{Duration, Instant};

use super::{
    Arc, Cancellation, CleanState, Completion, Decoder, Finish, FiniteLogits, Generation,
    MediaSpan, Prefill, PromptEndCapture, Result, Runtime, Sampler, Snapshot, SpeculativeStats,
    VerifiedRound, check_deadline, invalid,
};
use crate::graph::{MtpDraftBlock, MtpDraftCheckpoint, Qwen35};
use crate::speculative::{
    AdaptiveGateConfig, AdaptiveGateDecision, AdaptiveSpeculationGate, MtpDraftConfig,
};

struct RoundOutcome {
    stopped: bool,
    accepted: usize,
    emitted_in_verify: usize,
    next_anchor: Option<u32>,
    has_pre_head: bool,
    verify_elapsed: Duration,
}

impl Runtime<Qwen35> {
    /// Generate tokens using the attached native MTP (`blk.64` / `nextn`) draft block
    /// with exact target-distribution verification.
    ///
    /// Preserves the caller's sampling policy, filtering, penalties, and RNG order:
    /// a draft token is accepted only when the caller's actual target draw equals it;
    /// otherwise the draw itself is the exact correction token. When no MTP draft
    /// block is attached, transparently falls back to exact serial
    /// [`Self::generate_sampled_until`].
    ///
    /// Cancellation and deadline checks execute cooperatively before/after draft,
    /// verification, sampling, and emission steps. On error or cancellation, both
    /// trunk state, MTP KV state, and the caller's cloned sampler state are restored
    /// atomically (closing admission if restoration fails).
    ///
    /// # Errors
    /// Rejects faulted admission, invalid request/MTP bounds, cancellation, deadline
    /// expiry, checkpoint-budget exhaustion, sampler errors, or decoder failures.
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit MTP config extends the established sampled deadline runtime API."
    )]
    pub fn generate_mtp_speculative_until<S: Sampler + Clone>(
        &mut self,
        prompt: &[u32],
        options: &Generation,
        prefill: Prefill,
        mtp_config: MtpDraftConfig,
        cancellation: &Cancellation,
        deadline: impl Into<Option<Instant>>,
        sampler: &mut S,
        mut emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<(Completion, SpeculativeStats)> {
        mtp_config.validate()?;
        let deadline = deadline.into();
        if self.decoder.mtp_draft().is_none() {
            let completion = self.generate_sampled_until(
                prompt,
                options,
                prefill,
                cancellation,
                deadline,
                sampler,
                &mut emit,
            )?;
            let stats = SpeculativeStats {
                fallback_tokens: u64::try_from(completion.generated_tokens).unwrap_or(u64::MAX),
                target_evaluations: completion.generated_tokens,
                ..SpeculativeStats::default()
            };
            return Ok((completion, stats));
        }

        let sampler_rollback = sampler.clone();
        let check = || check_deadline(cancellation, deadline, Instant::now());
        let result = self.mtp_transaction(
            prompt, options, prefill, mtp_config, &check, sampler, &mut emit,
        );
        if result.is_err() {
            *sampler = sampler_rollback;
        }
        result
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Transactional wrapper preserves atomic trunk, MTP, and prompt-end rollback."
    )]
    fn mtp_transaction(
        &mut self,
        prompt: &[u32],
        options: &Generation,
        prefill: Prefill,
        mtp_config: MtpDraftConfig,
        check: &(impl Fn() -> Result<()> + ?Sized),
        sampler: &mut (impl Sampler + ?Sized),
        emit: &mut (impl FnMut(u32) -> Result<()> + ?Sized),
    ) -> Result<(Completion, SpeculativeStats)> {
        if self.faulted {
            return Err(invalid(
                "native runtime requires reset after failed restoration",
            ));
        }
        check()?;
        self.validate_request(prompt, options, prefill)?;
        check()?;

        let rollback = self.capture_transient(0, check)?;
        let mtp_rollback = self
            .decoder
            .mtp_draft()
            .map(MtpDraftBlock::checkpoint)
            .transpose()?;
        let mut prompt_end = None;

        let result = (|| {
            if let Some(mtp) = self.decoder.mtp_draft_mut() {
                mtp.reset();
            }
            let mut prompt_end_capture = PromptEndCapture {
                reserved: rollback.bytes,
                slot: &mut prompt_end,
            };
            let (completion, stats) = self.generate_mtp_from_prompt(
                prompt,
                options,
                prefill,
                mtp_config,
                rollback.bytes,
                check,
                sampler,
                emit,
                &mut prompt_end_capture,
            )?;
            check()?;
            let snapshot = if self.limits.checkpoints == 0 {
                None
            } else {
                let snapshot_reserved = rollback
                    .bytes
                    .saturating_add(prompt_end.as_ref().map_or(0, |s| s.bytes));
                let snapshot = self.capture_reusable(snapshot_reserved, check).ok();
                check()?;
                snapshot
            };
            Ok((completion, stats, snapshot))
        })();

        match result {
            Ok((completion, stats, snapshot)) => {
                self.commit_prompt_end(prompt_end);
                self.commit_reusable_snapshot_as_clean(snapshot);
                self.recycle_snapshot(rollback);
                Ok((completion, stats))
            }
            Err(error) => {
                self.decoder.discard_folded_verification();
                let Snapshot {
                    state,
                    tokens,
                    media_spans,
                    logits,
                    ..
                } = rollback;
                let already_faulted = self.faulted;
                self.clean_state = CleanState::Dirty;
                let restored = if already_faulted {
                    Ok(())
                } else {
                    self.faulted = true;
                    self.decoder.restore(&state)
                };
                let mtp_restored = restore_mtp_snapshot(self.decoder.mtp_draft_mut(), mtp_rollback);
                self.tokens = tokens;
                self.media_spans = media_spans;
                let previous_logits = std::mem::replace(&mut self.logits, logits);
                restored?;
                mtp_restored?;
                if !already_faulted {
                    self.faulted = false;
                }
                self.recycle_arc_checkpoint(state);
                self.recycle_logits(previous_logits);
                self.recycle_optional_snapshot(prompt_end);
                Err(error)
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Core MTP draft-verify-commit loop keeps exact token, pre-head, carry, and KV invariants together."
    )]
    fn generate_mtp_from_prompt(
        &mut self,
        prompt: &[u32],
        options: &Generation,
        prefill: Prefill,
        mtp_config: MtpDraftConfig,
        reserved: usize,
        check: &(impl Fn() -> Result<()> + ?Sized),
        sampler: &mut (impl Sampler + ?Sized),
        emit: &mut (impl FnMut(u32) -> Result<()> + ?Sized),
        prompt_end: &mut PromptEndCapture<'_, <Qwen35 as Decoder>::Checkpoint>,
    ) -> Result<(Completion, SpeculativeStats)> {
        check()?;
        let incoming_spans: [MediaSpan; 0] = [];
        let (reused, _) =
            self.prepare_prompt_prefix_with_media(prompt, &incoming_spans, true, None, check)?;
        check()?;

        let mut pre_head = Vec::new();
        let mut has_pre_head = false;
        let remaining_prompt = prompt.len() - reused;
        if remaining_prompt > 0 {
            self.decoder.admit_work(
                remaining_prompt.saturating_sub(1),
                1_usize.saturating_add(options.max_tokens),
            )?;
            self.decoder
                .reserve_request(prompt.len(), options.max_tokens);
            if remaining_prompt > 1 {
                self.prefill_slice(
                    prompt,
                    reused,
                    prompt.len() - 1,
                    false,
                    &[],
                    prefill,
                    &mut None,
                    check,
                )?;
            }
            let last = prompt[prompt.len() - 1];
            self.eval_token_with_pre_head(last, &mut pre_head, check)?;
            self.tokens.try_reserve(1)?;
            self.tokens.push(last);
            has_pre_head = true;
            if self.limits.checkpoints > 0 && self.tokens.len() == prompt.len() {
                let candidate = self.capture_reusable(prompt_end.reserved, check).ok();
                *prompt_end.slot = candidate;
            }
        }

        let mut completion = Completion {
            prompt_tokens: prompt.len(),
            reused_tokens: reused,
            generated_tokens: 0,
            finish: Finish::Length,
        };
        let mut stats = SpeculativeStats::default();
        let gate_config = AdaptiveGateConfig {
            enabled: mtp_config.use_adaptive_gate,
            ..AdaptiveGateConfig::default()
        };
        let mut gate = AdaptiveSpeculationGate::new(gate_config)?;
        let mut carried_tokens: Vec<u32> = Vec::new();
        let mut pending_anchor: Option<u32> = None;
        let mut draft_tokens: Vec<u32> = Vec::new();
        let mut draft_last_hidden: Vec<f32> = Vec::new();
        let mut block_tokens: Vec<u32> = Vec::new();
        let mut batch_rows = self.take_batch_rows(mtp_config.draft_max.saturating_add(1))?;

        let result = (|| -> Result<()> {
            while completion.generated_tokens < options.max_tokens {
                check()?;
                if let Some(anchor) = pending_anchor.take() {
                    if self.decoder.has_pending_folded_verification() {
                        self.decoder.flush_folded_verification(check)?;
                        if !carried_tokens.is_empty() {
                            stats.record_folded_flush();
                        }
                    }
                    carried_tokens.clear();
                    let t_start = Instant::now();
                    self.eval_token_with_pre_head(anchor, &mut pre_head, check)?;
                    gate.record_serial_step(t_start.elapsed());
                    stats.target_evaluations = stats.target_evaluations.saturating_add(1);
                    has_pre_head = true;
                    continue;
                }

                let t0 = self.sample_mtp_token(check, sampler)?;
                if options.stop_tokens.contains(&t0) {
                    if self.decoder.has_pending_folded_verification() {
                        self.decoder.flush_folded_verification(check)?;
                    }
                    carried_tokens.clear();
                    completion.finish = Finish::Stop;
                    break;
                }
                self.tokens.try_reserve(1)?;
                self.tokens.push(t0);
                completion.generated_tokens += 1;
                check()?;
                emit(t0)?;
                check()?;

                let remaining = options.max_tokens - completion.generated_tokens;
                if remaining == 0 {
                    completion.finish = Finish::Length;
                    break;
                }

                let folded_enabled = self.decoder.supports_folded_verification();
                let batch_cap = self.decoder.batched_evaluation_capacity();
                let can_batch = batch_cap >= 2;
                let gate_decision = if mtp_config.use_adaptive_gate {
                    gate.decide()
                } else {
                    AdaptiveGateDecision::Speculate
                };
                let mtp_room = self
                    .decoder
                    .mtp_draft()
                    .map_or(0, |mtp| mtp.context_limit().saturating_sub(mtp.position()));
                let draft_budget = if can_batch {
                    remaining
                        .min(mtp_config.draft_max)
                        .min(batch_cap.saturating_sub(1))
                        .min(mtp_room)
                } else {
                    remaining.min(mtp_config.draft_max).min(mtp_room)
                };

                if !has_pre_head
                    || gate_decision == AdaptiveGateDecision::SerialBurst
                    || draft_budget == 0
                {
                    if self.decoder.has_pending_folded_verification() {
                        self.decoder.flush_folded_verification(check)?;
                    }
                    carried_tokens.clear();
                    let t_start = Instant::now();
                    self.eval_token_with_pre_head(t0, &mut pre_head, check)?;
                    gate.record_serial_step(t_start.elapsed());
                    if gate_decision == AdaptiveGateDecision::SerialBurst {
                        stats.record_adaptive_serial_burst(true);
                    }
                    stats.fallback_tokens = stats.fallback_tokens.saturating_add(1);
                    stats.target_evaluations = stats.target_evaluations.saturating_add(1);
                    has_pre_head = true;
                    continue;
                }

                let mtp_start_pos = self.decoder.mtp_draft().map_or(0, MtpDraftBlock::position);
                let rope_pos = self.tokens.len().saturating_sub(1);
                self.decoder.draft_mtp_chain_into(
                    t0,
                    &pre_head,
                    rope_pos,
                    draft_budget,
                    &options.stop_tokens,
                    &mut draft_tokens,
                    &mut draft_last_hidden,
                )?;
                let draft_len = draft_tokens.len();
                let mtp_end_pos = self.decoder.mtp_draft().map_or(0, MtpDraftBlock::position);

                if draft_len == 0 {
                    if self.decoder.has_pending_folded_verification() {
                        self.decoder.flush_folded_verification(check)?;
                    }
                    carried_tokens.clear();
                    let t_start = Instant::now();
                    self.eval_token_with_pre_head(t0, &mut pre_head, check)?;
                    gate.record_serial_step(t_start.elapsed());
                    stats.fallback_tokens = stats.fallback_tokens.saturating_add(1);
                    stats.target_evaluations = stats.target_evaluations.saturating_add(1);
                    has_pre_head = true;
                    continue;
                }

                block_tokens.clear();
                block_tokens.try_reserve(draft_len + 1)?;
                block_tokens.push(t0);
                block_tokens.extend_from_slice(&draft_tokens);

                let outcome = if folded_enabled && block_tokens.len() <= batch_cap {
                    self.verify_mtp_folded(
                        &mut carried_tokens,
                        &block_tokens,
                        &draft_tokens,
                        &mut batch_rows,
                        &mut pre_head,
                        options,
                        check,
                        sampler,
                        emit,
                        &mut stats,
                    )?
                } else if can_batch && block_tokens.len() <= batch_cap {
                    self.verify_mtp_batched(
                        &block_tokens,
                        &draft_tokens,
                        &mut batch_rows,
                        &mut pre_head,
                        options,
                        reserved,
                        check,
                        sampler,
                        emit,
                        &mut stats,
                    )?
                } else {
                    self.verify_mtp_sequential(
                        t0,
                        &draft_tokens,
                        &mut pre_head,
                        options,
                        check,
                        sampler,
                        emit,
                        &mut stats,
                    )?
                };

                // Keep confirmed MTP KV entry for `t0` plus `accepted` confirmed draft tokens.
                let keep_mtp = mtp_start_pos
                    .saturating_add(1)
                    .saturating_add(outcome.accepted)
                    .min(mtp_end_pos);
                if let Some(mtp) = self.decoder.mtp_draft_mut() {
                    mtp.truncate_to(keep_mtp)?;
                }

                completion.generated_tokens += outcome.emitted_in_verify;
                has_pre_head = outcome.has_pre_head;
                pending_anchor = outcome.next_anchor;
                gate.record_verify_round(
                    draft_len,
                    outcome.accepted,
                    outcome.emitted_in_verify.saturating_add(1),
                    outcome.verify_elapsed,
                    Duration::ZERO,
                );

                if outcome.stopped {
                    if self.decoder.has_pending_folded_verification() {
                        self.decoder.flush_folded_verification(check)?;
                    }
                    carried_tokens.clear();
                    completion.finish = Finish::Stop;
                    break;
                }
            }
            if self.decoder.has_pending_folded_verification() {
                self.decoder.flush_folded_verification(check)?;
                if !carried_tokens.is_empty() {
                    stats.record_folded_flush();
                }
            }
            Ok(())
        })();

        self.recycle_mtp_batch_rows(&mut batch_rows);
        result?;
        Ok((completion, stats))
    }

    fn populate_mtp_batch_rows(&mut self, rows: &mut Vec<Vec<f32>>, count: usize) -> Result<()> {
        rows.clear();
        if rows.capacity() < count {
            rows.try_reserve_exact(count)?;
        }
        let available = self.batch_logits.len().min(count);
        let start = self.batch_logits.len() - available;
        rows.extend(self.batch_logits.drain(start..));
        Ok(())
    }

    fn recycle_mtp_batch_rows(&mut self, rows: &mut Vec<Vec<f32>>) {
        for row in rows.drain(..) {
            self.recycle_logits_row(row);
        }
    }

    fn capture_batch_pre_head(&self, index: usize, pre_head: &mut Vec<f32>) -> Result<bool> {
        let Some(row) = self.decoder.last_batch_pre_head_row(index) else {
            return Ok(false);
        };
        pre_head.clear();
        if row.len() > pre_head.capacity() {
            pre_head.try_reserve(row.len())?;
        }
        pre_head.extend_from_slice(row);
        Ok(true)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Folded verification updates carried replay tape, batch rows, pre-head state, stats, and emission."
    )]
    fn verify_mtp_folded(
        &mut self,
        carried_tokens: &mut Vec<u32>,
        block_tokens: &[u32],
        draft_tokens: &[u32],
        batch_rows: &mut Vec<Vec<f32>>,
        pre_head: &mut Vec<f32>,
        options: &Generation,
        check: &(impl Fn() -> Result<()> + ?Sized),
        sampler: &mut (impl Sampler + ?Sized),
        emit: &mut (impl FnMut(u32) -> Result<()> + ?Sized),
        stats: &mut SpeculativeStats,
    ) -> Result<RoundOutcome> {
        let verify_start = Instant::now();
        let block_len = block_tokens.len();
        self.populate_mtp_batch_rows(batch_rows, block_len)?;
        check()?;
        let eval_res = (|| {
            self.clean_state = CleanState::Dirty;
            self.decoder.evaluate_verification_block_folded(
                carried_tokens,
                block_tokens,
                batch_rows,
                check,
            )?;
            check()?;
            if super::verification::has_invalid_batch_logits(&self.decoder, batch_rows, block_len) {
                return Err(invalid("folded MTP verifier returned invalid logits"));
            }
            Ok(())
        })();
        if let Err(error) = eval_res {
            self.recycle_mtp_batch_rows(batch_rows);
            return Err(error);
        }

        // Row 0 is target logits after `t0`, predicting `draft_tokens[0]`.
        self.publish_logits_row(std::mem::take(&mut batch_rows[0]));
        let mut accepted = 0_usize;
        for (index, &candidate) in draft_tokens.iter().enumerate() {
            let target = self.sample_mtp_token(check, sampler)?;
            let stopped = options.stop_tokens.contains(&target);
            if stopped || target != candidate {
                let kept = 1 + index;
                self.decoder.commit_folded_verification(kept)?;
                let captured = self.capture_batch_pre_head(kept - 1, pre_head)?;
                carried_tokens.clear();
                carried_tokens.extend_from_slice(&block_tokens[..kept]);
                if kept > 0 {
                    stats.record_folded_carry(kept);
                }
                self.recycle_mtp_batch_rows(batch_rows);
                let mut emitted_in_verify = accepted;
                let next_anchor = if stopped {
                    None
                } else {
                    self.tokens.try_reserve(1)?;
                    self.tokens.push(target);
                    emitted_in_verify += 1;
                    check()?;
                    emit(target)?;
                    check()?;
                    Some(target)
                };
                stats.record_verified_round(VerifiedRound {
                    proposed: draft_tokens.len(),
                    accepted,
                    verified: draft_tokens.len(),
                    target_evaluations: block_len,
                    rolled_back: false,
                    bonus_tokens: 0,
                    correction_tokens: u64::from(!stopped),
                    fallback_tokens: 0,
                    replay_tokens: 0,
                });
                return Ok(RoundOutcome {
                    stopped,
                    accepted,
                    emitted_in_verify,
                    next_anchor,
                    has_pre_head: stopped && captured,
                    verify_elapsed: verify_start.elapsed(),
                });
            }
            self.tokens.try_reserve(1)?;
            self.tokens.push(candidate);
            self.publish_logits_row(std::mem::take(&mut batch_rows[1 + index]));
            accepted += 1;
            check()?;
            emit(candidate)?;
            check()?;
        }

        self.decoder.commit_full_folded_verification(block_len)?;
        let has_pre_head = self.capture_batch_pre_head(block_len - 1, pre_head)?;
        carried_tokens.clear();
        if self.decoder.has_pending_folded_verification() {
            carried_tokens.extend_from_slice(block_tokens);
        }
        self.recycle_mtp_batch_rows(batch_rows);
        stats.record_verified_round(VerifiedRound {
            proposed: draft_tokens.len(),
            accepted,
            verified: draft_tokens.len(),
            target_evaluations: block_len,
            rolled_back: false,
            bonus_tokens: 0,
            correction_tokens: 0,
            fallback_tokens: 0,
            replay_tokens: 0,
        });
        Ok(RoundOutcome {
            stopped: false,
            accepted,
            emitted_in_verify: accepted,
            next_anchor: None,
            has_pre_head,
            verify_elapsed: verify_start.elapsed(),
        })
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Non-folded tiled verification snapshots trunk state and replays only the accepted prefix on mismatch."
    )]
    fn verify_mtp_batched(
        &mut self,
        block_tokens: &[u32],
        draft_tokens: &[u32],
        batch_rows: &mut Vec<Vec<f32>>,
        pre_head: &mut Vec<f32>,
        options: &Generation,
        reserved: usize,
        check: &(impl Fn() -> Result<()> + ?Sized),
        sampler: &mut (impl Sampler + ?Sized),
        emit: &mut (impl FnMut(u32) -> Result<()> + ?Sized),
        stats: &mut SpeculativeStats,
    ) -> Result<RoundOutcome> {
        let verify_start = Instant::now();
        let block_len = block_tokens.len();
        let cp_bytes = self
            .logits_snapshot_bytes()?
            .checked_add(self.decoder.checkpoint_bytes())
            .ok_or_else(|| invalid("MTP round checkpoint byte overflow"))?;
        self.check_transient_checkpoint_budget(reserved, cp_bytes)?;
        let round_cp = self.decoder.checkpoint()?;
        let round_logits = Arc::clone(&self.logits);
        self.populate_mtp_batch_rows(batch_rows, block_len)?;
        let eval_res = (|| {
            check()?;
            self.clean_state = CleanState::Dirty;
            self.decoder
                .evaluate_batch_into(block_tokens, batch_rows, check)?;
            check()?;
            if super::verification::has_invalid_batch_logits(&self.decoder, batch_rows, block_len) {
                return Err(invalid("batched MTP verifier returned invalid logits"));
            }
            Ok(())
        })();
        if let Err(error) = eval_res {
            self.recycle_checkpoint(round_cp);
            self.recycle_logits(round_logits);
            self.recycle_mtp_batch_rows(batch_rows);
            return Err(error);
        }

        self.publish_logits_row(std::mem::take(&mut batch_rows[0]));
        let mut accepted = 0_usize;
        for (index, &candidate) in draft_tokens.iter().enumerate() {
            let target = self.sample_mtp_token(check, sampler)?;
            let stopped = options.stop_tokens.contains(&target);
            if stopped || target != candidate {
                self.recycle_mtp_batch_rows(batch_rows);
                self.clean_state = CleanState::Dirty;
                self.decoder.restore(&round_cp)?;
                self.recycle_checkpoint(round_cp);
                self.recycle_logits(round_logits);
                let kept = 1 + index;
                if kept > 1 {
                    self.decoder
                        .ingest_block(&block_tokens[..kept - 1], check)?;
                }
                self.eval_token_with_pre_head(block_tokens[kept - 1], pre_head, check)?;
                let mut emitted_in_verify = accepted;
                let next_anchor = if stopped {
                    None
                } else {
                    self.tokens.try_reserve(1)?;
                    self.tokens.push(target);
                    emitted_in_verify += 1;
                    check()?;
                    emit(target)?;
                    check()?;
                    Some(target)
                };
                stats.record_verified_round(VerifiedRound {
                    proposed: draft_tokens.len(),
                    accepted,
                    verified: draft_tokens.len(),
                    target_evaluations: block_len + kept,
                    rolled_back: true,
                    bonus_tokens: 0,
                    correction_tokens: u64::from(!stopped),
                    fallback_tokens: 0,
                    replay_tokens: kept,
                });
                return Ok(RoundOutcome {
                    stopped,
                    accepted,
                    emitted_in_verify,
                    next_anchor,
                    has_pre_head: true,
                    verify_elapsed: verify_start.elapsed(),
                });
            }
            self.tokens.try_reserve(1)?;
            self.tokens.push(candidate);
            self.publish_logits_row(std::mem::take(&mut batch_rows[1 + index]));
            accepted += 1;
            check()?;
            emit(candidate)?;
            check()?;
        }

        let has_pre_head = self.capture_batch_pre_head(block_len - 1, pre_head)?;
        self.recycle_checkpoint(round_cp);
        self.recycle_logits(round_logits);
        self.recycle_mtp_batch_rows(batch_rows);
        stats.record_verified_round(VerifiedRound {
            proposed: draft_tokens.len(),
            accepted,
            verified: draft_tokens.len(),
            target_evaluations: block_len,
            rolled_back: false,
            bonus_tokens: 0,
            correction_tokens: 0,
            fallback_tokens: 0,
            replay_tokens: 0,
        });
        Ok(RoundOutcome {
            stopped: false,
            accepted,
            emitted_in_verify: accepted,
            next_anchor: None,
            has_pre_head,
            verify_elapsed: verify_start.elapsed(),
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Sequential fallback verifies MTP proposals one token at a time while keeping exact pre-head state."
    )]
    fn verify_mtp_sequential(
        &mut self,
        t0: u32,
        draft_tokens: &[u32],
        pre_head: &mut Vec<f32>,
        options: &Generation,
        check: &(impl Fn() -> Result<()> + ?Sized),
        sampler: &mut (impl Sampler + ?Sized),
        emit: &mut (impl FnMut(u32) -> Result<()> + ?Sized),
        stats: &mut SpeculativeStats,
    ) -> Result<RoundOutcome> {
        let verify_start = Instant::now();
        self.eval_token_with_pre_head(t0, pre_head, check)?;
        let mut target_evals = 1_usize;
        let mut accepted = 0_usize;

        for (index, &candidate) in draft_tokens.iter().enumerate() {
            let target = self.sample_mtp_token(check, sampler)?;
            let stopped = options.stop_tokens.contains(&target);
            if stopped || target != candidate {
                let mut emitted_in_verify = accepted;
                let next_anchor = if stopped {
                    None
                } else {
                    self.tokens.try_reserve(1)?;
                    self.tokens.push(target);
                    emitted_in_verify += 1;
                    check()?;
                    emit(target)?;
                    check()?;
                    Some(target)
                };
                stats.record_verified_round(VerifiedRound {
                    proposed: draft_tokens.len(),
                    accepted,
                    verified: index + 1,
                    target_evaluations: target_evals,
                    rolled_back: false,
                    bonus_tokens: 0,
                    correction_tokens: u64::from(!stopped),
                    fallback_tokens: 0,
                    replay_tokens: 0,
                });
                return Ok(RoundOutcome {
                    stopped,
                    accepted,
                    emitted_in_verify,
                    next_anchor,
                    has_pre_head: true,
                    verify_elapsed: verify_start.elapsed(),
                });
            }
            self.tokens.try_reserve(1)?;
            self.tokens.push(candidate);
            accepted += 1;
            check()?;
            emit(candidate)?;
            check()?;
            self.eval_token_with_pre_head(candidate, pre_head, check)?;
            target_evals += 1;
        }

        stats.record_verified_round(VerifiedRound {
            proposed: draft_tokens.len(),
            accepted,
            verified: draft_tokens.len(),
            target_evaluations: target_evals,
            rolled_back: false,
            bonus_tokens: 0,
            correction_tokens: 0,
            fallback_tokens: 0,
            replay_tokens: 0,
        });
        Ok(RoundOutcome {
            stopped: false,
            accepted,
            emitted_in_verify: accepted,
            next_anchor: None,
            has_pre_head: true,
            verify_elapsed: verify_start.elapsed(),
        })
    }

    fn eval_token_with_pre_head(
        &mut self,
        token: u32,
        pre_head: &mut Vec<f32>,
        check: &(impl Fn() -> Result<()> + ?Sized),
    ) -> Result<()> {
        check()?;
        let mut row = self.batch_logits.pop().unwrap_or_default();
        row.clear();
        let eval = self
            .decoder
            .evaluate_with_pre_head_into(token, pre_head, Some(&mut row));
        if let Err(error) = eval {
            self.recycle_logits_row(row);
            return Err(error);
        }
        if row.len() != self.decoder.vocab_size() || row.iter().any(|v| !v.is_finite()) {
            self.recycle_logits_row(row);
            return Err(invalid("native decoder returned invalid pre-head logits"));
        }
        check()?;
        self.publish_logits_row(row);
        Ok(())
    }

    fn sample_mtp_token(
        &self,
        check: &(impl Fn() -> Result<()> + ?Sized),
        sampler: &mut (impl Sampler + ?Sized),
    ) -> Result<u32> {
        check()?;
        let token = sampler.sample_finite(FiniteLogits::from_validated(&self.logits)?)?;
        check()?;
        if !usize::try_from(token).is_ok_and(|value| value < self.decoder.vocab_size()) {
            return Err(invalid(
                "native sampler returned an out-of-vocabulary token",
            ));
        }
        Ok(token)
    }
}

fn restore_mtp_snapshot(
    mtp: Option<&mut MtpDraftBlock>,
    snapshot: Option<MtpDraftCheckpoint>,
) -> Result<()> {
    match (mtp, snapshot) {
        (Some(mtp), Some(cp)) => mtp.restore(&cp),
        (Some(mtp), None) => {
            mtp.reset();
            Ok(())
        }
        (None, _) => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use bonsai_gguf::MetadataValue;

    use crate::Result;
    use crate::graph::{MtpDraftBlock, Qwen35};
    use crate::model::{Model, Tensor};
    use crate::runtime::{Cancellation, Finish, Generation, Limits, Prefill, Runtime};
    use crate::sampling::{FiniteLogits, Greedy, Sampler};
    use crate::speculative::MtpDraftConfig;

    fn f32_tensor(name: &str, dimensions: &[usize], values: &[f32]) -> Tensor {
        Tensor {
            name: name.to_owned(),
            dimensions: dimensions.to_vec(),
            kind: 0,
            data: Arc::<[u8]>::from(
                values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .into(),
        }
    }

    fn pattern(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        const TABLE: [f32; 8] = [0.25, -0.375, 0.5, -0.125, 0.3125, -0.25, 0.1875, -0.5];
        (0..len)
            .map(|i| TABLE[(i.wrapping_mul(5).wrapping_add(seed)) % TABLE.len()] * scale)
            .collect()
    }

    /// Build a synthetic hybrid (1 recurrent + 1 full-attention) Qwen35 model
    /// plus an attached `blk.2` MTP draft block.
    ///
    /// When `clone_trunk_to_mtp` is true, MTP's attention/FFN weights match the
    /// full-attention layer and `eh_proj` emphasizes `h` (so drafts frequently match
    /// target tokens cleanly); when false, perturbed weights force mismatches.
    #[expect(
        clippy::too_many_lines,
        reason = "Synthetic test builder populates all hybrid trunk and blk.2 MTP tensors explicitly."
    )]
    fn synthetic_hybrid_mtp_model(clone_trunk_to_mtp: bool, perturb_seed: usize) -> Model {
        let emb = 4_usize;
        let ffn = 4_usize;
        let heads = 1_usize;
        let kv_heads = 1_usize;
        let head = 6_usize;
        let rope = 6_usize;
        let ssm_head = 2_usize;
        let ssm_keys = 1_usize;
        let ssm_values = 2_usize;
        let conv = 2_usize;
        let vocab = 6_usize;
        let key_w = ssm_keys * ssm_head;
        let val_w = ssm_values * ssm_head;
        let conv_w = 2 * key_w + val_w;
        let q_gate = heads * head * 2;
        let kv = kv_heads * head;
        let attn_in = heads * head;

        let metadata = BTreeMap::from([
            (
                "general.architecture".to_owned(),
                MetadataValue::from("qwen35"),
            ),
            ("qwen35.block_count".to_owned(), MetadataValue::from(3_u32)),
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
                MetadataValue::from(u32::try_from(rope).unwrap_or(0)),
            ),
            (
                "qwen35.rope.dimension_sections".to_owned(),
                MetadataValue::from(vec![1_u32, 1, 1, 0]),
            ),
            (
                "qwen35.rope.freq_base".to_owned(),
                MetadataValue::from(10_000.0_f32),
            ),
            (
                "qwen35.ssm.state_size".to_owned(),
                MetadataValue::from(u32::try_from(ssm_head).unwrap_or(0)),
            ),
            (
                "qwen35.ssm.group_count".to_owned(),
                MetadataValue::from(u32::try_from(ssm_keys).unwrap_or(0)),
            ),
            (
                "qwen35.ssm.time_step_rank".to_owned(),
                MetadataValue::from(u32::try_from(ssm_values).unwrap_or(0)),
            ),
            (
                "qwen35.ssm.inner_size".to_owned(),
                MetadataValue::from(u32::try_from(val_w).unwrap_or(0)),
            ),
            (
                "qwen35.ssm.conv_kernel".to_owned(),
                MetadataValue::from(u32::try_from(conv).unwrap_or(0)),
            ),
            (
                "qwen35.attention.recurrent_layers".to_owned(),
                MetadataValue::from(vec![true, false, false]),
            ),
        ]);

        let mut tensors = BTreeMap::new();
        let mut insert = |name: &str, dims: &[usize], vals: Vec<f32>| {
            tensors.insert(name.to_owned(), f32_tensor(name, dims, &vals));
        };
        insert(
            "token_embd.weight",
            &[emb, vocab],
            pattern(emb * vocab, 1, 0.75),
        );
        insert(
            "output.weight",
            &[emb, vocab],
            pattern(emb * vocab, 2, 0.75),
        );
        insert("output_norm.weight", &[emb], vec![1.0; emb]);

        // Layer 0: recurrent GDN
        insert("blk.0.attn_norm.weight", &[emb], vec![1.0; emb]);
        insert("blk.0.post_attention_norm.weight", &[emb], vec![1.0; emb]);
        insert(
            "blk.0.attn_qkv.weight",
            &[emb, conv_w],
            pattern(emb * conv_w, 3, 0.5),
        );
        insert(
            "blk.0.attn_gate.weight",
            &[emb, val_w],
            pattern(emb * val_w, 4, 0.5),
        );
        insert(
            "blk.0.ssm_beta.weight",
            &[emb, ssm_values],
            pattern(emb * ssm_values, 5, 0.5),
        );
        insert(
            "blk.0.ssm_alpha.weight",
            &[emb, ssm_values],
            pattern(emb * ssm_values, 6, 0.5),
        );
        insert(
            "blk.0.ssm_conv1d.weight",
            &[conv, conv_w],
            pattern(conv * conv_w, 7, 0.25),
        );
        insert("blk.0.ssm_dt.bias", &[ssm_values], vec![0.0; ssm_values]);
        insert("blk.0.ssm_a", &[ssm_values], vec![-0.5; ssm_values]);
        insert("blk.0.ssm_norm.weight", &[ssm_head], vec![1.0; ssm_head]);
        insert(
            "blk.0.ssm_out.weight",
            &[val_w, emb],
            pattern(val_w * emb, 8, 0.5),
        );
        insert(
            "blk.0.ffn_up.weight",
            &[emb, ffn],
            pattern(emb * ffn, 9, 0.5),
        );
        insert(
            "blk.0.ffn_gate.weight",
            &[emb, ffn],
            pattern(emb * ffn, 10, 0.5),
        );
        insert(
            "blk.0.ffn_down.weight",
            &[ffn, emb],
            pattern(ffn * emb, 11, 0.5),
        );

        // Layer 1: full attention
        insert("blk.1.attn_norm.weight", &[emb], vec![1.0; emb]);
        insert("blk.1.post_attention_norm.weight", &[emb], vec![1.0; emb]);
        insert(
            "blk.1.attn_q.weight",
            &[emb, q_gate],
            pattern(emb * q_gate, 12, 0.5),
        );
        insert(
            "blk.1.attn_k.weight",
            &[emb, kv],
            pattern(emb * kv, 13, 0.5),
        );
        insert(
            "blk.1.attn_v.weight",
            &[emb, kv],
            pattern(emb * kv, 14, 0.5),
        );
        insert(
            "blk.1.attn_output.weight",
            &[attn_in, emb],
            pattern(attn_in * emb, 15, 0.5),
        );
        insert("blk.1.attn_q_norm.weight", &[head], vec![1.0; head]);
        insert("blk.1.attn_k_norm.weight", &[head], vec![1.0; head]);
        insert(
            "blk.1.ffn_up.weight",
            &[emb, ffn],
            pattern(emb * ffn, 16, 0.5),
        );
        insert(
            "blk.1.ffn_gate.weight",
            &[emb, ffn],
            pattern(emb * ffn, 17, 0.5),
        );
        insert(
            "blk.1.ffn_down.weight",
            &[ffn, emb],
            pattern(ffn * emb, 18, 0.5),
        );

        // Layer 2: MTP draft block (blk.2.*)
        let mut eh = vec![0.0_f32; 2 * emb * emb];
        if clone_trunk_to_mtp {
            for r in 0..emb {
                eh[r * (2 * emb) + emb + r] = 1.0;
            }
        } else {
            eh = pattern(2 * emb * emb, 20 + perturb_seed, 0.75);
        }
        let s = if clone_trunk_to_mtp {
            0
        } else {
            30 + perturb_seed
        };
        insert("blk.2.nextn.eh_proj.weight", &[2 * emb, emb], eh);
        insert("blk.2.nextn.enorm.weight", &[emb], vec![1.0; emb]);
        insert("blk.2.nextn.hnorm.weight", &[emb], vec![1.0; emb]);
        insert(
            "blk.2.nextn.shared_head_norm.weight",
            &[emb],
            vec![1.0; emb],
        );
        insert("blk.2.attn_norm.weight", &[emb], vec![1.0; emb]);
        insert("blk.2.post_attention_norm.weight", &[emb], vec![1.0; emb]);
        insert(
            "blk.2.attn_q.weight",
            &[emb, q_gate],
            pattern(emb * q_gate, 12 + s, 0.5),
        );
        insert(
            "blk.2.attn_k.weight",
            &[emb, kv],
            pattern(emb * kv, 13 + s, 0.5),
        );
        insert(
            "blk.2.attn_v.weight",
            &[emb, kv],
            pattern(emb * kv, 14 + s, 0.5),
        );
        insert(
            "blk.2.attn_output.weight",
            &[attn_in, emb],
            pattern(attn_in * emb, 15 + s, 0.5),
        );
        insert("blk.2.attn_q_norm.weight", &[head], vec![1.0; head]);
        insert("blk.2.attn_k_norm.weight", &[head], vec![1.0; head]);
        insert(
            "blk.2.ffn_up.weight",
            &[emb, ffn],
            pattern(emb * ffn, 16 + s, 0.5),
        );
        insert(
            "blk.2.ffn_gate.weight",
            &[emb, ffn],
            pattern(emb * ffn, 17 + s, 0.5),
        );
        insert(
            "blk.2.ffn_down.weight",
            &[ffn, emb],
            pattern(ffn * emb, 18 + s, 0.5),
        );

        Model {
            metadata,
            tensors,
            identity: format!("mtp-runtime-fixture-{clone_trunk_to_mtp}-{perturb_seed}"),
        }
    }

    /// Tiny model where `token_embd` and `output.weight` form a constant-token
    /// argmax so MTP drafts achieve 100% full acceptance across multiple rounds.
    fn always_accept_mtp_model(target_token: u32) -> Model {
        let mut model = synthetic_hybrid_mtp_model(true, 0);
        let emb = 4_usize;
        let vocab = 6_usize;
        let mut out = vec![-1.0_f32; emb * vocab];
        for r in 0..vocab {
            let val = if u32::try_from(r).ok() == Some(target_token) {
                10.0
            } else {
                0.0
            };
            for c in 0..emb {
                out[r * emb + c] = val;
            }
        }
        // Make norms and hidden strictly positive so row `target_token` always wins.
        model.tensors.insert(
            "token_embd.weight".to_owned(),
            f32_tensor("token_embd.weight", &[emb, vocab], &vec![1.0; emb * vocab]),
        );
        model.tensors.insert(
            "output.weight".to_owned(),
            f32_tensor("output.weight", &[emb, vocab], &out),
        );
        model.tensors.insert(
            "blk.2.nextn.eh_proj.weight".to_owned(),
            f32_tensor(
                "blk.2.nextn.eh_proj.weight",
                &[2 * emb, emb],
                &vec![0.5; 2 * emb * emb],
            ),
        );
        model.tensors.insert(
            "blk.2.attn_output.weight".to_owned(),
            f32_tensor("blk.2.attn_output.weight", &[6, emb], &vec![0.0; 6 * emb]),
        );
        model.tensors.insert(
            "blk.2.ffn_down.weight".to_owned(),
            f32_tensor("blk.2.ffn_down.weight", &[4, emb], &vec![0.0; 4 * emb]),
        );
        model
    }

    fn make_limits() -> Limits {
        Limits {
            context_tokens: 32,
            checkpoints: 2,
            checkpoint_bytes: 16 * 1024 * 1024,
        }
    }

    fn make_runtime(model: Model, tiled: bool) -> Result<Runtime<Qwen35>> {
        let mut decoder = Qwen35::new(model, 32)?;
        if tiled {
            let prefill_scratch = decoder.tiled_prefill_scratch_bytes(8)?;
            decoder = decoder.with_tiled_prefill(8, prefill_scratch)?;
            let verify_scratch = decoder.tiled_verification_scratch_bytes()?;
            decoder = decoder.with_tiled_verification(verify_scratch)?;
        }
        Runtime::new(decoder, make_limits())
    }

    #[test]
    fn mtp_full_acceptance_matches_serial_bit_exact_sequential_and_folded() -> Result<()> {
        for tiled in [false, true] {
            let prompt = [1_u32, 2, 3];
            let opts = Generation {
                max_tokens: 10,
                stop_tokens: vec![],
            };
            let mut serial_rt = make_runtime(always_accept_mtp_model(4), false)?;
            let mut serial_out = Vec::new();
            let serial_completion =
                serial_rt.generate_until(&prompt, &opts, &Cancellation::default(), None, |t| {
                    serial_out.push(t);
                    Ok(())
                })?;

            let mut mtp_rt = make_runtime(always_accept_mtp_model(4), tiled)?;
            let mut mtp_out = Vec::new();
            let cfg = MtpDraftConfig {
                draft_max: 3,
                use_adaptive_gate: false,
            };
            let (mtp_completion, stats) = mtp_rt.generate_mtp_speculative_until(
                &prompt,
                &opts,
                Prefill { block_tokens: 2 },
                cfg,
                &Cancellation::default(),
                None,
                &mut Greedy,
                |t| {
                    mtp_out.push(t);
                    Ok(())
                },
            )?;

            assert_eq!(mtp_out, serial_out, "tiled={tiled}");
            assert_eq!(mtp_completion, serial_completion, "tiled={tiled}");
            assert!(stats.draft_rounds > 0, "tiled={tiled}");
            assert_eq!(
                stats.draft_tokens_accepted, stats.draft_tokens_proposed,
                "expected 100% acceptance for tiled={tiled}"
            );
            if tiled {
                assert_eq!(
                    stats.fallback_tokens, 0,
                    "full-acceptance folded MTP rounds must not trigger serial fallback"
                );
                assert_eq!(
                    stats.draft_rounds, 3,
                    "expected 3 back-to-back draft rounds for 10 tokens with draft_max=3"
                );
                assert_eq!(
                    stats.target_evaluations, 10,
                    "target evaluations must equal verification block lengths (4+4+2)"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn mtp_batch_pre_head_row_matches_serial_and_clears_on_reset() -> Result<()> {
        use crate::Decoder;

        let mut serial_dec = Qwen35::new(always_accept_mtp_model(4), 32)?;
        let mut serial_pre_head = Vec::new();
        for tok in [1_u32, 2, 3] {
            serial_dec.evaluate_with_pre_head_into(tok, &mut serial_pre_head, None)?;
        }

        let mut tiled_dec = Qwen35::new(always_accept_mtp_model(4), 32)?;
        let prefill_scratch = tiled_dec.tiled_prefill_scratch_bytes(8)?;
        tiled_dec = tiled_dec.with_tiled_prefill(8, prefill_scratch)?;
        let verify_scratch = tiled_dec.tiled_verification_scratch_bytes()?;
        tiled_dec = tiled_dec.with_tiled_verification(verify_scratch)?;
        let mut rows = Vec::new();
        let check = || Ok(());
        tiled_dec.evaluate_batch_into(&[1_u32, 2, 3], &mut rows, &check)?;
        let captured = tiled_dec
            .last_batch_pre_head_row(2)
            .ok_or_else(|| crate::invalid("missing captured batch pre-head row"))?;
        assert_eq!(captured, serial_pre_head.as_slice());
        assert!(tiled_dec.last_batch_pre_head_row(3).is_none());

        tiled_dec.reset()?;
        assert!(tiled_dec.last_batch_pre_head_row(0).is_none());
        Ok(())
    }

    #[test]
    fn mtp_partial_and_zero_acceptance_match_serial_and_truncate_kv() -> Result<()> {
        for tiled in [false, true] {
            for seed in [1_usize, 5, 11] {
                let prompt = [0_u32, 2, 1];
                let opts = Generation {
                    max_tokens: 9,
                    stop_tokens: vec![],
                };
                let mut serial_rt = make_runtime(synthetic_hybrid_mtp_model(false, seed), false)?;
                let mut serial_out = Vec::new();
                let serial_completion = serial_rt.generate_until(
                    &prompt,
                    &opts,
                    &Cancellation::default(),
                    None,
                    |t| {
                        serial_out.push(t);
                        Ok(())
                    },
                )?;

                let mut mtp_rt = make_runtime(synthetic_hybrid_mtp_model(false, seed), tiled)?;
                let mut mtp_out = Vec::new();
                let cfg = MtpDraftConfig {
                    draft_max: 4,
                    use_adaptive_gate: false,
                };
                let (mtp_completion, stats) = mtp_rt.generate_mtp_speculative_until(
                    &prompt,
                    &opts,
                    Prefill { block_tokens: 1 },
                    cfg,
                    &Cancellation::default(),
                    None,
                    &mut Greedy,
                    |t| {
                        mtp_out.push(t);
                        Ok(())
                    },
                )?;

                assert_eq!(mtp_out, serial_out, "tiled={tiled}, seed={seed}");
                assert_eq!(
                    mtp_completion, serial_completion,
                    "tiled={tiled}, seed={seed}"
                );
                assert!(stats.draft_rounds > 0);
            }
        }

        // Explicitly force 0-acceptance on a single round (target=4, MTP drafts=2).
        let mut model = always_accept_mtp_model(4);
        let emb: usize = 4;
        let vocab = 6_usize;
        // Invert shared_head_norm sign so MTP drafts 0 instead of 4.
        model.tensors.insert(
            "blk.2.nextn.shared_head_norm.weight".to_owned(),
            f32_tensor("blk.2.nextn.shared_head_norm.weight", &[emb], &[-1.0; 4]),
        );
        let mut rt = make_runtime(model, true)?;
        let mut out = Vec::new();
        let (_, stats) = rt.generate_mtp_speculative_until(
            &[0_u32, 1],
            &Generation {
                max_tokens: 5,
                stop_tokens: vec![],
            },
            Prefill::default(),
            MtpDraftConfig {
                draft_max: 3,
                use_adaptive_gate: false,
            },
            &Cancellation::default(),
            None,
            &mut Greedy,
            |t| {
                out.push(t);
                Ok(())
            },
        )?;
        assert_eq!(out, vec![4_u32; vocab - 1]);
        assert_eq!(stats.draft_tokens_accepted, 0);
        assert!(stats.correction_tokens > 0);
        assert_eq!(
            rt.decoder.mtp_draft().map(MtpDraftBlock::position),
            Some(stats.draft_rounds),
            "MTP KV cache must retain only confirmed t0 entries on 0% acceptance"
        );
        Ok(())
    }

    #[test]
    fn mtp_stop_inside_draft_and_on_anchor_match_serial() -> Result<()> {
        for tiled in [false, true] {
            let prompt = [1_u32, 2, 3];
            let opts = Generation {
                max_tokens: 10,
                stop_tokens: vec![4],
            };
            let mut serial_rt = make_runtime(always_accept_mtp_model(4), false)?;
            let mut serial_out = Vec::new();
            let serial_completion =
                serial_rt.generate_until(&prompt, &opts, &Cancellation::default(), None, |t| {
                    serial_out.push(t);
                    Ok(())
                })?;

            let mut mtp_rt = make_runtime(always_accept_mtp_model(4), tiled)?;
            let mut mtp_out = Vec::new();
            let (mtp_completion, _) = mtp_rt.generate_mtp_speculative_until(
                &prompt,
                &opts,
                Prefill::default(),
                MtpDraftConfig {
                    draft_max: 4,
                    use_adaptive_gate: false,
                },
                &Cancellation::default(),
                None,
                &mut Greedy,
                |t| {
                    mtp_out.push(t);
                    Ok(())
                },
            )?;
            assert_eq!(mtp_out, serial_out);
            assert_eq!(mtp_completion, serial_completion);
            assert_eq!(mtp_completion.finish, Finish::Stop);
            assert_eq!(mtp_out.len(), 0);

            // Stop token appearing mid-stream in synthetic model.
            let mut serial_rt2 = make_runtime(synthetic_hybrid_mtp_model(true, 0), false)?;
            let mut full_tokens = Vec::new();
            serial_rt2.generate_until(
                &prompt,
                &Generation {
                    max_tokens: 8,
                    stop_tokens: vec![],
                },
                &Cancellation::default(),
                None,
                |t| {
                    full_tokens.push(t);
                    Ok(())
                },
            )?;
            let stop_tok = full_tokens[2];
            let stop_opts = Generation {
                max_tokens: 10,
                stop_tokens: vec![stop_tok],
            };
            let mut serial_stop_rt = make_runtime(synthetic_hybrid_mtp_model(true, 0), false)?;
            let mut serial_stop_out = Vec::new();
            let serial_stop_cmp = serial_stop_rt.generate_until(
                &prompt,
                &stop_opts,
                &Cancellation::default(),
                None,
                |t| {
                    serial_stop_out.push(t);
                    Ok(())
                },
            )?;
            let mut mtp_stop_rt = make_runtime(synthetic_hybrid_mtp_model(true, 0), tiled)?;
            let mut mtp_stop_out = Vec::new();
            let (mtp_stop_cmp, _) = mtp_stop_rt.generate_mtp_speculative_until(
                &prompt,
                &stop_opts,
                Prefill::default(),
                MtpDraftConfig {
                    draft_max: 4,
                    use_adaptive_gate: false,
                },
                &Cancellation::default(),
                None,
                &mut Greedy,
                |t| {
                    mtp_stop_out.push(t);
                    Ok(())
                },
            )?;
            assert_eq!(mtp_stop_out, serial_stop_out, "tiled={tiled}");
            assert_eq!(mtp_stop_cmp, serial_stop_cmp, "tiled={tiled}");
            assert_eq!(mtp_stop_cmp.finish, Finish::Stop);
        }
        Ok(())
    }

    #[derive(Clone)]
    struct CountingSampler {
        draws: usize,
    }

    impl Sampler for CountingSampler {
        fn sample(&mut self, logits: &[f32]) -> Result<u32> {
            self.draws += 1;
            Greedy.sample(logits)
        }

        fn sample_finite(&mut self, logits: FiniteLogits<'_>) -> Result<u32> {
            self.draws += 1;
            Greedy.sample_finite(logits)
        }
    }

    #[test]
    fn mtp_cancellation_and_error_roll_back_trunk_mtp_and_sampler() -> Result<()> {
        let mut rt = make_runtime(always_accept_mtp_model(4), true)?;
        let prompt = [1_u32, 2];
        // Prime one committed request so rollback targets non-empty trunk + MTP state.
        let mut first_out = Vec::new();
        let (first_cmp, _) = rt.generate_mtp_speculative_until(
            &prompt,
            &Generation {
                max_tokens: 4,
                stop_tokens: vec![],
            },
            Prefill::default(),
            MtpDraftConfig::new(2)?,
            &Cancellation::default(),
            None,
            &mut Greedy,
            |t| {
                first_out.push(t);
                Ok(())
            },
        )?;
        assert_eq!(first_cmp.generated_tokens, 4);
        assert_eq!(first_out.len(), 4);
        let tokens_before = rt.tokens.clone();
        let mtp_pos_before = rt.decoder.mtp_draft().map(MtpDraftBlock::position);
        let logits_before = rt.logits.clone();

        // Cancel inside emit callback mid-generation.
        let cancel = Cancellation::default();
        let mut sampler = CountingSampler { draws: 0 };
        let mut emitted = 0_usize;
        let err = rt.generate_mtp_speculative_until(
            &[1_u32, 2, 4, 4],
            &Generation {
                max_tokens: 6,
                stop_tokens: vec![],
            },
            Prefill::default(),
            MtpDraftConfig::new(3)?,
            &cancel,
            None,
            &mut sampler,
            |_t| {
                emitted += 1;
                if emitted == 2 {
                    cancel.cancel();
                }
                Ok(())
            },
        );
        assert!(err.is_err());
        assert_eq!(rt.tokens, tokens_before);
        assert_eq!(
            rt.decoder.mtp_draft().map(MtpDraftBlock::position),
            mtp_pos_before
        );
        assert_eq!(*rt.logits, *logits_before);
        assert_eq!(
            sampler.draws, 0,
            "sampler state must roll back on cancellation"
        );

        // Follow-up request succeeds cleanly after rollback.
        let mut retry_out = Vec::new();
        let (retry_cmp, _) = rt.generate_mtp_speculative_until(
            &[1_u32, 2, 4, 4],
            &Generation {
                max_tokens: 3,
                stop_tokens: vec![],
            },
            Prefill::default(),
            MtpDraftConfig::new(2)?,
            &Cancellation::default(),
            None,
            &mut Greedy,
            |t| {
                retry_out.push(t);
                Ok(())
            },
        )?;
        assert_eq!(retry_cmp.generated_tokens, 3);
        assert_eq!(retry_out, vec![4_u32; 3]);
        Ok(())
    }
}
