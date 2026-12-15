//! Host-side ownership controls for a future two-bank hybrid prefill screen.
//!
//! This deliberately schedules no asynchronous device work. A caller must
//! separately own the activation banks, per-stage causal state and terminal
//! device completion; a host notification is not evidence of a device fence.

use crate::{HybridPrefillSchedule, Result, invalid, plan_hybrid_prefill_pipeline};

/// One of the independently ordered stages of a prefill pipeline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefillStage {
    /// Contiguous Hexagon-prefix layers.
    Prefix,
    /// Contiguous Adreno/CPU-suffix layers.
    Suffix,
}

impl PrefillStage {
    const fn index(self) -> usize {
        match self {
            Self::Prefix => 0,
            Self::Suffix => 1,
        }
    }
}

/// One exact provisional bank lease. Only terminal completion releases it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrefillStageTicket {
    generation: u64,
    stage: PrefillStage,
    microbatch: usize,
    start: usize,
    end: usize,
    layer_start: usize,
    layer_end: usize,
    byte_start: usize,
    byte_end: usize,
}

impl PrefillStageTicket {
    /// Identity of the owning request generation.
    #[must_use]
    pub const fn generation(self) -> u64 {
        self.generation
    }

    /// Stage that owns this lease.
    #[must_use]
    pub const fn stage(self) -> PrefillStage {
        self.stage
    }

    /// Absolute causal token range for this stage.
    #[must_use]
    pub const fn token_range(self) -> std::ops::Range<usize> {
        self.start..self.end
    }

    /// Exact contiguous graph-layer range this stage owns.
    #[must_use]
    pub const fn layer_range(self) -> std::ops::Range<usize> {
        self.layer_start..self.layer_end
    }

    /// Exact live F32 payload within the combined two-bank arena, excluding
    /// unused capacity in the terminal tail.
    #[must_use]
    pub const fn activation_byte_range(self) -> std::ops::Range<usize> {
        self.byte_start..self.byte_end
    }

    /// Alternating activation bank; adjacent microbatches cannot alias.
    #[must_use]
    pub const fn bank(self) -> usize {
        self.microbatch % 2
    }
}

/// Outcome from a separately verified terminal stage completion.
///
/// Counts describe the actual work and live handoff extent, not reserved bank
/// capacity. This structure is not a device fence or evidence of completion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefillStageOutcome {
    /// Stage claims successful completion.
    Completed {
        /// Number of causal token rows processed.
        tokens: usize,
        /// Number of contiguous layers processed.
        layers: usize,
        /// Byte extent of the live activation payload transferred or consumed.
        activation_bytes: usize,
    },
    /// Terminal failure (including a partial device execution).
    Failed,
}

/// Request settlement; only the final three states have no outstanding leases.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OverlapStatus {
    /// More work is permitted, or previously issued work is still running.
    Running,
    /// Cancelled/failed work still has outstanding terminal completions.
    Draining,
    /// Every scheduled step completed successfully; model commit remains separate.
    Complete,
    /// Cancelled, drained, and ready for graph rollback.
    Cancelled,
    /// A stage failed and the issued work drained; the executor requires teardown.
    Failed,
}

/// Fixed geometry and admission budget for an overlap screen.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OverlapAdmission {
    /// Never-reused request generation within the owning worker.
    pub generation: u64,
    /// Number of active graph layers.
    pub total_layers: usize,
    /// Number of contiguous prefix layers.
    pub npu_layers: usize,
    /// Absolute token position of the first new prompt token.
    pub origin: usize,
    /// Count of new prompt tokens to ingest.
    pub prompt_tokens: usize,
    /// Maximum token rows per activation bank.
    pub tile_tokens: usize,
    /// Activation elements per row.
    pub hidden_width: usize,
    /// Byte allowance for both F32 activation banks only.
    pub activation_budget_bytes: usize,
}

/// Generation-bound two-bank trial coordinator with separate terminal receipts.
///
/// The conservative wave schedule leaves each stage in causal token order and
/// will not admit the next wave before both current stages reach terminal
/// completion. It does not establish that the executors can overlap or that
/// their graph states are transferable.
pub struct OverlappedPrefill {
    schedule: HybridPrefillSchedule,
    generation: u64,
    bank_bytes: usize,
    row_bytes: usize,
    next_step: usize,
    pending: [Option<PrefillStageTicket>; 2],
    terminal_failure: bool,
    cancelled: bool,
    completed_stages: [usize; 2],
}

impl OverlappedPrefill {
    /// Admit exactly two F32 activation banks; `origin` is the committed prompt
    /// prefix length. The caller must choose a never-reused generation for its
    /// worker. This charge excludes the graph's other state and scratch.
    ///
    /// # Errors
    /// Rejects invalid schedule geometry, token/byte overflow and insufficient
    /// bank capacity before issuing any lease.
    pub fn new(admission: OverlapAdmission) -> Result<Self> {
        let OverlapAdmission {
            generation,
            total_layers,
            npu_layers,
            origin,
            prompt_tokens,
            tile_tokens,
            hidden_width,
            activation_budget_bytes,
        } = admission;
        if generation == 0
            || hidden_width == 0
            || origin
                .checked_add(prompt_tokens)
                .is_none_or(|end| end > bonsai_prism_runtime::model::swift::TRAINING_CONTEXT_TOKENS)
        {
            return Err(invalid("invalid overlap generation or causal token range"));
        }
        let row_bytes = hidden_width
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| invalid("activation row byte overflow"))?;
        let bank_bytes = tile_tokens
            .checked_mul(row_bytes)
            .filter(|&n| n != 0)
            .ok_or_else(|| invalid("activation bank byte overflow"))?;
        if bank_bytes
            .checked_mul(2)
            .is_none_or(|n| n > activation_budget_bytes)
        {
            return Err(invalid("two activation banks exceed admission"));
        }
        let mut schedule =
            plan_hybrid_prefill_pipeline(total_layers, npu_layers, prompt_tokens, tile_tokens)?;
        for step in &mut schedule.steps {
            if step.npu_microbatch.is_some() {
                step.npu_token_range.start += origin;
                step.npu_token_range.end += origin;
            }
            if step.cpu_microbatch.is_some() {
                step.cpu_token_range.start += origin;
                step.cpu_token_range.end += origin;
            }
        }
        Ok(Self {
            schedule,
            generation,
            bank_bytes,
            row_bytes,
            next_step: 0,
            pending: [None; 2],
            terminal_failure: false,
            cancelled: false,
            completed_stages: [0; 2],
        })
    }

    /// Identity of the owning request generation.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Reserved bytes for both full activation banks, including the last tail.
    #[must_use]
    pub const fn activation_bytes(&self) -> usize {
        self.bank_bytes * 2
    }

    /// Completed logical microbatches per stage, including provisional work
    /// completed during drain before eventual rollback.
    #[must_use]
    pub const fn completed_stages(&self) -> [usize; 2] {
        self.completed_stages
    }

    /// Whether a stage failure or terminal count mismatch has been latched.
    #[must_use]
    pub const fn has_terminal_failure(&self) -> bool {
        self.terminal_failure
    }

    /// Whether either pipeline stage still holds an unretired lease.
    #[must_use]
    pub fn has_pending_leases(&self) -> bool {
        self.pending.iter().any(Option::is_some)
    }

    /// Current request settlement; cancellation is never immediate bank release.
    #[must_use]
    pub fn status(&self) -> OverlapStatus {
        if self.terminal_failure || self.cancelled {
            if self.pending.iter().any(Option::is_some) {
                OverlapStatus::Draining
            } else if self.terminal_failure {
                OverlapStatus::Failed
            } else {
                OverlapStatus::Cancelled
            }
        } else if self.next_step == self.schedule.steps.len() {
            OverlapStatus::Complete
        } else {
            OverlapStatus::Running
        }
    }

    /// Issue one wave of leases. The prefix and suffix (if both present) use
    /// different banks. Copying a ticket does not allow replay of a completion.
    ///
    /// # Errors
    /// Rejects early, cancelled, failed or post-completion dispatch.
    pub fn admit_step(&mut self) -> Result<[Option<PrefillStageTicket>; 2]> {
        if self.status() != OverlapStatus::Running || self.pending.iter().any(Option::is_some) {
            return Err(invalid(
                "overlap step unavailable before terminal settlement",
            ));
        }
        let step = &self.schedule.steps[self.next_step];
        let make = |stage: PrefillStage, microbatch: usize, range: &std::ops::Range<usize>| {
            let layers = match stage {
                PrefillStage::Prefix => &self.schedule.npu_layer_range,
                PrefillStage::Suffix => &self.schedule.cpu_layer_range,
            };
            // Admission has checked both full banks and the schedule limits
            // the live token range to at most one bank.
            let byte_start = (microbatch % 2) * self.bank_bytes;
            PrefillStageTicket {
                generation: self.generation,
                stage,
                microbatch,
                start: range.start,
                end: range.end,
                layer_start: layers.start,
                layer_end: layers.end,
                byte_start,
                byte_end: byte_start + range.len() * self.row_bytes,
            }
        };
        self.pending = [
            step.npu_microbatch
                .map(|mb| make(PrefillStage::Prefix, mb, &step.npu_token_range)),
            step.cpu_microbatch
                .map(|mb| make(PrefillStage::Suffix, mb, &step.cpu_token_range)),
        ];
        Ok(self.pending)
    }

    /// Stop admission without discarding pending leases. The caller must drain
    /// each stage or retain its banks through supervised worker exit.
    pub const fn cancel(&mut self) {
        self.cancelled = true;
    }

    /// Record one verified terminal device completion. On failure or a
    /// contradictory work count, the peer stage must still drain; failed
    /// work cannot authorize a handoff.
    ///
    /// # Errors
    /// Rejects stale, duplicate, unissued or mismatched tickets before mutation.
    /// A verified terminal receipt with inconsistent successful-work counts
    /// releases only that lease, latches failure and returns an error.
    pub fn record_terminal(
        &mut self,
        ticket: PrefillStageTicket,
        outcome: PrefillStageOutcome,
    ) -> Result<()> {
        let stage = ticket.stage.index();
        if self.pending[stage] != Some(ticket) {
            return Err(invalid("unknown overlap completion ticket"));
        }
        self.pending[stage] = None;
        match outcome {
            PrefillStageOutcome::Completed {
                tokens,
                layers,
                activation_bytes,
            } => {
                if tokens != ticket.token_range().len()
                    || layers != ticket.layer_range().len()
                    || activation_bytes != ticket.activation_byte_range().len()
                {
                    self.terminal_failure = true;
                    return Err(invalid(
                        "overlap terminal work count or payload extent mismatch",
                    ));
                }
                self.completed_stages[stage] += 1;
            }
            PrefillStageOutcome::Failed => self.terminal_failure = true,
        }
        if self.pending.iter().all(Option::is_none) && !self.cancelled && !self.terminal_failure {
            self.next_step += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ADMISSION: OverlapAdmission = OverlapAdmission {
        generation: 1,
        total_layers: 64,
        npu_layers: 27,
        origin: 11,
        prompt_tokens: 19,
        tile_tokens: 8,
        hidden_width: 5120,
        activation_budget_bytes: 327_680,
    };

    fn trial(generation: u64) -> Result<OverlappedPrefill> {
        OverlappedPrefill::new(OverlapAdmission {
            generation,
            ..ADMISSION
        })
    }

    fn completed(ticket: PrefillStageTicket) -> PrefillStageOutcome {
        PrefillStageOutcome::Completed {
            tokens: ticket.token_range().len(),
            layers: ticket.layer_range().len(),
            activation_bytes: ticket.activation_byte_range().len(),
        }
    }

    #[test]
    fn overlap_waves_preserve_order_distinct_banks_and_tail() -> Result<()> {
        let mut run = trial(1)?;
        assert_eq!(run.activation_bytes(), 327_680);
        let [Some(prefix), None] = run.admit_step()? else {
            return Err(invalid("missing initial prefix"));
        };
        assert_eq!(prefix.token_range(), 11..19);
        assert_eq!(prefix.bank(), 0);
        assert_eq!(prefix.layer_range(), 0..27);
        assert_eq!(prefix.activation_byte_range(), 0..163_840);
        assert!(run.admit_step().is_err());
        run.record_terminal(prefix, completed(prefix))?;
        assert!(run.record_terminal(prefix, completed(prefix)).is_err());
        let [Some(prefix), Some(suffix)] = run.admit_step()? else {
            return Err(invalid("missing overlap stages"));
        };
        assert_eq!(prefix.token_range(), 19..27);
        assert_eq!(suffix.token_range(), 11..19);
        assert_eq!(suffix.layer_range(), 27..64);
        assert_eq!(suffix.activation_byte_range(), 0..163_840);
        assert_eq!(prefix.activation_byte_range(), 163_840..327_680);
        assert_ne!(prefix.bank(), suffix.bank());
        run.record_terminal(suffix, completed(suffix))?;
        assert!(run.admit_step().is_err());
        run.record_terminal(prefix, completed(prefix))?;
        let [Some(prefix), Some(suffix)] = run.admit_step()? else {
            return Err(invalid("missing overlap tail"));
        };
        assert_eq!(prefix.token_range(), 27..30);
        assert_eq!(suffix.token_range(), 19..27);
        assert_ne!(prefix.bank(), suffix.bank());
        run.record_terminal(prefix, completed(prefix))?;
        run.record_terminal(suffix, completed(suffix))?;
        let [None, Some(suffix)] = run.admit_step()? else {
            return Err(invalid("missing final suffix"));
        };
        assert_eq!(suffix.token_range(), 27..30);
        assert_eq!(suffix.activation_byte_range(), 0..61_440);
        run.record_terminal(suffix, completed(suffix))?;
        assert_eq!(run.status(), OverlapStatus::Complete);
        assert_eq!(run.completed_stages(), [3, 3]);
        assert!(run.admit_step().is_err());
        Ok(())
    }

    #[test]
    fn overlap_cancel_failure_and_stale_receipts_keep_banks_until_terminal() -> Result<()> {
        for failed in [false, true] {
            let mut run = trial(2)?;
            let stale =
                trial(1)?.admit_step()?[0].ok_or_else(|| invalid("missing stale ticket"))?;
            let first = run.admit_step()?[0].ok_or_else(|| invalid("missing initial ticket"))?;
            assert!(run.record_terminal(stale, completed(stale)).is_err());
            run.record_terminal(first, completed(first))?;
            let [Some(prefix), Some(suffix)] = run.admit_step()? else {
                return Err(invalid("missing overlap leases"));
            };
            if failed {
                run.record_terminal(prefix, PrefillStageOutcome::Failed)?;
            } else {
                run.cancel();
                run.record_terminal(prefix, completed(prefix))?;
            }
            assert_eq!(run.status(), OverlapStatus::Draining);
            assert!(run.admit_step().is_err());
            assert!(run.record_terminal(prefix, completed(prefix)).is_err());
            run.record_terminal(suffix, completed(suffix))?;
            assert_eq!(
                run.status(),
                if failed {
                    OverlapStatus::Failed
                } else {
                    OverlapStatus::Cancelled
                }
            );
            assert_eq!(run.completed_stages(), [if failed { 1 } else { 2 }, 1]);
            assert!(run.admit_step().is_err());
        }
        Ok(())
    }

    #[test]
    fn overlap_wrong_terminal_extent_drains_without_handoff() -> Result<()> {
        for outcome in [
            PrefillStageOutcome::Completed {
                tokens: 2,
                layers: 27,
                activation_bytes: 61_440,
            },
            PrefillStageOutcome::Completed {
                tokens: 3,
                layers: 26,
                activation_bytes: 61_440,
            },
            PrefillStageOutcome::Completed {
                tokens: 3,
                layers: 27,
                activation_bytes: 163_840,
            },
        ] {
            let mut run = trial(2)?;
            let first = run.admit_step()?[0].ok_or_else(|| invalid("missing initial ticket"))?;
            run.record_terminal(first, completed(first))?;
            let [Some(prefix), Some(suffix)] = run.admit_step()? else {
                return Err(invalid("missing second wave"));
            };
            run.record_terminal(suffix, completed(suffix))?;
            run.record_terminal(prefix, completed(prefix))?;
            let [Some(prefix), Some(suffix)] = run.admit_step()? else {
                return Err(invalid("missing terminal tail"));
            };
            assert_eq!(prefix.token_range(), 27..30);
            assert!(run.record_terminal(prefix, outcome).is_err());
            assert_eq!(run.status(), OverlapStatus::Draining);
            assert!(run.admit_step().is_err());
            assert!(run.record_terminal(prefix, completed(prefix)).is_err());
            run.record_terminal(suffix, completed(suffix))?;
            assert_eq!(run.status(), OverlapStatus::Failed);
            assert_eq!(run.completed_stages(), [2, 2]);
            assert!(run.admit_step().is_err());
        }
        Ok(())
    }

    #[test]
    fn overlap_admission_checks_both_banks_and_causal_end() {
        for admission in [
            OverlapAdmission {
                activation_budget_bytes: 327_679,
                ..ADMISSION
            },
            OverlapAdmission {
                generation: 0,
                ..ADMISSION
            },
            OverlapAdmission {
                origin: usize::MAX,
                ..ADMISSION
            },
            OverlapAdmission {
                hidden_width: usize::MAX,
                activation_budget_bytes: usize::MAX,
                ..ADMISSION
            },
        ] {
            assert!(OverlappedPrefill::new(admission).is_err());
        }
        assert!(plan_hybrid_prefill_pipeline(64, 27, usize::MAX, 1).is_err());
    }
}
