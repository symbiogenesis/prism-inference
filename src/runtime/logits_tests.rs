//! Immutable snapshot output and transactional buffer ownership controls.

use super::*;

#[test]
fn logits_witness_distinguishes_unique_recycled_and_fresh_rows() {
    let mut logits = Arc::new(vec![1.0; 8]);
    let mut pool = vec![Vec::with_capacity(8)];
    let unique = logits.as_ptr();
    let recycled = pool[0].as_ptr();
    let (row, detached) = mutable_logits_with_scratch(&mut logits, || pool.pop());
    assert_eq!(row.as_ptr(), unique);
    assert_eq!(detached, None);
    assert_eq!(pool.len(), 1);

    let snapshot = Arc::clone(&logits);
    let (row, detached) = mutable_logits_with_scratch(&mut logits, || pool.pop());
    assert_eq!(row.as_ptr(), recycled);
    assert_eq!(detached, None);
    assert_eq!(pool.len(), 0);
    assert_eq!(snapshot.as_ptr(), unique);

    let snapshot = Arc::clone(&logits);
    let (row, detached) = mutable_logits_with_scratch(&mut logits, || pool.pop());
    assert_eq!(row.capacity(), 0);
    assert_eq!(detached, Some(snapshot.capacity()));
}

#[derive(Clone, Copy)]
enum Failure {
    None,
    Nonfinite,
    WrongSize,
    Evaluate,
}

#[derive(Clone, Copy)]
enum CompactMode {
    Disabled,
    TopOne,
    TiedTopK,
    MissingWitness,
}

struct Reusable {
    tokens: Vec<u32>,
    initial_capacities: Vec<usize>,
    initial_lengths: Vec<usize>,
    overwrite: bool,
    failure: Failure,
    restore_fails: bool,
    compact: CompactMode,
    pending_logits: Vec<f32>,
    compact_evals: usize,
    materializations: usize,
}

impl Decoder for Reusable {
    type Checkpoint = Vec<u32>;

    fn identity(&self) -> &'static str {
        "shared-logits-control/v1"
    }
    fn vocab_size(&self) -> usize {
        257
    }
    fn checkpoint_bytes(&self) -> usize {
        self.tokens.len() * size_of::<u32>()
    }
    fn reset(&mut self) -> Result<()> {
        self.tokens.clear();
        Ok(())
    }
    fn evaluate(&mut self, token: u32) -> Result<Vec<f32>> {
        let mut output = Vec::new();
        self.evaluate_into(token, &mut output)?;
        Ok(output)
    }
    fn overwrites_decode_logits(&self) -> bool {
        self.overwrite
    }
    fn evaluate_into(&mut self, token: u32, output: &mut Vec<f32>) -> Result<()> {
        self.initial_lengths.push(output.len());
        self.initial_capacities.push(output.capacity());
        self.tokens.push(token);
        output.clear();
        output.try_reserve_exact(self.vocab_size())?;
        output.resize(self.vocab_size(), -0.0);
        let selected = usize::try_from(self.tokens.iter().sum::<u32>() % 257)?;
        output[selected] = 1.0;
        if matches!(self.compact, CompactMode::MissingWitness) {
            output[(selected + 1) % self.vocab_size()] = 0.5;
        }
        match self.failure {
            Failure::None => {}
            Failure::Nonfinite => output[256] = f32::NAN,
            Failure::WrongSize => {
                output.pop();
            }
            Failure::Evaluate => return Err(invalid("injected output failure")),
        }
        Ok(())
    }
    fn supports_top_logit(&self) -> bool {
        !matches!(self.compact, CompactMode::Disabled)
    }

    fn evaluate_top_logit(&mut self, token: u32) -> Result<(u32, f32)> {
        self.pending_logits = self.evaluate(token)?;
        let token = greedy(&self.pending_logits)?;
        self.compact_evals += 1;
        Ok((token, self.pending_logits[usize::try_from(token)?]))
    }

    fn max_compact_top_k(&self) -> usize {
        match self.compact {
            CompactMode::Disabled => 0,
            CompactMode::TopOne => 1,
            CompactMode::TiedTopK | CompactMode::MissingWitness => 2,
        }
    }

    fn evaluate_compact_top_k(&mut self, token: u32, output: &mut [(u32, f32)]) -> Result<()> {
        if let [candidate] = output {
            *candidate = self.evaluate_top_logit(token)?;
            return Ok(());
        }
        let [first, second, witness] = output else {
            return Err(invalid("unexpected compact extent"));
        };
        let (id, logit) = self.evaluate_top_logit(token)?;
        *first = (id, logit);
        if matches!(self.compact, CompactMode::MissingWitness) {
            *second = ((id + 1) % 257, 0.5);
            return Ok(());
        }
        // The target's other 256 entries all compare equal, including the
        // rank-2 candidate and the first discarded candidate.
        *second = (u32::from(id == 0), -0.0);
        *witness = (if id < 2 { 2 } else { 1 }, -0.0);
        Ok(())
    }

    fn read_current_finite_logits<'a>(
        &mut self,
        output: &'a mut Vec<f32>,
    ) -> Result<FiniteLogits<'a>> {
        self.materializations += 1;
        output.clear();
        output.append(&mut self.pending_logits);
        FiniteLogits::new(output)
    }

    fn checkpoint(&self) -> Result<Vec<u32>> {
        Ok(self.tokens.clone())
    }
    fn restore(&mut self, state: &Vec<u32>) -> Result<()> {
        if self.restore_fails {
            return Err(invalid("injected shared-logits restore failure"));
        }
        self.tokens.clone_from(state);
        Ok(())
    }
}

fn runtime() -> Result<Runtime<Reusable>> {
    Runtime::new(
        Reusable {
            tokens: Vec::new(),
            initial_capacities: Vec::new(),
            initial_lengths: Vec::new(),
            overwrite: false,
            failure: Failure::None,
            restore_fails: false,
            compact: CompactMode::Disabled,
            pending_logits: Vec::new(),
            compact_evals: 0,
            materializations: 0,
        },
        Limits {
            context_tokens: 64,
            checkpoints: 4,
            checkpoint_bytes: 64 * 1_024,
        },
    )
}

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn verifier_rows_reuse_the_live_owner_and_detach_from_snapshots() -> Result<()> {
    let mut runtime = runtime()?;
    runtime.publish_logits_row(vec![0.0; 257]);
    let owner = Arc::as_ptr(&runtime.logits);
    let previous = runtime.logits.as_ptr();
    let row = vec![1.0; 257];
    let incoming = row.as_ptr();
    runtime.publish_logits_row(row);
    assert_eq!(Arc::as_ptr(&runtime.logits), owner);
    assert_eq!(runtime.logits.as_ptr(), incoming);
    assert!(
        runtime
            .batch_logits
            .iter()
            .any(|row| row.as_ptr() == previous)
    );
    let snapshot = Arc::clone(&runtime.logits);
    runtime.publish_logits_row(vec![2.0; 257]);
    assert!(!Arc::ptr_eq(&snapshot, &runtime.logits));
    assert_eq!(snapshot[0].to_bits(), 1.0_f32.to_bits());
    assert_eq!(runtime.logits[0].to_bits(), 2.0_f32.to_bits());
    Ok(())
}

#[derive(Clone, Copy)]
struct CompactGreedy;

impl Sampler for CompactGreedy {
    fn sample(&mut self, logits: &[f32]) -> Result<u32> {
        greedy(logits)
    }

    fn accepts_top_logit(&self) -> bool {
        true
    }

    fn sample_top_logit(&mut self, token: u32, _logit: f32) -> Result<u32> {
        Ok(token)
    }
}

#[derive(Clone, Copy)]
struct TiedCutoff;

impl Sampler for TiedCutoff {
    fn sample(&mut self, logits: &[f32]) -> Result<u32> {
        greedy(logits)
    }

    fn compact_top_k(&self) -> Option<usize> {
        Some(2)
    }

    fn sample_compact_top_k(&mut self, _candidates: &[(u32, f32)]) -> Result<u32> {
        Err(invalid("tied compact candidates must be materialized"))
    }
}

#[test]
fn compact_top_k_boundary_tie_reads_full_logits_without_replaying_a_token() -> Result<()> {
    let mut reference = runtime()?;
    let mut compact = runtime()?;
    compact.decoder.compact = CompactMode::TiedTopK;
    let options = Generation {
        max_tokens: 4,
        stop_tokens: vec![6],
    };
    let cancellation = Cancellation::default();
    let reference_outcome = reference.generate(&[1, 2], &options, &cancellation, |_| Ok(()))?;
    let compact_outcome = compact.generate_sampled(
        &[1, 2],
        &options,
        Prefill::default(),
        &cancellation,
        &mut TiedCutoff,
        |_| Ok(()),
    )?;
    assert_eq!(compact_outcome.finish, reference_outcome.finish);
    assert_eq!(
        compact_outcome.generated_tokens,
        reference_outcome.generated_tokens
    );
    assert_eq!(compact.tokens, reference.tokens);
    assert_eq!(compact.decoder.tokens, reference.decoder.tokens);
    assert_eq!(bits(&compact.logits), bits(&reference.logits));
    assert_eq!(compact.decoder.compact_evals, 1);
    assert_eq!(compact.decoder.materializations, 1);
    Ok(())
}

#[test]
fn compact_top_k_rejects_an_unwritten_witness_and_restores_the_prefix() -> Result<()> {
    let mut compact = runtime()?;
    compact.evaluate(1, &|| Ok(()))?;
    let logits = bits(&compact.logits);
    compact.decoder.compact = CompactMode::MissingWitness;
    let options = Generation {
        max_tokens: 4,
        stop_tokens: vec![],
    };
    let result = compact.generate_sampled(
        &[1, 2],
        &options,
        Prefill::default(),
        &Cancellation::default(),
        &mut TiedCutoff,
        |_| Ok(()),
    );
    let error = result
        .err()
        .ok_or_else(|| invalid("expected compact failure"))?;
    assert!(
        error
            .to_string()
            .contains("returned invalid compact logits")
    );
    assert_eq!(compact.tokens, [1]);
    assert_eq!(compact.decoder.tokens, [1]);
    assert_eq!(bits(&compact.logits), logits);
    assert_eq!(compact.decoder.materializations, 0);
    Ok(())
}

#[test]
fn compact_stop_materializes_exact_prefix_and_callback_failure_rolls_back() -> Result<()> {
    let mut reference = runtime()?;
    let mut compact = runtime()?;
    compact.decoder.compact = CompactMode::TopOne;
    let options = Generation {
        max_tokens: 4,
        stop_tokens: vec![6],
    };
    let cancellation = Cancellation::default();
    let mut sampler = CompactGreedy;
    let mut tokens = Vec::new();
    let completion = compact.generate_sampled(
        &[1, 2],
        &options,
        Prefill::default(),
        &cancellation,
        &mut sampler,
        |token| {
            tokens.push(token);
            Ok(())
        },
    )?;
    reference.generate(&[1, 2], &options, &cancellation, |_| Ok(()))?;
    assert_eq!(completion.finish, Finish::Stop);
    assert_eq!(tokens, [3]);
    assert_eq!(compact.tokens, reference.tokens);
    assert_eq!(bits(&compact.logits), bits(&reference.logits));
    assert_eq!(compact.decoder.compact_evals, 1);
    assert_eq!(compact.decoder.materializations, 1);
    let committed = compact.tokens.clone();

    let error = compact.generate_sampled(
        &[1, 2],
        &options,
        Prefill::default(),
        &cancellation,
        &mut sampler,
        |_| Err(invalid("injected token delivery failure")),
    );
    assert!(error.is_err());
    assert_eq!(compact.tokens, committed);
    assert_eq!(compact.decoder.tokens, committed);
    assert_eq!(bits(&compact.logits), bits(&reference.logits));

    let outcome = compact.generate(&committed, &options, &cancellation, |_| Ok(()))?;
    assert_eq!(outcome.reused_tokens, committed.len());
    assert_eq!(outcome.generated_tokens, 0);
    Ok(())
}

#[test]
fn shared_logits_overwrite_reuses_only_complete_private_rows_and_clears_errors() -> Result<()> {
    for overwrite in [false, true] {
        let mut runtime = runtime()?;
        runtime.decoder.overwrite = overwrite;
        runtime.evaluate(1, &|| Ok(()))?;
        let snapshot = runtime.capture(0, &|| Ok(()))?;
        let expected = bits(&snapshot.logits);
        runtime.evaluate(2, &|| Ok(()))?;
        runtime.evaluate(3, &|| Ok(()))?;
        let retained = if overwrite { 257 } else { 0 };
        assert_eq!(runtime.decoder.initial_lengths, [0, 0, retained]);
        runtime.decoder.failure = Failure::Nonfinite;
        assert!(runtime.evaluate(4, &|| Ok(())).is_err());
        assert!(runtime.logits.is_empty());
        assert_eq!(bits(&snapshot.logits), expected);
    }
    Ok(())
}

#[test]
fn shared_logits_capture_restore_and_unique_steps_preserve_storage_and_bits() -> Result<()> {
    let mut runtime = runtime()?;
    runtime.evaluate(1, &|| Ok(()))?;
    let first_pointer = runtime.logits.as_ptr();
    let expected = bits(&runtime.logits);
    let snapshot = runtime.capture(0, &|| Ok(()))?;
    assert!(Arc::ptr_eq(&snapshot.logits, &runtime.logits));
    assert_eq!(snapshot.logits.as_ptr(), first_pointer);
    runtime.checkpoints.push(snapshot);

    runtime.evaluate(2, &|| Ok(()))?;
    assert_ne!(runtime.logits.as_ptr(), first_pointer);
    assert_eq!(runtime.decoder.initial_capacities, [0, 0]);
    assert_eq!(bits(&runtime.checkpoints[0].logits), expected);
    let second_pointer = runtime.logits.as_ptr();
    runtime.evaluate(3, &|| Ok(()))?;
    assert_eq!(runtime.logits.as_ptr(), second_pointer);
    assert_eq!(runtime.decoder.initial_capacities, [0, 0, 257]);

    assert_eq!(runtime.prepare_prompt_prefix(&[1, 4], &|| Ok(()))?, 1);
    assert_eq!(runtime.logits.as_ptr(), first_pointer);
    assert!(Arc::ptr_eq(&runtime.logits, &runtime.checkpoints[0].logits));
    assert_eq!(bits(&runtime.logits), expected);
    assert_eq!(runtime.decoder.tokens, [1]);
    runtime.ingest_block(&[4], &|| Ok(()))?;
    assert!(runtime.logits.is_empty());
    assert_eq!(bits(&runtime.checkpoints[0].logits), expected);
    runtime.reset()?;
    assert!(runtime.logits.is_empty());
    assert!(runtime.checkpoints.is_empty());
    Ok(())
}

#[test]
fn shared_logits_complete_stop_and_output_caps_retain_immutable_distributions() -> Result<()> {
    let mut runtime = runtime()?;
    let cancellation = Cancellation::default();
    let options = Generation {
        max_tokens: 1,
        stop_tokens: vec![],
    };
    runtime.generate(&[1], &options, &cancellation, |_| Ok(()))?;
    let committed = runtime.tokens().to_vec();
    let old = Arc::clone(&runtime.logits);
    let expected = bits(&old);
    assert!(Arc::ptr_eq(&runtime.checkpoints[0].logits, &old));
    let evaluations = runtime.decoder.initial_capacities.len();
    let stop = greedy(&old)?;
    let complete = runtime.generate(
        &committed,
        &Generation {
            max_tokens: 3,
            stop_tokens: vec![stop],
        },
        &cancellation,
        |_| Err(invalid("stop token must not emit")),
    )?;
    assert_eq!(complete.finish, Finish::Stop);
    assert_eq!(complete.generated_tokens, 0);
    assert_eq!(runtime.decoder.initial_capacities.len(), evaluations);
    assert!(Arc::ptr_eq(&runtime.logits, &old));
    assert!(Arc::ptr_eq(&runtime.checkpoints[1].logits, &old));

    let mut emitted = Vec::new();
    let complete = runtime.generate(
        &committed,
        &Generation {
            max_tokens: 3,
            stop_tokens: vec![],
        },
        &cancellation,
        |token| {
            emitted.push(token);
            Ok(())
        },
    )?;
    assert_eq!(complete.finish, Finish::Length);
    assert_eq!(complete.generated_tokens, 3);
    assert_eq!(emitted.len(), 3);
    assert_eq!(bits(&old), expected);
    assert!(Arc::ptr_eq(&runtime.logits, &runtime.checkpoints[2].logits));
    Ok(())
}

#[test]
fn shared_logits_failed_custom_outputs_delivery_and_cancellation_restore_exact_snapshot()
-> Result<()> {
    for failure in [
        Failure::Nonfinite,
        Failure::WrongSize,
        Failure::Evaluate,
        Failure::None,
    ] {
        for cancel in [false, true] {
            let mut runtime = runtime()?;
            let options = Generation {
                max_tokens: 2,
                stop_tokens: vec![],
            };
            runtime.generate(&[1], &options, &Cancellation::default(), |_| Ok(()))?;
            let committed = runtime.tokens().to_vec();
            let old = Arc::clone(&runtime.logits);
            let expected = bits(&old);
            runtime.decoder.failure = failure;
            let cancellation = Cancellation::default();
            let result = runtime.generate(&committed, &options, &cancellation, |_| {
                if cancel {
                    cancellation.cancel();
                    Ok(())
                } else {
                    Err(invalid("injected shared-logits delivery failure"))
                }
            });
            assert!(result.is_err());
            assert_eq!(runtime.tokens(), committed);
            assert_eq!(runtime.decoder.tokens, committed);
            assert!(Arc::ptr_eq(&runtime.logits, &old));
            assert_eq!(bits(&runtime.logits), expected);
            assert!(!runtime.is_faulted());
            runtime.decoder.failure = Failure::None;
            runtime.generate(&committed, &options, &Cancellation::default(), |_| Ok(()))?;
            assert_eq!(bits(&old), expected);
        }
    }
    Ok(())
}

#[test]
fn shared_logits_failed_restore_keeps_committed_output_and_fault_latch() -> Result<()> {
    let mut runtime = runtime()?;
    let options = Generation {
        max_tokens: 1,
        stop_tokens: vec![],
    };
    runtime.generate(&[1], &options, &Cancellation::default(), |_| Ok(()))?;
    let committed = runtime.tokens().to_vec();
    let old = Arc::clone(&runtime.logits);
    let expected = bits(&old);
    runtime.decoder.restore_fails = true;
    assert!(
        runtime
            .generate(&committed, &options, &Cancellation::default(), |_| {
                Err(invalid("injected shared-logits failed delivery"))
            })
            .is_err()
    );
    assert!(runtime.is_faulted());
    assert_eq!(runtime.tokens(), committed);
    assert!(Arc::ptr_eq(&runtime.logits, &old));
    assert_eq!(bits(&old), expected);
    let evaluations = runtime.decoder.initial_capacities.len();
    assert!(
        runtime
            .generate(&committed, &options, &Cancellation::default(), |_| Ok(()))
            .is_err()
    );
    assert_eq!(runtime.decoder.initial_capacities.len(), evaluations);
    runtime.decoder.restore_fails = false;
    runtime.reset()?;
    assert!(!runtime.is_faulted());
    assert!(runtime.logits.is_empty());
    assert_eq!(bits(&old), expected);
    Ok(())
}

#[test]
fn shared_logits_snapshot_budget_charges_full_capacity_for_every_owner() -> Result<()> {
    let mut runtime = runtime()?;
    runtime.evaluate(1, &|| Ok(()))?;
    // Retained spare output capacity is real storage even though logits use a
    // shorter prefix. Conservatively charge it for each immutable owner.
    mutable_logits(&mut runtime.logits).try_reserve_exact(257)?;
    let snapshot = runtime.capture(0, &|| Ok(()))?;
    let minimum = runtime.logits.capacity() * size_of::<f32>()
        + size_of::<Vec<f32>>()
        + 2 * size_of::<usize>()
        + size_of::<Snapshot<Vec<u32>>>();
    assert!(snapshot.bytes >= minimum);
    runtime.limits.checkpoint_bytes = 2 * snapshot.bytes - 1;
    assert!(runtime.capture(snapshot.bytes, &|| Ok(())).is_err());
    assert!(Arc::ptr_eq(&runtime.logits, &snapshot.logits));
    runtime.limits.checkpoint_bytes += 1;
    let second = runtime.capture(snapshot.bytes, &|| Ok(()))?;
    assert_eq!(second.bytes, snapshot.bytes);
    assert!(Arc::ptr_eq(&snapshot.logits, &second.logits));
    Ok(())
}

#[test]
fn shared_logits_empty_snapshots_keep_reset_output_capacity_unique_and_reusable() -> Result<()> {
    let mut runtime = runtime()?;
    let options = Generation {
        max_tokens: 2,
        stop_tokens: vec![],
    };
    let mut pointer = None;
    for _ in 0..4 {
        runtime.generate(&[1], &options, &Cancellation::default(), |_| Ok(()))?;
        if let Some(expected) = pointer {
            assert_eq!(runtime.logits.as_ptr(), expected);
        }
        pointer = Some(runtime.logits.as_ptr());
        runtime.reset()?;
        assert!(runtime.logits.is_empty());
        assert_eq!(runtime.logits.capacity(), 257);
        let snapshot = runtime.capture(0, &|| Ok(()))?;
        assert!(snapshot.logits.is_empty());
        assert_eq!(snapshot.logits.capacity(), 0);
        assert!(!Arc::ptr_eq(&runtime.logits, &snapshot.logits));
        assert_eq!(Arc::strong_count(&runtime.logits), 1);
    }
    Ok(())
}
