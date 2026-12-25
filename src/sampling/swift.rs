//! Seeded Swift sampler bridge to the production Prism candidate/RNG contract.

use super::{
    FiniteLogits, MAX_COMPACT_TOP_K, Sampler,
    reasoning_budget::{ReasoningBudget, State as BudgetState},
    upstream::{
        Candidate, Candidates, Config, State, select_wide_logits, top_k_adjusted_logits,
        top_k_finite_logits, top_k_logits,
    },
};
use crate::kernels::{MAX_ROW_WORKERS, RowParallelism};
use crate::{Result, invalid};
#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
use fearless_simd::{Neon, f32x4, prelude::*, u32x4};
use std::collections::BTreeSet;

const PARALLEL_SCAN_MIN_LOGITS: usize = 16_384;

/// Delimiter sequences resolved from the verified Swift vocabulary for [`ReasoningBudget`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReasoningBudgetSequences {
    /// Opening delimiter token sequences (for example `<think>`).
    pub start: Vec<Vec<i32>>,
    /// Natural closing delimiter token sequences (for example `</think>`).
    pub end: Vec<Vec<i32>>,
    /// Forced suffix sequence emitted when budget exhausts (for example `\n</think>\n\n`).
    pub forced: Vec<i32>,
    /// Whether the prepared prompt already opens an active reasoning block.
    pub initial_thinking: bool,
}

/// Per-token model log-probability confidence captured from decoder logits before
/// sampling penalties or truncation.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenConfidence {
    /// Chosen vocabulary token identifier.
    pub token: u32,
    /// Exact `log_softmax` probability of [`Self::token`] from raw decoder logits (`<= 0.0`).
    pub logprob: f32,
    /// Top candidate `(token_id, logprob)` entries sorted descending by logprob.
    pub top_logprobs: Vec<(u32, f32)>,
}

/// Per-request sampling, anti-repetition, reasoning-budget, and logprob configuration
/// for [`SwiftSampler`].
#[derive(Clone, Debug, PartialEq)]
pub struct SwiftSamplerConfig {
    /// Sampling temperature in `(0.0, 2.0]` (default `1.0`).
    pub temperature: f32,
    /// Nucleus sampling cutoff in `(0.0, 1.0]` (default `0.95`).
    pub top_p: f32,
    /// Top-k cutoff in `0..=248_320`, where `0` admits the full vocabulary (default `20`).
    pub top_k: usize,
    /// Min-p threshold relative to the highest probability token in `[0.0, 1.0]` (default `0.0`).
    pub min_p: f32,
    /// Presence penalty in `[-2.0, 2.0]` applied to previously seen tokens (default `0.0`).
    pub presence_penalty: f32,
    /// Frequency penalty in `[-2.0, 2.0]` scaled by token count (default `0.0`).
    pub frequency_penalty: f32,
    /// Multiplicative repetition penalty in `(0.0, 2.0]` (default `1.0`).
    pub repeat_penalty: f32,
    /// Window length for repetition/frequency/presence penalties (default `64`).
    pub repeat_last_n: usize,
    /// DRY exponential repetition penalty multiplier in `[0.0, 4.0]` (default `0.0`).
    pub dry_multiplier: f32,
    /// DRY exponential base in `[1.0, 4.0]` (default `1.75`).
    pub dry_base: f32,
    /// DRY matched-prefix allowance before penalizing continuation in `1..=64` (default `2`).
    pub dry_allowed_length: usize,
    /// DRY sliding history window in `0..=8192` (default `1024`).
    pub dry_penalty_last_n: usize,
    /// Optional soft thinking-token budget; exhaustion forces `\n</think>\n\n` (default `None`).
    pub reasoning_budget: Option<u32>,
    /// Optional top-k raw log-probability count in `1..=20` streamed for `DeepConf` (default `None`).
    pub top_logprobs: Option<u8>,
}

impl Default for SwiftSamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: 1024,
            reasoning_budget: None,
            top_logprobs: None,
        }
    }
}

impl SwiftSamplerConfig {
    /// Validate all parameter bounds and reject nonfinite values.
    ///
    /// # Errors
    /// Rejects nonfinite or out-of-range sampling, penalty, DRY, budget, or logprob values.
    pub fn validate(&self) -> Result<()> {
        let finite = self.temperature.is_finite()
            && self.top_p.is_finite()
            && self.min_p.is_finite()
            && self.presence_penalty.is_finite()
            && self.frequency_penalty.is_finite()
            && self.repeat_penalty.is_finite()
            && self.dry_multiplier.is_finite()
            && self.dry_base.is_finite();
        if !(finite
            && 0.0 < self.temperature
            && self.temperature <= 2.0
            && 0.0 < self.top_p
            && self.top_p <= 1.0
            && self.top_k <= SwiftSampler::VOCABULARY
            && (0.0..=1.0).contains(&self.min_p)
            && (-2.0..=2.0).contains(&self.presence_penalty)
            && (-2.0..=2.0).contains(&self.frequency_penalty)
            && 0.0 < self.repeat_penalty
            && self.repeat_penalty <= 2.0
            && self.repeat_last_n <= 4096
            && (0.0..=4.0).contains(&self.dry_multiplier)
            && (1.0..=4.0).contains(&self.dry_base)
            && (self.dry_multiplier <= 0.0 || (1..=64).contains(&self.dry_allowed_length))
            && self.dry_allowed_length <= 64
            && self.dry_penalty_last_n <= 8192
            && self
                .reasoning_budget
                .is_none_or(|budget| (1..=262_144).contains(&budget))
            && self
                .top_logprobs
                .is_none_or(|count| (1..=20).contains(&count)))
        {
            return Err(invalid("Swift sampling configuration is out of bounds"));
        }
        Ok(())
    }

    /// True when the token-filtering/distribution stages match the canonical pinned default
    /// bitwise (`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, no penalties, no DRY`).
    #[must_use]
    pub const fn is_canonical_default_sampling(&self) -> bool {
        self.top_k == SwiftSampler::TOP_K && self.has_canonical_filters_except_top_k()
    }

    /// True for the explicit single-candidate policy supported by compact Vulkan readback.
    #[must_use]
    pub const fn is_compact_top_one(&self) -> bool {
        self.top_k == 1
            && self.has_canonical_filters_except_top_k()
            && self.reasoning_budget.is_none()
            && self.top_logprobs.is_none()
    }

    const fn has_canonical_filters_except_top_k(&self) -> bool {
        self.temperature.to_bits() == 1.0_f32.to_bits()
            && self.top_p.to_bits() == 0.95_f32.to_bits()
            && self.min_p.to_bits() == 0.0_f32.to_bits()
            && self.presence_penalty.to_bits() == 0.0_f32.to_bits()
            && self.frequency_penalty.to_bits() == 0.0_f32.to_bits()
            && self.repeat_penalty.to_bits() == 1.0_f32.to_bits()
            && self.dry_multiplier.to_bits() == 0.0_f32.to_bits()
    }
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Raw log_softmax value is finite and bounded in f64 before narrowing to binary32."
)]
const fn f64_to_f32(value: f64) -> f32 {
    value as f32
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn vector_exp_neg_x4(neon: Neon, neg_abs: f32x4<Neon>) -> f32x4<Neon> {
    let min_arg = f32x4::splat(neon, -87.0);
    let clamped = neg_abs.simd_lt(min_arg).select(min_arg, neg_abs);
    let magic = f32x4::splat(neon, 12_582_912.0);
    let z = clamped.mul_add(f32x4::splat(neon, f32::from_bits(0x3fb8_aa3b)), magic);
    let n = z - magic;
    let neg_n = -n;
    let remainder = neg_n.mul_add(f32x4::splat(neon, f32::from_bits(0x3f31_7200)), clamped);
    let remainder = neg_n.mul_add(f32x4::splat(neon, f32::from_bits(0x35bf_be8e)), remainder);
    let exponent = z.bitcast::<u32x4<Neon>>() << 23;
    let k = (exponent + u32x4::splat(neon, 1.0_f32.to_bits())).bitcast::<f32x4<Neon>>();
    let square = remainder * remainder;
    let inner = f32x4::splat(neon, f32::from_bits(0x3c07_2010))
        .mul_add(remainder, f32x4::splat(neon, f32::from_bits(0x3d2b_9f17)))
        .mul_add(
            square,
            f32x4::splat(neon, f32::from_bits(0x3e2a_af33))
                .mul_add(remainder, f32x4::splat(neon, f32::from_bits(0x3eff_fedb))),
        );
    let polynomial = inner.mul_add(
        square,
        f32x4::splat(neon, f32::from_bits(0x3f7f_fff6)) * remainder,
    );
    let exp_val = polynomial.mul_add(k, k);
    neg_abs
        .simd_lt(min_arg)
        .select(f32x4::splat(neon, 0.0), exp_val)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn sum_exp_neon(neon: Neon, logits: &[f32], max_logit: f32) -> f64 {
    let max_vec = f32x4::splat(neon, max_logit);
    let max_f64 = f64::from(max_logit);
    let (chunks4, tail) = logits.as_chunks::<4>();
    let mut sum_exp = 0.0_f64;
    // Flush 4-lane f32 accumulators every 256 chunks (1024 logits) to keep
    // floating-point summation drift well below 1e-6 while avoiding f64 exp.
    for block in chunks4.chunks(256) {
        let (pairs, rem) = block.as_chunks::<2>();
        let mut s0 = f32x4::splat(neon, 0.0);
        let mut s1 = f32x4::splat(neon, 0.0);
        for [a, b] in pairs {
            s0 += vector_exp_neg_x4(neon, f32x4::from_slice(neon, a) - max_vec);
            s1 += vector_exp_neg_x4(neon, f32x4::from_slice(neon, b) - max_vec);
        }
        for a in rem {
            s0 += vector_exp_neg_x4(neon, f32x4::from_slice(neon, a) - max_vec);
        }
        let arr = (s0 + s1).to_array();
        sum_exp += f64::from(arr[0]) + f64::from(arr[1]) + f64::from(arr[2]) + f64::from(arr[3]);
    }
    for &logit in tail {
        sum_exp += (f64::from(logit) - max_f64).exp();
    }
    sum_exp
}

fn sum_exp_chunk(logits: &[f32], max_logit: f32) -> f64 {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(neon) = fearless_simd::Level::baseline().as_neon() {
        return sum_exp_neon(neon, logits, max_logit);
    }

    let max_f64 = f64::from(max_logit);
    let mut sum_exp = 0.0_f64;
    for &logit in logits {
        sum_exp += (f64::from(logit) - max_f64).exp();
    }
    sum_exp
}

fn log_sum_exp(logits: &[f32], max_logit: f32) -> f64 {
    f64::from(max_logit) + sum_exp_chunk(logits, max_logit).ln()
}

fn log_sum_exp_with_parallelism(
    logits: &[f32],
    max_logit: f32,
    parallelism: &RowParallelism,
) -> Result<f64> {
    let workers = parallelism.workers().min(MAX_ROW_WORKERS);
    if workers <= 1 || logits.len() < PARALLEL_SCAN_MIN_LOGITS {
        return Ok(log_sum_exp(logits, max_logit));
    }
    let chunk_len = logits.len().div_ceil(workers).div_ceil(1024) * 1024;
    let chunk_count = logits.len().div_ceil(chunk_len);
    if chunk_count <= 1 {
        return Ok(log_sum_exp(logits, max_logit));
    }
    let mut partial_sums = [0.0_f64; MAX_ROW_WORKERS];
    parallelism.update_chunks(&mut partial_sums[..chunk_count], 1, |chunk_idx, slot| {
        let start = chunk_idx * chunk_len;
        let end = (start + chunk_len).min(logits.len());
        slot[0] = sum_exp_chunk(&logits[start..end], max_logit);
        Ok(())
    })?;
    let mut total_sum = 0.0_f64;
    for &sum in &partial_sums[..chunk_count] {
        total_sum += sum;
    }
    Ok(f64::from(max_logit) + total_sum.ln())
}

fn greedy_argmax_chunk<const VALIDATE: bool>(
    chunk: &[f32],
    base_index: usize,
) -> Result<(usize, f32)> {
    let mut best = 0_usize;
    let mut maximum = chunk[0];
    if VALIDATE && !maximum.is_finite() {
        return Err(invalid("greedy sampling requires nonempty finite logits"));
    }
    let (blocks, remainder) = chunk.as_chunks::<64>();
    for (block_index, block) in blocks.iter().enumerate() {
        let mut lanes = super::selection::candidate_lane_mask64::<VALIDATE>(block, maximum);
        let block_base = block_index * 64;
        while lanes != 0 {
            let offset = usize::try_from(lanes.trailing_zeros())?;
            lanes &= lanes - 1;
            let value = block[offset];
            if VALIDATE && !value.is_finite() {
                return Err(invalid("greedy sampling requires nonempty finite logits"));
            }
            if value > maximum {
                best = block_base + offset;
                maximum = value;
            }
        }
    }
    let tail_base = blocks.len() * 64;
    for (offset, &value) in remainder.iter().enumerate() {
        if VALIDATE && !value.is_finite() {
            return Err(invalid("greedy sampling requires nonempty finite logits"));
        }
        if value > maximum {
            best = tail_base + offset;
            maximum = value;
        }
    }
    Ok((base_index + best, maximum))
}

fn greedy_argmax_with_parallelism<const VALIDATE: bool>(
    logits: &[f32],
    parallelism: &RowParallelism,
) -> Result<u32> {
    if logits.is_empty() || logits.len() > 1_048_576 {
        return Err(invalid("greedy sampling requires nonempty finite logits"));
    }
    let workers = parallelism.workers().min(MAX_ROW_WORKERS);
    if workers <= 1 || logits.len() < PARALLEL_SCAN_MIN_LOGITS {
        let (best, _) = greedy_argmax_chunk::<VALIDATE>(logits, 0)?;
        return u32::try_from(best).map_err(Into::into);
    }
    let chunk_len = logits.len().div_ceil(workers).div_ceil(64) * 64;
    let chunk_count = logits.len().div_ceil(chunk_len);
    if chunk_count <= 1 {
        let (best, _) = greedy_argmax_chunk::<VALIDATE>(logits, 0)?;
        return u32::try_from(best).map_err(Into::into);
    }
    let mut slots = [(0_usize, f32::NEG_INFINITY); MAX_ROW_WORKERS];
    parallelism.update_chunks(&mut slots[..chunk_count], 1, |chunk_idx, slot| {
        let start = chunk_idx * chunk_len;
        let end = (start + chunk_len).min(logits.len());
        slot[0] = greedy_argmax_chunk::<VALIDATE>(&logits[start..end], start)?;
        Ok(())
    })?;
    let (mut best_id, mut best_val) = slots[0];
    for &(id, val) in &slots[1..chunk_count] {
        if val > best_val {
            best_id = id;
            best_val = val;
        }
    }
    u32::try_from(best_id).map_err(Into::into)
}

#[derive(Default)]
struct TopKChunkState {
    heap: Vec<Candidate>,
    heap_min: f32,
}

fn make_top_k_heap(data: &mut [Candidate]) {
    let keep = data.len();
    if keep > 1 {
        for parent in (0..=(keep - 2) / 2).rev() {
            let value = data[parent];
            adjust_heap(data, parent, keep, value);
        }
    }
}

fn sort_top_k_heap(data: &mut [Candidate]) {
    for end in (1..data.len()).rev() {
        let value = data[end];
        data[end] = data[0];
        adjust_heap(data, 0, end, value);
    }
}

fn adjust_heap(data: &mut [Candidate], mut hole: usize, length: usize, value: Candidate) {
    let top = hole;
    let mut child = hole;
    while child < (length - 1) / 2 {
        child = 2 * (child + 1);
        if data[child].logit > data[child - 1].logit {
            child -= 1;
        }
        data[hole] = data[child];
        hole = child;
    }
    if length.is_multiple_of(2) && child == (length - 2) / 2 {
        child = 2 * (child + 1);
        data[hole] = data[child - 1];
        hole = child - 1;
    }
    while hole > top {
        let parent = (hole - 1) / 2;
        if data[parent].logit.partial_cmp(&value.logit) != Some(std::cmp::Ordering::Greater) {
            break;
        }
        data[hole] = data[parent];
        hole = parent;
    }
    data[hole] = value;
}

const fn adjusted_logit_at(
    raw_logit: f32,
    token_idx: usize,
    chunk_adjusted: &[(usize, f32)],
    adjustment_index: &mut usize,
) -> f32 {
    while *adjustment_index < chunk_adjusted.len()
        && chunk_adjusted[*adjustment_index].0 < token_idx
    {
        *adjustment_index += 1;
    }
    if *adjustment_index < chunk_adjusted.len() && chunk_adjusted[*adjustment_index].0 == token_idx
    {
        let adj = chunk_adjusted[*adjustment_index].1;
        *adjustment_index += 1;
        adj
    } else {
        raw_logit
    }
}

fn init_chunk_top_k_heap<const VALIDATE: bool>(
    chunk_logits: &[f32],
    base_token: usize,
    init_len: usize,
    chunk_adjusted: &[(usize, f32)],
    heap: &mut Vec<Candidate>,
) -> Result<usize> {
    heap.clear();
    if heap.capacity() < init_len {
        heap.try_reserve_exact(init_len)?;
    }
    let mut adjustment_index = 0_usize;
    for (offset, &raw_logit) in chunk_logits[..init_len].iter().enumerate() {
        if VALIDATE && !raw_logit.is_finite() {
            heap.clear();
            return Err(invalid(
                "Swift sampling requires the complete finite pinned vocabulary",
            ));
        }
        let token_idx = base_token + offset;
        let logit = adjusted_logit_at(raw_logit, token_idx, chunk_adjusted, &mut adjustment_index);
        heap.push(Candidate {
            id: i32::try_from(token_idx)?,
            logit,
            probability: 0.0,
        });
    }
    Ok(adjustment_index)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn scan_top_k_tail_neon<const VALIDATE: bool>(
    neon: Neon,
    tail: &[f32],
    base_token: usize,
    keep: usize,
    heap: &mut Vec<Candidate>,
) -> Result<()> {
    let mut cutoff = f32x4::splat(neon, heap[0].logit);
    let (blocks, remainder) = tail.as_chunks::<16>();
    for (block_index, block) in blocks.iter().enumerate() {
        let v0 = f32x4::from_slice(neon, &block[0..4]);
        let v1 = f32x4::from_slice(neon, &block[4..8]);
        let v2 = f32x4::from_slice(neon, &block[8..12]);
        let v3 = f32x4::from_slice(neon, &block[12..16]);
        let m0 = v0.simd_gt(cutoff);
        let m1 = v1.simd_gt(cutoff);
        let m2 = v2.simd_gt(cutoff);
        let m3 = v3.simd_gt(cutoff);
        let mut hit = m0.to_bitmask()
            | (m1.to_bitmask() << 4)
            | (m2.to_bitmask() << 8)
            | (m3.to_bitmask() << 12);
        let bad = if VALIDATE {
            u64::from(
                !((v0.is_finite() & v1.is_finite()) & (v2.is_finite() & v3.is_finite())).all_true(),
            )
        } else {
            0
        };
        if (hit | bad) == 0 {
            continue;
        }
        if VALIDATE && bad != 0 {
            heap.clear();
            return Err(invalid(
                "Swift sampling requires the complete finite pinned vocabulary",
            ));
        }
        let block_base = base_token + block_index * 16;
        let mut root_changed = false;
        while hit != 0 {
            let offset = usize::try_from(hit.trailing_zeros())?;
            hit &= hit - 1;
            let logit = block[offset];
            if logit > heap[0].logit {
                let value = Candidate {
                    id: i32::try_from(block_base + offset)?,
                    logit,
                    probability: 0.0,
                };
                adjust_heap(heap, 0, keep, value);
                root_changed = true;
            }
        }
        if root_changed {
            cutoff = f32x4::splat(neon, heap[0].logit);
        }
    }
    let tail_base = base_token + blocks.len() * 16;
    for (offset, &logit) in remainder.iter().enumerate() {
        if VALIDATE && !logit.is_finite() {
            heap.clear();
            return Err(invalid(
                "Swift sampling requires the complete finite pinned vocabulary",
            ));
        }
        if logit > heap[0].logit {
            let value = Candidate {
                id: i32::try_from(tail_base + offset)?,
                logit,
                probability: 0.0,
            };
            adjust_heap(heap, 0, keep, value);
        }
    }
    Ok(())
}

fn select_top_k_unadjusted<const VALIDATE: bool>(
    logits: &[f32],
    keep: usize,
    backing: &mut Vec<Candidate>,
) -> Result<()> {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(neon) = fearless_simd::Level::baseline().as_neon() {
        let _ = init_chunk_top_k_heap::<VALIDATE>(logits, 0, keep, &[], backing)?;
        make_top_k_heap(backing);
        scan_top_k_tail_neon::<VALIDATE>(neon, &logits[keep..], keep, keep, backing)?;
        sort_top_k_heap(backing);
        return Ok(());
    }

    if VALIDATE {
        top_k_logits(logits, keep, backing)
    } else {
        top_k_finite_logits(FiniteLogits::from_validated(logits)?, keep, backing)
    }
}

fn scan_top_k_chunk<const VALIDATE: bool>(
    chunk_logits: &[f32],
    base_token: usize,
    keep: usize,
    chunk_adjusted: &[(usize, f32)],
    state: &mut TopKChunkState,
    sort_by_id: bool,
) -> Result<()> {
    let init_len = keep.min(chunk_logits.len());
    let mut adjustment_index = init_chunk_top_k_heap::<VALIDATE>(
        chunk_logits,
        base_token,
        init_len,
        chunk_adjusted,
        &mut state.heap,
    )?;
    if chunk_logits.len() <= keep {
        state.heap_min = f32::NEG_INFINITY;
        if !sort_by_id {
            make_top_k_heap(&mut state.heap);
        }
        return Ok(());
    }
    make_top_k_heap(&mut state.heap);
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if chunk_adjusted.is_empty()
        && let Some(neon) = fearless_simd::Level::baseline().as_neon()
    {
        scan_top_k_tail_neon::<VALIDATE>(
            neon,
            &chunk_logits[keep..],
            base_token + keep,
            keep,
            &mut state.heap,
        )?;
        state.heap_min = state.heap[0].logit;
        if sort_by_id {
            state.heap.sort_unstable_by_key(|candidate| candidate.id);
        }
        return Ok(());
    }
    let (blocks, remainder) = chunk_logits[keep..].as_chunks::<64>();
    for (block_index, block) in blocks.iter().enumerate() {
        let global_base = base_token + keep + block_index * 64;
        let mut lanes =
            super::selection::candidate_lane_mask64::<VALIDATE>(block, state.heap[0].logit);
        let first_adjustment = adjustment_index;
        while adjustment_index < chunk_adjusted.len()
            && chunk_adjusted[adjustment_index].0 < global_base + 64
        {
            lanes |= 1_u64 << (chunk_adjusted[adjustment_index].0 - global_base);
            adjustment_index += 1;
        }
        let mut block_adj_idx = 0_usize;
        let block_adjustments = &chunk_adjusted[first_adjustment..adjustment_index];
        while lanes != 0 {
            let offset = usize::try_from(lanes.trailing_zeros())?;
            lanes &= lanes - 1;
            let raw_logit = block[offset];
            if VALIDATE && !raw_logit.is_finite() {
                state.heap.clear();
                return Err(invalid(
                    "Swift sampling requires the complete finite pinned vocabulary",
                ));
            }
            let token_idx = global_base + offset;
            let logit =
                adjusted_logit_at(raw_logit, token_idx, block_adjustments, &mut block_adj_idx);
            if logit > state.heap[0].logit {
                let value = Candidate {
                    id: i32::try_from(token_idx)?,
                    logit,
                    probability: 0.0,
                };
                adjust_heap(&mut state.heap, 0, keep, value);
            }
        }
    }
    let tail_base = base_token + keep + blocks.len() * 64;
    for (offset, &raw_logit) in remainder.iter().enumerate() {
        if VALIDATE && !raw_logit.is_finite() {
            state.heap.clear();
            return Err(invalid(
                "Swift sampling requires the complete finite pinned vocabulary",
            ));
        }
        let token_idx = tail_base + offset;
        let logit = adjusted_logit_at(raw_logit, token_idx, chunk_adjusted, &mut adjustment_index);
        if logit > state.heap[0].logit {
            let value = Candidate {
                id: i32::try_from(token_idx)?,
                logit,
                probability: 0.0,
            };
            adjust_heap(&mut state.heap, 0, keep, value);
        }
    }
    state.heap_min = state.heap[0].logit;
    if sort_by_id {
        state.heap.sort_unstable_by_key(|candidate| candidate.id);
    }
    Ok(())
}

fn select_top_k_with_parallelism<const VALIDATE: bool>(
    logits: &[f32],
    keep: usize,
    adjusted: &[(usize, f32)],
    backing: &mut Vec<Candidate>,
    states: &mut [TopKChunkState; MAX_ROW_WORKERS],
    parallelism: &RowParallelism,
) -> Result<()> {
    if keep == 0 || keep > 128 || keep > logits.len() || logits.len() > 1_048_576 {
        backing.clear();
        return Err(invalid("bounded logit top-k extent is invalid"));
    }
    let workers = parallelism.workers().min(MAX_ROW_WORKERS);
    if workers <= 1 || logits.len() < PARALLEL_SCAN_MIN_LOGITS {
        return if adjusted.is_empty() {
            select_top_k_unadjusted::<VALIDATE>(logits, keep, backing)
        } else {
            top_k_adjusted_logits::<VALIDATE>(logits, keep, adjusted, backing)
        };
    }
    let chunk_len = logits.len().div_ceil(workers).div_ceil(64) * 64;
    let chunk_count = logits.len().div_ceil(chunk_len);
    if chunk_count <= 1 {
        return if adjusted.is_empty() {
            select_top_k_unadjusted::<VALIDATE>(logits, keep, backing)
        } else {
            top_k_adjusted_logits::<VALIDATE>(logits, keep, adjusted, backing)
        };
    }
    let dispatch_result =
        parallelism.update_chunks(&mut states[..chunk_count], 1, |chunk_idx, slot| {
            let start = chunk_idx * chunk_len;
            let end = (start + chunk_len).min(logits.len());
            let adj_lo = adjusted.partition_point(|&(id, _)| id < start);
            let adj_hi = adj_lo + adjusted[adj_lo..].partition_point(|&(id, _)| id < end);
            scan_top_k_chunk::<VALIDATE>(
                &logits[start..end],
                start,
                keep,
                &adjusted[adj_lo..adj_hi],
                &mut slot[0],
                chunk_idx > 0,
            )
        });
    if let Err(error) = dispatch_result {
        backing.clear();
        return Err(error);
    }
    backing.clear();
    backing.try_reserve_exact(keep)?;
    backing.extend_from_slice(&states[0].heap);
    let h0_initial_min = backing[0].logit;
    let mut any_later_exceeded_h0 = false;
    let mut max_evicted = f32::NEG_INFINITY;
    for state in &states[..chunk_count] {
        max_evicted = max_evicted.max(state.heap_min);
    }
    for state in &states[1..chunk_count] {
        for &candidate in &state.heap {
            if candidate.logit > h0_initial_min {
                any_later_exceeded_h0 = true;
            }
            if candidate.logit > backing[0].logit {
                max_evicted = max_evicted.max(backing[0].logit);
                adjust_heap(backing, 0, keep, candidate);
            } else {
                max_evicted = max_evicted.max(candidate.logit);
            }
        }
    }
    sort_top_k_heap(backing);
    if keep > 1 && any_later_exceeded_h0 {
        let final_cutoff = backing[keep - 1].logit;
        let has_internal_tie = backing.windows(2).any(|pair| {
            pair[0].logit.partial_cmp(&pair[1].logit) == Some(std::cmp::Ordering::Equal)
        });
        if has_internal_tie || max_evicted >= final_cutoff {
            return if adjusted.is_empty() {
                select_top_k_unadjusted::<VALIDATE>(logits, keep, backing)
            } else {
                top_k_adjusted_logits::<VALIDATE>(logits, keep, adjusted, backing)
            };
        }
    }
    Ok(())
}

fn compute_token_confidence<const VALIDATE: bool>(
    logits: &[f32],
    chosen: u32,
    top_k: usize,
    confidence_buffer: &mut Vec<Candidate>,
    top_k_states: &mut [TopKChunkState; MAX_ROW_WORKERS],
    parallelism: &RowParallelism,
) -> Result<TokenConfidence> {
    let max_logit = if top_k > 0 {
        select_top_k_with_parallelism::<VALIDATE>(
            logits,
            top_k,
            &[],
            confidence_buffer,
            top_k_states,
            parallelism,
        )?;
        confidence_buffer
            .first()
            .map_or(f32::NEG_INFINITY, |c| c.logit)
    } else {
        confidence_buffer.clear();
        let best_id = greedy_argmax_with_parallelism::<VALIDATE>(logits, parallelism)?;
        logits[usize::try_from(best_id)?]
    };

    let log_z = log_sum_exp_with_parallelism(logits, max_logit, parallelism)?;
    let chosen_idx = usize::try_from(chosen)?;
    let chosen_logit = *logits
        .get(chosen_idx)
        .ok_or_else(|| invalid("Swift sampler selected out-of-range token"))?;
    let logprob = f64_to_f32(f64::from(chosen_logit) - log_z);

    let top_logprobs = confidence_buffer
        .iter()
        .filter_map(|candidate| {
            u32::try_from(candidate.id)
                .ok()
                .map(|id| (id, f64_to_f32(f64::from(candidate.logit) - log_z)))
        })
        .collect();
    Ok(TokenConfidence {
        token: chosen,
        logprob,
        top_logprobs,
    })
}

/// Seeded sampler for the pinned 248,320-token Swift model.
///
/// The canonical default configuration retains the fixed top-k 20, top-p 0.95
/// (`min_keep = 1`), min-p 0, temperature 1, zero-history, and Windows MSVC
/// MT19937 distribution fast path bit-for-bit. Explicit calibrated sampling,
/// penalties, DRY anti-repetition, soft reasoning budgets, and opt-in per-token
/// log-probability confidence are also supported while preserving independent
/// rollback cloning and reset semantics.
pub struct SwiftSampler {
    config: SwiftSamplerConfig,
    top_p: State,
    distribution: State,
    penalties: Option<State>,
    dry: Option<State>,
    budget: Option<ReasoningBudget>,
    min_p_stage: Option<State>,
    temperature_stage: Option<State>,
    backing: Vec<Candidate>,
    confidence_backing: Vec<Candidate>,
    top_k_states: [TopKChunkState; MAX_ROW_WORKERS],
    dry_scratch: Vec<(i32, f32)>,
    rep_scratch: Vec<(i32, usize)>,
    adjusted_scratch: Vec<(usize, f32)>,
    last_confidence: Option<TokenConfidence>,
    row_parallelism: RowParallelism,
}

impl Clone for SwiftSampler {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            top_p: self.top_p.clone(),
            distribution: self.distribution.clone(),
            penalties: self.penalties.clone(),
            dry: self.dry.clone(),
            budget: self.budget.clone(),
            min_p_stage: self.min_p_stage.clone(),
            temperature_stage: self.temperature_stage.clone(),
            backing: Vec::new(),
            confidence_backing: Vec::new(),
            top_k_states: std::array::from_fn(|_| TopKChunkState::default()),
            dry_scratch: Vec::new(),
            rep_scratch: Vec::new(),
            adjusted_scratch: Vec::new(),
            last_confidence: None,
            row_parallelism: self.row_parallelism.clone(),
        }
    }
}

impl SwiftSampler {
    const TOP_K: usize = 20;

    /// Vocabulary extent declared by the pinned Swift model.
    pub const VOCABULARY: usize = 248_320;

    /// Creates the fixed chain with a reproducible explicit native seed.
    ///
    /// # Errors
    /// Rejects `u32::MAX`, the upstream entropy sentinel, so reset and replay
    /// retain the exact seed instead of silently selecting fresh entropy.
    pub fn new(seed: u32) -> Result<Self> {
        if seed == u32::MAX {
            return Err(invalid(
                "Swift sampling requires an explicit non-sentinel seed",
            ));
        }
        Ok(Self {
            config: SwiftSamplerConfig::default(),
            top_p: State::new(Config::TopP {
                probability: 0.95,
                min_keep: 1,
            })?,
            distribution: State::new(Config::Distribution(seed))?,
            penalties: None,
            dry: None,
            budget: None,
            min_p_stage: None,
            temperature_stage: None,
            backing: Vec::new(),
            confidence_backing: Vec::new(),
            top_k_states: std::array::from_fn(|_| TopKChunkState::default()),
            dry_scratch: Vec::new(),
            rep_scratch: Vec::new(),
            adjusted_scratch: Vec::new(),
            last_confidence: None,
            row_parallelism: RowParallelism::default(),
        })
    }

    /// Binds a [`RowParallelism`] worker pool for parallel vocabulary scanning.
    #[cfg_attr(
        not(feature = "parallel-rows"),
        expect(
            clippy::missing_const_for_fn,
            reason = "With parallel-rows enabled, replacing RowParallelism drops the previous pool handle."
        )
    )]
    pub fn set_row_parallelism(&mut self, parallelism: RowParallelism) {
        self.row_parallelism = parallelism;
    }

    /// Returns a copy of this sampler configured with `parallelism` for vocabulary scans.
    #[must_use]
    #[cfg_attr(
        not(feature = "parallel-rows"),
        expect(
            clippy::missing_const_for_fn,
            reason = "With parallel-rows enabled, replacing RowParallelism drops the previous pool handle."
        )
    )]
    pub fn with_row_parallelism(mut self, parallelism: RowParallelism) -> Self {
        self.row_parallelism = parallelism;
        self
    }

    /// Creates a configured sampler with an explicit reproducible native seed.
    ///
    /// # Errors
    /// Rejects sentinel `u32::MAX` seeds or invalid sampling/budget options.
    pub fn with_config(
        seed: u32,
        config: SwiftSamplerConfig,
        budget_sequences: Option<ReasoningBudgetSequences>,
        dry_breakers: &[Vec<i32>],
    ) -> Result<Self> {
        let mut sampler = Self::new(seed)?;
        sampler.apply_request_config(config, budget_sequences, dry_breakers)?;
        Ok(sampler)
    }

    /// Reconfigures per-request sampling, penalties, DRY, and soft reasoning budget
    /// while preserving the active MT19937 RNG progression across requests.
    ///
    /// # Errors
    /// Validates all parameters atomically before replacing active stages.
    pub fn apply_request_config(
        &mut self,
        config: SwiftSamplerConfig,
        budget_sequences: Option<ReasoningBudgetSequences>,
        dry_breakers: &[Vec<i32>],
    ) -> Result<()> {
        config.validate()?;
        let top_p = State::new(Config::TopP {
            probability: config.top_p,
            min_keep: 1,
        })?;
        let min_p_stage = if config.min_p > 0.0 {
            Some(State::new(Config::MinP {
                probability: config.min_p,
                min_keep: 1,
            })?)
        } else {
            None
        };
        let temperature_stage = if config.temperature.to_bits() == 1.0_f32.to_bits() {
            None
        } else {
            Some(State::new(Config::Temperature(config.temperature))?)
        };
        let has_penalties = config.repeat_last_n > 0
            && (config.repeat_penalty.to_bits() != 1.0_f32.to_bits()
                || config.frequency_penalty.to_bits() != 0.0_f32.to_bits()
                || config.presence_penalty.to_bits() != 0.0_f32.to_bits());
        let penalties = if has_penalties {
            Some(State::new(Config::Penalties {
                vocabulary_size: Self::VOCABULARY,
                last_n: i32::try_from(config.repeat_last_n)?,
                repeat: config.repeat_penalty,
                frequency: config.frequency_penalty,
                presence: config.presence_penalty,
            })?)
        } else {
            None
        };
        let has_dry = config.dry_multiplier > 0.0 && config.dry_penalty_last_n > 0;
        let dry = if has_dry {
            Some(State::new(Config::Dry {
                multiplier: config.dry_multiplier,
                base: config.dry_base,
                allowed_length: config.dry_allowed_length,
                last_n: i32::try_from(config.dry_penalty_last_n)?,
                sequence_breakers: unique_sorted_dry_breakers(dry_breakers.to_vec()),
            })?)
        } else {
            None
        };
        let budget = match (config.reasoning_budget, budget_sequences) {
            (Some(limit), Some(sequences)) => Some(ReasoningBudget::new(
                sequences.start,
                sequences.end,
                sequences.forced,
                i32::try_from(limit)?,
                if sequences.initial_thinking {
                    BudgetState::Counting
                } else {
                    BudgetState::Done
                },
            )?),
            (Some(_), None) => {
                return Err(invalid(
                    "Swift reasoning budget requires tokenizer delimiter sequences",
                ));
            }
            (None, _) => None,
        };
        self.config = config;
        self.top_p = top_p;
        self.min_p_stage = min_p_stage;
        self.temperature_stage = temperature_stage;
        self.penalties = penalties;
        self.dry = dry;
        self.budget = budget;
        self.last_confidence = None;
        Ok(())
    }

    /// Active sampler configuration.
    #[must_use]
    pub const fn config(&self) -> &SwiftSamplerConfig {
        &self.config
    }

    /// Record prior prompt history tokens into active repetition/DRY states without drawing RNG.
    pub fn seed_history(&mut self, tokens: &[u32]) {
        if self.penalties.is_none() && self.dry.is_none() {
            return;
        }
        for &tok in tokens {
            if let Ok(token) = i32::try_from(tok) {
                if let Some(penalties) = &mut self.penalties {
                    penalties.accept(token);
                }
                if let Some(dry) = &mut self.dry {
                    dry.accept(token);
                }
            }
        }
    }

    /// Restores the original seed, including the production draw ordering.
    pub fn reset(&mut self) {
        self.distribution.reset();
        if let Some(penalties) = &mut self.penalties {
            penalties.reset();
        }
        if let Some(dry) = &mut self.dry {
            dry.reset();
        }
        if let Some(budget) = &mut self.budget {
            budget.reset();
        }
        self.last_confidence = None;
    }

    fn accept_sampled_token(&mut self, token: u32) -> Result<()> {
        let token_i32 = i32::try_from(token)?;
        if let Some(penalties) = &mut self.penalties {
            penalties.accept(token_i32);
        }
        if let Some(dry) = &mut self.dry {
            dry.accept(token_i32);
        }
        if let Some(budget) = &mut self.budget {
            budget.accept(token_i32);
        }
        Ok(())
    }
}

impl Sampler for SwiftSampler {
    fn sample(&mut self, logits: &[f32]) -> Result<u32> {
        self.last_confidence = None;
        if logits.len() != Self::VOCABULARY {
            return Err(invalid(
                "Swift sampling requires the complete finite pinned vocabulary",
            ));
        }
        self.sample_with_logits::<true>(logits)
    }

    fn sample_finite(&mut self, logits: FiniteLogits<'_>) -> Result<u32> {
        self.last_confidence = None;
        let slice = logits.as_slice();
        if slice.len() != Self::VOCABULARY {
            return Err(invalid(
                "Swift sampling requires the complete finite pinned vocabulary",
            ));
        }
        self.sample_with_logits::<false>(slice)
    }

    fn accepts_top_logit(&self) -> bool {
        self.config.is_compact_top_one()
    }

    fn sample_top_logit(&mut self, token: u32, logit: f32) -> Result<u32> {
        if !self.accepts_top_logit()
            || !logit.is_finite()
            || !usize::try_from(token).is_ok_and(|id| id < Self::VOCABULARY)
        {
            return Err(invalid("Swift sampler cannot accept the compact top logit"));
        }
        self.last_confidence = None;
        let mut backing = std::mem::take(&mut self.backing);
        backing.clear();
        backing.push(Candidate {
            id: i32::try_from(token)?,
            logit,
            probability: 0.0,
        });
        let mut candidates = Candidates::new(backing, -1, true)?;
        let result = self.apply_custom_filter_and_draw(&mut candidates);
        self.backing = candidates.into_backing();
        let selected = result?;
        self.accept_sampled_token(selected)?;
        Ok(selected)
    }

    fn compact_top_k(&self) -> Option<usize> {
        if self.accepts_top_logit() {
            return Some(1);
        }
        ((2..=MAX_COMPACT_TOP_K).contains(&self.config.top_k)
            && self.penalties.is_none()
            && self.dry.is_none()
            && self.budget.is_none()
            && self.config.top_logprobs.is_none())
        .then_some(self.config.top_k)
    }

    fn sample_compact_top_k(&mut self, ranked: &[(u32, f32)]) -> Result<u32> {
        if self.compact_top_k() != Some(ranked.len())
            || ranked.windows(2).any(|pair| pair[0].1 <= pair[1].1)
            || ranked.iter().enumerate().any(|(index, &(token, logit))| {
                !logit.is_finite()
                    || !usize::try_from(token).is_ok_and(|id| id < Self::VOCABULARY)
                    || ranked[..index].iter().any(|&(id, _)| id == token)
            })
        {
            return Err(invalid("Swift sampler cannot accept these compact logits"));
        }
        if let [(token, logit)] = ranked {
            return self.sample_top_logit(*token, *logit);
        }
        self.last_confidence = None;
        let mut backing = std::mem::take(&mut self.backing);
        backing.clear();
        backing.try_reserve_exact(ranked.len())?;
        for &(token, logit) in ranked {
            backing.push(Candidate {
                id: i32::try_from(token)?,
                logit,
                probability: 0.0,
            });
        }
        let mut candidates = Candidates::new(backing, -1, true)?;
        let result = if self.config.is_canonical_default_sampling() {
            self.sample_candidates(&mut candidates)
        } else {
            self.apply_custom_filter_and_draw(&mut candidates)
        };
        self.backing = candidates.into_backing();
        let selected = result?;
        self.accept_sampled_token(selected)?;
        Ok(selected)
    }

    fn take_last_confidence(&mut self) -> Option<TokenConfidence> {
        self.last_confidence.take()
    }
}

impl SwiftSampler {
    fn sample_with_logits<const VALIDATE: bool>(&mut self, logits: &[f32]) -> Result<u32> {
        if VALIDATE
            && self
                .budget
                .as_ref()
                .and_then(ReasoningBudget::forced_token)
                .is_some()
        {
            for &value in logits {
                if !value.is_finite() {
                    return Err(invalid(
                        "Swift sampling requires the complete finite pinned vocabulary",
                    ));
                }
            }
        }
        let token =
            if let Some(forced) = self.budget.as_ref().and_then(ReasoningBudget::forced_token) {
                let forced_idx = usize::try_from(forced)?;
                let forced_logit = *logits
                    .get(forced_idx)
                    .ok_or_else(|| invalid("Swift forced reasoning token out of bounds"))?;
                let mut backing = std::mem::take(&mut self.backing);
                backing.clear();
                backing.push(Candidate {
                    id: forced,
                    logit: forced_logit,
                    probability: 0.0,
                });
                let mut candidates = Candidates::new(backing, -1, true)?;
                let selected = (|| -> Result<u32> {
                    self.distribution.apply(&mut candidates)?;
                    let idx = usize::try_from(candidates.selected())?;
                    let token = candidates
                        .data()
                        .get(idx)
                        .ok_or_else(|| invalid("Swift sampler selected an invalid candidate"))?;
                    Ok(u32::try_from(token.id)?)
                })();
                self.backing = candidates.into_backing();
                selected?
            } else if self.config.is_canonical_default_sampling() {
                let mut backing = std::mem::take(&mut self.backing);
                let result = select_top_k_with_parallelism::<VALIDATE>(
                    logits,
                    Self::TOP_K,
                    &[],
                    &mut backing,
                    &mut self.top_k_states,
                    &self.row_parallelism,
                );
                if let Err(error) = result {
                    self.backing = backing;
                    return Err(error);
                }
                let mut candidates = Candidates::new(backing, -1, true)?;
                let selected = self.sample_candidates(&mut candidates);
                self.backing = candidates.into_backing();
                selected?
            } else {
                self.sample_custom::<VALIDATE>(logits)?
            };
        if let Some(top_k_logprobs) = self.config.top_logprobs {
            let confidence = compute_token_confidence::<false>(
                logits,
                token,
                usize::from(top_k_logprobs),
                &mut self.confidence_backing,
                &mut self.top_k_states,
                &self.row_parallelism,
            )?;
            self.last_confidence = Some(confidence);
        }
        self.accept_sampled_token(token)?;
        Ok(token)
    }

    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        clippy::suboptimal_flops,
        reason = "Bounded native integer token counts convert to binary32 with upstream separate multiply-add rounding."
    )]
    fn build_sparse_adjusted_logits(&mut self, logits: &[f32]) {
        self.adjusted_scratch.clear();
        if let Some(dry) = &self.dry {
            dry.collect_dry_penalties(&mut self.dry_scratch);
        } else {
            self.dry_scratch.clear();
        }
        let rep_params = self
            .penalties
            .as_ref()
            .and_then(|p| p.collect_repetition_penalties(&mut self.rep_scratch));
        let dry_slice = &self.dry_scratch;
        let rep_slice = if rep_params.is_some() {
            &self.rep_scratch[..]
        } else {
            &[]
        };
        let mut d_idx = 0_usize;
        let mut r_idx = 0_usize;
        while d_idx < dry_slice.len() || r_idx < rep_slice.len() {
            let (next_id, dry_pen, rep_count) = match (dry_slice.get(d_idx), rep_slice.get(r_idx)) {
                (Some(&(d_id, pen)), Some(&(r_id, count))) => match d_id.cmp(&r_id) {
                    std::cmp::Ordering::Less => {
                        d_idx += 1;
                        (d_id, Some(pen), None)
                    }
                    std::cmp::Ordering::Greater => {
                        r_idx += 1;
                        (r_id, None, Some(count))
                    }
                    std::cmp::Ordering::Equal => {
                        d_idx += 1;
                        r_idx += 1;
                        (d_id, Some(pen), Some(count))
                    }
                },
                (Some(&(d_id, pen)), None) => {
                    d_idx += 1;
                    (d_id, Some(pen), None)
                }
                (None, Some(&(r_id, count))) => {
                    r_idx += 1;
                    (r_id, None, Some(count))
                }
                (None, None) => break,
            };
            let Ok(idx) = usize::try_from(next_id) else {
                continue;
            };
            let Some(&raw_logit) = logits.get(idx) else {
                continue;
            };
            let mut logit = raw_logit;
            if let Some(pen) = dry_pen {
                logit -= pen;
            }
            if let (Some(count), Some((repeat, frequency, presence))) = (rep_count, rep_params) {
                if logit <= 0.0 {
                    logit *= repeat;
                } else {
                    logit /= repeat;
                }
                logit -= count as f32 * frequency + presence;
            }
            self.adjusted_scratch.push((idx, logit));
        }
    }

    fn sample_custom<const VALIDATE: bool>(&mut self, logits: &[f32]) -> Result<u32> {
        let keep = self.config.top_k;
        let adjusted = if self.penalties.is_some() || self.dry.is_some() {
            self.build_sparse_adjusted_logits(logits);
            self.adjusted_scratch.as_slice()
        } else {
            &[]
        };
        let mut backing = std::mem::take(&mut self.backing);
        let selection = if (1..=128).contains(&keep) {
            select_top_k_with_parallelism::<VALIDATE>(
                logits,
                keep,
                adjusted,
                &mut backing,
                &mut self.top_k_states,
                &self.row_parallelism,
            )
        } else {
            select_wide_logits::<VALIDATE>(logits, keep, adjusted, &mut backing)
        };
        if let Err(error) = selection {
            self.backing = backing;
            return Err(error);
        }
        let mut candidates = Candidates::new(backing, -1, keep != 0)?;
        let result = self.apply_custom_filter_and_draw(&mut candidates);
        self.backing = candidates.into_backing();
        result
    }

    fn apply_custom_filter_and_draw(&mut self, candidates: &mut Candidates) -> Result<u32> {
        if let Some(min_p) = &mut self.min_p_stage {
            min_p.apply(candidates)?;
        }
        self.top_p.apply(candidates)?;
        if let Some(temperature) = &mut self.temperature_stage {
            temperature.apply(candidates)?;
        }
        self.distribution.apply(candidates)?;
        let selected = usize::try_from(candidates.selected())?;
        let token = candidates
            .data()
            .get(selected)
            .ok_or_else(|| invalid("Swift sampler selected an invalid candidate"))?;
        Ok(u32::try_from(token.id)?)
    }
}

/// Check DRY-breaker deduplication cleanly when callers resolve custom breaker slices.
fn unique_sorted_dry_breakers(breakers: Vec<Vec<i32>>) -> Vec<Vec<i32>> {
    let seen: BTreeSet<Vec<i32>> = breakers.into_iter().filter(|seq| !seq.is_empty()).collect();
    seen.into_iter().collect()
}

impl SwiftSampler {
    fn sample_candidates(&mut self, candidates: &mut Candidates) -> Result<u32> {
        if candidates.sorted() && candidates.data().len() <= Self::TOP_K {
            let mut weights = [0.0_f32; Self::TOP_K];
            self.distribution.apply_sorted_top_p_distribution(
                &self.top_p,
                candidates,
                &mut weights,
            )?;
        } else {
            // Keep the original independent stages for private unsorted inputs.
            // Ordinary Swift selection always supplies the bounded sorted heap.
            self.top_p.apply(candidates)?;
            self.distribution.apply(candidates)?;
        }
        // Native MinP(0) returns without mutation, and division by temperature
        // one preserves every finite logit bit (including signed zero). They
        // consume no draws and change no candidate metadata or probability.
        let selected = usize::try_from(candidates.selected())?;
        let token = candidates
            .data()
            .get(selected)
            .ok_or_else(|| invalid("Swift sampler selected an invalid candidate"))?;
        Ok(u32::try_from(token.id)?)
    }
}

#[cfg(test)]
mod tests {
    use super::{Sampler, SwiftSampler};
    use crate::sampling::upstream::{Candidate, Candidates, Config, State, top_k_logits};

    fn original_fixed_chain(
        distribution: &mut State,
        candidates: &mut Candidates,
    ) -> crate::Result<u32> {
        for config in [
            Config::TopP {
                probability: 0.95,
                min_keep: 1,
            },
            Config::MinP {
                probability: 0.0,
                min_keep: 1,
            },
            Config::Temperature(1.0),
        ] {
            State::new(config)?.apply(candidates)?;
        }
        distribution.apply(candidates)?;
        let selected = usize::try_from(candidates.selected())?;
        Ok(u32::try_from(candidates.data()[selected].id)?)
    }

    fn assert_candidate_bits(actual: &Candidates, expected: &Candidates) {
        assert_eq!(actual.selected(), expected.selected());
        assert_eq!(actual.sorted(), expected.sorted());
        assert_eq!(actual.offset(), expected.offset());
        assert_eq!(actual.data().len(), expected.data().len());
        let actual = actual.clone().into_backing();
        let expected = expected.clone().into_backing();
        assert_eq!(actual.len(), expected.len());
        for (observed, original) in actual.iter().zip(expected) {
            assert_eq!(observed.id, original.id);
            assert_eq!(observed.logit.to_bits(), original.logit.to_bits());
            assert_eq!(
                observed.probability.to_bits(),
                original.probability.to_bits()
            );
        }
    }

    #[test]
    fn compact_top_one_preserves_ties_and_seeded_draws_across_policy_switches() -> crate::Result<()>
    {
        use crate::sampling::Sampler;

        let config = super::SwiftSamplerConfig {
            top_k: 1,
            ..super::SwiftSamplerConfig::default()
        };
        let mut full = SwiftSampler::with_config(1234, config, None, &[])?;
        let mut compact = full.clone();
        let mut logits = vec![-1.0_f32; SwiftSampler::VOCABULARY];
        logits[64] = -0.0;
        logits[256] = 0.0;
        assert!(compact.accepts_top_logit());
        for _ in 0..5 {
            assert_eq!(full.sample(&logits)?, 64);
            assert_eq!(compact.sample_top_logit(64, -0.0)?, 64);
        }

        for sampler in [&mut full, &mut compact] {
            sampler.apply_request_config(super::SwiftSamplerConfig::default(), None, &[])?;
            assert!(!sampler.accepts_top_logit());
        }
        for _ in 0..32 {
            assert_eq!(full.sample(&logits)?, compact.sample(&logits)?);
        }
        Ok(())
    }

    #[test]
    fn compact_top_k_preserves_seeded_canonical_and_custom_draws() -> crate::Result<()> {
        use crate::sampling::Sampler;

        let mut logits = vec![-30.0; SwiftSampler::VOCABULARY];
        let mut ranked = Vec::new();
        for rank in 0_u16..20 {
            let id = u32::from(rank) * 97 + 17;
            let logit = -f32::from(rank) * 0.125;
            ranked.push((id, logit));
            logits[usize::try_from(id)?] = logit;
        }
        for config in [
            super::SwiftSamplerConfig::default(),
            super::SwiftSamplerConfig {
                top_k: 8,
                min_p: 0.7,
                top_p: 0.81,
                temperature: 0.67,
                ..Default::default()
            },
        ] {
            let cutoff = config.top_k;
            let mut full = SwiftSampler::with_config(1234, config, None, &[])?;
            let mut compact = full.clone();
            assert_eq!(compact.compact_top_k(), Some(cutoff));
            let mut duplicate = ranked[..cutoff].to_vec();
            duplicate[1].0 = duplicate[0].0;
            assert!(compact.sample_compact_top_k(&duplicate).is_err());
            for _ in 0..16 {
                assert_eq!(
                    full.sample(&logits)?,
                    compact.sample_compact_top_k(&ranked[..cutoff])?
                );
            }
        }
        for config in [
            super::SwiftSamplerConfig {
                presence_penalty: -0.25,
                ..Default::default()
            },
            super::SwiftSamplerConfig {
                dry_multiplier: 1.0,
                ..Default::default()
            },
            super::SwiftSamplerConfig {
                top_logprobs: Some(1),
                ..Default::default()
            },
        ] {
            let sampler = SwiftSampler::with_config(1234, config, None, &[])?;
            assert_eq!(sampler.compact_top_k(), None);
        }
        Ok(())
    }

    #[test]
    fn cached_top_p_exponents_preserve_original_backing_bits_draws_and_reset() -> crate::Result<()>
    {
        for width in [1_usize, 2, 19, 20] {
            let mut sampler = SwiftSampler::new(4242)?;
            let mut reference = State::new(Config::Distribution(4242))?;
            for round in 0_usize..64 {
                if round == 32 {
                    sampler.reset();
                    reference.reset();
                }
                let input = (0..width)
                    .map(|index| {
                        let value = f32::from(u16::try_from(index)?);
                        Ok(Candidate {
                            id: i32::try_from(index)?,
                            logit: match round % 10 {
                                0 => 0.0,
                                1 => {
                                    if index.is_multiple_of(2) {
                                        -0.0
                                    } else {
                                        0.0
                                    }
                                }
                                2 => -value,
                                3 => -value * 5.0,
                                4 => f32::MIN,
                                5 => f32::MAX,
                                6 => {
                                    if index == 0 {
                                        f32::MAX
                                    } else {
                                        f32::MIN
                                    }
                                }
                                7 => -value * 1000.0,
                                8 => -value * f32::EPSILON,
                                _ => -value * f32::from_bits(1),
                            },
                            probability: -0.0,
                        })
                    })
                    .collect::<crate::Result<Vec<_>>>()?;
                let mut original = Candidates::new(input, -1, true)?;
                let mut actual = original.clone();
                let mut independent = sampler.clone();
                let mut cloned_candidates = original.clone();
                let token = original_fixed_chain(&mut reference, &mut original)?;
                assert_eq!(sampler.sample_candidates(&mut actual)?, token);
                assert_eq!(
                    independent.sample_candidates(&mut cloned_candidates)?,
                    token
                );
                assert_candidate_bits(&actual, &original);
                assert_candidate_bits(&cloned_candidates, &original);
            }
        }
        Ok(())
    }

    fn assert_cached_rejected(
        distribution: &mut State,
        filter: &State,
        original: &Candidates,
        weights: &mut [f32],
    ) {
        let mut actual = original.clone();
        assert!(
            distribution
                .apply_sorted_top_p_distribution(filter, &mut actual, weights)
                .is_err()
        );
        assert_candidate_bits(&actual, original);
    }

    #[test]
    fn cached_top_p_guards_preserve_candidates_and_rng_with_unsorted_fallback() -> crate::Result<()>
    {
        let filter = State::new(Config::TopP {
            probability: 0.95,
            min_keep: 1,
        })?;
        let mut sampler = SwiftSampler::new(4242)?;
        let mut reference = State::new(Config::Distribution(4242))?;
        let backing = (0..20)
            .map(|id| Candidate {
                id,
                logit: 0.0,
                probability: -0.0,
            })
            .collect::<Vec<_>>();
        let original = Candidates::new(backing, -1, true)?;
        for capacity in [0, 19] {
            let mut weights = vec![0.0_f32; capacity];
            assert_cached_rejected(&mut sampler.distribution, &filter, &original, &mut weights);
        }
        for invalid in [
            Config::Temperature(1.0),
            Config::TopP {
                probability: 1.0,
                min_keep: 1,
            },
        ] {
            assert_cached_rejected(
                &mut sampler.distribution,
                &State::new(invalid)?,
                &original,
                &mut [0.0_f32; 20],
            );
        }
        let mut wrong_distribution = State::new(Config::TopK(20))?;
        assert_cached_rejected(
            &mut wrong_distribution,
            &filter,
            &original,
            &mut [0.0_f32; 20],
        );
        let mut candidates = original.clone();
        let mut expected = original.clone();
        assert_eq!(
            sampler.sample_candidates(&mut candidates)?,
            original_fixed_chain(&mut reference, &mut expected)?
        );
        assert_candidate_bits(&candidates, &expected);
        let mut unsorted = Candidates::new(original.into_backing(), -1, false)?;
        let before = unsorted.clone();
        assert_cached_rejected(
            &mut sampler.distribution,
            &filter,
            &unsorted,
            &mut [0.0_f32; 20],
        );
        let mut expected = before;
        assert_eq!(
            sampler.sample_candidates(&mut unsorted)?,
            original_fixed_chain(&mut reference, &mut expected)?
        );
        assert_candidate_bits(&unsorted, &expected);
        Ok(())
    }

    #[test]
    fn finite_selection_matches_checked_heap_bits_rng_reset_and_rejection() -> crate::Result<()> {
        let mut checked = SwiftSampler::new(4242)?;
        let mut finite = SwiftSampler::new(4242)?;
        let mut logits = vec![0.0; SwiftSampler::VOCABULARY];
        for round in 0_usize..32 {
            if round == 16 {
                checked.reset();
                finite.reset();
            }
            for (index, logit) in logits.iter_mut().enumerate() {
                *logit = match round % 8 {
                    0 => -0.0,
                    1 => {
                        if index.is_multiple_of(2) {
                            -0.0
                        } else {
                            0.0
                        }
                    }
                    2 => f32::MIN,
                    3 => f32::MAX,
                    4 => f32::from(u8::try_from(index % 7)?) - 3.0,
                    5 => f32::from(u16::try_from(index / 4)?),
                    6 => -f32::from(u16::try_from(index / 4)?),
                    _ => f32::from_bits(u32::try_from(index % 1024)?),
                };
            }
            let expected = checked.sample(&logits)?;
            let view = super::FiniteLogits::new(&logits)?;
            let mut independent = finite.clone();
            assert_eq!(finite.sample_finite(view)?, expected);
            assert_eq!(independent.sample_finite(view)?, expected);
            assert_eq!(checked.backing.len(), finite.backing.len());
            for (original, actual) in checked.backing.iter().zip(&finite.backing) {
                assert_eq!(actual.id, original.id);
                assert_eq!(actual.logit.to_bits(), original.logit.to_bits());
                assert_eq!(actual.probability.to_bits(), original.probability.to_bits());
            }
            // Rejected public and typed extents must not consume a draw or
            // replace the reusable allocation of either path.
            let allocation = finite.backing.as_ptr();
            assert!(
                finite
                    .sample_finite(super::FiniteLogits::new(&[0.0])?)
                    .is_err()
            );
            assert!(finite.sample(&[f32::NAN]).is_err());
            assert_eq!(finite.backing.as_ptr(), allocation);
        }
        assert_eq!(checked.sample(&logits)?, finite.sample(&logits)?);
        Ok(())
    }

    #[test]
    fn fixed_chain_reuses_filter_and_preserves_original_stage_bits_and_rng() -> crate::Result<()> {
        let mut actual = SwiftSampler::new(4242)?;
        let mut reference_distribution = State::new(Config::Distribution(4242))?;
        let mut invalid_logits = vec![0.0; SwiftSampler::VOCABULARY];
        invalid_logits[SwiftSampler::VOCABULARY - 1] = f32::NAN;
        for round in 0_usize..64 {
            if round == 32 {
                actual.reset();
                reference_distribution.reset();
            }
            // Rejected full-vocabulary input must not advance the retained
            // filter or distribution. The reference deliberately does no work.
            if round.is_multiple_of(16) {
                assert!(actual.sample(&invalid_logits).is_err());
            }
            let input = (0..SwiftSampler::TOP_K)
                .map(|index| {
                    let value = f32::from(u16::try_from(index)?);
                    Ok(Candidate {
                        id: i32::try_from(index)?,
                        logit: match round % 8 {
                            0 => 0.0,
                            1 => {
                                if index.is_multiple_of(2) {
                                    -0.0
                                } else {
                                    0.0
                                }
                            }
                            2 => value - 10.0,
                            3 => 10.0 - value,
                            4 => f32::MAX,
                            5 => f32::MIN,
                            6 => value * f32::from_bits(1),
                            _ => (value - 10.0) * 1000.0,
                        },
                        probability: -0.0,
                    })
                })
                .collect::<crate::Result<Vec<_>>>()?;
            let mut expected = Candidates::new(input, -1, false)?;
            let mut optimized = expected.clone();
            let mut independent_clone = actual.clone();
            let mut clone_candidates = expected.clone();
            let expected_token = original_fixed_chain(&mut reference_distribution, &mut expected)?;
            assert_eq!(actual.sample_candidates(&mut optimized)?, expected_token);
            assert_eq!(
                independent_clone.sample_candidates(&mut clone_candidates)?,
                expected_token
            );
            assert_eq!(optimized.selected(), expected.selected());
            assert_eq!(optimized.sorted(), expected.sorted());
            assert_eq!(optimized.offset(), expected.offset());
            assert_eq!(optimized.data().len(), expected.data().len());
            for (observed, original) in optimized.into_backing().iter().zip(expected.into_backing())
            {
                assert_eq!(observed.id, original.id);
                assert_eq!(observed.logit.to_bits(), original.logit.to_bits());
                assert_eq!(
                    observed.probability.to_bits(),
                    original.probability.to_bits()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn bounded_top_k_matches_full_candidate_filter_bit_for_bit() -> crate::Result<()> {
        let mut bounded = Vec::new();
        for kind in 0..8 {
            let logits = (0..SwiftSampler::VOCABULARY)
                .map(|index| {
                    Ok(match kind {
                        0 => 0.0,
                        1 => {
                            if index.is_multiple_of(2) {
                                0.0
                            } else {
                                -0.0
                            }
                        }
                        2 => f32::from(u16::try_from(index * 17 % 7)?) - 3.0,
                        3 => f32::from(u16::try_from(index / 4)?),
                        4 => -f32::from(u16::try_from(index / 4)?),
                        5 => {
                            let bits = u32::try_from(index)?
                                .wrapping_mul(1_664_525)
                                .wrapping_add(1_013_904_223);
                            // Clear one exponent bit to retain finite values,
                            // including subnormals, signs and wide magnitudes.
                            f32::from_bits(bits & 0xff7f_ffff)
                        }
                        6 => {
                            if index == SwiftSampler::VOCABULARY - 1 {
                                f32::MAX
                            } else {
                                f32::MIN
                            }
                        }
                        _ => {
                            if index == SwiftSampler::VOCABULARY - 1 {
                                f32::MIN
                            } else {
                                f32::MAX
                            }
                        }
                    })
                })
                .collect::<crate::Result<Vec<_>>>()?;
            let full = logits
                .iter()
                .enumerate()
                .map(|(index, &logit)| {
                    Ok(Candidate {
                        id: i32::try_from(index)?,
                        logit,
                        probability: 0.0,
                    })
                })
                .collect::<crate::Result<Vec<_>>>()?;
            let mut reference = Candidates::new(full, -1, false)?;
            State::new(Config::TopK(20))?.apply(&mut reference)?;
            top_k_logits(&logits, SwiftSampler::TOP_K, &mut bounded)?;
            assert_eq!(bounded.len(), SwiftSampler::TOP_K);
            assert_eq!(bounded.capacity(), SwiftSampler::TOP_K);
            for (actual, expected) in bounded.iter().zip(reference.data()) {
                assert_eq!(actual.id, expected.id, "input kind {kind}");
                assert_eq!(actual.logit.to_bits(), expected.logit.to_bits());
                assert_eq!(actual.probability.to_bits(), expected.probability.to_bits());
            }

            // Compare the unchanged probability and RNG stages against the full
            // candidate route after exercising every replacement/tie pattern.
            let mut sampler = SwiftSampler::new(4242)?;
            let mut control = SwiftSampler::new(4242)?;
            assert_eq!(
                sampler.sample(&logits)?,
                original_fixed_chain(&mut control.distribution, &mut reference)?,
                "input kind {kind}"
            );
            let uniform = vec![0.0; SwiftSampler::VOCABULARY];
            assert_eq!(sampler.sample(&uniform)?, control.sample(&uniform)?);
        }
        Ok(())
    }

    #[test]
    fn lane_pruned_heap_preserves_native_ties_threshold_advances_and_tails() -> crate::Result<()> {
        let mut bounded = Vec::new();
        for keep in [1_usize, 2, 20, 128] {
            for tail in 0..64 {
                for pattern in 0..7 {
                    let logits = (0..keep + 128 + tail)
                        .map(|index| {
                            let value = f32::from(u16::try_from(index)?);
                            Ok(match pattern {
                                0 => {
                                    if index.is_multiple_of(2) {
                                        0.0
                                    } else {
                                        -0.0
                                    }
                                }
                                1 => value,
                                2 => -value,
                                3 => {
                                    if index.is_multiple_of(16) {
                                        f32::MAX
                                    } else {
                                        f32::MIN
                                    }
                                }
                                4 => f32::from(u8::try_from(index % 7)?),
                                5 => f32::from_bits(u32::try_from(index % 5)?),
                                _ => {
                                    if index % 16 == 15 {
                                        value
                                    } else {
                                        -value
                                    }
                                }
                            })
                        })
                        .collect::<crate::Result<Vec<_>>>()?;
                    let backing = logits
                        .iter()
                        .enumerate()
                        .map(|(index, &logit)| {
                            Ok(Candidate {
                                id: i32::try_from(index)?,
                                logit,
                                probability: 0.0,
                            })
                        })
                        .collect::<crate::Result<Vec<_>>>()?;
                    let mut reference = Candidates::new(backing, -1, false)?;
                    State::new(Config::TopK(i32::try_from(keep)?))?.apply(&mut reference)?;
                    top_k_logits(&logits, keep, &mut bounded)?;
                    assert_eq!(bounded.len(), keep);
                    for (actual, expected) in bounded.iter().zip(reference.data()) {
                        assert_eq!(actual.id, expected.id);
                        assert_eq!(actual.logit.to_bits(), expected.logit.to_bits());
                        assert_eq!(actual.probability.to_bits(), expected.probability.to_bits());
                    }
                    let mut finite = Vec::new();
                    super::top_k_finite_logits(
                        super::FiniteLogits::new(&logits)?,
                        keep,
                        &mut finite,
                    )?;
                    for (actual, expected) in finite.iter().zip(&bounded) {
                        assert_eq!(actual.id, expected.id);
                        assert_eq!(actual.logit.to_bits(), expected.logit.to_bits());
                        assert_eq!(actual.probability.to_bits(), expected.probability.to_bits());
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn lane_pruned_heap_rejects_every_nonfinite_position_without_consuming_rng() -> crate::Result<()>
    {
        let mut logits = vec![0.0_f32; SwiftSampler::VOCABULARY];
        let mut sampler = SwiftSampler::new(4242)?;
        let mut control = sampler.clone();
        assert_eq!(sampler.sample(&logits)?, control.sample(&logits)?);
        let allocation = sampler.backing.as_ptr();
        // Initial heap, every SIMD lane after the heap, and every tail position
        // of the private selector all retain complete-vocabulary rejection.
        let mut small = vec![0.0_f32; SwiftSampler::TOP_K + 32 + 15];
        for index in 0..small.len() {
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                small[index] = invalid;
                assert!(top_k_logits(&small, SwiftSampler::TOP_K, &mut sampler.backing).is_err());
                assert_eq!(sampler.backing.len(), 0);
                assert_eq!(sampler.backing.as_ptr(), allocation);
            }
            small[index] = 0.0;
        }
        for lane in 0..16 {
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let index = SwiftSampler::TOP_K + lane;
                logits[index] = invalid;
                assert!(sampler.sample(&logits).is_err());
                assert_eq!(sampler.backing.as_ptr(), allocation);
                logits[index] = 0.0;
            }
        }
        assert_eq!(sampler.sample(&logits)?, control.sample(&logits)?);
        Ok(())
    }

    #[test]
    fn candidate_storage_reuses_top_k_backing_across_filters_rejection_and_reset()
    -> crate::Result<()> {
        let mut sampler = SwiftSampler::new(0)?;
        let mut logits = vec![0.0; SwiftSampler::VOCABULARY];
        assert_eq!(sampler.sample(&logits)?, 13);
        let allocation = sampler.backing.as_ptr();
        let capacity = sampler.backing.capacity();
        assert_eq!(sampler.backing.len(), SwiftSampler::TOP_K);
        assert_eq!(capacity, SwiftSampler::TOP_K);

        // Transaction checkpoints copy RNG state but never the top-k
        // scratch allocation. Subsequent independent draws still match.
        let mut control = sampler.clone();
        assert_eq!(control.backing.capacity(), 0);
        for peak in [248_319, 21, 0] {
            logits.fill(0.0);
            logits[peak] = 1000.0;
            let expected = u32::try_from(peak)?;
            assert_eq!(sampler.sample(&logits)?, expected);
            assert_eq!(control.sample(&logits)?, expected);
            assert_eq!(sampler.backing.as_ptr(), allocation);
            assert_eq!(sampler.backing.capacity(), capacity);
        }
        assert_ne!(control.backing.as_ptr(), allocation);

        logits.fill(0.0);
        logits[248_319] = f32::NAN;
        assert!(sampler.sample(&logits).is_err());
        assert!(sampler.sample(&[]).is_err());
        assert_eq!(sampler.backing.as_ptr(), allocation);
        logits[248_319] = 0.0;
        assert_eq!(sampler.sample(&logits)?, control.sample(&logits)?);

        sampler.reset();
        for expected in [13, 0, 0, 0, 13, 1, 8, 10, 8, 5, 9, 5] {
            assert_eq!(sampler.sample(&logits)?, expected);
            assert_eq!(sampler.backing.as_ptr(), allocation);
            assert_eq!(sampler.backing.capacity(), capacity);
        }
        Ok(())
    }

    #[test]
    fn selection_rejects_nonfinite_discarded_logits_without_losing_rng_or_storage()
    -> crate::Result<()> {
        let mut actual = SwiftSampler::new(42)?;
        let mut expected = SwiftSampler::new(42)?;
        let mut logits = vec![0.0; SwiftSampler::VOCABULARY];
        assert_eq!(actual.sample(&logits)?, expected.sample(&logits)?);
        let allocation = actual.backing.as_ptr();
        let capacity = actual.backing.capacity();
        for index in [0, 19, 20, SwiftSampler::VOCABULARY - 1] {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                logits[index] = value;
                assert!(actual.sample(&logits).is_err());
                assert_eq!(actual.backing.len(), 0);
                assert_eq!(actual.backing.as_ptr(), allocation);
                assert_eq!(actual.backing.capacity(), capacity);
                logits[index] = 0.0;
                assert_eq!(actual.sample(&logits)?, expected.sample(&logits)?);
            }
        }
        Ok(())
    }

    #[test]
    fn swift_sampler_config_preserves_canonical_default_and_supports_calibrated_controls()
    -> crate::Result<()> {
        let mut baseline = SwiftSampler::new(777)?;
        let mut configured_default =
            SwiftSampler::with_config(777, super::SwiftSamplerConfig::default(), None, &[])?;
        let mut logits = vec![-2.0_f32; SwiftSampler::VOCABULARY];
        logits[10] = 4.5;
        logits[11] = 4.25;
        logits[12] = 4.0;
        logits[13] = 3.75;
        for _ in 0..8 {
            assert_eq!(
                baseline.sample(&logits)?,
                configured_default.sample(&logits)?
            );
            assert!(configured_default.take_last_confidence().is_none());
        }

        // Reject out-of-range parameters atomically.
        for bad in [
            super::SwiftSamplerConfig {
                temperature: 0.0,
                ..super::SwiftSamplerConfig::default()
            },
            super::SwiftSamplerConfig {
                min_p: 1.5,
                ..super::SwiftSamplerConfig::default()
            },
            super::SwiftSamplerConfig {
                dry_multiplier: f32::NAN,
                ..super::SwiftSamplerConfig::default()
            },
            super::SwiftSamplerConfig {
                top_logprobs: Some(21),
                ..super::SwiftSamplerConfig::default()
            },
            super::SwiftSamplerConfig {
                reasoning_budget: Some(0),
                ..super::SwiftSamplerConfig::default()
            },
        ] {
            assert!(bad.validate().is_err());
        }

        // Verify calibrated sampling + penalties + DRY + top_logprobs confidence extraction.
        let mut calibrated = SwiftSampler::with_config(
            99,
            super::SwiftSamplerConfig {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 40,
                min_p: 0.05,
                presence_penalty: 0.4,
                frequency_penalty: 0.0,
                repeat_penalty: 1.15,
                repeat_last_n: 64,
                dry_multiplier: 0.8,
                dry_base: 1.75,
                dry_allowed_length: 2,
                dry_penalty_last_n: 128,
                reasoning_budget: None,
                top_logprobs: Some(3),
            },
            None,
            &[vec![100]],
        )?;
        let token = calibrated.sample(&logits)?;
        let conf = calibrated
            .take_last_confidence()
            .ok_or_else(|| crate::invalid("missing token confidence"))?;
        assert_eq!(conf.token, token);
        assert!(conf.logprob <= 0.0);
        assert_eq!(conf.top_logprobs.len(), 3);
        assert_eq!(conf.top_logprobs[0].0, 10);
        assert!(conf.top_logprobs.windows(2).all(|w| w[0].1 >= w[1].1));
        assert!(calibrated.take_last_confidence().is_none());

        // Verify ReasoningBudget forces </think> sequence cleanly even when logits disfavor it.
        let sequences = super::ReasoningBudgetSequences {
            start: vec![vec![50]],
            end: vec![vec![51]],
            forced: vec![52, 51, 52],
            initial_thinking: true,
        };
        let mut budgeted = SwiftSampler::with_config(
            17,
            super::SwiftSamplerConfig {
                reasoning_budget: Some(2),
                top_logprobs: Some(2),
                ..super::SwiftSamplerConfig::default()
            },
            Some(sequences),
            &[],
        )?;
        logits.fill(-50.0);
        logits[10] = 10.0;
        assert_eq!(budgeted.sample(&logits)?, 10); // remaining: 2 -> 1
        assert_eq!(budgeted.sample(&logits)?, 10); // remaining: 1 -> 0 -> Forcing
        let saved = budgeted.clone();
        assert_eq!(budgeted.sample(&logits)?, 52); // forced[0] even though logit[52] == -50.0
        assert_eq!(budgeted.sample(&logits)?, 51); // forced[1]
        assert_eq!(budgeted.sample(&logits)?, 52); // forced[2] -> Done
        assert_eq!(budgeted.sample(&logits)?, 10); // normal sampling resumes
        // Clone rollback restores exact forcing cursor.
        let mut restored = saved;
        assert_eq!(restored.sample(&logits)?, 52);
        Ok(())
    }

    struct FullVocabRefChain {
        dry: Option<State>,
        penalties: Option<State>,
        top_k: Option<State>,
        min_p: Option<State>,
        top_p: State,
        temperature: Option<State>,
        distribution: State,
    }

    impl FullVocabRefChain {
        fn new(
            seed: u32,
            config: &super::SwiftSamplerConfig,
            dry_breakers: &[Vec<i32>],
            history: &[u32],
        ) -> crate::Result<Self> {
            let mut dry = if config.dry_multiplier > 0.0 && config.dry_penalty_last_n > 0 {
                Some(State::new(Config::Dry {
                    multiplier: config.dry_multiplier,
                    base: config.dry_base,
                    allowed_length: config.dry_allowed_length,
                    last_n: i32::try_from(config.dry_penalty_last_n)?,
                    sequence_breakers: super::unique_sorted_dry_breakers(dry_breakers.to_vec()),
                })?)
            } else {
                None
            };
            let mut penalties = if config.repeat_last_n > 0
                && (config.repeat_penalty.to_bits() != 1.0_f32.to_bits()
                    || config.frequency_penalty.to_bits() != 0.0_f32.to_bits()
                    || config.presence_penalty.to_bits() != 0.0_f32.to_bits())
            {
                Some(State::new(Config::Penalties {
                    vocabulary_size: SwiftSampler::VOCABULARY,
                    last_n: i32::try_from(config.repeat_last_n)?,
                    repeat: config.repeat_penalty,
                    frequency: config.frequency_penalty,
                    presence: config.presence_penalty,
                })?)
            } else {
                None
            };
            for &tok in history {
                let t = i32::try_from(tok)?;
                if let Some(d) = &mut dry {
                    d.accept(t);
                }
                if let Some(p) = &mut penalties {
                    p.accept(t);
                }
            }
            Ok(Self {
                dry,
                penalties,
                top_k: (config.top_k > 0)
                    .then(|| State::new(Config::TopK(i32::try_from(config.top_k).unwrap_or(1))))
                    .transpose()?,
                min_p: (config.min_p > 0.0)
                    .then(|| {
                        State::new(Config::MinP {
                            probability: config.min_p,
                            min_keep: 1,
                        })
                    })
                    .transpose()?,
                top_p: State::new(Config::TopP {
                    probability: config.top_p,
                    min_keep: 1,
                })?,
                temperature: (config.temperature.to_bits() != 1.0_f32.to_bits())
                    .then(|| State::new(Config::Temperature(config.temperature)))
                    .transpose()?,
                distribution: State::new(Config::Distribution(seed))?,
            })
        }

        fn step(&mut self, logits: &[f32]) -> crate::Result<(u32, Vec<Candidate>)> {
            let backing = logits
                .iter()
                .enumerate()
                .map(|(index, &logit)| {
                    Ok(Candidate {
                        id: i32::try_from(index)?,
                        logit,
                        probability: 0.0,
                    })
                })
                .collect::<crate::Result<Vec<_>>>()?;
            let mut candidates = Candidates::new(backing, -1, false)?;
            for stage in [
                &mut self.dry,
                &mut self.penalties,
                &mut self.top_k,
                &mut self.min_p,
            ]
            .into_iter()
            .flatten()
            {
                stage.apply(&mut candidates)?;
            }
            self.top_p.apply(&mut candidates)?;
            if let Some(temp) = &mut self.temperature {
                temp.apply(&mut candidates)?;
            }
            self.distribution.apply(&mut candidates)?;
            let selected = usize::try_from(candidates.selected())?;
            let token = u32::try_from(candidates.data()[selected].id)?;
            let t_i32 = i32::try_from(token)?;
            if let Some(d) = &mut self.dry {
                d.accept(t_i32);
            }
            if let Some(p) = &mut self.penalties {
                p.accept(t_i32);
            }
            Ok((token, candidates.into_backing()))
        }
    }

    fn verify_sparse_vs_full_vocab(
        seed: u32,
        config: &super::SwiftSamplerConfig,
        breakers: &[Vec<i32>],
        history: &[u32],
        logits: &[f32],
        steps: usize,
    ) -> crate::Result<()> {
        let mut sparse = SwiftSampler::with_config(seed, config.clone(), None, breakers)?;
        sparse.seed_history(history);
        let mut finite_sampler = sparse.clone();
        let mut reference = FullVocabRefChain::new(seed, config, breakers, history)?;

        for _ in 0..steps {
            let (ref_tok, ref_backing) = reference.step(logits)?;
            let sparse_tok = sparse.sample(logits)?;
            let finite_tok = finite_sampler.sample_finite(super::FiniteLogits::new(logits)?)?;
            assert_eq!(sparse_tok, ref_tok);
            assert_eq!(finite_tok, ref_tok);
            if config.top_k > 0 {
                assert_eq!(sparse.backing.len(), config.top_k);
                assert_eq!(finite_sampler.backing.len(), config.top_k);
                for (a, e) in sparse.backing.iter().zip(&ref_backing[..config.top_k]) {
                    assert_eq!(a.id, e.id);
                    assert_eq!(a.logit.to_bits(), e.logit.to_bits());
                    assert_eq!(a.probability.to_bits(), e.probability.to_bits());
                }
            }
        }
        Ok(())
    }

    fn mixed_vocab_logits(vocab: usize) -> Vec<f32> {
        let mut mixed_logits: Vec<f32> = (0..vocab)
            .map(|i| {
                let rem = i16::try_from((i.wrapping_mul(37) + 13) % 41).unwrap_or(0) - 25;
                f32::from(rem) * 0.25
            })
            .collect();
        mixed_logits[0] = -1.5;
        mixed_logits[5] = 6.0;
        mixed_logits[19] = -0.0;
        mixed_logits[20] = 0.0;
        mixed_logits[vocab - 1] = 5.5;
        mixed_logits
    }

    #[test]
    fn sparse_penalty_dry_top_k_matches_full_vocab_across_edge_cases() -> crate::Result<()> {
        let vocab = SwiftSampler::VOCABULARY;
        let mixed_logits = mixed_vocab_logits(vocab);
        let all_neg_logits: Vec<f32> = (0..vocab)
            .map(|i| f32::from(u8::try_from(i % 19).unwrap_or(0)).mul_add(-0.5, -1.0))
            .collect();

        let mut long_history = Vec::new();
        for rep in 0..12_u32 {
            long_history.extend([5, 12, 33, 5, 12, 33, 100, 101 + rep]);
        }
        let short_history = [5_u32, 12, 5, 19, 20, 200, 5, 12];
        let breakers = vec![vec![100], vec![5, 999]];

        let cases = [
            (
                super::SwiftSamplerConfig {
                    temperature: 0.7,
                    top_p: 0.9,
                    top_k: 5,
                    min_p: 0.05,
                    presence_penalty: 0.4,
                    frequency_penalty: 0.25,
                    repeat_penalty: 1.25,
                    repeat_last_n: 128,
                    dry_multiplier: 1.2,
                    dry_base: 1.75,
                    dry_allowed_length: 2,
                    dry_penalty_last_n: 256,
                    ..super::SwiftSamplerConfig::default()
                },
                &long_history[..],
                &mixed_logits[..],
            ),
            (
                super::SwiftSamplerConfig {
                    temperature: 0.85,
                    top_p: 0.95,
                    top_k: 40,
                    min_p: 0.02,
                    presence_penalty: -0.8,
                    frequency_penalty: -0.15,
                    repeat_penalty: 0.75,
                    repeat_last_n: 64,
                    dry_multiplier: 0.5,
                    dry_base: 1.5,
                    dry_allowed_length: 2,
                    dry_penalty_last_n: 128,
                    ..super::SwiftSamplerConfig::default()
                },
                &short_history[..],
                &all_neg_logits[..],
            ),
        ];

        for (idx, (cfg, hist, logits)) in cases.into_iter().enumerate() {
            verify_sparse_vs_full_vocab(
                100 + u32::try_from(idx)?,
                &cfg,
                &breakers,
                hist,
                logits,
                4,
            )?;
        }
        Ok(())
    }

    #[test]
    fn wide_selection_matches_full_sort_across_partitions_and_rejects_late_nan() -> crate::Result<()>
    {
        let mut logits = mixed_vocab_logits(SwiftSampler::VOCABULARY);
        for (index, logit) in logits.iter_mut().enumerate() {
            if index % 3 != 0 {
                *logit = if index.is_multiple_of(2) { -0.0 } else { 0.0 };
            }
        }
        for keep in [129, 513, logits.len() / 2, logits.len() - 1, logits.len()] {
            let config = super::SwiftSamplerConfig {
                top_k: keep,
                presence_penalty: -1.0,
                repeat_penalty: 1.15,
                min_p: 0.2,
                temperature: 0.8,
                ..super::SwiftSamplerConfig::default()
            };
            verify_sparse_vs_full_vocab(76, &config, &[], &[1, 5, 259, 512], &logits, 1)?;
        }
        let mut backing = Vec::new();
        super::select_wide_logits::<true>(&logits, 129, &[], &mut backing)?;
        assert_eq!(backing.len(), 129);
        let storage = backing.as_ptr();
        logits[SwiftSampler::VOCABULARY - 1] = f32::NAN;
        assert!(super::select_wide_logits::<true>(&logits, 129, &[], &mut backing).is_err());
        assert_eq!(backing.len(), 0);
        assert_eq!(storage, backing.as_ptr());
        Ok(())
    }

    #[test]
    fn sparse_penalty_dry_ties_and_fallback_top_k_match_full_vocab() -> crate::Result<()> {
        let vocab = SwiftSampler::VOCABULARY;
        let tied_logits = vec![0.0_f32; vocab];
        let mixed_logits = mixed_vocab_logits(vocab);
        let mut long_history = Vec::new();
        for rep in 0..12_u32 {
            long_history.extend([5, 12, 33, 5, 12, 33, 100, 101 + rep]);
        }
        let short_history = [5_u32, 12, 5, 19, 20, 200, 5, 12];
        let breakers = vec![vec![100], vec![5, 999]];

        let cases = [
            (
                super::SwiftSamplerConfig {
                    top_k: 1,
                    presence_penalty: 0.5,
                    repeat_penalty: 1.2,
                    repeat_last_n: 64,
                    dry_multiplier: 0.8,
                    dry_penalty_last_n: 128,
                    ..super::SwiftSamplerConfig::default()
                },
                &short_history[..],
                &tied_logits[..],
            ),
            (
                super::SwiftSamplerConfig {
                    top_k: 128,
                    presence_penalty: -0.5,
                    frequency_penalty: 0.2,
                    repeat_penalty: 1.1,
                    repeat_last_n: 64,
                    dry_multiplier: 0.8,
                    dry_penalty_last_n: 128,
                    ..super::SwiftSamplerConfig::default()
                },
                &long_history[..],
                &tied_logits[..],
            ),
            (
                super::SwiftSamplerConfig {
                    top_k: 0,
                    presence_penalty: 0.3,
                    repeat_penalty: 1.15,
                    repeat_last_n: 64,
                    dry_multiplier: 0.6,
                    dry_penalty_last_n: 128,
                    ..super::SwiftSamplerConfig::default()
                },
                &short_history[..],
                &mixed_logits[..],
            ),
            (
                super::SwiftSamplerConfig {
                    top_k: 200,
                    presence_penalty: 0.3,
                    repeat_penalty: 1.15,
                    repeat_last_n: 64,
                    dry_multiplier: 0.6,
                    dry_penalty_last_n: 128,
                    ..super::SwiftSamplerConfig::default()
                },
                &short_history[..],
                &mixed_logits[..],
            ),
        ];

        for (idx, (cfg, hist, logits)) in cases.into_iter().enumerate() {
            verify_sparse_vs_full_vocab(
                200 + u32::try_from(idx)?,
                &cfg,
                &breakers,
                hist,
                logits,
                4,
            )?;
        }
        Ok(())
    }

    #[test]
    fn sparse_penalty_dry_rejects_nonfinite_and_preserves_rng_rollback() -> crate::Result<()> {
        let cfg = super::SwiftSamplerConfig {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 20,
            min_p: 0.05,
            presence_penalty: 0.4,
            frequency_penalty: 0.1,
            repeat_penalty: 1.2,
            repeat_last_n: 64,
            dry_multiplier: 0.8,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: 128,
            ..super::SwiftSamplerConfig::default()
        };
        let mut sampler = SwiftSampler::with_config(555, cfg.clone(), None, &[])?;
        let history = [5_u32, 12, 33, 5, 12, 33];
        sampler.seed_history(&history);
        let mut control = sampler.clone();

        let mut logits = vec![-1.0_f32; SwiftSampler::VOCABULARY];
        logits[5] = 3.0;
        logits[33] = 2.5;
        let first_tok = sampler.sample(&logits)?;
        assert_eq!(first_tok, control.sample(&logits)?);
        let saved = sampler.clone();

        let alloc = sampler.backing.as_ptr();
        let cap = sampler.backing.capacity();
        for bad_idx in [0, 5, 19, 20, 32, 33, SwiftSampler::VOCABULARY - 1] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                logits[bad_idx] = bad;
                assert!(sampler.sample(&logits).is_err());
                assert_eq!(sampler.backing.len(), 0);
                assert_eq!(sampler.backing.as_ptr(), alloc);
                assert_eq!(sampler.backing.capacity(), cap);
                logits[bad_idx] = -1.0;
            }
        }
        logits[5] = 3.0;
        logits[33] = 2.5;
        assert_eq!(sampler.sample(&logits)?, control.sample(&logits)?);
        let mut restored = saved;
        let mut expected_next = SwiftSampler::with_config(555, cfg, None, &[])?;
        expected_next.seed_history(&history);
        assert_eq!(expected_next.sample(&logits)?, first_tok);
        assert_eq!(restored.sample(&logits)?, expected_next.sample(&logits)?);
        Ok(())
    }

    #[test]
    fn compute_token_confidence_neon_matches_scalar_f64_reference() -> crate::Result<()> {
        let vocab = SwiftSampler::VOCABULARY;
        let scalar_ref =
            |logits: &[f32], chosen: u32, top_k: usize| -> crate::Result<(f32, Vec<(u32, f32)>)> {
                let max_f64 = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
                let sum_exp: f64 = logits.iter().map(|&v| (f64::from(v) - max_f64).exp()).sum();
                let log_z = max_f64 + sum_exp.ln();
                let logprob =
                    super::f64_to_f32(f64::from(logits[usize::try_from(chosen)?]) - log_z);
                let mut top = Vec::new();
                if top_k > 0 {
                    top_k_logits(logits, top_k, &mut top)?;
                }
                let top_lps = top
                    .into_iter()
                    .map(|c| {
                        Ok((
                            u32::try_from(c.id)?,
                            super::f64_to_f32(f64::from(c.logit) - log_z),
                        ))
                    })
                    .collect::<crate::Result<Vec<_>>>()?;
                Ok((logprob, top_lps))
            };

        let varied: Vec<f32> = (0..vocab)
            .map(|i| {
                let s = i16::try_from((i.wrapping_mul(17) + 3) % 59).unwrap_or(0) - 29;
                f32::from(s) * 0.25
            })
            .collect();
        let mut peaked = vec![-20.0_f32; vocab];
        peaked[42] = 10.0;
        peaked[1000] = 9.5;
        let mut extreme = vec![-1.0e38_f32; vocab];
        extreme[7] = 1.0e38;
        let uniform = vec![0.0_f32; vocab];

        let mut buf = Vec::new();
        for (logits, chosen) in [
            (&varied, 17_u32),
            (&peaked, 42_u32),
            (&extreme, 7_u32),
            (&uniform, 0_u32),
        ] {
            for top_k in [0_usize, 1, 5, 20] {
                let (ref_lp, ref_top) = scalar_ref(logits, chosen, top_k)?;
                let mut states: [super::TopKChunkState; super::MAX_ROW_WORKERS] =
                    std::array::from_fn(|_| super::TopKChunkState::default());
                let got = super::compute_token_confidence::<true>(
                    logits,
                    chosen,
                    top_k,
                    &mut buf,
                    &mut states,
                    &super::RowParallelism::default(),
                )?;
                assert!(
                    (got.logprob - ref_lp).abs() <= 1e-5,
                    "logprob diff={} for top_k={top_k}",
                    (got.logprob - ref_lp).abs()
                );
                assert_eq!(got.top_logprobs.len(), ref_top.len());
                for ((gid, glp), (eid, elp)) in got.top_logprobs.iter().zip(&ref_top) {
                    assert_eq!(gid, eid);
                    assert!(
                        (glp - elp).abs() <= 1e-5,
                        "top_logprob diff={} for id={gid}",
                        (glp - elp).abs()
                    );
                }
            }
        }

        let mut bad = uniform;
        bad[vocab - 1] = f32::NAN;
        let mut states: [super::TopKChunkState; super::MAX_ROW_WORKERS] =
            std::array::from_fn(|_| super::TopKChunkState::default());
        assert!(
            super::compute_token_confidence::<true>(
                &bad,
                0,
                0,
                &mut buf,
                &mut states,
                &super::RowParallelism::default()
            )
            .is_err()
        );
        assert!(
            super::compute_token_confidence::<true>(
                &bad,
                0,
                5,
                &mut buf,
                &mut states,
                &super::RowParallelism::default()
            )
            .is_err()
        );
        Ok(())
    }

    fn assert_parallel_vocab_dataset(
        logits: &[f32],
        serial: &super::RowParallelism,
        policies: &[super::RowParallelism],
    ) -> crate::Result<()> {
        let expected_greedy = super::greedy_argmax_with_parallelism::<true>(logits, serial)?;
        assert_eq!(
            super::greedy_argmax_with_parallelism::<false>(logits, serial)?,
            expected_greedy
        );
        let max_logit = logits[usize::try_from(expected_greedy)?];
        let expected_lse = super::log_sum_exp_with_parallelism(logits, max_logit, serial)?;

        for policy in policies {
            assert_eq!(
                super::greedy_argmax_with_parallelism::<true>(logits, policy)?,
                expected_greedy
            );
            assert_eq!(
                super::greedy_argmax_with_parallelism::<false>(logits, policy)?,
                expected_greedy
            );
            let actual_lse = super::log_sum_exp_with_parallelism(logits, max_logit, policy)?;
            assert!(
                (actual_lse - expected_lse).abs() <= 1e-6,
                "lse diff={} workers={}",
                (actual_lse - expected_lse).abs(),
                policy.workers()
            );

            for keep in [1_usize, 20, 64, 128] {
                let mut expected_backing = Vec::new();
                let mut actual_backing = Vec::new();
                let mut expected_states: [super::TopKChunkState; super::MAX_ROW_WORKERS] =
                    std::array::from_fn(|_| super::TopKChunkState::default());
                let mut actual_states: [super::TopKChunkState; super::MAX_ROW_WORKERS] =
                    std::array::from_fn(|_| super::TopKChunkState::default());
                super::select_top_k_with_parallelism::<true>(
                    logits,
                    keep,
                    &[],
                    &mut expected_backing,
                    &mut expected_states,
                    serial,
                )?;
                super::select_top_k_with_parallelism::<true>(
                    logits,
                    keep,
                    &[],
                    &mut actual_backing,
                    &mut actual_states,
                    policy,
                )?;
                assert_eq!(actual_backing.len(), expected_backing.len());
                for (got, want) in actual_backing.iter().zip(&expected_backing) {
                    assert_eq!(got.id, want.id);
                    assert_eq!(got.logit.to_bits(), want.logit.to_bits());
                }

                // Warm call must reuse pre-reserved worker heap buffers without reallocation.
                let warm_ptrs: Vec<(*const Candidate, usize)> = actual_states
                    .iter()
                    .map(|state| (state.heap.as_ptr(), state.heap.capacity()))
                    .collect();
                super::select_top_k_with_parallelism::<false>(
                    logits,
                    keep,
                    &[],
                    &mut actual_backing,
                    &mut actual_states,
                    policy,
                )?;
                for (state, &(ptr, cap)) in actual_states.iter().zip(&warm_ptrs) {
                    assert_eq!(state.heap.as_ptr(), ptr);
                    assert_eq!(state.heap.capacity(), cap);
                }
                for (got, want) in actual_backing.iter().zip(&expected_backing) {
                    assert_eq!(got.id, want.id);
                    assert_eq!(got.logit.to_bits(), want.logit.to_bits());
                }
            }

            let mut serial_sampler = SwiftSampler::new(4242)?;
            let mut parallel_sampler =
                SwiftSampler::new(4242)?.with_row_parallelism(policy.clone());
            let finite = super::FiniteLogits::new(logits)?;
            for _ in 0..8 {
                assert_eq!(
                    parallel_sampler.sample(logits)?,
                    serial_sampler.sample(logits)?
                );
                assert_eq!(
                    parallel_sampler.sample_finite(finite)?,
                    serial_sampler.sample_finite(finite)?
                );
            }
        }
        Ok(())
    }

    fn assert_parallel_nonfinite_rejection(
        bad_logits: &mut [f32],
        policies: &[super::RowParallelism],
    ) -> crate::Result<()> {
        for policy in policies {
            let mut sampler = SwiftSampler::new(777)?.with_row_parallelism(policy.clone());
            let mut control = SwiftSampler::new(777)?;
            assert_eq!(sampler.sample(bad_logits)?, control.sample(bad_logits)?);
            let alloc_ptr = sampler.backing.as_ptr();
            let alloc_cap = sampler.backing.capacity();

            for bad_pos in [0_usize, 16_384, 62_080, 124_160, 248_319] {
                let saved = bad_logits[bad_pos];
                for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    bad_logits[bad_pos] = bad_val;
                    assert!(
                        super::greedy_argmax_with_parallelism::<true>(bad_logits, policy).is_err()
                    );
                    assert!(
                        super::select_top_k_with_parallelism::<true>(
                            bad_logits,
                            20,
                            &[],
                            &mut sampler.backing,
                            &mut sampler.top_k_states,
                            policy
                        )
                        .is_err()
                    );
                    assert_eq!(sampler.backing.len(), 0);
                    assert_eq!(sampler.backing.as_ptr(), alloc_ptr);
                    assert_eq!(sampler.backing.capacity(), alloc_cap);
                    assert!(sampler.sample(bad_logits).is_err());
                    assert_eq!(sampler.backing.len(), 0);
                    assert_eq!(sampler.backing.as_ptr(), alloc_ptr);
                }
                bad_logits[bad_pos] = saved;
            }
            assert_eq!(sampler.sample(bad_logits)?, control.sample(bad_logits)?);
        }
        Ok(())
    }

    #[test]
    fn parallel_vocab_top_k_and_greedy_match_serial_bit_exact_ties_and_nonfinite()
    -> crate::Result<()> {
        let vocab = SwiftSampler::VOCABULARY;
        let serial = super::RowParallelism::default();

        #[cfg_attr(
            not(feature = "parallel-rows"),
            allow(
                unused_mut,
                reason = "Multi-worker pools are appended only when parallel-rows is enabled."
            )
        )]
        let mut policies = vec![serial.clone()];
        #[cfg(feature = "parallel-rows")]
        for workers in [2_usize, 4, 12] {
            policies.push(super::RowParallelism::new(workers)?);
        }

        let uniform_zero = vec![0.0_f32; vocab];
        let alternating_signed_zero: Vec<f32> = (0..vocab)
            .map(|idx| if idx.is_multiple_of(2) { -0.0 } else { 0.0 })
            .collect();
        let mut scattered_ties = vec![-5.0_f32; vocab];
        for (idx, pos) in [
            17_usize, 1_024, 19_999, 41_234, 82_000, 124_160, 165_001, 205_000, 248_300,
        ]
        .iter()
        .enumerate()
        {
            scattered_ties[*pos] = if idx.is_multiple_of(2) { -0.0 } else { 0.0 };
        }
        for pos in [3_usize, 30_000, 90_000, 150_000, 210_000] {
            scattered_ties[pos] = 7.5;
        }
        let mut mixed = mixed_vocab_logits(vocab);
        let mut cutoff_ties = mixed.clone();
        for pos in [
            500_usize, 25_000, 55_000, 85_000, 115_000, 145_000, 175_000, 205_000, 235_000,
        ] {
            cutoff_ties[pos] = 5.25;
        }
        let mut extreme = vec![f32::MIN; vocab];
        extreme[16_384] = f32::MAX;
        extreme[248_319] = f32::MAX;

        for logits in [
            &uniform_zero,
            &alternating_signed_zero,
            &scattered_ties,
            &mixed,
            &cutoff_ties,
            &extreme,
        ] {
            assert_parallel_vocab_dataset(logits, &serial, &policies)?;
        }

        let adjustments = [
            (5_usize, -10.0_f32),
            (20_000, 12.0),
            (100_000, 12.0),
            (248_319, 15.0),
        ];
        let mut expected_adj = Vec::new();
        let mut expected_states: [super::TopKChunkState; super::MAX_ROW_WORKERS] =
            std::array::from_fn(|_| super::TopKChunkState::default());
        super::select_top_k_with_parallelism::<true>(
            &mixed,
            20,
            &adjustments,
            &mut expected_adj,
            &mut expected_states,
            &serial,
        )?;
        for policy in &policies {
            let mut actual_adj = Vec::new();
            let mut actual_states: [super::TopKChunkState; super::MAX_ROW_WORKERS] =
                std::array::from_fn(|_| super::TopKChunkState::default());
            super::select_top_k_with_parallelism::<true>(
                &mixed,
                20,
                &adjustments,
                &mut actual_adj,
                &mut actual_states,
                policy,
            )?;
            for (got, want) in actual_adj.iter().zip(&expected_adj) {
                assert_eq!(got.id, want.id);
                assert_eq!(got.logit.to_bits(), want.logit.to_bits());
            }
        }

        assert_parallel_nonfinite_rejection(&mut mixed, &policies)
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Covers 16-wide NEON top-k across ties, subnormals, tails, and nonfinite injection in every lane."
    )]
    fn neon_top_k_16_wide_matches_scalar_ties_subnormals_and_rejects_every_lane()
    -> crate::Result<()> {
        let mut got_checked = Vec::new();
        let mut got_finite = Vec::new();
        for keep in [1_usize, 2, 20, 64, 128] {
            for tail in 0_usize..16 {
                let len = keep + 32 + tail;
                for pattern in 0_usize..6 {
                    let mut logits: Vec<f32> = (0..len)
                        .map(|index| {
                            let val = f32::from(u16::try_from(index).unwrap_or(0));
                            match pattern {
                                0 => {
                                    if index.is_multiple_of(2) {
                                        0.0
                                    } else {
                                        -0.0
                                    }
                                }
                                1 => -val - 1.0,
                                2 => f32::from_bits(u32::try_from((index % 17) + 1).unwrap_or(1)),
                                3 => -f32::from_bits(u32::try_from((index % 17) + 1).unwrap_or(1)),
                                4 => {
                                    if index % 16 == 15 {
                                        f32::MAX
                                    } else {
                                        f32::MIN
                                    }
                                }
                                _ => val.mul_add(0.25, -10.0),
                            }
                        })
                        .collect();
                    // Also spike every lane offset inside the first 16-wide block.
                    if pattern == 1 {
                        logits[keep + (tail % 16)] = 100.0;
                    }
                    let backing = logits
                        .iter()
                        .enumerate()
                        .map(|(index, &logit)| {
                            Ok(Candidate {
                                id: i32::try_from(index)?,
                                logit,
                                probability: 0.0,
                            })
                        })
                        .collect::<crate::Result<Vec<_>>>()?;
                    let mut reference = Candidates::new(backing, -1, false)?;
                    State::new(Config::TopK(i32::try_from(keep)?))?.apply(&mut reference)?;

                    super::select_top_k_unadjusted::<true>(&logits, keep, &mut got_checked)?;
                    super::select_top_k_unadjusted::<false>(&logits, keep, &mut got_finite)?;
                    assert_eq!(got_checked.len(), keep);
                    assert_eq!(got_finite.len(), keep);
                    for (expected, (c, f)) in reference
                        .data()
                        .iter()
                        .zip(got_checked.iter().zip(&got_finite))
                    {
                        assert_eq!(c.id, expected.id);
                        assert_eq!(c.logit.to_bits(), expected.logit.to_bits());
                        assert_eq!(c.probability.to_bits(), expected.probability.to_bits());
                        assert_eq!(f.id, expected.id);
                        assert_eq!(f.logit.to_bits(), expected.logit.to_bits());
                        assert_eq!(f.probability.to_bits(), expected.probability.to_bits());
                    }
                }
            }
        }

        // Inject NaN, +Inf, and -Inf at every lane offset 0..16 (and with a concurrent spike).
        let keep = SwiftSampler::TOP_K;
        let mut logits = vec![-1.0_f32; keep + 32 + 15];
        let mut backing = Vec::new();
        super::select_top_k_unadjusted::<true>(&logits, keep, &mut backing)?;
        let ptr = backing.as_ptr();
        let cap = backing.capacity();

        for lane in 0_usize..16 {
            let spike_lane = (lane + 7) % 16;
            for base in [keep, keep + 16] {
                logits[base + spike_lane] = 50.0;
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    logits[base + lane] = bad;
                    assert!(
                        super::select_top_k_unadjusted::<true>(&logits, keep, &mut backing)
                            .is_err()
                    );
                    assert_eq!(backing.len(), 0);
                    assert_eq!(backing.as_ptr(), ptr);
                    assert_eq!(backing.capacity(), cap);
                    logits[base + lane] = -1.0;
                }
                logits[base + spike_lane] = -1.0;
            }
        }
        // Remainder positions beyond the 16-wide SIMD blocks.
        for idx in (keep + 32)..logits.len() {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                logits[idx] = bad;
                assert!(
                    super::select_top_k_unadjusted::<true>(&logits, keep, &mut backing).is_err()
                );
                assert_eq!(backing.len(), 0);
                assert_eq!(backing.as_ptr(), ptr);
                assert_eq!(backing.capacity(), cap);
                logits[idx] = -1.0;
            }
        }
        // Full 248,320-token finite + checked parity check against scalar reference.
        let mut full_logits = mixed_vocab_logits(SwiftSampler::VOCABULARY);
        full_logits[keep + 5] = f32::from_bits(1);
        let mut full_scalar = Vec::new();
        top_k_logits(&full_logits, keep, &mut full_scalar)?;
        super::select_top_k_unadjusted::<true>(&full_logits, keep, &mut backing)?;
        super::select_top_k_unadjusted::<false>(&full_logits, keep, &mut got_finite)?;
        for (expected, (c, f)) in full_scalar.iter().zip(backing.iter().zip(&got_finite)) {
            assert_eq!(c.id, expected.id);
            assert_eq!(c.logit.to_bits(), expected.logit.to_bits());
            assert_eq!(f.id, expected.id);
            assert_eq!(f.logit.to_bits(), expected.logit.to_bits());
        }
        Ok(())
    }
}
