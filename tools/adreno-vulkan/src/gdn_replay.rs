//! Checked descriptor ranges for the opt-in FP32 GDN verifier replay pilot.
//!
//! The existing shader indexes from each descriptor's base. An arena can
//! therefore hold independent recurrent owners without changing arithmetic or
//! introducing a second storage precision. The caller still owns generation,
//! submission, rollback and device lifetime; this plan owns dispatch geometry.

use crate::{Error, device::BufferSpan};
use bonsai_prism_runtime::MAX_PREFILL_BLOCK_TOKENS;

#[derive(Debug)]
pub(crate) struct GdnReplayPlan {
    pub(crate) spans: [BufferSpan; 6],
    pub(crate) push: [u32; 7],
    pub(crate) grid: [u32; 3],
}

impl GdnReplayPlan {
    pub(crate) fn new(
        mut spans: [BufferSpan; 6],
        v_heads: usize,
        k_heads: usize,
        tokens: usize,
        snapshot_step: u32,
        restore_from_replay: bool,
    ) -> Result<Self, Error> {
        if k_heads == 0
            || v_heads == 0
            || !v_heads.is_multiple_of(k_heads)
            || !(1..=MAX_PREFILL_BLOCK_TOKENS).contains(&tokens)
        {
            return Err(Error::InvalidInput(
                "invalid GDN replay geometry".to_owned(),
            ));
        }
        let overflow = || Error::ResourceLimit("GDN replay shader index overflow".to_owned());
        let v_heads = u32::try_from(v_heads).map_err(|_| overflow())?;
        let k_heads = u32::try_from(k_heads).map_err(|_| overflow())?;
        let tokens = u32::try_from(tokens).map_err(|_| overflow())?;
        if !restore_from_replay && snapshot_step >= tokens {
            return Err(Error::InvalidInput(
                "GDN replay snapshot is outside the tile".to_owned(),
            ));
        }
        // Bound all shader indices, not just the host's allocation size.
        let state_words = v_heads.checked_mul(128 * 128).ok_or_else(overflow)?;
        let qkv_words = k_heads
            .checked_mul(2)
            .and_then(|n| n.checked_add(v_heads))
            .and_then(|n| n.checked_mul(128))
            .and_then(|n| n.checked_mul(tokens))
            .ok_or_else(overflow)?;
        let gate_words = v_heads.checked_mul(tokens).ok_or_else(overflow)?;
        let output_words = gate_words.checked_mul(128).ok_or_else(overflow)?;
        let words = [
            state_words,
            qkv_words,
            gate_words,
            gate_words,
            output_words,
            state_words,
        ];
        for (index, (span, words)) in spans.iter_mut().zip(words).enumerate() {
            // State, QKV and replay descriptors are indexed as vec4s; the
            // remaining slots are scalars. Device alignment can be stricter.
            let align = if matches!(index, 0 | 1 | 5) { 16 } else { 4 };
            if !span.offset.is_multiple_of(align) {
                return Err(Error::InvalidInput(
                    "misaligned GDN replay binding".to_owned(),
                ));
            }
            *span = span.subspan(0, u64::from(words) * 4)?;
            span.offset.checked_add(span.range).ok_or_else(overflow)?;
        }
        // Reject all overlapping bindings in the same backing allocation.
        // Even snapshot mode reads the replay descriptor during initialization.
        for (index, lhs) in spans.iter().enumerate() {
            for rhs in &spans[index + 1..] {
                if lhs.buffer == rhs.buffer
                    && lhs.offset < rhs.offset + rhs.range
                    && rhs.offset < lhs.offset + lhs.range
                {
                    return Err(Error::InvalidInput(
                        "overlapping GDN replay bindings".to_owned(),
                    ));
                }
            }
        }
        Ok(Self {
            spans,
            push: [
                v_heads,
                k_heads,
                128,
                (1.0_f32 / 128.0_f32.sqrt()).to_bits(),
                tokens,
                if restore_from_replay {
                    0
                } else {
                    snapshot_step
                },
                u32::from(restore_from_replay),
            ],
            grid: [32, v_heads, 1],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::BufferId;

    #[test]
    fn indexed_gdn_replay_narrows_exact_ranges_and_rejects_aliases() -> Result<(), Error> {
        let matrix_bytes = 2 * 128 * 128 * 4;
        let shared = BufferSpan::whole(BufferId(0));
        let spans = [
            shared.subspan(matrix_bytes, matrix_bytes)?,
            BufferSpan::whole(BufferId(1)),
            BufferSpan::whole(BufferId(2)),
            BufferSpan::whole(BufferId(3)),
            BufferSpan::whole(BufferId(4)),
            shared.subspan(3 * matrix_bytes, matrix_bytes)?,
        ];
        let plan = GdnReplayPlan::new(spans, 2, 1, 3, 1, false)?;
        assert_eq!(plan.spans[0], spans[0]);
        assert_eq!(plan.spans[5], spans[5]);
        assert_eq!(plan.spans[1].range, 3 * 4 * 128 * 4);
        assert_eq!(plan.spans[2].range, 3 * 2 * 4);
        assert_eq!(plan.spans[3].range, 3 * 2 * 4);
        assert_eq!(plan.spans[4].range, 3 * 2 * 128 * 4);
        assert_eq!(plan.grid, [32, 2, 1]);
        assert_eq!(plan.push[4..], [3, 1, 0]);
        assert_eq!(
            GdnReplayPlan::new(spans, 2, 1, 3, u32::MAX, true)?.push[4..],
            [3, 0, 1]
        );

        let mut overlap = spans;
        overlap[5] = spans[0];
        assert!(GdnReplayPlan::new(overlap, 2, 1, 3, 1, false).is_err());
        overlap[5] = shared.subspan(matrix_bytes + 16, matrix_bytes)?;
        assert!(GdnReplayPlan::new(overlap, 2, 1, 3, 1, false).is_err());
        let mut undersized = spans;
        undersized[4] = spans[4].subspan(0, 3 * 2 * 128 * 4 - 4)?;
        assert!(GdnReplayPlan::new(undersized, 2, 1, 3, 1, false).is_err());
        let mut unaligned = spans;
        unaligned[5].offset += 4;
        assert!(GdnReplayPlan::new(unaligned, 2, 1, 3, 1, false).is_err());
        let mut overflowing = spans;
        overflowing[5].offset = u64::MAX - 15;
        assert!(GdnReplayPlan::new(overflowing, 2, 1, 3, 1, false).is_err());
        assert!(GdnReplayPlan::new(spans, 2, 1, 0, 0, false).is_err());
        assert!(GdnReplayPlan::new(spans, 2, 1, 3, 3, false).is_err());
        assert!(GdnReplayPlan::new(spans, 3, 2, 3, 1, false).is_err());
        assert!(GdnReplayPlan::new(spans, 1 << 22, 1, 3, 1, false).is_err());
        Ok(())
    }

    fn read_bits(
        device: &crate::device::AdrenoVulkanDevice,
        span: BufferSpan,
    ) -> Result<Vec<u32>, Error> {
        let words = usize::try_from(span.range / 4)
            .map_err(|_| Error::ResourceLimit("test span exceeds usize".to_owned()))?;
        let mut values = vec![0.0_f32; words];
        device.read_buffer_f32_at(span.buffer, span.offset, &mut values)?;
        Ok(values.into_iter().map(f32::to_bits).collect())
    }

    #[test]
    #[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
    #[expect(
        clippy::too_many_lines,
        reason = "Compares isolated dispatches with both shared-arena owners at every accepted prefix."
    )]
    fn live_indexed_gdn_replay_preserves_independent_owners_and_accepted_prefixes()
    -> Result<(), Error> {
        use crate::{
            device::{AdrenoVulkanDevice, CommandBatchRecorder},
            spirv,
        };

        const TOKENS: usize = 5;
        const V_HEADS: usize = 2;
        const K_HEADS: usize = 1;
        const MATRIX_WORDS: usize = V_HEADS * 128 * 128;
        const MATRIX_BYTES: u64 = 2 * 128 * 128 * 4;

        let mut device = AdrenoVulkanDevice::open()?;
        let candidate = device.create_compute_pipeline(
            &spirv::gdn_scan_batched_4row_d128_vec4_replay_f32_with_subgroup(false),
            6,
            7,
        )?;
        let control = device.create_compute_pipeline(
            &spirv::gdn_scan_batched_4row_d128_vec4_f32_with_subgroup(false),
            5,
            5,
        )?;
        let arena = BufferSpan::whole(device.create_storage_buffer(4 * MATRIX_BYTES)?);
        let slots = [
            arena.subspan(0, MATRIX_BYTES)?,
            arena.subspan(MATRIX_BYTES, MATRIX_BYTES)?,
            arena.subspan(2 * MATRIX_BYTES, MATRIX_BYTES)?,
            arena.subspan(3 * MATRIX_BYTES, MATRIX_BYTES)?,
        ];
        let reference = BufferSpan::whole(device.create_storage_buffer(MATRIX_BYTES)?)
            .subspan(0, MATRIX_BYTES)?;
        let qkv = BufferSpan::whole(device.create_storage_buffer(5 * 4 * 128 * 4)?);
        let alpha = BufferSpan::whole(device.create_storage_buffer(5 * 2 * 4)?);
        let beta = BufferSpan::whole(device.create_storage_buffer(5 * 2 * 4)?);
        let output = BufferSpan::whole(device.create_storage_buffer(5 * 2 * 128 * 4)?);

        let projection: Vec<f32> = (0..TOKENS * (2 * K_HEADS + V_HEADS) * 128)
            .map(|i| -> Result<f32, Error> {
                let v = u16::try_from(i % 41)
                    .map_err(|_| Error::InvalidInput("test value overflow".to_owned()))?;
                Ok((f32::from(v) - 20.0) / 128.0)
            })
            .collect::<Result<_, _>>()?;
        device.write_buffer_f32(qkv.buffer, &projection)?;
        device.write_buffer_f32(alpha.buffer, &[0.875; TOKENS * V_HEADS])?;
        device.write_buffer_f32(beta.buffer, &[0.125; TOKENS * V_HEADS])?;
        let initial = [
            vec![0.03125_f32; MATRIX_WORDS],
            vec![-0.0625_f32; MATRIX_WORDS],
        ];
        let sentinel = vec![0.25_f32; MATRIX_WORDS];

        for owner in 0..2 {
            let other = 1 - owner;
            let active = [slots[owner], qkv, alpha, beta, output, slots[owner + 2]];
            let isolated = [reference, qkv, alpha, beta, output, slots[owner + 2]];
            for accepted in 1..=TOKENS {
                for (index, slot) in slots.into_iter().enumerate() {
                    let bytes = if index < 2 {
                        &initial[index]
                    } else {
                        &sentinel
                    };
                    device.write_buffer_f32_at(slot.buffer, slot.offset, bytes)?;
                }
                let other_live = read_bits(&device, slots[other])?;
                let other_replay = read_bits(&device, slots[other + 2])?;
                device.write_buffer_f32(reference.buffer, &initial[owner])?;
                let step = u32::try_from(accepted - 1)
                    .map_err(|_| Error::InvalidInput("test step overflow".to_owned()))?;
                let trial = GdnReplayPlan::new(active, V_HEADS, K_HEADS, TOKENS, step, false)?;
                let mut batch = CommandBatchRecorder::new();
                batch.push_barrier(candidate, &trial.spans, &trial.push, trial.grid);
                device.submit_compute_batch(&batch)?;
                let provisional = read_bits(&device, slots[owner])?;
                let captured = read_bits(&device, slots[owner + 2])?;
                let trial_output = read_bits(&device, trial.spans[4])?;

                // Compare the entire provisional tile with the ordinary isolated scan.
                let full = GdnReplayPlan::new(isolated, V_HEADS, K_HEADS, TOKENS, 0, false)?;
                let mut batch = CommandBatchRecorder::new();
                batch.push_barrier(control, &full.spans[..5], &full.push[..5], full.grid);
                device.submit_compute_batch(&batch)?;
                assert_eq!(read_bits(&device, reference)?, provisional);
                assert_eq!(read_bits(&device, full.spans[4])?, trial_output);

                // Independently stop at the accepted prefix, without running rejected rows.
                device.write_buffer_f32(reference.buffer, &initial[owner])?;
                let prefix = GdnReplayPlan::new(isolated, V_HEADS, K_HEADS, accepted, 0, false)?;
                let mut batch = CommandBatchRecorder::new();
                batch.push_barrier(control, &prefix.spans[..5], &prefix.push[..5], prefix.grid);
                device.submit_compute_batch(&batch)?;
                assert_eq!(read_bits(&device, reference)?, captured);
                let prefix_output = read_bits(&device, prefix.spans[4])?;
                assert_eq!(prefix_output, trial_output[..prefix_output.len()]);

                // Reusing the beginning of the projection fixture as a new branch
                // starts from captured state rather than the rejected full suffix.
                let replay = GdnReplayPlan::new(active, V_HEADS, K_HEADS, 2, 0, true)?;
                let mut batch = CommandBatchRecorder::new();
                batch.push_barrier(candidate, &replay.spans, &replay.push, replay.grid);
                device.submit_compute_batch(&batch)?;
                let branch_output = read_bits(&device, replay.spans[4])?;
                let branch_state = read_bits(&device, slots[owner])?;
                let branch = GdnReplayPlan::new(isolated, V_HEADS, K_HEADS, 2, 0, false)?;
                let mut batch = CommandBatchRecorder::new();
                batch.push_barrier(control, &branch.spans[..5], &branch.push[..5], branch.grid);
                device.submit_compute_batch(&batch)?;
                assert_eq!(read_bits(&device, reference)?, branch_state);
                assert_eq!(read_bits(&device, branch.spans[4])?, branch_output);
                assert_eq!(read_bits(&device, slots[owner + 2])?, captured);
                assert_eq!(read_bits(&device, slots[other])?, other_live);
                assert_eq!(read_bits(&device, slots[other + 2])?, other_replay);
            }
        }
        Ok(())
    }
}
