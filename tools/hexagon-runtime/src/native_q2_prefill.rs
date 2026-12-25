//! Tiled multi-token (`N > 1`) prefill planning and packet-dispatch helpers over
//! already-resident `HTP_TYPE_Q2_0 (42)` weights.
//!
//! This module is standalone so `NativeQ2Executor` can wire it cleanly once full-`K`
//! signed `v0.10.0` `N > 1` numerical qualification completes. Unsupported shapes,
//! `V2Hexagon20` ABI requests (blocked on a missing signed V2 binary), DMA32 stride
//! limits on `v73`, and VTCM/working-buffer pressure fall back cleanly to `N = 1`.

use hexagon_native_rpc::{
    HtpAbiVersion, HtpArchProfile,
    native_q2_prefill::{
        PREFILL_SUPPORTED_N, PrefillAdmissionError, PrefillBufferDesc, PrefillKparams,
        PrefillPacketLayout, PrefillWeightRef, build_resident_prefill_packet,
        solve_prefill_kparams,
    },
};

use crate::{Result, invalid};

/// Explicit reason a token or tile fell back from `N > 1` to single-token (`N = 1`) execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillFallbackReason {
    /// Selected ABI is not supported by signed V1 binaries (e.g. `V2Hexagon20`).
    UnsupportedAbi,
    /// Architecture is outside `{73, 81}`.
    UnsupportedArchitecture,
    /// Geometry violates `K % 128 == 0`, `M % 32 == 0`, or max native bounds.
    InvalidGeometry,
    /// A tensor stride exceeds the 24-bit DMA32 limit on `v73`.
    Dma32StrideExceeded,
    /// Even `N = 2` exceeds the profile's guarded VTCM budget.
    VtcmExceeded,
    /// Even `N = 2` exceeds the caller's available working-buffer budget.
    WorkingBufferExceeded,
    /// Remainder after greedy `N ∈ {32, 16, 8, 4, 2}` tiling is a single token.
    SingleTokenTail,
}

impl From<PrefillAdmissionError> for PrefillFallbackReason {
    fn from(error: PrefillAdmissionError) -> Self {
        match error {
            PrefillAdmissionError::UnsupportedAbi(_) => Self::UnsupportedAbi,
            PrefillAdmissionError::UnsupportedArchitecture(_) => Self::UnsupportedArchitecture,
            PrefillAdmissionError::InvalidGeometry { .. }
            | PrefillAdmissionError::InvalidWeightRef
            | PrefillAdmissionError::NonFiniteActivation
            | PrefillAdmissionError::ArithmeticOverflow
            | PrefillAdmissionError::UnsupportedTokenCount(_) => Self::InvalidGeometry,
            PrefillAdmissionError::Dma32StrideExceeded { .. } => Self::Dma32StrideExceeded,
            PrefillAdmissionError::VtcmExceeded { .. } => Self::VtcmExceeded,
            PrefillAdmissionError::BufferOutOfBounds => Self::WorkingBufferExceeded,
        }
    }
}

/// One step in a tiled multi-token projection schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentTileStep {
    /// Execute `tokens ∈ {2, 4, 8, 16, 32}` consecutive tokens in a single `N > 1` op.
    MultiToken {
        /// Zero-based index of the first token in this step.
        start_token: usize,
        /// Number of tokens processed together (`2, 4, 8, 16, or 32`).
        tokens: usize,
        /// Solved signed-V1 `kparams` verified against VTCM and DMA bounds.
        kparams: PrefillKparams,
        /// Deterministic working-buffer layout for this packet.
        layout: PrefillPacketLayout,
    },
    /// Execute one token through the existing `N = 1` resident path.
    SingleTokenFallback {
        /// Zero-based index of the token routed to `N = 1`.
        token: usize,
        /// Why this token was not batched into `N > 1`.
        reason: PrefillFallbackReason,
    },
}

/// Complete tiled execution schedule covering `0..total_tokens` in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentTilePlan {
    /// Input column count (`K`).
    pub columns: usize,
    /// Output row count (`M`).
    pub rows: usize,
    /// Total tokens covered by [`Self::steps`].
    pub total_tokens: usize,
    /// Ordered sequence of `N > 1` steps and `N = 1` fallbacks.
    pub steps: Vec<ResidentTileStep>,
}

impl ResidentTilePlan {
    /// Largest multi-token batch size admitted in this plan (`0` when all tokens use `N = 1`).
    #[must_use]
    pub fn max_batch_tokens(&self) -> usize {
        self.steps
            .iter()
            .filter_map(|step| match step {
                ResidentTileStep::MultiToken { tokens, .. } => Some(*tokens),
                ResidentTileStep::SingleTokenFallback { .. } => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// Number of `N > 1` operations in this plan.
    #[must_use]
    pub fn multi_token_op_count(&self) -> usize {
        self.steps
            .iter()
            .filter(|step| matches!(step, ResidentTileStep::MultiToken { .. }))
            .count()
    }

    /// Number of tokens routed to single-token `N = 1` fallback.
    #[must_use]
    pub fn fallback_token_count(&self) -> usize {
        self.steps
            .iter()
            .filter(|step| matches!(step, ResidentTileStep::SingleTokenFallback { .. }))
            .count()
    }
}

/// Metadata for one built resident `N > 1` packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuiltResidentTilePacket {
    /// Zero-based index of the first token encoded in the packet.
    pub start_token: usize,
    /// Number of tokens encoded in the packet.
    pub tokens: usize,
    /// Exact packet layout returned by `build_resident_prefill_packet`.
    pub layout: PrefillPacketLayout,
}

/// Plan greedy `N ∈ {32, 16, 8, 4, 2}` multi-token steps over resident `HTP_TYPE_Q2_0` weights.
///
/// Falls back cleanly to `N = 1` whenever a shape, ABI, DMA32, VTCM, or working-buffer
/// limit rejects batching.
#[must_use]
pub fn plan_resident_tile_n_gt_1(
    abi: HtpAbiVersion,
    profile: HtpArchProfile,
    columns: usize,
    rows: usize,
    total_tokens: usize,
    max_working_bytes: usize,
) -> ResidentTilePlan {
    let mut steps = Vec::new();
    let mut cursor = 0_usize;

    while cursor < total_tokens {
        let remaining = total_tokens - cursor;
        if remaining == 1 {
            steps.push(ResidentTileStep::SingleTokenFallback {
                token: cursor,
                reason: PrefillFallbackReason::SingleTokenTail,
            });
            break;
        }
        let mut chosen: Option<(usize, PrefillKparams, PrefillPacketLayout)> = None;
        let mut last_reason = PrefillFallbackReason::SingleTokenTail;
        for &candidate in PREFILL_SUPPORTED_N.iter().rev() {
            if candidate > remaining {
                continue;
            }
            match solve_prefill_kparams(abi, profile, columns, rows, candidate) {
                Ok(kparams) => match PrefillPacketLayout::compute(kparams) {
                    Ok(layout) if layout.working_bytes <= max_working_bytes => {
                        chosen = Some((candidate, kparams, layout));
                        break;
                    }
                    Ok(_) => {
                        last_reason = PrefillFallbackReason::WorkingBufferExceeded;
                    }
                    Err(error) => {
                        last_reason = PrefillFallbackReason::from(error);
                    }
                },
                Err(error) => {
                    let reason = PrefillFallbackReason::from(error);
                    last_reason = reason;
                    // Fatal shape/ABI/architecture/DMA errors apply to every N.
                    if matches!(
                        reason,
                        PrefillFallbackReason::UnsupportedAbi
                            | PrefillFallbackReason::UnsupportedArchitecture
                            | PrefillFallbackReason::InvalidGeometry
                            | PrefillFallbackReason::Dma32StrideExceeded
                    ) {
                        break;
                    }
                }
            }
        }
        if let Some((tokens, kparams, layout)) = chosen {
            steps.push(ResidentTileStep::MultiToken {
                start_token: cursor,
                tokens,
                kparams,
                layout,
            });
            cursor += tokens;
        } else {
            for token in cursor..total_tokens {
                steps.push(ResidentTileStep::SingleTokenFallback {
                    token,
                    reason: last_reason,
                });
            }
            break;
        }
    }

    ResidentTilePlan {
        columns,
        rows,
        total_tokens,
        steps,
    }
}

/// Single-callback event emitted in plan order by [`dispatch_resident_tile_packets`].
pub enum ResidentTileDispatch<'a> {
    /// Materialized `N > 1` packet ready for resident submission.
    Packet(BuiltResidentTilePacket, &'a mut [u8]),
    /// Single token routed back to `N = 1`.
    Fallback {
        /// Zero-based index of the fallback token.
        token: usize,
        /// Borrowed `K`-element `F32` activation slice for this token.
        activation: &'a [f32],
        /// Why this token was not batched into `N > 1`.
        reason: PrefillFallbackReason,
    },
}

/// Build and dispatch each step in `plan` in order through a single mutable
/// callback, allowing callers to hold one exclusive submitter borrow for both
/// `N > 1` packets and `N = 1` fallback tokens.
///
/// # Errors
/// Rejects activation/weight length mismatches, out-of-bounds buffers, non-finite
/// activations, or any error returned by `on_event`.
#[expect(
    clippy::too_many_arguments,
    reason = "Explicitly supplies session buffers, resident weight reference, activations and dispatch callback"
)]
pub fn dispatch_resident_tile_packets(
    abi: HtpAbiVersion,
    profile: HtpArchProfile,
    plan: &ResidentTilePlan,
    packet_buffer: &mut [u8],
    primary: PrefillBufferDesc,
    arena_start: usize,
    extra_arenas: &[PrefillBufferDesc],
    weight: PrefillWeightRef,
    activations: &[f32],
    mut on_event: impl FnMut(ResidentTileDispatch<'_>) -> Result<()>,
) -> Result<Vec<BuiltResidentTilePacket>> {
    if weight.columns != plan.columns || weight.rows != plan.rows {
        return Err(invalid("resident tile weight dimensions mismatch plan"));
    }
    let expected_act_elems = plan
        .columns
        .checked_mul(plan.total_tokens)
        .ok_or_else(|| invalid("resident tile activation size overflow"))?;
    if activations.len() != expected_act_elems {
        return Err(invalid("resident tile activation length mismatch"));
    }

    let mut built = Vec::with_capacity(plan.multi_token_op_count());
    for &step in &plan.steps {
        match step {
            ResidentTileStep::MultiToken {
                start_token,
                tokens,
                ..
            } => {
                let start = start_token
                    .checked_mul(plan.columns)
                    .ok_or_else(|| invalid("resident tile activation offset overflow"))?;
                let len = tokens
                    .checked_mul(plan.columns)
                    .ok_or_else(|| invalid("resident tile activation span overflow"))?;
                let slice = activations
                    .get(start..start + len)
                    .ok_or_else(|| invalid("resident tile activation slice out of bounds"))?;
                let layout = build_resident_prefill_packet(
                    abi,
                    profile,
                    packet_buffer,
                    primary,
                    arena_start,
                    extra_arenas,
                    weight,
                    slice,
                    tokens,
                )
                .map_err(|err| invalid(&format!("failed to build prefill packet: {err}")))?;
                let record = BuiltResidentTilePacket {
                    start_token,
                    tokens,
                    layout,
                };
                on_event(ResidentTileDispatch::Packet(record, packet_buffer))?;
                built.push(record);
            }
            ResidentTileStep::SingleTokenFallback { token, reason } => {
                let start = token
                    .checked_mul(plan.columns)
                    .ok_or_else(|| invalid("resident fallback activation offset overflow"))?;
                let activation = activations
                    .get(start..start + plan.columns)
                    .ok_or_else(|| invalid("resident fallback activation slice out of bounds"))?;
                on_event(ResidentTileDispatch::Fallback {
                    token,
                    activation,
                    reason,
                })?;
            }
        }
    }
    Ok(built)
}

/// Build and dispatch each `N > 1` packet in `plan` into a reusable session buffer,
/// invoking `on_packet` immediately after each packet is materialized and `on_fallback`
/// for each `N = 1` fallback token.
///
/// # Errors
/// Rejects activation/weight length mismatches, out-of-bounds buffers, non-finite
/// activations, or any error returned by `on_packet` / `on_fallback`.
#[expect(
    clippy::too_many_arguments,
    reason = "Explicitly supplies session buffers, resident weight reference, activations and dispatch callbacks"
)]
pub fn build_resident_tile_packets(
    abi: HtpAbiVersion,
    profile: HtpArchProfile,
    plan: &ResidentTilePlan,
    packet_buffer: &mut [u8],
    primary: PrefillBufferDesc,
    arena_start: usize,
    extra_arenas: &[PrefillBufferDesc],
    weight: PrefillWeightRef,
    activations: &[f32],
    mut on_packet: impl FnMut(BuiltResidentTilePacket, &mut [u8]) -> Result<()>,
    mut on_fallback: impl FnMut(usize, &[f32], PrefillFallbackReason) -> Result<()>,
) -> Result<Vec<BuiltResidentTilePacket>> {
    dispatch_resident_tile_packets(
        abi,
        profile,
        plan,
        packet_buffer,
        primary,
        arena_start,
        extra_arenas,
        weight,
        activations,
        |event| match event {
            ResidentTileDispatch::Packet(record, buffer) => on_packet(record, buffer),
            ResidentTileDispatch::Fallback {
                token,
                activation,
                reason,
            } => on_fallback(token, activation, reason),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexagon_native_rpc::native_q2_prefill::{
        PREFILL_OUTPUT_POISON_BITS, PrefillMatmulKernel, expected_q2_weight_bytes,
    };

    #[test]
    fn greedy_tiling_decomposes_arbitrary_token_counts_on_v81() {
        let v81 = HtpArchProfile::v81();
        let plan =
            plan_resident_tile_n_gt_1(HtpAbiVersion::V1GenieX010, v81, 256, 64, 35, 1024 * 1024);
        assert_eq!(plan.total_tokens, 35);
        assert_eq!(plan.max_batch_tokens(), 32);
        assert_eq!(plan.multi_token_op_count(), 2);
        assert_eq!(plan.fallback_token_count(), 1);
        assert!(matches!(
            plan.steps[0],
            ResidentTileStep::MultiToken {
                start_token: 0,
                tokens: 32,
                kparams,
                ..
            } if kparams.kernel == PrefillMatmulKernel::Hmx2d
        ));
        assert!(matches!(
            plan.steps[1],
            ResidentTileStep::MultiToken {
                start_token: 32,
                tokens: 2,
                kparams,
                ..
            } if kparams.kernel == PrefillMatmulKernel::HvxQuantRow
        ));
        assert!(matches!(
            plan.steps[2],
            ResidentTileStep::SingleTokenFallback {
                token: 34,
                reason: PrefillFallbackReason::SingleTokenTail,
            }
        ));
    }

    #[test]
    fn v73_steps_down_on_vtcm_and_falls_back_on_dma32_overflow() {
        let v73 = HtpArchProfile::v73_default();
        // K=5120, M=4096 fits DMA32 and steps down from 32/16 to N=8 on 2 MiB VTCM
        // (8 * 204_800 src1 + 4 * 80 * 640 src0 = 1_843_200 <= 2_097_024).
        let plan = plan_resident_tile_n_gt_1(
            HtpAbiVersion::V1GenieX010,
            v73,
            5120,
            4096,
            9,
            16 * 1024 * 1024,
        );
        assert_eq!(plan.max_batch_tokens(), 8);
        assert_eq!(plan.multi_token_op_count(), 1);
        assert_eq!(plan.fallback_token_count(), 1);
        for step in &plan.steps {
            if let ResidentTileStep::MultiToken { kparams, .. } = step {
                assert_eq!(kparams.kernel, PrefillMatmulKernel::HvxQuantRow);
            }
        }

        // K=5120, M=17408 exceeds DMA32 on v73 -> clean N=1 fallback for every token.
        let fallback_plan = plan_resident_tile_n_gt_1(
            HtpAbiVersion::V1GenieX010,
            v73,
            5120,
            17_408,
            4,
            16 * 1024 * 1024,
        );
        assert_eq!(fallback_plan.multi_token_op_count(), 0);
        assert_eq!(fallback_plan.fallback_token_count(), 4);
        assert!(fallback_plan.steps.iter().all(|step| matches!(
            step,
            ResidentTileStep::SingleTokenFallback {
                reason: PrefillFallbackReason::Dma32StrideExceeded,
                ..
            }
        )));
    }

    #[test]
    fn v2_abi_and_tiny_working_buffer_fall_back_cleanly_to_n1() {
        let v81 = HtpArchProfile::v81();
        let v2_plan =
            plan_resident_tile_n_gt_1(HtpAbiVersion::V2Hexagon20, v81, 256, 64, 8, 1024 * 1024);
        assert_eq!(v2_plan.multi_token_op_count(), 0);
        assert_eq!(v2_plan.fallback_token_count(), 8);
        assert!(v2_plan.steps.iter().all(|step| matches!(
            step,
            ResidentTileStep::SingleTokenFallback {
                reason: PrefillFallbackReason::UnsupportedAbi,
                ..
            }
        )));

        // Working buffer only holds 1024 header + small N=2 payload, not N=8.
        let tight_plan =
            plan_resident_tile_n_gt_1(HtpAbiVersion::V1GenieX010, v81, 256, 64, 8, 4096);
        assert_eq!(tight_plan.max_batch_tokens(), 2);
        assert_eq!(tight_plan.multi_token_op_count(), 4);
        assert_eq!(tight_plan.fallback_token_count(), 0);
    }

    #[test]
    fn build_resident_tile_packets_dispatches_multi_and_fallback_steps() -> Result<()> {
        let v81 = HtpArchProfile::v81();
        let columns = 256_usize;
        let rows = 64_usize;
        let total_tokens = 11_usize; // 8 (HMX) + 2 (HVX) + 1 (fallback)
        let weight_bytes =
            expected_q2_weight_bytes(columns, rows).map_err(|err| invalid(&format!("{err}")))?;
        let arena_start = 32_768_usize;
        let plan = plan_resident_tile_n_gt_1(
            HtpAbiVersion::V1GenieX010,
            v81,
            columns,
            rows,
            total_tokens,
            arena_start,
        );
        let mut buffer = vec![0_u8; arena_start + weight_bytes + 4096];
        let activations: Vec<f32> = (0..columns * total_tokens)
            .map(|idx| f32::from(u16::try_from(idx % 251).unwrap_or(0)) * 0.125)
            .collect();
        let weight = PrefillWeightRef {
            arena_index: 0,
            offset: 0,
            columns,
            rows,
            packed_bytes: weight_bytes,
        };
        let primary = PrefillBufferDesc {
            base: 0x0020_0000,
            size: buffer.len(),
            fd: 5,
        };

        let mut seen_packets = Vec::new();
        let mut seen_fallbacks = Vec::new();
        let built = build_resident_tile_packets(
            HtpAbiVersion::V1GenieX010,
            v81,
            &plan,
            &mut buffer,
            primary,
            arena_start,
            &[],
            weight,
            &activations,
            |packet, bytes| {
                let first_out =
                    &bytes[packet.layout.output_offset..packet.layout.output_offset + 4];
                let bits =
                    u32::from_le_bytes([first_out[0], first_out[1], first_out[2], first_out[3]]);
                assert_eq!(bits, PREFILL_OUTPUT_POISON_BITS);
                seen_packets.push((
                    packet.start_token,
                    packet.tokens,
                    packet.layout.kparams.kernel,
                ));
                Ok(())
            },
            |token, act_slice, reason| {
                assert_eq!(act_slice.len(), columns);
                seen_fallbacks.push((token, reason));
                Ok(())
            },
        )?;
        assert_eq!(built.len(), 2);
        assert_eq!(
            seen_packets,
            vec![
                (0, 8, PrefillMatmulKernel::Hmx2d),
                (8, 2, PrefillMatmulKernel::HvxQuantRow),
            ]
        );
        assert_eq!(
            seen_fallbacks,
            vec![(10, PrefillFallbackReason::SingleTokenTail)]
        );
        Ok(())
    }
}
