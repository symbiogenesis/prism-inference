//! Exact candidate-lane pruning shared by bounded heaps and greedy selection.

// Scalar fallback visits every lane once, as before. Eligible NEON paths retain
// the comparison mask instead of rescanning all sixteen lanes after one hit.
// A heap root / greedy maximum never decreases as tokens are visited, so a lane
// excluded at block entry cannot become eligible later in the same block.
const ALL_LANES: u64 = (1 << 16) - 1;

#[inline]
#[cfg_attr(
    not(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )),
    allow(
        clippy::missing_const_for_fn,
        reason = "Portable signature matches the dynamically selected NEON implementation."
    )
)]
#[expect(
    clippy::redundant_pub_crate,
    reason = "The private sampler module shares this helper with Runtime while retaining the explicit crate boundary."
)]
pub(crate) fn candidate_lane_mask<const VALIDATE: bool>(values: &[f32; 16], threshold: f32) -> u64 {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(lanes) = neon_candidate_lane_mask::<VALIDATE>(values, threshold) {
        return lanes;
    }
    let _ = (values, threshold);
    ALL_LANES
}

// The pinned vocabulary heap rejects almost all of its tail once populated.
// Test a cache-contiguous 64-logit block before paying for any lane bitmasks.
// On a hit, revisit only this block and retain the original token ordering.
#[inline]
#[cfg_attr(
    not(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )),
    allow(
        clippy::missing_const_for_fn,
        reason = "Portable signature matches the dynamically selected NEON implementation."
    )
)]
#[expect(
    clippy::redundant_pub_crate,
    reason = "Runtime greedy selection and the bounded sampling heap share the block mask."
)]
pub(crate) fn candidate_lane_mask64<const VALIDATE: bool>(
    values: &[f32; 64],
    threshold: f32,
) -> u64 {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(mask) = neon_candidate_lane_mask64::<VALIDATE>(values, threshold) {
        return mask;
    }
    let _ = (values, threshold);
    u64::MAX
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn neon_candidate_lane_mask64<const VALIDATE: bool>(
    values: &[f32; 64],
    threshold: f32,
) -> Option<u64> {
    use fearless_simd::{f32x4, prelude::*};

    let neon = fearless_simd::Level::baseline().as_neon()?;
    let cutoff = f32x4::splat(neon, threshold);
    let mut maxima = [cutoff; 4];
    // Maintain the finite mask across all four groups without a horizontal
    // reduction/branch per sixteen logits. The cutoff can be infinite after
    // sparse penalties, so initialize the mask with a known finite value.
    let mut finite = f32x4::splat(neon, 0.0).is_finite();
    for block in values.as_chunks::<16>().0 {
        let v0 = f32x4::from_slice(neon, &block[..4]);
        let v1 = f32x4::from_slice(neon, &block[4..8]);
        let v2 = f32x4::from_slice(neon, &block[8..12]);
        let v3 = f32x4::from_slice(neon, &block[12..]);
        if VALIDATE {
            finite = finite & v0.is_finite() & v1.is_finite() & v2.is_finite() & v3.is_finite();
        }
        maxima[0] = maxima[0].max(v0);
        maxima[1] = maxima[1].max(v1);
        maxima[2] = maxima[2].max(v2);
        maxima[3] = maxima[3].max(v3);
    }
    if VALIDATE && !finite.all_true() {
        // Visit the complete invalid block in token order before rejection.
        return Some(u64::MAX);
    }
    let maximum = maxima[0].max(maxima[1]).max(maxima[2].max(maxima[3]));
    if !maximum.simd_gt(cutoff).any_true() {
        return Some(0);
    }
    let mut mask = 0_u64;
    for (block_index, block) in values.as_chunks::<4>().0.iter().enumerate() {
        let eligible = f32x4::from_slice(neon, block).simd_gt(cutoff);
        mask |= eligible.to_bitmask() << (block_index * 4);
    }
    Some(mask)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn neon_candidate_lane_mask<const VALIDATE: bool>(
    values: &[f32; 16],
    threshold: f32,
) -> Option<u64> {
    use fearless_simd::{f32x4, prelude::*};

    let neon = fearless_simd::Level::baseline().as_neon()?;
    let v0 = f32x4::from_slice(neon, &values[0..4]);
    let v1 = f32x4::from_slice(neon, &values[4..8]);
    let v2 = f32x4::from_slice(neon, &values[8..12]);
    let v3 = f32x4::from_slice(neon, &values[12..16]);
    if VALIDATE && !(v0.is_finite() & v1.is_finite() & v2.is_finite() & v3.is_finite()).all_true() {
        // Visit in original token order so the caller retains its original
        // first-error, scratch-clear and RNG semantics, including discarded NaNs.
        return Some(ALL_LANES);
    }
    let threshold = f32x4::splat(neon, threshold);
    // The heap usually rejects the whole block. Test its four column maxima
    // once, building individual lane masks only for blocks with a contender.
    let maxima = v0.max(v1).max(v2.max(v3));
    if !maxima.simd_gt(threshold).any_true() {
        return Some(0);
    }
    let m0 = v0.simd_gt(threshold);
    let m1 = v1.simd_gt(threshold);
    let m2 = v2.simd_gt(threshold);
    let m3 = v3.simd_gt(threshold);
    Some(
        m0.to_bitmask() | (m1.to_bitmask() << 4) | (m2.to_bitmask() << 8) | (m3.to_bitmask() << 12),
    )
}

#[cfg(test)]
mod tests {
    use super::{ALL_LANES, candidate_lane_mask};
    use crate::{Result, runtime, sampling::FiniteLogits};

    #[cfg_attr(
        not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        )),
        allow(
            clippy::missing_const_for_fn,
            reason = "Portable control matches the dynamic NEON availability check."
        )
    )]
    fn accelerated() -> bool {
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        {
            fearless_simd::Level::baseline().as_neon().is_some()
        }
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        )))]
        {
            false
        }
    }

    #[test]
    fn lane_masks_preserve_signed_zero_winners_and_invalid_visitation() {
        for threshold in [f32::MIN, -1.0, -0.0, 0.0, 1.0, f32::MAX] {
            for lane in 0..16 {
                for value in [f32::MIN, -1.0, -0.0, 0.0, f32::from_bits(1), 1.0, f32::MAX] {
                    let mut block = [threshold; 16];
                    block[lane] = value;
                    let expected = if value > threshold { 1_u64 << lane } else { 0 };
                    let actual = candidate_lane_mask::<true>(&block, threshold);
                    assert_eq!(actual & expected, expected);
                    assert_eq!(actual, candidate_lane_mask::<false>(&block, threshold));
                    if accelerated() {
                        assert_eq!(actual, expected);
                    } else {
                        assert_eq!(actual, ALL_LANES);
                    }
                }
                for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut block = [threshold; 16];
                    block[lane] = invalid;
                    assert_eq!(candidate_lane_mask::<true>(&block, threshold), ALL_LANES);
                }
            }
        }
    }

    #[test]
    fn lane_masks_preserve_dense_and_sparse_visits_as_threshold_advances() -> Result<()> {
        let mut ascending = [0.0_f32; 16];
        for (index, value) in ascending.iter_mut().enumerate() {
            *value = f32::from(u8::try_from(index + 1)?);
        }
        for threshold in 0_u8..=16 {
            let expected = (ALL_LANES << threshold) & ALL_LANES;
            let actual = candidate_lane_mask::<false>(&ascending, f32::from(threshold));
            assert_eq!(actual & expected, expected);
            if accelerated() {
                assert_eq!(actual, expected);
                assert_eq!(actual.count_ones(), u32::from(16 - threshold));
            }
        }
        for lane in 0..16 {
            let mut sparse = [-1.0_f32; 16];
            sparse[lane] = 100.0;
            let actual = candidate_lane_mask::<true>(&sparse, 0.0);
            if accelerated() {
                assert_eq!(actual.count_ones(), 1);
                assert_eq!(actual, 1_u64 << lane);
            }
        }
        Ok(())
    }

    #[test]
    fn wide_heap_lane_mask_preserves_every_lane_and_signed_zero_tie() {
        for lane in 0..64 {
            let mut values = [-0.0_f32; 64];
            values[lane] = f32::from_bits(1);
            let expected = 1_u64 << lane;
            let actual = super::candidate_lane_mask64::<false>(&values, 0.0);
            assert_eq!(actual & expected, expected);
            assert_eq!(actual, super::candidate_lane_mask64::<true>(&values, 0.0));
            if accelerated() {
                assert_eq!(actual, expected);
            }
            values[lane] = 0.0;
            if accelerated() {
                assert_eq!(super::candidate_lane_mask64::<true>(&values, -0.0), 0);
            }
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                values[lane] = invalid;
                assert_eq!(super::candidate_lane_mask64::<true>(&values, 0.0), u64::MAX);
            }
        }
    }

    #[test]
    fn greedy_lane_pruning_preserves_scalar_ties_tails_and_rejections() -> Result<()> {
        for tail in 0..64 {
            for pattern in 0..6 {
                let mut logits = vec![-0.0_f32; 128 + tail];
                for (index, logit) in logits.iter_mut().enumerate() {
                    let value = f32::from(u16::try_from(index)?);
                    *logit = match pattern {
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
                        _ => f32::from_bits(u32::try_from(index % 5)?),
                    };
                }
                let mut expected = 0;
                for (index, &value) in logits.iter().enumerate().skip(1) {
                    if value > logits[expected] {
                        expected = index;
                    }
                }
                assert_eq!(runtime::greedy(&logits)?, u32::try_from(expected)?);
                assert_eq!(
                    runtime::greedy_finite(FiniteLogits::new(&logits)?)?,
                    u32::try_from(expected)?
                );
                for index in 0..logits.len() {
                    let original = logits[index];
                    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                        logits[index] = invalid;
                        assert!(runtime::greedy(&logits).is_err());
                    }
                    logits[index] = original;
                }
            }
        }
        Ok(())
    }
}
