//! Exact Q8 integer preparation after the caller's original scale selection.

/// Returns the exact nonnegative binary32 magnitude maximum of a Q8 block.
/// Rejects infinities and every NaN payload, including in the last lane.
#[inline]
#[must_use]
pub fn q8_max_abs(values: &[f32; 32]) -> Option<f32> {
    let bits = max_magnitude_bits(values.as_chunks::<16>().0);
    (bits < f32::INFINITY.to_bits()).then_some(f32::from_bits(bits))
}

/// Finds the signed largest magnitude of a `Q8_K` block, breaking ties by the
/// earliest source position as in the scalar quantizer. All-zero inputs yield
/// positive zero; nonfinite inputs are rejected before scale formation.
#[inline]
#[must_use]
pub fn q8k_signed_max(values: &[f32; 256]) -> Option<f32> {
    let quarters = values.as_chunks::<64>().0;
    let maxima: [u32; 4] =
        std::array::from_fn(|i| max_magnitude_bits(quarters[i].as_chunks::<16>().0));
    let maximum = maxima.into_iter().max()?;
    if maximum >= f32::INFINITY.to_bits() {
        return None;
    }
    if maximum == 0 {
        return Some(0.0);
    }
    // Only the first quarter containing the global maximum can contribute
    // its original sign. At most 64 source words are searched in order.
    let quarter = maxima.iter().position(|&bits| bits == maximum)?;
    quarters[quarter]
        .iter()
        .copied()
        .find(|value| value.to_bits() & 0x7fff_ffff == maximum)
}

#[inline]
fn max_magnitude_bits(values: &[[f32; 16]]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        native::max_bits(values)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        values
            .iter()
            .flatten()
            .map(|value| value.to_bits() & 0x7fff_ffff)
            .max()
            .unwrap_or(0)
    }
}
/// Quantizes 32 binary32 products to signed codes with the original rounding.
///
/// Uses ties-to-even when `PINNED`, ties away from zero otherwise. Returns the
/// exact integer code sum. Rejects nonfinite products or inverse scales and
/// any rounded code outside `-127..=127`.
#[inline]
#[must_use]
pub fn quantize_q8_codes<const PINNED: bool>(
    values: &[f32; 32],
    inverse_scale: f32,
) -> Option<([i8; 32], i32)> {
    if !inverse_scale.is_finite() {
        return None;
    }
    #[cfg(target_arch = "aarch64")]
    {
        native::quantize::<PINNED>(values, inverse_scale)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        portable::<PINNED>(values, inverse_scale)
    }
}

#[cfg(any(test, not(target_arch = "aarch64")))]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Exact scalar reference conversion occurs only after a finite rounded code range check."
)]
fn portable<const PINNED: bool>(values: &[f32; 32], inverse_scale: f32) -> Option<([i8; 32], i32)> {
    let mut output = [0; 32];
    let mut sum = 0_i32;
    for (dst, &value) in output.iter_mut().zip(values) {
        let product = value * inverse_scale;
        let rounded = if PINNED {
            product.round_ties_even()
        } else {
            product.round()
        };
        if !rounded.is_finite() || !(-127.0..=127.0).contains(&rounded) {
            return None;
        }
        *dst = rounded as i8;
        sum += i32::from(*dst);
    }
    Some((output, sum))
}

#[cfg(target_arch = "aarch64")]
#[allow(
    unsafe_code,
    reason = "Baseline NEON float-to-integer conversion stays behind fixed-array loads and stores."
)]
mod native {
    use core::arch::aarch64::{
        float32x4_t, vaddq_s32, vaddvq_s32, vandq_u32, vcombine_s16, vcvtaq_s32_f32,
        vcvtnq_s32_f32, vdupq_n_f32, vdupq_n_s32, vdupq_n_u32, vld1q_f32, vmaxq_u32, vmaxvq_u32,
        vmovn_s16, vmovn_s32, vmulq_f32, vreinterpretq_u32_f32, vst1q_s8,
    };

    #[inline]
    pub(super) fn max_bits(values: &[[f32; 16]]) -> u32 {
        // SAFETY: NEON is mandatory on AArch64; every group supplies four
        // complete fixed-array loads.
        unsafe { max_bits_neon(values) }
    }

    #[target_feature(enable = "neon")]
    fn max_bits_neon(values: &[[f32; 16]]) -> u32 {
        let mask = vdupq_n_u32(0x7fff_ffff);
        // Four independent integer max chains instead of one serial FP
        // maximum chain plus per-vector finite classification. Positive
        // IEEE magnitude bits order every finite value and every exceptional
        // payload, allowing a single finite check at the block boundary.
        let mut maxima = [vdupq_n_u32(0); 4];
        for group in values {
            for (maximum, lanes) in maxima.iter_mut().zip(group.as_chunks::<4>().0) {
                // SAFETY: each fixed four-float array supplies one unaligned load.
                let values = unsafe { vld1q_f32(lanes.as_ptr()) };
                *maximum = vmaxq_u32(*maximum, vandq_u32(vreinterpretq_u32_f32(values), mask));
            }
        }
        let [a, b, c, d] = maxima;
        vmaxvq_u32(vmaxq_u32(vmaxq_u32(a, b), vmaxq_u32(c, d)))
    }
    #[inline]
    pub(super) fn quantize<const PINNED: bool>(
        values: &[f32; 32],
        inverse_scale: f32,
    ) -> Option<([i8; 32], i32)> {
        // SAFETY: NEON is mandatory on AArch64 and fixed arrays provide complete
        // load/store extents. Only validated codes and sums leave the helper.
        unsafe { quantize_neon::<PINNED>(values, inverse_scale) }
    }

    #[target_feature(enable = "neon")]
    fn quantize_neon<const PINNED: bool>(
        values: &[f32; 32],
        inverse_scale: f32,
    ) -> Option<([i8; 32], i32)> {
        let scale = vdupq_n_f32(inverse_scale);
        let abs_mask = vdupq_n_u32(0x7fff_ffff);
        let mut magnitudes = vdupq_n_u32(0);
        let mut sums = vdupq_n_s32(0);
        let mut output = [0; 32];
        for (group, dst) in values
            .as_chunks::<16>()
            .0
            .iter()
            .zip(output.as_chunks_mut::<16>().0)
        {
            let chunks = group.as_chunks::<4>().0;
            let products: [float32x4_t; 4] = std::array::from_fn(|index| {
                // SAFETY: each fixed array supplies all four binary32 lanes.
                let activation = unsafe { vld1q_f32(chunks[index].as_ptr()) };
                vmulq_f32(activation, scale)
            });
            let codes = products.map(|product| {
                magnitudes = vmaxq_u32(
                    magnitudes,
                    vandq_u32(vreinterpretq_u32_f32(product), abs_mask),
                );
                if PINNED {
                    vcvtnq_s32_f32(product)
                } else {
                    vcvtaq_s32_f32(product)
                }
            });
            let [c0, c1, c2, c3] = codes;
            sums = vaddq_s32(sums, vaddq_s32(vaddq_s32(c0, c1), vaddq_s32(c2, c3)));
            let lo = vcombine_s16(vmovn_s32(c0), vmovn_s32(c1));
            let hi = vcombine_s16(vmovn_s32(c2), vmovn_s32(c3));
            let bytes = core::arch::aarch64::vcombine_s8(vmovn_s16(lo), vmovn_s16(hi));
            // SAFETY: the destination is a unique full sixteen-byte array.
            unsafe { vst1q_s8(dst.as_mut_ptr(), bytes) };
        }
        // Both rounding modes admit precisely |product| < 127.5. The unsigned
        // IEEE magnitude ordering also rejects all infinities and NaNs. A
        // saturated hardware conversion or narrow outside that bound is never
        // published. Accepted thirty-two-byte sums fit every i32 lane.
        if vmaxvq_u32(magnitudes) >= 127.5_f32.to_bits() {
            return None;
        }
        Some((output, vaddvq_s32(sums)))
    }
}

#[cfg(test)]
mod tests {
    use super::{portable, q8_max_abs, q8k_signed_max, quantize_q8_codes};

    #[test]
    fn q8_magnitude_reduction_preserves_ieee_bits_and_leftmost_sign() {
        for maximum in [f32::from_bits(1), f32::MIN_POSITIVE, 1.0, f32::MAX] {
            for first in 0_usize..256 {
                let mut values = [-0.0; 256];
                values[first] = if first.is_multiple_of(2) {
                    -maximum
                } else {
                    maximum
                };
                if first != 255 {
                    values[255] = -values[first];
                }
                let scalar = values.iter().fold(0.0_f32, |best, &value| {
                    if value.abs() > best.abs() {
                        value
                    } else {
                        best
                    }
                });
                assert_eq!(
                    q8k_signed_max(&values).map(f32::to_bits),
                    Some(scalar.to_bits())
                );
                let q8 = &values.as_chunks::<32>().0[first / 32];
                let scalar_abs = q8
                    .iter()
                    .fold(0.0_f32, |best, &value| best.max(value.abs()));
                assert_eq!(q8_max_abs(q8).map(f32::to_bits), Some(scalar_abs.to_bits()));
            }
        }
        assert_eq!(q8k_signed_max(&[-0.0; 256]).map(f32::to_bits), Some(0));
        assert_eq!(q8_max_abs(&[-0.0; 32]).map(f32::to_bits), Some(0));
        for payload in [
            0x7f80_0000,
            0xff80_0000,
            0x7f80_0001,
            0xff80_0001,
            0x7fc0_0000,
            0xffff_ffff,
        ] {
            let mut values = [f32::MAX; 256];
            values[255] = f32::from_bits(payload);
            assert!(q8k_signed_max(&values).is_none());
            assert!(q8_max_abs(&values.as_chunks::<32>().0[7]).is_none());
        }
    }
    #[test]
    fn exact_q8_code_conversion_matches_scalar_rounding_and_rejects_range()
    -> Result<(), &'static str> {
        let inputs = [
            0.0_f32,
            -0.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            126.5,
            -126.5,
            127.0,
            -127.0,
            127.5_f32.next_down(),
            -127.5_f32.next_down(),
            f32::from_bits(1),
            -f32::from_bits(1),
        ];
        let values = std::array::from_fn(|i| inputs[i % inputs.len()]);
        for scale in [0.0, -0.0, 0.5, -1.0, 1.0, 1.0_f32.next_down()] {
            assert_eq!(
                quantize_q8_codes::<true>(&values, scale),
                portable::<true>(&values, scale)
            );
            assert_eq!(
                quantize_q8_codes::<false>(&values, scale),
                portable::<false>(&values, scale)
            );
        }
        let tied = quantize_q8_codes::<true>(&values, 1.0).ok_or("finite tied products")?;
        let away = quantize_q8_codes::<false>(&values, 1.0).ok_or("finite source products")?;
        assert_eq!(&tied.0[2..8], &[0, 0, 2, -2, 2, -2]);
        assert_eq!(&away.0[2..8], &[1, -1, 2, -2, 3, -3]);
        for bad in [
            127.5,
            -127.5,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            let mut values = values;
            values[31] = bad;
            assert!(quantize_q8_codes::<true>(&values, 1.0).is_none());
            assert!(quantize_q8_codes::<false>(&values, 1.0).is_none());
        }
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(quantize_q8_codes::<true>(&values, bad).is_none());
            assert!(quantize_q8_codes::<false>(&values, bad).is_none());
        }
        assert!(quantize_q8_codes::<true>(&[f32::MAX; 32], 2.0).is_none());
        assert!(quantize_q8_codes::<false>(&[f32::MAX; 32], 2.0).is_none());
        Ok(())
    }
}
