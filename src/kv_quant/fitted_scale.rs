//! Encoding-only scale fitting; packed readers retain their existing arithmetic.

use super::{Bits, HEAD_DIM, scalar};

#[cfg_attr(
    not(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )),
    expect(
        unused_variables,
        reason = "Scalar fallback runs unconditionally when native NEON helpers are disabled."
    )
)]
fn unpack_codes(codes: &[u8], bit_width: u8, scalar_only: bool) -> [u8; HEAD_DIM] {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if !scalar_only {
        let mut unpacked = [0_u8; HEAD_DIM];
        if bonsai_neon_dot::kv_quant::unpack_codes(codes, bit_width, &mut unpacked) {
            return unpacked;
        }
    }
    std::array::from_fn(|index| {
        u8::try_from(scalar::read_code(codes, bit_width, index)).unwrap_or(0)
    })
}

#[cfg_attr(
    not(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )),
    expect(
        unused_variables,
        reason = "Scalar fallback runs unconditionally when native NEON helpers are disabled."
    )
)]
fn pack_codes(unpacked: &[u8; HEAD_DIM], bit_width: u8, codes: &mut [u8], scalar_only: bool) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if !scalar_only && bonsai_neon_dot::kv_quant::pack_codes(unpacked, bit_width, codes) {
        return;
    }
    codes.fill(0);
    for (index, &code) in unpacked.iter().enumerate() {
        scalar::write_code(codes, bit_width, index, code);
    }
}

#[cfg_attr(
    not(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )),
    expect(
        unused_variables,
        reason = "Scalar fallback runs unconditionally when native NEON helpers are disabled."
    )
)]
fn precompute_targets(
    row: &[f32; HEAD_DIM],
    norm_scale: f32,
    scalar_only: bool,
) -> [f64; HEAD_DIM] {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if !scalar_only {
        let mut targets = [0.0_f64; HEAD_DIM];
        bonsai_neon_dot::kv_quant::precompute_targets(row, norm_scale, &mut targets);
        return targets;
    }
    let norm_scale_f64 = f64::from(norm_scale);
    std::array::from_fn(|index| f64::from(row[index]) * norm_scale_f64)
}

#[cfg_attr(
    not(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )),
    expect(
        unused_variables,
        reason = "Scalar fallback runs unconditionally when native NEON helpers are disabled."
    )
)]
fn reconstruction_error_unpacked(
    targets: &[f64; HEAD_DIM],
    unpacked_codes: &[u8; HEAD_DIM],
    centroids: &[f32; 16],
    scale: f32,
    scalar_only: bool,
) -> Option<f64> {
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if !scalar_only {
        return bonsai_neon_dot::kv_quant::ordered_reconstruction_error(
            targets,
            unpacked_codes,
            centroids,
            scale,
        );
    }
    let mut error = 0.0_f64;
    for (&target, &code) in targets.iter().zip(unpacked_codes) {
        let reconstructed = scale * centroids[usize::from(code)];
        if !reconstructed.is_finite() {
            return None;
        }
        let delta = target - f64::from(reconstructed);
        error = delta.mul_add(delta, error);
    }
    error.is_finite().then_some(error)
}

fn reconstruction_errors_unpacked(
    targets: &[f64; HEAD_DIM],
    unpacked_codes: &[u8; HEAD_DIM],
    centroids: &[f32; 16],
    scale: f32,
    other: Option<f32>,
    scalar_only: bool,
) -> [Option<f64>; 2] {
    let other = other.filter(|other| other.to_bits() != scale.to_bits());
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if !scalar_only && let Some(other) = other {
        return bonsai_neon_dot::kv_quant::ordered_reconstruction_errors(
            targets,
            unpacked_codes,
            centroids,
            [scale, other],
        );
    }
    let error = |scale| {
        reconstruction_error_unpacked(targets, unpacked_codes, centroids, scale, scalar_only)
    };
    [error(scale), other.and_then(error)]
}

#[cfg_attr(
    not(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )),
    expect(
        unused_variables,
        reason = "Scalar fallback runs unconditionally when native NEON helpers are disabled."
    )
)]
fn least_squares_scale_unpacked(
    row: &[f32; HEAD_DIM],
    unpacked_codes: &[u8; HEAD_DIM],
    centroids: &[f32; 16],
    norm_scale: f32,
    scalar_only: bool,
) -> Option<f32> {
    let mut cross = 0.0_f64;
    let mut energy = 0.0_f64;
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if !scalar_only {
        let mut lookup = [0.0_f32; HEAD_DIM];
        if bonsai_neon_dot::kv_quant::lookup_centroids_f32(unpacked_codes, centroids, &mut lookup) {
            for (&value, &centroid_f32) in row.iter().zip(&lookup) {
                let centroid = f64::from(centroid_f32);
                cross = f64::from(value).mul_add(centroid, cross);
                energy = centroid.mul_add(centroid, energy);
            }
            if !energy.is_finite() || energy <= 0.0 {
                return None;
            }
            let candidate = scalar::checked_f32(f64::from(norm_scale) * (cross / energy)).ok()?;
            return (candidate.is_finite() && candidate > 0.0).then_some(candidate);
        }
    }
    for (&value, &code) in row.iter().zip(unpacked_codes) {
        let centroid = f64::from(centroids[usize::from(code)]);
        cross = f64::from(value).mul_add(centroid, cross);
        energy = centroid.mul_add(centroid, energy);
    }
    if !energy.is_finite() || energy <= 0.0 {
        return None;
    }
    let candidate = scalar::checked_f32(f64::from(norm_scale) * (cross / energy)).ok()?;
    (candidate.is_finite() && candidate > 0.0).then_some(candidate)
}

#[cfg(test)]
fn select_from_baseline(
    row: &[f32; HEAD_DIM],
    targets: &[f64; HEAD_DIM],
    unpacked_codes: &[u8; HEAD_DIM],
    centroids: &[f32; 16],
    norm_scale: f32,
    baseline_error: f64,
    scalar_only: bool,
) -> (f32, f64) {
    let Some(candidate) =
        least_squares_scale_unpacked(row, unpacked_codes, centroids, norm_scale, scalar_only)
    else {
        return (norm_scale, baseline_error);
    };
    if candidate.to_bits() == norm_scale.to_bits() {
        return (norm_scale, baseline_error);
    }
    let Some(candidate_error) =
        reconstruction_error_unpacked(targets, unpacked_codes, centroids, candidate, scalar_only)
    else {
        return (norm_scale, baseline_error);
    };
    if candidate_error < baseline_error {
        (candidate, candidate_error)
    } else {
        (norm_scale, baseline_error)
    }
}

/// The target is the normalized, rotated binary32 row times the norm scale in
/// binary64. Reconstruction uses actual binary32 scale/codebook products. This
/// metric precedes the rounded inverse transform and does not certify its error.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "Retained 5-argument entry point exercised by unit tests."
    )
)]
pub(super) fn select(
    row: &[f32; HEAD_DIM],
    codes: &[u8],
    bits: Bits,
    centroids: &[f32; 16],
    norm_scale: f32,
) -> f32 {
    select_with_mode(row, codes, bits, centroids, norm_scale, false)
}

pub(super) fn select_with_mode(
    row: &[f32; HEAD_DIM],
    codes: &[u8],
    bits: Bits,
    centroids: &[f32; 16],
    norm_scale: f32,
    scalar_only: bool,
) -> f32 {
    let unpacked_codes = unpack_codes(codes, bits.bit_width(), scalar_only);
    let Some(candidate) =
        least_squares_scale_unpacked(row, &unpacked_codes, centroids, norm_scale, scalar_only)
    else {
        return norm_scale;
    };
    if candidate.to_bits() == norm_scale.to_bits() {
        return norm_scale;
    }
    let targets = precompute_targets(row, norm_scale, scalar_only);
    let [Some(baseline_error), Some(candidate_error)] = reconstruction_errors_unpacked(
        &targets,
        &unpacked_codes,
        centroids,
        norm_scale,
        Some(candidate),
        scalar_only,
    ) else {
        return norm_scale;
    };
    if candidate_error < baseline_error {
        candidate
    } else {
        norm_scale
    }
}

fn requantize_unpacked(
    targets: &[f64; HEAD_DIM],
    current_scale: f32,
    bits: Bits,
    centroids: &[f32; 16],
    scalar_only: bool,
    out_codes: &mut [u8; HEAD_DIM],
) -> bool {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if !scalar_only {
        return bonsai_neon_dot::kv_quant::rescale_and_quantize_ordered(
            targets,
            current_scale,
            bits.bit_width(),
            centroids,
            out_codes,
        );
    }
    let levels = bits.levels();
    let current_scale_f64 = f64::from(current_scale);
    for (index, &target) in targets.iter().enumerate() {
        let Ok(rescaled) = scalar::checked_f32(target / current_scale_f64) else {
            return false;
        };
        let code = if scalar_only {
            scalar::nearest(rescaled, centroids, levels)
        } else {
            scalar::nearest_ordered(rescaled, centroids, levels)
        };
        if !(current_scale * centroids[usize::from(code)]).is_finite() {
            return false;
        }
        out_codes[index] = code;
    }
    true
}

/// Two-step alternating least-squares scale and Lloyd-Max code co-optimization
/// for rotated KV rows. Strictly monotonic in binary64 rotated squared error
/// against binary32 reconstruction products; falls back cleanly to single-step
/// scale fitting if arithmetic overflows or fails to improve.
pub(super) fn cooptimize(
    row: &[f32; HEAD_DIM],
    codes: &mut [u8],
    bits: Bits,
    centroids: &[f32; 16],
    norm_scale: f32,
    scalar_only: bool,
) -> f32 {
    let bit_width = bits.bit_width();
    let initial_codes = unpack_codes(codes, bit_width, scalar_only);
    let targets = precompute_targets(row, norm_scale, scalar_only);

    let candidate =
        least_squares_scale_unpacked(row, &initial_codes, centroids, norm_scale, scalar_only);
    let [Some(baseline_error), candidate_error] = reconstruction_errors_unpacked(
        &targets,
        &initial_codes,
        centroids,
        norm_scale,
        candidate,
        scalar_only,
    ) else {
        return norm_scale;
    };
    let (mut best_scale, mut best_error) = match candidate.zip(candidate_error) {
        Some((scale, error)) if error < baseline_error => (scale, error),
        _ => (norm_scale, baseline_error),
    };
    let mut best_codes = initial_codes;
    let mut codes_changed = false;

    let mut last_evaluated_codes = initial_codes;
    let mut current_scale = best_scale;
    for _ in 0..2 {
        let mut candidate_codes = [0_u8; HEAD_DIM];
        if !requantize_unpacked(
            &targets,
            current_scale,
            bits,
            centroids,
            scalar_only,
            &mut candidate_codes,
        ) {
            break;
        }
        if candidate_codes == last_evaluated_codes {
            break;
        }
        last_evaluated_codes = candidate_codes;
        let refit_scale =
            least_squares_scale_unpacked(row, &candidate_codes, centroids, norm_scale, scalar_only);
        let [current_error, refit_error] = reconstruction_errors_unpacked(
            &targets,
            &candidate_codes,
            centroids,
            current_scale,
            refit_scale,
            scalar_only,
        );
        if let Some(error) = current_error
            && error < best_error
        {
            best_error = error;
            best_scale = current_scale;
            best_codes = candidate_codes;
            codes_changed = true;
        }
        if let Some((refit_scale, error)) = refit_scale.zip(refit_error)
            && error < best_error
        {
            best_error = error;
            best_scale = refit_scale;
            best_codes = candidate_codes;
            codes_changed = true;
        }
        if best_scale.to_bits() == current_scale.to_bits() {
            break;
        }
        current_scale = best_scale;
    }

    if codes_changed {
        pack_codes(&best_codes, bit_width, codes, scalar_only);
    }
    best_scale
}

#[cfg(test)]
mod tests {
    use super::super::tables;
    use super::*;

    fn cooptimize_reference(
        row: &[f32; HEAD_DIM],
        codes: &mut [u8],
        bits: Bits,
        centroids: &[f32; 16],
        norm_scale: f32,
        scalar_only: bool,
    ) -> f32 {
        let bit_width = bits.bit_width();
        let initial_codes = unpack_codes(codes, bit_width, scalar_only);
        let targets = precompute_targets(row, norm_scale, scalar_only);

        let Some(baseline_error) = reconstruction_error_unpacked(
            &targets,
            &initial_codes,
            centroids,
            norm_scale,
            scalar_only,
        ) else {
            return norm_scale;
        };
        let (mut best_scale, mut best_error) = select_from_baseline(
            row,
            &targets,
            &initial_codes,
            centroids,
            norm_scale,
            baseline_error,
            scalar_only,
        );
        let mut best_codes = initial_codes;
        let mut codes_changed = false;

        let mut current_scale = best_scale;
        for _ in 0..2 {
            let mut candidate_codes = [0_u8; HEAD_DIM];
            if !requantize_unpacked(
                &targets,
                current_scale,
                bits,
                centroids,
                scalar_only,
                &mut candidate_codes,
            ) {
                break;
            }
            if let Some(error) = reconstruction_error_unpacked(
                &targets,
                &candidate_codes,
                centroids,
                current_scale,
                scalar_only,
            ) && error < best_error
            {
                best_error = error;
                best_scale = current_scale;
                best_codes = candidate_codes;
                codes_changed = true;
            }
            if let Some(refit_scale) = least_squares_scale_unpacked(
                row,
                &candidate_codes,
                centroids,
                norm_scale,
                scalar_only,
            ) && let Some(error) = reconstruction_error_unpacked(
                &targets,
                &candidate_codes,
                centroids,
                refit_scale,
                scalar_only,
            ) && error < best_error
            {
                best_error = error;
                best_scale = refit_scale;
                best_codes = candidate_codes;
                codes_changed = true;
            }
            if best_scale.to_bits() == current_scale.to_bits() && best_codes == candidate_codes {
                break;
            }
            current_scale = best_scale;
        }

        if codes_changed {
            pack_codes(&best_codes, bit_width, codes, scalar_only);
        }
        best_scale
    }

    fn next_u32(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        u32::try_from(*state >> 32).unwrap_or(0)
    }

    fn initial_codes_and_scale(
        row: &[f32; HEAD_DIM],
        bits: Bits,
        centroids: &[f32; 16],
        scalar_only: bool,
    ) -> (Vec<u8>, f32) {
        let levels = bits.levels();
        let bit_width = bits.bit_width();
        let norm_sq: f64 = row
            .iter()
            .map(|&v| {
                let d = f64::from(v);
                d * d
            })
            .sum();
        let norm = norm_sq.sqrt();
        let norm_scale = if norm == 0.0 {
            0.0_f32
        } else {
            scalar::checked_f32(norm / 16.0).unwrap_or(f32::MAX)
        };
        let mut unpacked = [0_u8; HEAD_DIM];
        if norm_scale > 0.0 && norm_scale.is_finite() {
            for (dst, &val) in unpacked.iter_mut().zip(row) {
                let normalized = val / norm_scale;
                *dst = if normalized.is_finite() {
                    scalar::nearest_ordered(normalized, centroids, levels)
                } else {
                    0
                };
            }
        }
        let packed_len = HEAD_DIM * usize::from(bit_width) / 8;
        let mut packed = vec![0_u8; packed_len];
        pack_codes(&unpacked, bit_width, &mut packed, scalar_only);
        (packed, norm_scale)
    }

    #[test]
    fn cooptimize_short_circuit_preserves_bit_exact_parity_with_reference() {
        let mut rng = 0x517c_c1b7_2722_0a95_u64;
        let mut rows: Vec<[f32; HEAD_DIM]> = Vec::with_capacity(620);

        rows.push([0.0_f32; HEAD_DIM]);
        rows.push([-0.0_f32; HEAD_DIM]);
        rows.push([f32::MIN_POSITIVE; HEAD_DIM]);
        rows.push([-f32::MIN_POSITIVE; HEAD_DIM]);
        rows.push([f32::MAX / 64.0; HEAD_DIM]);
        rows.push([-f32::MAX / 64.0; HEAD_DIM]);
        rows.push([1.0e-38_f32; HEAD_DIM]);
        rows.push([1.0e30_f32; HEAD_DIM]);

        for spike_pos in [0_usize, 1, 63, 127, 255] {
            let mut sparse = [0.0_f32; HEAD_DIM];
            sparse[spike_pos] = if spike_pos % 2 == 0 { 17.5 } else { -23.25 };
            rows.push(sparse);

            let mut outlier = [0.02_f32; HEAD_DIM];
            outlier[spike_pos] = 42.0;
            outlier[(spike_pos + 128) % HEAD_DIM] = -31.5;
            rows.push(outlier);
        }

        for case_idx in 0..600_usize {
            let scale_exp = match case_idx % 5 {
                0 => 1.0e-18_f32,
                1 => 1.0e-4_f32,
                2 => 1.0_f32,
                3 => 1.0e4_f32,
                _ => 1.0e14_f32,
            };
            let row = std::array::from_fn(|i| {
                let bits = next_u32(&mut rng);
                let low = u16::try_from(bits & 0xffff).unwrap_or(0);
                let signed = i16::from_ne_bytes(low.to_ne_bytes());
                let unit = f32::from(signed) / f32::from(i16::MAX);
                let spike = if case_idx % 3 == 0 && i % 37 == 0 {
                    12.0
                } else {
                    1.0
                };
                unit * scale_exp * spike
            });
            rows.push(row);
        }

        for bits in [Bits::Three, Bits::Four] {
            let centroids = match bits {
                Bits::Three => &tables::THREE,
                Bits::Four => &tables::FOUR,
            };
            for scalar_only in [false, true] {
                for (idx, row) in rows.iter().enumerate() {
                    let (mut actual_codes, norm_scale) =
                        initial_codes_and_scale(row, bits, centroids, scalar_only);
                    let mut ref_codes = actual_codes.clone();

                    let actual_scale = cooptimize(
                        row,
                        &mut actual_codes,
                        bits,
                        centroids,
                        norm_scale,
                        scalar_only,
                    );
                    let ref_scale = cooptimize_reference(
                        row,
                        &mut ref_codes,
                        bits,
                        centroids,
                        norm_scale,
                        scalar_only,
                    );

                    assert_eq!(
                        actual_scale.to_bits(),
                        ref_scale.to_bits(),
                        "scale mismatch at row {idx}, bits={bits:?}, scalar_only={scalar_only}"
                    );
                    assert_eq!(
                        actual_codes, ref_codes,
                        "codes mismatch at row {idx}, bits={bits:?}, scalar_only={scalar_only}"
                    );
                }
            }
        }
    }
}
