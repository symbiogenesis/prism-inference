//! Scoped PQ2 activation layout for baseline NEON's packed consumption order.
//!
//! Only activation bytes are rearranged. Original `Q8_K` blocks remain available
//! to other formats and external executors; weights never expand or repack.

use bonsai_ternary::Q8KBlock;

use crate::{Result, invalid};

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[path = "packed_pq2_scoped.rs"]
mod scoped;

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
pub(super) use scoped::Consumer;

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
pub(super) use bonsai_neon_dot::Pq2Activation as Activation;

#[cfg(not(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
)))]
/// One original 128-weight block's exact scale and reordered activation bytes.
pub(super) struct Activation {
    pub(super) scale: f32,
    pub(super) values: [i8; 128],
}

/// Byte planes shared by every backend, with wide planes only for baseline NEON.
#[derive(Default)]
pub(super) struct Activations {
    blocks: Vec<Activation>,
    pub(super) widened: Vec<[i16; 128]>,
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    pub(super) dotprod: Option<bonsai_neon_dot::Pq2Dotprod>,
}

impl std::ops::Deref for Activations {
    type Target = [Activation];

    fn deref(&self) -> &Self::Target {
        &self.blocks
    }
}

impl Activations {
    pub(super) fn clear(&mut self) {
        self.blocks.clear();
        self.widened.clear();
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        {
            self.dotprod = None;
        }
    }

    #[cfg(test)]
    pub(super) const fn capacity(&self) -> usize {
        self.blocks.capacity()
    }
}

/// Prepare four digit planes for each consecutive 16-byte weight load.
#[cfg(test)]
pub(super) fn prepare(input: &[Q8KBlock], output: &mut Activations) -> Result<()> {
    prepare_detected::<false>(input, output)
}

impl super::MatvecScratch {
    /// Only the internal quantizers populate this private `Q8_K` owner. Their
    /// exact per-sixteen sums can replace a second reduction during rearranging.
    /// Public arbitrary `Q8_K` inputs never enter this method.
    pub(super) fn prepare_pq2_consumption(&mut self) -> Result<()> {
        prepare_detected::<true>(&self.q8k, &mut self.pq2_consumption)
    }

    /// Quantizes finite `F32` activations directly into PQ2 consumption planes
    /// in a single pass without materializing intermediate `Q8KBlock` storage.
    #[cfg(any(
        test,
        all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        )
    ))]
    pub(super) fn prepare_pq2_from_f32(&mut self, input: &[f32]) -> Result<()> {
        prepare_from_f32(input, &mut self.pq2_consumption, self.pinned_accumulation)
    }
}

/// Quantizes `input` (`256`-multiple width) directly into packed PQ2 `Activations`
/// without allocating or reading back `Q8KBlock` buffers.
#[cfg(any(
    test,
    all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )
))]
#[expect(
    clippy::too_many_lines,
    reason = "Single-pass F32-to-PQ2 activation quantization preserves per-group rounding, extrema, and fallback."
)]
pub(super) fn prepare_from_f32(
    input: &[f32],
    output: &mut Activations,
    pinned: bool,
) -> Result<()> {
    output.clear();
    if !input.len().is_multiple_of(256) {
        return Err(invalid(
            "Q8_K activations require a multiple of 256 columns",
        ));
    }
    if !super::is_finite_slice(input) {
        return Err(invalid(
            "matvec requires a matching finite activation vector",
        ));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    let dotprod = bonsai_neon_dot::Pq2Dotprod::detect();
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    let widened = dotprod.is_none();
    #[cfg(not(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )))]
    let widened = false;

    let result = (|| {
        let count = (input.len() / 256)
            .checked_mul(2)
            .ok_or_else(|| invalid("packed activation extent overflow"))?;
        output.blocks.try_reserve_exact(count)?;
        if widened {
            output.widened.try_reserve_exact(count)?;
        }
        for chunk in input.as_chunks::<256>().0 {
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc",
                target_feature = "neon"
            ))]
            {
                let pair = bonsai_neon_dot::quantize_pq2_activation_pair(chunk, pinned)
                    .ok_or_else(|| invalid("Q8_K activation quantization overflow"))?;
                if widened {
                    for block in &pair {
                        output.widened.push(block.values.map(i16::from));
                    }
                }
                output.blocks.extend(pair);
            }
            #[cfg(not(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc",
                target_feature = "neon"
            )))]
            {
                let _ = widened;
                let mut maximum = 0.0_f32;
                for &value in chunk {
                    if value.abs() > maximum.abs() {
                        maximum = value;
                    }
                }
                if maximum == 0.0 {
                    output.blocks.push(Activation {
                        scale: 0.0,
                        values: [0; 128],
                    });
                    output.blocks.push(Activation {
                        scale: 0.0,
                        values: [0; 128],
                    });
                    continue;
                }
                let inverse_scale = -127.0 / maximum;
                if !inverse_scale.is_finite() {
                    return Err(invalid("Q8_K activation scale overflow"));
                }
                let scale = 1.0 / inverse_scale;
                for half_chunk in chunk.as_chunks::<128>().0 {
                    let mut values = [0_i8; 128];
                    for (src_idx, &value) in half_chunk.iter().enumerate() {
                        let code = if pinned {
                            super::pinned_q8k_integer(value, inverse_scale)?
                        } else {
                            super::quantized((value * inverse_scale).round_ties_even().min(127.0))?
                        };
                        let dst_idx = (src_idx & 64) | ((src_idx & 3) << 4) | ((src_idx >> 2) & 15);
                        values[dst_idx] = code;
                    }
                    output.blocks.push(Activation { scale, values });
                }
            }
        }
        Ok(())
    })();
    if result.is_err() {
        output.clear();
        return result;
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    {
        output.dotprod = dotprod;
    }
    Ok(())
}

fn prepare_detected<const QUANTIZED: bool>(
    input: &[Q8KBlock],
    output: &mut Activations,
) -> Result<()> {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    let dotprod = bonsai_neon_dot::Pq2Dotprod::detect();
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    let widened = dotprod.is_none();
    #[cfg(not(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )))]
    let widened = false;
    prepare_with_source_sums::<QUANTIZED>(input, output, widened)?;
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    {
        output.dotprod = dotprod;
    }
    Ok(())
}

#[cfg(test)]
fn prepare_with_layout(input: &[Q8KBlock], output: &mut Activations, widened: bool) -> Result<()> {
    prepare_with_source_sums::<false>(input, output, widened)
}

fn prepare_with_source_sums<const QUANTIZED: bool>(
    input: &[Q8KBlock],
    output: &mut Activations,
    widened: bool,
) -> Result<()> {
    output.clear();
    let result = (|| {
        let count = input
            .len()
            .checked_mul(2)
            .ok_or_else(|| invalid("packed activation extent overflow"))?;
        output.blocks.try_reserve_exact(count)?;
        if widened {
            output.widened.try_reserve_exact(count)?;
        }
        for block in input {
            let scale = super::finite(block.scale)?;
            for (half, source) in block.values.as_chunks::<128>().0.iter().enumerate() {
                #[cfg(all(
                    feature = "experimental-neon",
                    target_arch = "aarch64",
                    target_os = "windows",
                    target_env = "msvc",
                    target_feature = "neon"
                ))]
                {
                    let wide = if widened {
                        output.widened.push([0; 128]);
                        output.widened.last_mut()
                    } else {
                        None
                    };
                    let known_sum = QUANTIZED.then(|| {
                        block.sums[half * 8..half * 8 + 8]
                            .iter()
                            .map(|&sum| i32::from(sum))
                            .sum()
                    });
                    let (values, sum) =
                        super::neon::prepare_pq2_activations(source, wide, known_sum);
                    output.blocks.push(Activation { scale, values, sum });
                }
                #[cfg(not(all(
                    feature = "experimental-neon",
                    target_arch = "aarch64",
                    target_os = "windows",
                    target_env = "msvc",
                    target_feature = "neon"
                )))]
                {
                    let _ = (QUANTIZED, half);
                    let values = std::array::from_fn(|index| {
                        source[(index / 64) * 64 + (index % 16) * 4 + (index / 16) % 4]
                    });
                    if widened {
                        output.widened.push(values.map(i16::from));
                    }
                    output.blocks.push(Activation { scale, values });
                }
            }
        }
        Ok(())
    })();
    if result.is_err() {
        output.clear();
    }
    result
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[expect(
    clippy::suboptimal_flops,
    reason = "Preserve original per-128 scalar multiply/add or pinned FMA rounding."
)]
pub(super) fn dot_row<const FUSED: bool>(bytes: &[u8], input: &Activations) -> Result<f32> {
    if input.is_empty() || bytes.len() / 34 != input.len() || !bytes.len().is_multiple_of(34) {
        return Err(invalid("incompatible packed consumption activation extent"));
    }
    if let Some(dotprod) = input.dotprod {
        return dotprod
            .dot_scaled_rows::<1, FUSED>([bytes], input)
            .ok_or_else(|| invalid("nonfinite tensor or activation value"))
            .map(|output| output[0]);
    }
    let mut output = 0.0;
    for (index, (block, activation)) in bytes
        .as_chunks::<34>()
        .0
        .iter()
        .zip(input.iter())
        .enumerate()
    {
        let d = super::scale(block)? * activation.scale;
        let sum = super::integer_float(super::neon::dot_consumption_order_prewidened(
            block[2..].try_into()?,
            &activation.values,
            input.widened.get(index),
            activation.sum,
            input.dotprod,
        ));
        output = if FUSED {
            d.mul_add(sum, output)
        } else {
            output + d * sum
        };
    }
    super::finite(output)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[expect(
    clippy::suboptimal_flops,
    reason = "Preserve original per-128 scalar multiply/add or pinned FMA rounding."
)]
pub(super) fn dot_four_rows<const FUSED: bool>(
    rows: [&[u8]; 4],
    input: &Activations,
) -> Result<[f32; 4]> {
    if input.is_empty()
        || rows
            .iter()
            .any(|bytes| bytes.len() / 34 != input.len() || !bytes.len().is_multiple_of(34))
    {
        return Err(invalid("incompatible packed consumption activation extent"));
    }
    if let Some(dotprod) = input.dotprod {
        return dotprod
            .dot_scaled_rows::<4, FUSED>(rows, input)
            .ok_or_else(|| invalid("nonfinite tensor or activation value"));
    }
    if let Some(result) = super::neon::dot_four_rows_consumption::<FUSED>(rows, input) {
        return result;
    }
    let mut outputs = [0.0_f32; 4];
    let c0 = rows[0].as_chunks::<34>().0;
    let c1 = rows[1].as_chunks::<34>().0;
    let c2 = rows[2].as_chunks::<34>().0;
    let c3 = rows[3].as_chunks::<34>().0;
    for ((((b0, b1), b2), b3), activation) in c0.iter().zip(c1).zip(c2).zip(c3).zip(input.iter()) {
        let act_scale = activation.scale;
        let ds = [
            super::scale(b0)? * act_scale,
            super::scale(b1)? * act_scale,
            super::scale(b2)? * act_scale,
            super::scale(b3)? * act_scale,
        ];
        let sums = super::neon::dot_consumption_order_four(
            [
                b0[2..].try_into()?,
                b1[2..].try_into()?,
                b2[2..].try_into()?,
                b3[2..].try_into()?,
            ],
            &activation.values,
        );
        for lane in 0..4 {
            let sum = super::integer_float(sums[lane]);
            outputs[lane] = if FUSED {
                ds[lane].mul_add(sum, outputs[lane])
            } else {
                outputs[lane] + ds[lane] * sum
            };
        }
    }
    Ok([
        super::finite(outputs[0])?,
        super::finite(outputs[1])?,
        super::finite(outputs[2])?,
        super::finite(outputs[3])?,
    ])
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
pub(super) fn dot_eight_rows<const FUSED: bool>(
    rows: [&[u8]; 8],
    input: &Activations,
) -> Result<[f32; 8]> {
    if input.is_empty()
        || rows
            .iter()
            .any(|bytes| bytes.len() / 34 != input.len() || !bytes.len().is_multiple_of(34))
    {
        return Err(invalid("incompatible packed consumption activation extent"));
    }
    if let Some(dotprod) = input.dotprod {
        return dotprod
            .dot_scaled_rows::<8, FUSED>(rows, input)
            .ok_or_else(|| invalid("nonfinite tensor or activation value"));
    }
    if let Some(result) = super::neon::dot_eight_rows_consumption::<FUSED>(rows, input) {
        return result;
    }
    let lo = dot_four_rows::<FUSED>([rows[0], rows[1], rows[2], rows[3]], input)?;
    let hi = dot_four_rows::<FUSED>([rows[4], rows[5], rows[6], rows[7]], input)?;
    Ok([lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]])
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
pub(super) fn dot_sixteen_rows<const FUSED: bool>(
    rows: [&[u8]; 16],
    input: &Activations,
) -> Result<[f32; 16]> {
    if input.is_empty()
        || rows
            .iter()
            .any(|bytes| bytes.len() / 34 != input.len() || !bytes.len().is_multiple_of(34))
    {
        return Err(invalid("incompatible packed consumption activation extent"));
    }
    if let Some(dotprod) = input.dotprod {
        return dotprod
            .dot_scaled_rows::<16, FUSED>(rows, input)
            .ok_or_else(|| invalid("nonfinite tensor or activation value"));
    }
    let lo = dot_eight_rows::<FUSED>(
        [
            rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[6], rows[7],
        ],
        input,
    )?;
    let hi = dot_eight_rows::<FUSED>(
        [
            rows[8], rows[9], rows[10], rows[11], rows[12], rows[13], rows[14], rows[15],
        ],
        input,
    )?;
    Ok([
        lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], hi[0], hi[1], hi[2], hi[3], hi[4],
        hi[5], hi[6], hi[7],
    ])
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bonsai_ternary::Q8KBlock;

    use super::prepare;
    #[cfg(feature = "parallel-rows")]
    use crate::kernels::RowParallelism;
    use crate::{
        Result,
        kernels::{MatvecBackend, MatvecScratch, matvec_into},
        model::Tensor,
    };

    #[test]
    fn x1_pq2_compact_preparation_preserves_baseline_planes_and_clears_both_layouts() -> Result<()>
    {
        let mut input = [Q8KBlock {
            scale: f32::from_bits(0x3eaa_aaab),
            sums: [123; 16],
            values: std::array::from_fn(|index| i8::from_ne_bytes([index.to_le_bytes()[0]])),
        }];
        let mut compact = super::Activations::default();
        let mut baseline = super::Activations::default();
        super::prepare_with_layout(&input, &mut compact, false)?;
        super::prepare_with_layout(&input, &mut baseline, true)?;
        assert_eq!(compact.len(), 2);
        assert_eq!(compact.widened.capacity(), 0);
        assert_eq!(baseline.widened.len(), 2);
        for (index, (actual, wide)) in compact.iter().zip(&baseline.widened).enumerate() {
            assert_eq!(actual.scale.to_bits(), baseline[index].scale.to_bits());
            assert_eq!(actual.values, baseline[index].values);
            for lane in 0..128 {
                let source = index * 128 + (lane / 64) * 64 + (lane % 16) * 4 + (lane / 16) % 4;
                assert_eq!(actual.values[lane], input[0].values[source]);
                assert_eq!(wide[lane], i16::from(input[0].values[source]));
            }
        }
        // Native compact blocks have scale + bytes + exact integer correction,
        // independent of whether this host can execute the optional ISA.
        assert!(size_of::<super::Activation>() <= 136);
        input[0].scale = f32::NAN;
        assert!(super::prepare_with_layout(&input, &mut baseline, true).is_err());
        assert!(baseline.is_empty());
        assert_eq!(baseline.widened.len(), 0);
        assert!(super::prepare_with_layout(&input, &mut compact, false).is_err());
        assert!(compact.is_empty());
        assert_eq!(compact.widened.len(), 0);
        Ok(())
    }

    #[test]
    fn fused_pq2_activation_quantize_matches_q8k_plus_pack_zero_ulp() -> Result<()> {
        for columns in [256, 512, 1024] {
            let tensor = weights(columns, 8);
            for pinned in [false, true] {
                let mut q8k_scratch = if pinned {
                    MatvecScratch::with_pinned_backend(MatvecBackend::ExperimentalNeon)
                } else {
                    MatvecScratch::with_backend(MatvecBackend::ExperimentalNeon)
                };
                let mut fused_scratch = if pinned {
                    MatvecScratch::with_pinned_backend(MatvecBackend::ExperimentalNeon)
                } else {
                    MatvecScratch::with_backend(MatvecBackend::ExperimentalNeon)
                };
                let mut scalar_scratch = if pinned {
                    MatvecScratch::with_pinned_backend(MatvecBackend::Scalar)
                } else {
                    MatvecScratch::with_backend(MatvecBackend::Scalar)
                };
                for offset in [0, 1, 3, 7] {
                    let input: Vec<f32> = (0..columns)
                        .map(|lane| {
                            if offset == 7 {
                                -0.0
                            } else {
                                [
                                    0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 127.0, -128.0, 63.5, -3.25,
                                    0.125,
                                ][(lane + offset) % 11]
                            }
                        })
                        .collect();
                    q8k_scratch.prepare_input(&tensor, &input)?;
                    q8k_scratch.prepare_pq2_consumption()?;
                    fused_scratch.prepare_pq2_from_f32(&input)?;

                    assert_eq!(
                        fused_scratch.pq2_consumption.len(),
                        q8k_scratch.pq2_consumption.len()
                    );
                    assert_eq!(
                        fused_scratch.pq2_consumption.widened,
                        q8k_scratch.pq2_consumption.widened
                    );
                    for (actual, expected) in fused_scratch
                        .pq2_consumption
                        .iter()
                        .zip(q8k_scratch.pq2_consumption.iter())
                    {
                        assert_eq!(actual.scale.to_bits(), expected.scale.to_bits());
                        assert_eq!(actual.values, expected.values);
                        #[cfg(all(
                            feature = "experimental-neon",
                            target_arch = "aarch64",
                            target_os = "windows",
                            target_env = "msvc",
                            target_feature = "neon"
                        ))]
                        assert_eq!(actual.sum, expected.sum);
                    }

                    let mut expected_rows = Vec::new();
                    matvec_into(&tensor, &input, &mut expected_rows, &mut scalar_scratch)?;
                    #[cfg(all(
                        feature = "experimental-neon",
                        target_arch = "aarch64",
                        target_os = "windows",
                        target_env = "msvc",
                        target_feature = "neon"
                    ))]
                    {
                        let consumer = super::Consumer::new(&fused_scratch.pq2_consumption)?;
                        let row_bytes = (columns / 128) * 34;
                        let rows: [&[u8]; 8] = std::array::from_fn(|r| {
                            &tensor.data[r * row_bytes..(r + 1) * row_bytes]
                        });
                        let actual_rows = if pinned {
                            consumer.dot_eight_rows::<true>(rows)?
                        } else {
                            consumer.dot_eight_rows::<false>(rows)?
                        };
                        assert_eq!(
                            actual_rows.map(f32::to_bits).as_slice(),
                            expected_rows
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>()
                                .as_slice()
                        );
                    }
                }

                let mut bad_input = vec![1.0_f32; columns];
                bad_input[columns - 1] = f32::NAN;
                assert!(fused_scratch.prepare_pq2_from_f32(&bad_input).is_err());
                assert!(fused_scratch.pq2_consumption.is_empty());
                assert!(fused_scratch.prepare_pq2_from_f32(&[1.0_f32; 128]).is_err());
            }
        }
        Ok(())
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Single parity test checks decode, siblings, prefill tiles, reuse invalidation, and errors."
    )]
    fn pq2_single_pass_decode_siblings_and_prefill_skip_q8k_with_bit_exact_parity() -> Result<()> {
        for columns in [256, 512] {
            let input: Vec<f32> = (0..columns)
                .map(|lane| {
                    [
                        0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 127.0, -128.0, 63.5, -3.25, 0.125,
                    ][lane % 11]
                })
                .collect();
            let first = weights(columns, 13);
            let second = weights(columns, 5);
            for pinned in [false, true] {
                let mut scalar_scratch = if pinned {
                    MatvecScratch::with_pinned_backend(MatvecBackend::Scalar)
                } else {
                    MatvecScratch::with_backend(MatvecBackend::Scalar)
                };
                let mut expected_first = Vec::new();
                let mut expected_second = Vec::new();
                matvec_into(&first, &input, &mut expected_first, &mut scalar_scratch)?;
                matvec_into(&second, &input, &mut expected_second, &mut scalar_scratch)?;
                let exp_first_bits: Vec<u32> =
                    expected_first.iter().copied().map(f32::to_bits).collect();
                let exp_second_bits: Vec<u32> =
                    expected_second.iter().copied().map(f32::to_bits).collect();

                // 1) Decode fast path skips Q8KBlock materialization completely.
                let mut decode_scratch = if pinned {
                    MatvecScratch::with_pinned_backend(MatvecBackend::ExperimentalNeon)
                } else {
                    MatvecScratch::with_backend(MatvecBackend::ExperimentalNeon)
                };
                let mut decode_out = Vec::new();
                matvec_into(&first, &input, &mut decode_out, &mut decode_scratch)?;
                assert_eq!(decode_scratch.q8k.len(), 0);
                assert_eq!(decode_scratch.q8k.capacity(), 0);
                assert_eq!(decode_scratch.pq2_consumption.len(), columns / 128);
                assert_eq!(
                    decode_out
                        .iter()
                        .copied()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>(),
                    exp_first_bits
                );
                assert_eq!(decode_scratch.statistics().matrix_successes, 1);
                assert_eq!(decode_scratch.statistics().preparations, 1);
                assert!(decode_scratch.diagnostics().succeeded);

                // Error parity on NaN, +Inf, -Inf, subnormal scale overflow, and bad length.
                for bad_value in [
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::MIN_POSITIVE,
                ] {
                    let mut bad_input = vec![0.0_f32; columns];
                    bad_input[columns - 1] = bad_value;
                    let mut err_out = vec![1.0_f32; 4];
                    assert!(
                        matvec_into(&first, &bad_input, &mut err_out, &mut decode_scratch).is_err()
                    );
                    assert_eq!(err_out.len(), 0);
                    assert!(decode_scratch.pq2_consumption.is_empty());
                    assert_eq!(decode_scratch.q8k.len(), 0);
                }
                let mut bad_out = vec![1.0_f32; 4];
                assert!(
                    matvec_into(
                        &first,
                        &input[..columns - 1],
                        &mut bad_out,
                        &mut decode_scratch
                    )
                    .is_err()
                );
                assert_eq!(bad_out.len(), 0);

                // 2) Sibling group calls prepare_pq2_from_f32 directly and matches bit-for-bit.
                let mut sib_scratch = if pinned {
                    MatvecScratch::with_pinned_backend(MatvecBackend::ExperimentalNeon)
                } else {
                    MatvecScratch::with_backend(MatvecBackend::ExperimentalNeon)
                };
                let mut out_a = Vec::new();
                let mut out_b = Vec::new();
                {
                    let mut prepared = sib_scratch.prepare(&first, &input)?;
                    prepared.matvec_pq2_siblings_into(
                        &[&first, &second],
                        &mut [&mut out_a, &mut out_b],
                    )?;
                }
                assert_eq!(
                    out_a.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                    exp_first_bits
                );
                assert_eq!(
                    out_b.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                    exp_second_bits
                );

                // 3) Prefill tile skips Q8KBlock materialization including odd tail rows (13, 5).
                let inputs = vec![input.clone(); 5];
                let mut tile = crate::kernels::prefill::ProjectionTile::with_backend(
                    MatvecBackend::ExperimentalNeon,
                );
                let mut tile_a = vec![Vec::new(); inputs.len()];
                let mut tile_b = vec![Vec::new(); inputs.len()];
                tile.project_siblings_with_previous(
                    None,
                    &[&first, &second],
                    &inputs,
                    &mut [&mut tile_a, &mut tile_b],
                    pinned,
                    &|| Ok(()),
                )?;
                if bonsai_neon_dot::Pq2Dotprod::detect().is_some() {
                    assert!(tile.preparations_q8k_empty(inputs.len()));
                }
                for out in &tile_a {
                    assert_eq!(
                        out.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                        exp_first_bits
                    );
                }
                for out in &tile_b {
                    assert_eq!(
                        out.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                        exp_second_bits
                    );
                }

                // 4) Switching from a pq2_only batch to Q4_K (same Q8K contract) must re-prepare q8k.
                let q4k_row_bytes = (columns / 256) * 144;
                let mut q4k_data = vec![0_u8; q4k_row_bytes * 4];
                for row in q4k_data.chunks_exact_mut(q4k_row_bytes) {
                    row[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
                }
                let q4k = Tensor {
                    name: "q4k-after-pq2".to_owned(),
                    dimensions: vec![columns, 4],
                    kind: 12,
                    data: Arc::<[u8]>::from(q4k_data).into(),
                };
                let mut q4k_out = vec![Vec::new(); inputs.len()];
                tile.project_with_previous(
                    Some(&first),
                    &q4k,
                    &inputs,
                    &mut q4k_out,
                    pinned,
                    &|| Ok(()),
                )?;
                let mut expected_q4k = Vec::new();
                matvec_into(&q4k, &input, &mut expected_q4k, &mut scalar_scratch)?;
                let exp_q4k_bits: Vec<u32> =
                    expected_q4k.iter().copied().map(f32::to_bits).collect();
                for out in &q4k_out {
                    assert_eq!(
                        out.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                        exp_q4k_bits
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn packed_consumption_preparation_preserves_each_lane_scale_and_source() -> Result<()> {
        let input = [Q8KBlock {
            scale: f32::from_bits(0x3eaa_aaab),
            sums: [123; 16],
            values: std::array::from_fn(|index| i8::from_ne_bytes([index.to_le_bytes()[0]])),
        }];
        let original = input[0].values;
        let mut output = super::Activations::default();
        prepare(&input, &mut output)?;
        assert_eq!(output.len(), 2);
        for (half, activation) in output.iter().enumerate() {
            assert_eq!(activation.scale.to_bits(), input[0].scale.to_bits());
            for load in 0..2 {
                for byte in 0..16 {
                    for digit in 0..4 {
                        assert_eq!(
                            activation.values[load * 64 + digit * 16 + byte],
                            original[half * 128 + load * 64 + byte * 4 + digit]
                        );
                    }
                }
            }
        }
        assert_eq!(input[0].values, original);
        assert_eq!(input[0].sums, [123; 16]);
        Ok(())
    }

    #[test]
    fn packed_consumption_preparation_replaces_previous_data_and_clears_failures() -> Result<()> {
        let mut input = [Q8KBlock {
            scale: -0.0,
            sums: [0; 16],
            values: [-128; 256],
        }];
        let mut output = super::Activations::default();
        prepare(&input, &mut output)?;
        assert_eq!(output[0].scale.to_bits(), (-0.0_f32).to_bits());
        let capacity = output.capacity();
        input[0].values.fill(127);
        input[0].scale = 0.5;
        prepare(&input, &mut output)?;
        assert_eq!(output.len(), 2);
        assert!(output.iter().all(|block| block.values == [127; 128]));
        assert_eq!(output.capacity(), capacity);
        input[0].scale = f32::INFINITY;
        assert!(prepare(&input, &mut output).is_err());
        assert!(output.is_empty());
        assert_eq!(output.capacity(), capacity);
        prepare(&[], &mut output)?;
        assert!(output.is_empty());
        Ok(())
    }

    fn weights(columns: usize, rows: usize) -> Tensor {
        let blocks = columns / 128;
        let mut data = Vec::new();
        for index in 0..blocks * rows {
            let scale = [0x0000_u16, 0x8000, 0x3555, 0x3c01, 0xb787][index % 5];
            data.extend_from_slice(&scale.to_le_bytes());
            data.extend((0..32_usize).map(|byte| {
                (byte + index).to_le_bytes()[0]
                    .wrapping_mul(197)
                    .wrapping_add(13)
            }));
        }
        Tensor {
            name: "packed-consumption-control".to_owned(),
            dimensions: vec![columns, rows],
            kind: super::super::PQ2,
            data: Arc::<[u8]>::from(data).into(),
        }
    }

    #[test]
    fn x1_pq2_sums_quantizer_reuse_matches_byte_reduction_for_both_layouts() -> Result<()> {
        for columns in [256, 512, 5120] {
            let tensor = weights(columns, 8);
            for pinned in [false, true] {
                let mut scratch = if pinned {
                    MatvecScratch::with_pinned_backend(MatvecBackend::ExperimentalNeon)
                } else {
                    MatvecScratch::with_backend(MatvecBackend::ExperimentalNeon)
                };
                for offset in [0, 1, 7] {
                    let input: Vec<_> = (0..columns)
                        .map(|lane| {
                            if offset == 7 {
                                -0.0
                            } else {
                                [0.0, -0.0, 127.0, -128.0, 63.5, -3.25, 0.125][(lane + offset) % 7]
                            }
                        })
                        .collect();
                    scratch.prepare_input(&tensor, &input)?;
                    let original = scratch.q8k.clone();
                    scratch.prepare_pq2_consumption()?;
                    for widened in [false, true] {
                        let mut actual = super::Activations::default();
                        let mut expected = super::Activations::default();
                        super::prepare_with_source_sums::<true>(
                            &scratch.q8k,
                            &mut actual,
                            widened,
                        )?;
                        super::prepare_with_layout(&scratch.q8k, &mut expected, widened)?;
                        assert_eq!(actual.widened, expected.widened);
                        assert_eq!(actual.len(), expected.len());
                        for (index, (actual, expected)) in
                            actual.iter().zip(expected.iter()).enumerate()
                        {
                            assert_eq!(actual.scale.to_bits(), expected.scale.to_bits());
                            assert_eq!(actual.values, expected.values);
                            assert_eq!(actual.values, scratch.pq2_consumption[index].values);
                            #[cfg(all(
                                feature = "experimental-neon",
                                target_arch = "aarch64",
                                target_os = "windows",
                                target_env = "msvc",
                                target_feature = "neon"
                            ))]
                            {
                                assert_eq!(actual.sum, expected.sum);
                                assert_eq!(actual.sum, scratch.pq2_consumption[index].sum);
                            }
                        }
                    }
                    assert_eq!(scratch.q8k, original);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn x1_pq2_sums_arbitrary_input_metadata_remains_ignored() -> Result<()> {
        let mut input = [Q8KBlock {
            scale: 0.125,
            values: std::array::from_fn(|index| i8::from_ne_bytes([index.to_le_bytes()[0]])),
            sums: [i16::MIN; 16],
        }];
        let mut output = super::Activations::default();
        prepare(&input, &mut output)?;
        let expected_values: Vec<_> = output.iter().map(|block| block.values).collect();
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        for (half, activation) in output.iter().enumerate() {
            let expected: i32 = input[0].values[half * 128..half * 128 + 128]
                .iter()
                .map(|&value| i32::from(value))
                .sum();
            assert_eq!(activation.sum, expected);
        }
        let mut weights = weights(256, 1);
        for block in crate::model::TensorBytes::make_mut(&mut weights.data)
            .as_chunks_mut::<34>()
            .0
        {
            block[..2].copy_from_slice(&0x3555_u16.to_le_bytes());
        }
        let expected = super::super::dot_pq2::<false>(&weights.data, &input)?;
        input[0].sums.fill(i16::MAX);
        prepare(&input, &mut output)?;
        assert_eq!(
            output.iter().map(|block| block.values).collect::<Vec<_>>(),
            expected_values
        );
        assert_eq!(
            super::super::dot_pq2::<false>(&weights.data, &input)?.to_bits(),
            expected.to_bits()
        );
        Ok(())
    }

    #[test]
    fn x1_pq2_compact_prefill_matches_independent_scalar_rows() -> Result<()> {
        let tensor = weights(512, 9);
        for count in [1, 8, 9, 16, 32] {
            let inputs: Vec<Vec<f32>> = (0..count)
                .map(|token| {
                    (0..512)
                        .map(|lane| [0.0, -0.0, 127.0, -128.0, 63.5, -3.25][(lane + token) % 6])
                        .collect()
                })
                .collect();
            for pinned in [false, true] {
                let mut tile = crate::kernels::prefill::ProjectionTile::with_backend(
                    MatvecBackend::ExperimentalNeon,
                );
                #[cfg(feature = "parallel-rows")]
                tile.set_row_parallelism(RowParallelism::new(4)?);
                let mut outputs = vec![Vec::new(); count];
                tile.project(&tensor, &inputs, &mut outputs, pinned, &|| Ok(()))?;
                let mut reference = if pinned {
                    MatvecScratch::with_pinned_backend(MatvecBackend::Scalar)
                } else {
                    MatvecScratch::with_backend(MatvecBackend::Scalar)
                };
                for (input, output) in inputs.iter().zip(outputs) {
                    let mut expected = Vec::new();
                    matvec_into(&tensor, input, &mut expected, &mut reference)?;
                    assert_eq!(
                        output.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                        expected.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn packed_consumption_dispatch_matches_scalar_and_reuses_only_the_current_scope() -> Result<()>
    {
        for columns in [256, 512, 5120] {
            let tensor = weights(columns, 7);
            let mut input: Vec<_> = (0..columns)
                .map(|index| [0.0, -0.0, 1.0, -1.0, 1.5, 127.0, -128.0][index % 7])
                .collect();
            for pinned in [false, true] {
                let make_scratch = |backend| {
                    if pinned {
                        MatvecScratch::with_pinned_backend(backend)
                    } else {
                        MatvecScratch::with_backend(backend)
                    }
                };
                let mut reference = make_scratch(MatvecBackend::Scalar);
                let mut actual = make_scratch(MatvecBackend::ExperimentalNeon);
                let (mut expected, mut output) = (Vec::new(), Vec::new());
                for preparations in 1..=2 {
                    matvec_into(&tensor, &input, &mut expected, &mut reference)?;
                    {
                        let mut prepared = actual.prepare(&tensor, &input)?;
                        prepared.matvec_into(&tensor, &mut output)?;
                        assert_eq!(
                            output
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>(),
                            expected
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>()
                        );
                        let storage = prepared.scratch.pq2_consumption.as_ptr();
                        let count = prepared.scratch.pq2_consumption.len();
                        assert_eq!(
                            count,
                            if matches!(
                                prepared.scratch.selected_backend(),
                                MatvecBackend::ExperimentalNeon
                            ) {
                                columns / 128
                            } else {
                                0
                            }
                        );
                        let original = prepared.scratch.q8k[0].values;
                        prepared.matvec_into(&tensor, &mut output)?;
                        assert_eq!(prepared.scratch.pq2_consumption.as_ptr(), storage);
                        assert_eq!(prepared.scratch.pq2_consumption.len(), count);
                        assert_eq!(prepared.scratch.q8k[0].values, original);
                        assert_eq!(prepared.scratch.preparation_count(), preparations);
                    }
                    // Mutate the same allocation after the guard ends: neither
                    // its address nor retained scratch can authorize reuse.
                    input.rotate_left(1);
                    input[0] = -63.5;
                    assert!(actual.prepare(&tensor, &[1.0]).is_err());
                    assert!(actual.pq2_consumption.is_empty());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn packed_consumption_failures_clear_output_and_leave_scalar_storage_unprepared() -> Result<()>
    {
        let tensor = weights(256, 3);
        let mut input = vec![1.0; 256];
        let mut scratch = MatvecScratch::with_backend(MatvecBackend::Scalar);
        let mut output = vec![99.0];
        matvec_into(&tensor, &input, &mut output, &mut scratch)?;
        assert!(scratch.pq2_consumption.is_empty());
        let mut bad = tensor.clone();
        let mut bytes = bad.data.to_vec();
        bytes[68..70].copy_from_slice(&0x7c00_u16.to_le_bytes());
        bad.data = Arc::<[u8]>::from(bytes).into();
        for backend in [MatvecBackend::Scalar, MatvecBackend::ExperimentalNeon] {
            scratch = MatvecScratch::with_backend(backend);
            assert!(matvec_into(&bad, &input, &mut output, &mut scratch).is_err());
            assert_eq!(output, [0.0_f32; 0]);
            assert!(!scratch.diagnostics().succeeded);
            matvec_into(&tensor, &input, &mut output, &mut scratch)?;
            assert_eq!(output.len(), 3);
            input[0] = f32::NAN;
            assert!(matvec_into(&tensor, &input, &mut output, &mut scratch).is_err());
            assert_eq!(output, [0.0_f32; 0]);
            assert!(scratch.pq2_consumption.is_empty());
            input[0] = 1.0;
        }
        Ok(())
    }

    #[cfg(feature = "parallel-rows")]
    #[test]
    fn packed_consumption_parallel_rows_match_scalar_for_partial_worker_tiles() -> Result<()> {
        for rows in [1, 3, 4, 5, 7, 8, 9, 17, 25] {
            let tensor = weights(512, rows);
            let input: Vec<_> = (0..512)
                .map(|index| [1.5, -127.0, 0.0, -0.0, 63.5][index % 5])
                .collect();
            let mut scalar = MatvecScratch::with_pinned_backend(MatvecBackend::Scalar);
            let mut parallel = MatvecScratch::with_pinned_backend(MatvecBackend::ExperimentalNeon);
            parallel.set_row_parallelism(RowParallelism::new(4)?);
            let (mut expected, mut actual) = (Vec::new(), Vec::new());
            matvec_into(&tensor, &input, &mut expected, &mut scalar)?;
            matvec_into(&tensor, &input, &mut actual, &mut parallel)?;
            assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                parallel.statistics().parallel_row_operations,
                u64::from(rows > 1)
            );
        }
        Ok(())
    }
}

#[cfg(all(
    test,
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
mod native_tests {
    use bonsai_ternary::Q8KBlock;

    use super::{dot_eight_rows, dot_four_rows, dot_row, prepare};
    use crate::Result;

    #[test]
    fn x1_scoped_pq2_consumer_retains_baseline_rounding_and_failure() -> Result<()> {
        let mut values = [3; 256];
        values[128..].fill(-13);
        let input = [Q8KBlock {
            scale: f32::from_bits(0x3da0_0001),
            values,
            sums: [0; 16],
        }];
        let mut detected = super::Activations::default();
        let mut baseline = super::Activations::default();
        prepare(&input, &mut detected)?;
        super::prepare_with_layout(&input, &mut baseline, true)?;
        let mut weights = [0xaa; 68];
        weights[..2].copy_from_slice(&0x3c01_u16.to_le_bytes());
        weights[34..36].copy_from_slice(&0x3787_u16.to_le_bytes());
        for activations in [&detected, &baseline] {
            let consumer = super::Consumer::new(activations)?;
            assert_eq!(consumer.dot_row::<true>(&weights)?.to_bits(), 0xc1f9_0b01);
            assert_eq!(
                consumer
                    .dot_four_rows::<false>([&weights; 4])?
                    .map(f32::to_bits),
                [0xc1f9_0b02; 4]
            );
            assert_eq!(
                consumer
                    .dot_eight_rows::<true>([&weights; 8])?
                    .map(f32::to_bits),
                [0xc1f9_0b01; 8]
            );
            assert!(
                consumer
                    .dot_eight_rows::<true>([&weights[..67]; 8])
                    .is_err()
            );
        }
        weights[34..36].copy_from_slice(&0x7c01_u16.to_le_bytes());
        let consumer = super::Consumer::new(&detected)?;
        assert!(consumer.dot_row::<true>(&weights).is_err());
        assert!(consumer.dot_four_rows::<false>([&weights; 4]).is_err());
        assert!(consumer.dot_eight_rows::<true>([&weights; 8]).is_err());
        Ok(())
    }

    #[test]
    fn x1_scoped_pq2_rejection_preserves_extent_precedence_and_numeric_diagnostics() -> Result<()> {
        let input = [Q8KBlock {
            scale: 0.125,
            values: [3; 256],
            sums: [0; 16],
        }];
        let mut detected = super::Activations::default();
        let mut baseline = super::Activations::default();
        prepare(&input, &mut detected)?;
        super::prepare_with_layout(&input, &mut baseline, true)?;
        let mut weights = [0xaa; 68];
        weights[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        // A numerical defect in the first row must not hide malformed extents
        // in a later row. The helper rejects complete geometry before work.
        weights[34..36].copy_from_slice(&0x7c01_u16.to_le_bytes());
        let oversized = [0_u8; 69];
        for activations in [&detected, &baseline] {
            let consumer = super::Consumer::new(activations)?;
            for malformed in [
                &weights[..0],
                &weights[..34],
                &weights[..67],
                oversized.as_slice(),
            ] {
                assert_eq!(
                    consumer
                        .dot_row::<true>(malformed)
                        .err()
                        .map(|error| error.to_string())
                        .as_deref(),
                    Some("incompatible packed consumption activation extent")
                );
                assert_eq!(
                    consumer
                        .dot_four_rows::<false>([&weights, &weights, &weights, malformed])
                        .err()
                        .map(|error| error.to_string())
                        .as_deref(),
                    Some("incompatible packed consumption activation extent")
                );
                let mut rows = [weights.as_slice(); 8];
                rows[7] = malformed;
                assert_eq!(
                    consumer
                        .dot_eight_rows::<true>(rows)
                        .err()
                        .map(|error| error.to_string())
                        .as_deref(),
                    Some("incompatible packed consumption activation extent")
                );
            }
            assert_eq!(
                consumer
                    .dot_eight_rows::<false>([&weights; 8])
                    .err()
                    .map(|error| error.to_string())
                    .as_deref(),
                Some("nonfinite tensor or activation value")
            );
        }
        Ok(())
    }

    #[test]
    fn x1_pq2_prepared_dispatch_matches_forced_baseline_and_clears_on_failure() -> Result<()> {
        let mut input = [Q8KBlock {
            scale: f32::from_bits(0x3eaa_aaab),
            values: std::array::from_fn(|index| i8::from_ne_bytes([index.to_le_bytes()[0]])),
            sums: [0; 16],
        }];
        let mut detected = super::Activations::default();
        let mut baseline = super::Activations::default();
        prepare(&input, &mut detected)?;
        super::prepare_with_layout(&input, &mut baseline, true)?;
        assert_eq!(detected.dotprod.is_some(), bonsai_neon_dot::has_dotprod());
        assert!(baseline.dotprod.is_none());
        let rows: [[u8; 68]; 8] = std::array::from_fn(|row| {
            let mut bytes = std::array::from_fn(|index: usize| {
                index.to_le_bytes()[0]
                    .wrapping_mul(73)
                    .wrapping_add(row.to_le_bytes()[0])
            });
            bytes[..2].copy_from_slice(&0x3555_u16.to_le_bytes());
            bytes[34..36].copy_from_slice(&0xb787_u16.to_le_bytes());
            bytes
        });
        let refs: [&[u8]; 8] = std::array::from_fn(|row| rows[row].as_slice());
        for (pinned, expected) in [
            (true, dot_eight_rows::<true>(refs, &baseline)?),
            (false, dot_eight_rows::<false>(refs, &baseline)?),
        ] {
            let actual = if pinned {
                dot_eight_rows::<true>(refs, &detected)?
            } else {
                dot_eight_rows::<false>(refs, &detected)?
            };
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            let (single, four) = if pinned {
                (
                    dot_row::<true>(refs[0], &detected)?,
                    dot_four_rows::<true>([refs[0], refs[1], refs[2], refs[3]], &detected)?,
                )
            } else {
                (
                    dot_row::<false>(refs[0], &detected)?,
                    dot_four_rows::<false>([refs[0], refs[1], refs[2], refs[3]], &detected)?,
                )
            };
            assert_eq!(single.to_bits(), expected[0].to_bits());
            assert_eq!(
                four.map(f32::to_bits),
                [expected[0], expected[1], expected[2], expected[3]].map(f32::to_bits)
            );
        }
        let mut malformed = rows;
        malformed[7][34..36].copy_from_slice(&0x7c01_u16.to_le_bytes());
        let refs: [&[u8]; 8] = std::array::from_fn(|row| malformed[row].as_slice());
        assert!(dot_eight_rows::<true>(refs, &detected).is_err());
        assert!(dot_eight_rows::<false>(refs, &detected).is_err());
        assert!(dot_row::<true>(refs[7], &detected).is_err());
        assert!(dot_four_rows::<true>([refs[4], refs[5], refs[6], refs[7]], &detected).is_err());
        detected.clear();
        assert!(detected.dotprod.is_none());
        prepare(&input, &mut detected)?;
        input[0].scale = f32::NAN;
        assert!(prepare(&input, &mut detected).is_err());
        assert!(detected.is_empty());
        assert!(detected.dotprod.is_none());
        Ok(())
    }

    #[test]
    fn x1_packed_consumption_preserves_independent_pinned_fma_rounding_control() -> Result<()> {
        // Frozen native arithmetic control from kernels' original PQ2 test.
        // Its pinned FMA differs by one bit from multiply-then-add.
        let mut weights = [0xaa; 68];
        weights[..2].copy_from_slice(&0x3c01_u16.to_le_bytes());
        weights[34..36].copy_from_slice(&0x3787_u16.to_le_bytes());
        let mut values = [3; 256];
        values[128..].fill(-13);
        let mut sums = [48; 16];
        sums[8..].fill(-208);
        let input = [Q8KBlock {
            scale: f32::from_bits(0x3da0_0001),
            values,
            sums,
        }];
        let mut prepared = super::Activations::default();
        prepare(&input, &mut prepared)?;
        assert_eq!(prepared.widened.is_empty(), bonsai_neon_dot::has_dotprod());
        if bonsai_neon_dot::has_dotprod() {
            assert_eq!(prepared.widened.capacity(), 0);
        }
        assert_eq!(dot_row::<true>(&weights, &prepared)?.to_bits(), 0xc1f9_0b01);
        assert_eq!(
            dot_row::<false>(&weights, &prepared)?.to_bits(),
            0xc1f9_0b02
        );
        assert_eq!(
            dot_four_rows::<true>([&weights; 4], &prepared)?.map(f32::to_bits),
            [0xc1f9_0b01; 4]
        );
        assert_eq!(
            dot_four_rows::<false>([&weights; 4], &prepared)?.map(f32::to_bits),
            [0xc1f9_0b02; 4]
        );
        assert_eq!(
            dot_eight_rows::<true>([&weights; 8], &prepared)?.map(f32::to_bits),
            [0xc1f9_0b01; 8]
        );
        assert_eq!(
            dot_eight_rows::<false>([&weights; 8], &prepared)?.map(f32::to_bits),
            [0xc1f9_0b02; 8]
        );
        assert!(dot_row::<true>(&weights[..34], &prepared).is_err());
        assert!(dot_row::<true>(&weights[..67], &prepared).is_err());
        assert!(dot_row::<true>(&[], &super::Activations::default()).is_err());
        assert!(dot_four_rows::<true>([&weights[..34]; 4], &prepared).is_err());
        assert!(dot_eight_rows::<true>([&weights[..34]; 8], &prepared).is_err());
        weights[..2].copy_from_slice(&0x7c00_u16.to_le_bytes());
        assert!(dot_row::<true>(&weights, &prepared).is_err());
        assert!(dot_four_rows::<true>([&weights; 4], &prepared).is_err());
        assert!(dot_eight_rows::<true>([&weights; 8], &prepared).is_err());
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Tests 16-row packed PQ2 kernel against row reference across fused/unfused and block counts."
    )]
    fn x1_packed_pq2_sixteen_rows_match_row_reference_across_geometries() -> Result<()> {
        let mut input = [
            Q8KBlock {
                scale: 0.0,
                values: [0_i8; 256],
                sums: [0_i16; 16],
            },
            Q8KBlock {
                scale: 0.0,
                values: [0_i8; 256],
                sums: [0_i16; 16],
            },
        ];
        for (block_idx, block) in input.iter_mut().enumerate() {
            block.scale = if block_idx == 0 { 0.0625 } else { -0.03125 };
            for (elem_idx, slot) in block.values.iter_mut().enumerate() {
                let raw = i8::try_from((block_idx * 37 + elem_idx * 19) % 199).unwrap_or(0);
                *slot = raw.wrapping_sub(99);
            }
            for (group_idx, group_sum) in block.sums.iter_mut().enumerate() {
                let start = group_idx * 16;
                *group_sum = block.values[start..start + 16]
                    .iter()
                    .map(|&v| i16::from(v))
                    .sum();
            }
        }
        let mut detected = super::Activations::default();
        let mut baseline = super::Activations::default();
        prepare(&input, &mut detected)?;
        super::prepare_with_layout(&input, &mut baseline, true)?;

        let scale_bits_pool: [u16; 16] = [
            0x3c00, 0xbc00, 0x3800, 0xb800, 0x3a00, 0xba00, 0x3400, 0xb400, 0x3e00, 0xbe00, 0x4000,
            0xc000, 0x0001, 0x8001, 0x8000, 0x0000,
        ];
        let mut rows_data = vec![[0_u8; 136]; 33];
        for (row_idx, row) in rows_data.iter_mut().enumerate() {
            for block_idx in 0..4 {
                let start = block_idx * 34;
                let le = scale_bits_pool[(row_idx + block_idx * 5) % 16].to_le_bytes();
                row[start] = le[0];
                row[start + 1] = le[1];
                for byte_idx in 0..32 {
                    row[start + 2 + byte_idx] =
                        u8::try_from((row_idx * 41 + block_idx * 23 + byte_idx * 17 + 9) % 256)
                            .unwrap_or(0);
                }
            }
        }

        let refs16: [&[u8]; 16] = std::array::from_fn(|r| rows_data[r].as_slice());
        let expected_fused: Vec<u32> = rows_data
            .iter()
            .map(|row| dot_row::<true>(row, &baseline).map(f32::to_bits))
            .collect::<Result<_>>()?;
        let expected_source: Vec<u32> = rows_data
            .iter()
            .map(|row| dot_row::<false>(row, &baseline).map(f32::to_bits))
            .collect::<Result<_>>()?;

        for activations in [&detected, &baseline] {
            let consumer = super::Consumer::new(activations)?;
            assert_eq!(
                consumer.dot_sixteen_rows::<true>(refs16)?.map(f32::to_bits),
                expected_fused[..16]
            );
            assert_eq!(
                consumer
                    .dot_sixteen_rows::<false>(refs16)?
                    .map(f32::to_bits),
                expected_source[..16]
            );
            assert_eq!(
                super::dot_sixteen_rows::<true>(refs16, activations)?.map(f32::to_bits),
                expected_fused[..16]
            );
            assert_eq!(
                super::dot_sixteen_rows::<false>(refs16, activations)?.map(f32::to_bits),
                expected_source[..16]
            );

            let mut bad_rows = refs16;
            bad_rows[15] = &rows_data[15][..135];
            assert_eq!(
                consumer
                    .dot_sixteen_rows::<true>(bad_rows)
                    .err()
                    .map(|err| err.to_string())
                    .as_deref(),
                Some("incompatible packed consumption activation extent")
            );

            // Each scale lane must participate in the nonfinite check,
            // including those in the second eight-row group.
            for lane in 0..16 {
                let mut bad_weight = rows_data[lane];
                bad_weight[102..104].copy_from_slice(&0xfc01_u16.to_le_bytes());
                let mut bad_rows = refs16;
                bad_rows[lane] = &bad_weight;
                assert!(consumer.dot_sixteen_rows::<true>(bad_rows).is_err());
                assert!(consumer.dot_sixteen_rows::<false>(bad_rows).is_err());
            }
        }

        let flat_data: Vec<u8> = rows_data
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();
        let pool = crate::kernels::RowParallelism::default();
        let consumer = super::Consumer::new(&detected)?;
        let mut errors = Vec::new();
        for row_count in 1..=33_usize {
            let slice = &flat_data[..row_count * 136];
            for pinned in [true, false] {
                let mut output = Vec::new();
                pool.fill_sixteen_rows(
                    slice,
                    136,
                    &mut output,
                    &mut errors,
                    |rows| {
                        if pinned {
                            consumer.dot_sixteen_rows::<true>(rows)
                        } else {
                            consumer.dot_sixteen_rows::<false>(rows)
                        }
                    },
                    |rows| {
                        if pinned {
                            consumer.dot_eight_rows::<true>(rows)
                        } else {
                            consumer.dot_eight_rows::<false>(rows)
                        }
                    },
                    |rows| {
                        if pinned {
                            consumer.dot_four_rows::<true>(rows)
                        } else {
                            consumer.dot_four_rows::<false>(rows)
                        }
                    },
                    |row| {
                        if pinned {
                            consumer.dot_row::<true>(row)
                        } else {
                            consumer.dot_row::<false>(row)
                        }
                    },
                )?;
                let actual_bits: Vec<u32> = output.into_iter().map(f32::to_bits).collect();
                let expected = if pinned {
                    &expected_fused[..row_count]
                } else {
                    &expected_source[..row_count]
                };
                assert_eq!(
                    actual_bits, expected,
                    "row_count={row_count} pinned={pinned}"
                );
            }
        }
        Ok(())
    }
}
