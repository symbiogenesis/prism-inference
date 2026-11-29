use std::sync::Arc;

use super::*;
use crate::kernels::{MatvecBackend, MatvecScratch, PTQ1, Q8_0, matvec_into};

fn tensor(columns: usize, rows: usize) -> Result<Tensor> {
    let mut data = Vec::new();
    for index in 0..columns / 128 * rows {
        // Include signed zero, unequal scales and arbitrary fourth symbols.
        data.extend_from_slice(
            &[0x0000_u16, 0x8000, 0x3555, 0xb800, 0x3c00][index % 5].to_le_bytes(),
        );
        for byte in 0..32 {
            data.push(u8::try_from((index * 19 + byte * 73 + 47) % 256)?);
        }
    }
    Ok(Tensor {
        name: "pq2-lut-control".into(),
        dimensions: vec![columns, rows],
        kind: PQ2,
        data: Arc::<[u8]>::from(data).into(),
    })
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn lut_projection_preserves_quantizers_accumulation_and_activation_scope() -> Result<()> {
    let workers = if cfg!(feature = "parallel-rows") {
        4
    } else {
        1
    };
    let mut executor = Pq2LutExecutor::new(5120, RowParallelism::new(workers)?)?;
    for columns in [128, 256, 384, 512, 5120] {
        for pinned in [false, true] {
            let tensor = tensor(columns, 9)?;
            let make_scratch = || {
                if pinned {
                    MatvecScratch::with_pinned_backend(MatvecBackend::Scalar)
                } else {
                    MatvecScratch::with_backend(MatvecBackend::Scalar)
                }
            };
            let mut reference = make_scratch();
            let mut actual = make_scratch();
            let mut input: Vec<_> = (0..columns)
                .map(|index| [0.0, -0.0, 1.5, -127.0, -128.0, 63.5, 17.25][index % 7])
                .collect();
            let (mut expected, mut output) = (Vec::new(), Vec::new());
            for _ in 0..2 {
                matvec_into(&tensor, &input, &mut expected, &mut reference)?;
                let before = executor.preparations;
                actual.prepare(&tensor, &input)?.matvec_with_executor(
                    &tensor,
                    &mut output,
                    &mut executor,
                )?;
                assert_eq!(bits(&output), bits(&expected));
                // Each table is built once for all nine rows, never per row.
                assert_eq!(executor.preparations - before, columns / 128);
                assert!(executor.tables.is_empty());
                assert!(executor.row_errors.is_empty());
                // Reuse the same input storage with different quantized codes.
                input.rotate_left(1);
            }
        }
    }
    Ok(())
}

#[test]
fn lut_projection_checks_extents_scales_limits_and_late_row_failure() -> Result<()> {
    assert!(Pq2LutExecutor::new(0, RowParallelism::new(1)?).is_err());
    assert!(Pq2LutExecutor::new(129, RowParallelism::new(1)?).is_err());
    let mut executor = Pq2LutExecutor::new(384, RowParallelism::new(1)?)?;
    assert!(!executor.supports(&tensor(512, 1)?));
    let mut activation = Q8KBlock {
        scale: -0.125,
        values: [-128; 256],
        sums: [0; 16],
    };
    let valid = tensor(256, 3)?;
    let mut output = vec![42.0];
    assert!(executor.project(&valid, &[], false, &mut output).is_err());
    assert_eq!(output, Vec::<f32>::new());
    activation.scale = f32::NAN;
    assert!(
        executor
            .project(&valid, std::slice::from_ref(&activation), true, &mut output)
            .is_err()
    );
    assert_eq!(output, Vec::<f32>::new());
    assert!(executor.tables.is_empty());
    activation.scale = -0.125;
    let mut invalid = valid.clone();
    let bytes = crate::model::TensorBytes::make_mut(&mut invalid.data);
    let row_bytes = 2 * 34;
    bytes[row_bytes * 2..row_bytes * 2 + 2].copy_from_slice(&0x7c00_u16.to_le_bytes());
    assert!(
        executor
            .project(
                &invalid,
                std::slice::from_ref(&activation),
                false,
                &mut output
            )
            .is_err()
    );
    assert_eq!(output, Vec::<f32>::new());
    assert!(executor.tables.is_empty());
    executor.project(
        &valid,
        std::slice::from_ref(&activation),
        false,
        &mut output,
    )?;
    let expected = valid
        .data
        .chunks_exact(row_bytes)
        .map(|row| super::super::dot_pq2::<false>(row, std::slice::from_ref(&activation)))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(bits(&output), bits(&expected));
    let odd = tensor(128, 1)?;
    let mut q8 = Vec::new();
    for scale in [0.0, -0.0, 0.125, -0.25] {
        q8.push(Q8Block {
            scale,
            sum: 0.0,
            values: [-128; 32],
        });
    }
    executor.project_q8(&odd, &q8, true, &mut output)?;
    assert_eq!(
        bits(&output),
        bits(&[super::super::dot_q8_groups(PQ2, &odd.data, &q8)?])
    );
    q8[3].scale = f32::INFINITY;
    assert!(executor.project_q8(&odd, &q8, false, &mut output).is_err());
    assert_eq!(output, Vec::<f32>::new());
    assert!(executor.tables.is_empty());
    Ok(())
}

#[test]
fn lut_tables_cover_every_pq2_symbol_and_integer_boundary() {
    for value in [-128, -127, 0, 1, 127] {
        let activations = [value; 128];
        let table = Tl1BlockLut::from_contiguous_activations(&activations);
        for byte in 0_u8..=255 {
            let packed = [byte; 32];
            let digit_sum: i32 = (0..4)
                .map(|digit| i32::from((byte >> (2 * digit)) & 3) - 1)
                .sum();
            let expected = digit_sum * i32::from(value) * 32;
            assert_eq!(table.dot(&packed), expected);
            assert_eq!(table.dot_groups(&packed), [expected / 4; 4]);
        }
    }
}

#[test]
fn lut_table_certification_computes_exact_tight_bounds_and_narrow_headroom() -> Result<()> {
    let min_act = [-128_i8; 128];
    let min_lut = Tl1BlockLut::from_contiguous_activations(&min_act);
    let min_range = min_lut.certify_bounds()?;
    assert_eq!(
        min_range,
        bonsai_ternary::CertifiedDotRange {
            min: -32_768,
            max: 16_384,
        }
    );
    let min_groups = min_lut.certify_group_bounds()?;
    assert_eq!(
        min_groups,
        [bonsai_ternary::CertifiedDotRange {
            min: -8_192,
            max: 4_096,
        }; 4]
    );

    let max_act = [127_i8; 128];
    let max_lut = Tl1BlockLut::from_contiguous_activations(&max_act);
    assert_eq!(
        max_lut.certify_bounds()?,
        bonsai_ternary::CertifiedDotRange {
            min: -16_256,
            max: 32_512,
        }
    );

    let zero_lut = Tl1BlockLut::from_contiguous_activations(&[0_i8; 128]);
    assert_eq!(
        zero_lut.certify_bounds()?,
        bonsai_ternary::CertifiedDotRange { min: 0, max: 0 }
    );

    let trimmed_lut = Tl1BlockLut::from_contiguous_activations(&[-127_i8; 128]);
    assert_eq!(
        trimmed_lut.certify_bounds()?,
        bonsai_ternary::CertifiedDotRange {
            min: -32_512,
            max: 16_256,
        }
    );
    Ok(())
}

fn make_pq2_ceiling_block(scale_bits: u16, code_byte: u8) -> [u8; 34] {
    let mut block = [code_byte; 34];
    block[..2].copy_from_slice(&scale_bits.to_le_bytes());
    block
}

fn make_q8k_ceiling_block(scale: f32, val: i8) -> Q8KBlock {
    let values = [val; 256];
    let mut sums = [0_i16; 16];
    for (sum, chunk) in sums.iter_mut().zip(values.as_chunks::<16>().0) {
        *sum = chunk.iter().map(|&v| i16::from(v)).sum();
    }
    Q8KBlock {
        scale,
        values,
        sums,
    }
}

fn assert_zero_ulp_slices(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}: element {idx} diverged: {a} (0x{:08x}) vs {e} (0x{:08x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Exercises PQ2_0, Q8_0, and PTQ1_0 exact integer and +-2^24 FP32 accumulator ceilings across Scalar, Auto, and LUT backends."
)]
fn adversarial_accumulator_ceiling_parity_across_backends() -> Result<()> {
    // 1. PQ2_0 x Q8_K integer ceilings (-32_768, +32_512, +16_384) and +-2^24 / (2^24 - 1) FP32 ceilings.
    // Row 0: -2^24 = -16_777_216.0 (4 blocks * 128.0 * (-32_768) + 2 zero blocks)
    // Row 1: +2^24 = +16_777_216.0 (4 blocks * (-128.0) * (-32_768) + 2 zero blocks)
    // Row 2: 2^24 - 1 = +16_777_215.0 (blocks 0..2 at -128.0 * (-32_768), block 3 at -128.0 * (-32_513),
    //        block 4 at -1.0 * (-32_639), block 5 zero)
    // Row 3: exact single-block -32_768.0 (block 0 at 1.0 * (-32_768), remaining blocks zero)
    // Row 4: exact single-block +16_384.0 (block 0 all -1 at 1.0 * (+16_384), remaining blocks zero)
    let cols_pq2 = 768_usize; // 6 * 128-element blocks = 3 * 256 Q8_K blocks
    let mut pq2_data = Vec::with_capacity(5 * 6 * 34);
    // Row 0: -2^24
    for _ in 0..4 {
        pq2_data.extend_from_slice(&make_pq2_ceiling_block(0x5800, 0xFF)); // +128.0 * -32_768
    }
    for _ in 0..2 {
        pq2_data.extend_from_slice(&make_pq2_ceiling_block(0x3c00, 0x55)); // 0
    }
    // Row 1: +2^24
    for _ in 0..4 {
        pq2_data.extend_from_slice(&make_pq2_ceiling_block(0xd800, 0xFF)); // -128.0 * -32_768
    }
    for _ in 0..2 {
        pq2_data.extend_from_slice(&make_pq2_ceiling_block(0x3c00, 0x55));
    }
    // Row 2: 2^24 - 1 = 16_777_215
    //   blocks 0..2: -128.0 * (-32_768) = +12_582_912
    //   block 3:     -128.0 * (-32_512) = +4_161_536 (weight 0 = 0, weights 1..128 = +2)
    //   block 4:     -1.0   * (-32_512) = +32_512    (weight 0 = 0, weights 1..128 = +2)
    //   block 5:     -1.0   * (-255)    = +255       (weight 0 = +1 * -127, weight 1 = +1 * -128, rest 0)
    for _ in 0..3 {
        pq2_data.extend_from_slice(&make_pq2_ceiling_block(0xd800, 0xFF));
    }
    let mut blk3 = make_pq2_ceiling_block(0xd800, 0xFF);
    blk3[2] = (blk3[2] & !3) | 1; // weight 0 = 0 => -32_512
    pq2_data.extend_from_slice(&blk3);
    let mut blk4 = make_pq2_ceiling_block(0xbc00, 0xFF); // -1.0
    blk4[2] = (blk4[2] & !3) | 1; // weight 0 = 0 => -32_512
    pq2_data.extend_from_slice(&blk4);
    let mut blk5 = make_pq2_ceiling_block(0xbc00, 0x55); // -1.0, all 0
    blk5[2] = (blk5[2] & !0x0f) | 2 | (2 << 2); // weight 0 = +1, weight 1 = +1
    pq2_data.extend_from_slice(&blk5);
    // Row 3: -32_768
    pq2_data.extend_from_slice(&make_pq2_ceiling_block(0x3c00, 0xFF));
    for _ in 0..5 {
        pq2_data.extend_from_slice(&make_pq2_ceiling_block(0x3c00, 0x55));
    }
    // Row 4: +16_384
    pq2_data.extend_from_slice(&make_pq2_ceiling_block(0x3c00, 0x00));
    for _ in 0..5 {
        pq2_data.extend_from_slice(&make_pq2_ceiling_block(0x3c00, 0x55));
    }

    let pq2_tensor = Tensor {
        name: "adversarial.pq2.768x5".into(),
        dimensions: vec![cols_pq2, 5],
        kind: PQ2,
        data: Arc::<[u8]>::from(pq2_data).into(),
    };
    let mut q8k_acts = [
        make_q8k_ceiling_block(1.0, -128),
        make_q8k_ceiling_block(1.0, -128),
        make_q8k_ceiling_block(1.0, -128),
    ];
    q8k_acts[2].values[128] = -127; // blk5 element 0
    q8k_acts[2].sums[8] = -127 - 15 * 128;

    let expected_pq2 = [
        -16_777_216.0_f32,
        16_777_216.0_f32,
        16_777_215.0_f32,
        -32_768.0_f32,
        16_384.0_f32,
    ];
    let mut lut_exec = Pq2LutExecutor::new(cols_pq2, RowParallelism::new(1)?)?;
    for fused in [false, true] {
        let mut scalar_rows = Vec::with_capacity(5);
        for row_idx in 0..5 {
            let row = &pq2_tensor.data[row_idx * 6 * 34..(row_idx + 1) * 6 * 34];
            let dot = if fused {
                super::super::dot_pq2::<true>(row, &q8k_acts)?
            } else {
                super::super::dot_pq2::<false>(row, &q8k_acts)?
            };
            scalar_rows.push(dot);
        }
        assert_zero_ulp_slices(&scalar_rows, &expected_pq2, "pq2 scalar vs exact expected");

        let mut lut_out = Vec::new();
        lut_exec.project(&pq2_tensor, &q8k_acts, fused, &mut lut_out)?;
        assert_zero_ulp_slices(&lut_out, &expected_pq2, "pq2 lut vs exact expected");
    }

    // Exercise PQ2 +32_512 per-block ceiling with [+127; 256] directly via matvec_into (Scalar vs Auto).
    let pq2_pos_tensor = Tensor {
        name: "adversarial.pq2.512x8".into(),
        dimensions: vec![512, 8],
        kind: PQ2,
        data: Arc::<[u8]>::from(
            [make_pq2_ceiling_block(0x5c00, 0xFF); 8 * 4] // +256.0 * 32_512 * 4? Wait: 4 * 128 * 32_512 = 16_646_144
                .into_iter()
                .flatten()
                .collect::<Vec<u8>>(),
        )
        .into(),
    };
    let pos_f32 = vec![-127.0_f32; 512]; // q8k gives scale = -1.0, values = [+127; 256] -> dot = +32_512 * -1 = -32_512 per block
    for pinned in [false, true] {
        let mut s_ref = if pinned {
            MatvecScratch::with_pinned_backend(MatvecBackend::Scalar)
        } else {
            MatvecScratch::with_backend(MatvecBackend::Scalar)
        };
        let mut s_auto = if pinned {
            MatvecScratch::with_pinned_backend(MatvecBackend::Auto)
        } else {
            MatvecScratch::with_backend(MatvecBackend::Auto)
        };
        let mut out_ref = Vec::new();
        let mut out_auto = Vec::new();
        matvec_into(&pq2_pos_tensor, &pos_f32, &mut out_ref, &mut s_ref)?;
        matvec_into(&pq2_pos_tensor, &pos_f32, &mut out_auto, &mut s_auto)?;
        assert_zero_ulp_slices(
            &out_auto,
            &out_ref,
            &format!("pq2 matvec auto vs scalar pinned={pinned}"),
        );
        assert_zero_ulp_slices(
            &out_ref,
            &[-33_292_288.0_f32; 8],
            "pq2 pos ceiling 4 * 256 * -32512",
        );
    }

    // 2. Q8_0 x Q8_0 INT32 (+524_288/block) and 2^24 / (2^24 - 1) FP32 ceilings via matvec_into (Scalar vs Auto).
    // 1056 cols = 33 blocks of 32 elements:
    // Row 0..8: 31 blocks at (-128 * -127 * 32 * 1.0 = +520_192) + block 31 zero + block 32 zero
    // Actually use exact Q8Block dot_legacy and matvec_into with scale=2.0 -> 16 blocks * 2.0 * 520_192 + block 16 * 1.0 * 131_072 = 16_777_216 (2^24)
    // and Row 1: 16 blocks * 2.0 * 520_192 + block 16 * 1.0 * 131_071 = 16_777_215 (2^24 - 1)!
    let q8_cols = 17 * 32; // 544 cols
    let mut q8_data = Vec::with_capacity(8 * 17 * 34);
    for row_idx in 0..8_usize {
        for blk_idx in 0..17_usize {
            if blk_idx < 16 {
                q8_data.extend_from_slice(&0x4000_u16.to_le_bytes()); // 2.0
                q8_data.extend_from_slice(&[0x80_u8; 32]); // -128
            } else {
                q8_data.extend_from_slice(&0x3c00_u16.to_le_bytes()); // 1.0
                // Wait: 16 * 2.0 * 520_192 = 16_646_144; deficit to 2^24 = 131_072 = 8 * 16_384? No, with act=-127: 128*127=16_256, 8*16_256=130_048 (+1_024).
                // 131_072 = 8 * (-128)*(-127) + (-128)*(-8) = 130_048 + 1_024!
                // With 9 weights = -128 and 1 weight = -8? Even simpler: 10 weights = -128 => 10 * 16_256 = 162_560, wait just pick weights so sum = 131_072 (row 0) or 131_071 (row 1):
                // Weight 0..8 = -128 (8 * 16_256 = 130_048), weight 8 = -127? No, 131_072 - 130_048 = 1_024: weight 8 = -8 (-8 * -127 = 1_016), weight 9 = -1 (+127)? Wait 1_016 + 127 = 1_143.
                // Actually: weight 0..8 = -128 (130_048); deficit 1_024: 1024 = 8 * 127 + 8 => weight 8 = -8 (+1_016), weight 9 = 0? No, 1016 + 8 != 1024.
                // 131_072 % 127 = 9 -> 131_072 = 1032 * 127 + 8 (not exact multiple of 127).
                // Let's use blk_idx < 16 at 2.0 with weight [-128; 32] except one weight so we hit an exact multiple of 127!
                // Wait: 16_777_216 = 132_104 * 127 + 8, so with act = -127 we don't hit 2^24 unless one activation isn't -127!
                // Just set input[16 * 32 + 31] = -1.0 (act = -1) while keeping maximum = 127.0 (scale = 1.0)!
                // Then weight[31] * act[31] = w * (-1), so any remainder mod 127 is exact!
                // Check: 8 * (-128) * (-127) = 130_048; remaining = 1_024 = 8 * 127 + 8!
                // Wait: weight[8] = -8 (* -127 = +1_016), weight[31] = -8 (* -1 = +8) => 130_048 + 1_016 + 8 = 131_072 (exact 2^24)!
                // For odd row_idx: weight[31] = -7 (* -1 = +7) => 130_048 + 1_016 + 7 = 131_071 (exact 2^24 - 1)!
                let mut w = [0_u8; 32];
                w[..8].fill(0x80_u8); // -128
                w[8] = (-8_i8).cast_unsigned();
                w[31] = if row_idx % 2 == 0 {
                    (-8_i8).cast_unsigned()
                } else {
                    (-7_i8).cast_unsigned()
                };
                q8_data.extend_from_slice(&w);
            }
        }
    }
    let q8_tensor = Tensor {
        name: "adversarial.q8_0.544x8".into(),
        dimensions: vec![q8_cols, 8],
        kind: Q8_0,
        data: Arc::<[u8]>::from(q8_data).into(),
    };
    let mut q8_f32_in = vec![-127.0_f32; q8_cols];
    q8_f32_in[16 * 32 + 31] = -1.0_f32;
    let mut expected_q8 = Vec::with_capacity(8);
    for row_idx in 0..8 {
        expected_q8.push(if row_idx % 2 == 0 {
            16_777_216.0_f32
        } else {
            16_777_215.0_f32
        });
    }
    let mut q8_scalar = MatvecScratch::with_backend(MatvecBackend::Scalar);
    let mut q8_auto = MatvecScratch::with_backend(MatvecBackend::Auto);
    let mut out_q8_scalar = Vec::new();
    let mut out_q8_auto = Vec::new();
    matvec_into(&q8_tensor, &q8_f32_in, &mut out_q8_scalar, &mut q8_scalar)?;
    matvec_into(&q8_tensor, &q8_f32_in, &mut out_q8_auto, &mut q8_auto)?;
    assert_zero_ulp_slices(&out_q8_scalar, &expected_q8, "q8_0 scalar 2^24 / 2^24-1");
    assert_zero_ulp_slices(&out_q8_auto, &out_q8_scalar, "q8_0 auto vs scalar 2^24");

    // Also test raw +524_288 per-block Q8_0 x Q8_0 INT32 ceiling directly via dot_legacy.
    let mut q8_max_weights = Vec::with_capacity(32 * 34);
    let mut q8_max_acts = Vec::with_capacity(32);
    for _ in 0..32 {
        q8_max_weights.extend_from_slice(&0x3c00_u16.to_le_bytes()); // 1.0
        q8_max_weights.extend_from_slice(&[0x80_u8; 32]); // -128
        q8_max_acts.push(Q8Block {
            scale: 1.0,
            sum: -4096.0,
            values: [-128; 32],
        });
    }
    let q8_full_2p24 = super::super::dot_legacy(Q8_0, &q8_max_weights, &q8_max_acts)?;
    assert_eq!(q8_full_2p24.to_bits(), 16_777_216.0_f32.to_bits());

    // 3. PTQ1_0 x Q8_0 ternary ceiling (+4_096 per group / +16_384 per block)
    let mut pq2_all_neg1 = [0x00_u8; 34]; // code 0 => -1
    pq2_all_neg1[..2].copy_from_slice(&0x3c00_u16.to_le_bytes()); // 1.0
    let ptq_blk = bonsai_ternary::pack_ptq(&pq2_all_neg1)?;
    let mut ptq_data = Vec::with_capacity(8 * 28);
    for _ in 0..8 {
        ptq_data.extend_from_slice(&ptq_blk);
    }
    let ptq_tensor = Tensor {
        name: "adversarial.ptq1.128x8".into(),
        dimensions: vec![128, 8],
        kind: PTQ1,
        data: Arc::<[u8]>::from(ptq_data).into(),
    };
    let ptq_f32_in = vec![-127.0_f32; 128];
    for pinned in [false, true] {
        let mut s_ref = if pinned {
            MatvecScratch::with_pinned_backend(MatvecBackend::Scalar)
        } else {
            MatvecScratch::with_backend(MatvecBackend::Scalar)
        };
        let mut s_auto = if pinned {
            MatvecScratch::with_pinned_backend(MatvecBackend::Auto)
        } else {
            MatvecScratch::with_backend(MatvecBackend::Auto)
        };
        let mut out_ref = Vec::new();
        let mut out_auto = Vec::new();
        matvec_into(&ptq_tensor, &ptq_f32_in, &mut out_ref, &mut s_ref)?;
        matvec_into(&ptq_tensor, &ptq_f32_in, &mut out_auto, &mut s_auto)?;
        assert_zero_ulp_slices(
            &out_auto,
            &out_ref,
            &format!("ptq1 ceiling auto vs scalar pinned={pinned}"),
        );
        assert_zero_ulp_slices(&out_ref, &[16_256.0_f32; 8], "ptq1 ceiling 128 * 127");
    }
    let ptq_q8_max: [Q8Block; 4] = std::array::from_fn(|_| Q8Block {
        scale: 1.0,
        sum: -4096.0,
        values: [-128; 32],
    });
    let ptq_dot_unpinned = super::super::dot_q8_groups(PTQ1, &ptq_blk, &ptq_q8_max)?;
    let ptq_dot_pinned = super::super::dot_q8_groups_pinned::<false>(PTQ1, &ptq_blk, &ptq_q8_max)?;
    assert_eq!(ptq_dot_unpinned.to_bits(), 16_384.0_f32.to_bits());
    assert_eq!(ptq_dot_pinned.to_bits(), 16_384.0_f32.to_bits());
    Ok(())
}
