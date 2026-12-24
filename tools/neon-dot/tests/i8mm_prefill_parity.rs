//! Bit-exact (`0 ULP`) parity tests for PQ2 and PTQ1 pinned `I8MM` prefill panel kernels.

use bonsai_neon_dot::{
    Pq2Activation, Pq2Dotprod, Pq2I8mmPairBlock, Ptq1Activation, Ptq1Dotprod,
    Ptq1PinnedI8mmPairBlock, Q8ActivationBlock, Q8Dotprod, Q8I8mmPairBlock, decode_ptq1_trits_i8,
    half_to_float,
};

const BLOCK_COUNTS: [usize; 9] = [1, 2, 3, 4, 7, 8, 9, 16, 40];
const CHUNK_COUNTS: [usize; 4] = [1, 2, 4, 8];

#[expect(
    clippy::suboptimal_flops,
    reason = "Nonfused mode intentionally tests separate multiply and add rounding."
)]
fn scalar_pq2_row<const FUSED: bool>(row: &[u8], activation: &[Pq2Activation]) -> Option<f32> {
    let mut output = 0.0_f32;
    for (bytes, act) in row.as_chunks::<34>().0.iter().zip(activation) {
        let row_scale = half_to_float(u16::from_le_bytes([bytes[0], bytes[1]]));
        if !row_scale.is_finite() || !act.scale.is_finite() {
            return None;
        }
        let mut dot = 0_i32;
        for (half, half_bytes) in bytes[2..].as_chunks::<16>().0.iter().enumerate() {
            for (index, &byte) in half_bytes.iter().enumerate() {
                for digit in 0..4 {
                    dot += i32::from((byte >> (digit * 2)) & 3)
                        * i32::from(act.values[half * 64 + digit * 16 + index]);
                }
            }
        }
        let dot = dot.wrapping_sub(act.sum);
        #[expect(
            clippy::cast_precision_loss,
            clippy::as_conversions,
            reason = "Exact 128-element PQ2 dot fits binary32; tests match kernel i32-to-f32 conversion."
        )]
        let dot_f = dot as f32;
        let combined = row_scale * act.scale;
        output = if FUSED {
            combined.mul_add(dot_f, output)
        } else {
            output + combined * dot_f
        };
    }
    output.is_finite().then_some(output)
}

fn scalar_ptq1_pinned_row(row: &[u8], activation: &[Q8ActivationBlock]) -> Option<f32> {
    let mut lanes = [0.0_f32; 4];
    for (block_idx, block) in row.as_chunks::<28>().0.iter().enumerate() {
        let weight_scale = half_to_float(u16::from_le_bytes([block[26], block[27]]));
        if !weight_scale.is_finite() {
            return None;
        }
        let trits = decode_ptq1_trits_i8(block);
        for group in 0..4 {
            let act = &activation[block_idx * 4 + group];
            if !act.scale.is_finite() {
                return None;
            }
            let w0 = &trits[group * 2];
            let w1 = &trits[group * 2 + 1];
            let d = weight_scale * act.scale;
            for (lane, lane_acc) in lanes.iter_mut().enumerate() {
                let base = lane * 4;
                let integer: i32 = (0..4)
                    .map(|k| {
                        i32::from(w0[base + k]) * i32::from(act.values[base + k])
                            + i32::from(w1[base + k]) * i32::from(act.values[16 + base + k])
                    })
                    .sum();
                let f = f32::from(i16::try_from(integer).ok()?);
                *lane_acc = f.mul_add(d, *lane_acc);
            }
        }
    }
    let val = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    val.is_finite().then_some(val)
}

fn make_pq2_fixture(block_count: usize, seed: usize) -> ([Vec<u8>; 8], Vec<Vec<Pq2Activation>>) {
    let f16_pool: [u16; 10] = [
        0x0000, 0x8000, 0x0001, 0x8001, 0x3c00, 0xbc00, 0x3555, 0xb787, 0x4001, 0xc203,
    ];
    let act_scales: [f32; 10] = [
        0.0_f32,
        -0.0_f32,
        f32::from_bits(1),
        -f32::from_bits(1),
        0.25_f32,
        -0.125_f32,
        0.375_f32,
        -0.0625_f32,
        0.5_f32,
        -0.75_f32,
    ];
    let rows = std::array::from_fn(|r| {
        let mut row = vec![0_u8; block_count * 34];
        for blk in 0..block_count {
            let s = f16_pool[(r * 3 + blk * 5 + seed) % f16_pool.len()].to_le_bytes();
            let off = blk * 34;
            row[off] = s[0];
            row[off + 1] = s[1];
            for i in 0..32 {
                row[off + 2 + i] =
                    u8::try_from((r * 43 + blk * 59 + i * 19 + seed * 7) % 256).unwrap_or(0);
            }
        }
        row
    });
    let acts = (0..16_usize)
        .map(|tok| {
            (0..block_count)
                .map(|blk| {
                    let values: [i8; 128] = if (tok + blk + seed).is_multiple_of(5) {
                        [0_i8; 128]
                    } else {
                        std::array::from_fn(|j| {
                            let byte =
                                u8::try_from((j * 71 + tok * 17 + blk * 29 + seed * 11) % 256)
                                    .unwrap_or(0);
                            i8::from_ne_bytes([byte])
                        })
                    };
                    let sum = values.iter().map(|&v| i32::from(v)).sum();
                    let scale = act_scales[(tok * 3 + blk + seed) % act_scales.len()];
                    Pq2Activation { scale, values, sum }
                })
                .collect()
        })
        .collect();
    (rows, acts)
}

fn make_ptq1_fixture(
    block_count: usize,
    seed: usize,
) -> ([Vec<u8>; 8], Vec<Vec<Q8ActivationBlock>>) {
    let f16_pool: [u16; 10] = [
        0x0000, 0x8000, 0x0001, 0x8001, 0x3c00, 0xbc00, 0x3555, 0xb787, 0x4100, 0xc100,
    ];
    let act_scales: [f32; 10] = [
        0.0_f32,
        -0.0_f32,
        f32::from_bits(1),
        -f32::from_bits(1),
        0.125_f32,
        -0.25_f32,
        0.5_f32,
        -0.375_f32,
        0.75_f32,
        -0.0625_f32,
    ];
    let q8_len = block_count * 4;
    let rows = std::array::from_fn(|r| {
        let mut row = vec![0_u8; block_count * 28];
        for blk in 0..block_count {
            let off = blk * 28;
            for i in 0..26 {
                row[off + i] = u8::try_from((r * 37 + blk * 53 + i * 23 + seed) % 256).unwrap_or(0);
            }
            let s = f16_pool[(r * 5 + blk * 3 + seed) % f16_pool.len()].to_le_bytes();
            row[off + 26] = s[0];
            row[off + 27] = s[1];
        }
        row
    });
    let acts = (0..16_usize)
        .map(|tok| {
            (0..q8_len)
                .map(|g| {
                    let values: [i8; 32] = if (tok + g + seed).is_multiple_of(6) {
                        [0_i8; 32]
                    } else {
                        std::array::from_fn(|j| {
                            let byte = u8::try_from((j * 67 + tok * 19 + g * 31 + seed) % 256)
                                .unwrap_or(0);
                            i8::from_ne_bytes([byte])
                        })
                    };
                    let scale = act_scales[(tok + g * 3 + seed) % act_scales.len()];
                    Q8ActivationBlock { scale, values }
                })
                .collect()
        })
        .collect();
    (rows, acts)
}

fn check_pq2_chunks_for_count<const FUSED: bool>(
    cap: Pq2Dotprod,
    row_refs: [&[u8]; 8],
    chunk_slices: &[[&[Pq2Activation]; 8]],
    block_count: usize,
) -> Result<(), &'static str> {
    let mut panel_storage = Vec::new();
    for chunk in chunk_slices {
        for p in 0..4 {
            cap.append_i8mm_pair_blocks(chunk[2 * p], chunk[2 * p + 1], &mut panel_storage)
                .ok_or("append_i8mm_pair_blocks must succeed")?;
        }
    }
    let panel_chunks: Vec<[&[Pq2I8mmPairBlock]; 4]> = (0..chunk_slices.len())
        .map(|c| {
            std::array::from_fn(|p| {
                let start = (c * 4 + p) * block_count;
                &panel_storage[start..start + block_count]
            })
        })
        .collect();

    let prepared = cap
        .prepare_scaled_chunks(chunk_slices)
        .ok_or("prepare_scaled_chunks must succeed")?;
    let mut actual = vec![[[f32::NAN; 8]; 8]; chunk_slices.len()];
    prepared
        .dot_scaled_8x8_chunks_with_panels::<FUSED>(row_refs, &panel_chunks, &mut actual)
        .ok_or("dot_scaled_8x8_chunks_with_panels must succeed")?;

    for (c, (chunk, got_chunk)) in chunk_slices.iter().zip(&actual).enumerate() {
        for (t, act) in chunk.iter().enumerate() {
            for r in 0..8 {
                let expected =
                    scalar_pq2_row::<FUSED>(row_refs[r], act).ok_or("scalar must be finite")?;
                assert_eq!(
                    got_chunk[r][t].to_bits(),
                    expected.to_bits(),
                    "PQ2 chunk mismatch (FUSED={FUSED}, blocks={block_count}, chunk={c}, row={r}, tok={t})"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn pq2_i8mm_chunks_and_tokens_zero_ulp_parity() -> Result<(), &'static str> {
    let Some(cap) = Pq2Dotprod::detect() else {
        return Ok(());
    };

    for (seed, &block_count) in BLOCK_COUNTS.iter().enumerate() {
        let (rows, acts) = make_pq2_fixture(block_count, seed + 1);
        let row_refs: [&[u8]; 8] = std::array::from_fn(|r| rows[r].as_slice());
        let chunk_slices: [[&[Pq2Activation]; 8]; 8] = std::array::from_fn(|c| {
            std::array::from_fn(|t| acts[(c * 5 + t) % acts.len()].as_slice())
        });

        for &chunks_len in &CHUNK_COUNTS {
            let active = &chunk_slices[..chunks_len];
            check_pq2_chunks_for_count::<false>(cap, row_refs, active, block_count)?;
            check_pq2_chunks_for_count::<true>(cap, row_refs, active, block_count)?;
        }

        let tok_slices: [&[Pq2Activation]; 8] =
            std::array::from_fn(|t| acts[(t * 3 + 1) % acts.len()].as_slice());
        for tok_count in 1..=8_usize {
            let active_toks = &tok_slices[..tok_count];
            let pair_count = tok_count / 2;
            let mut panel_storage = Vec::new();
            for p in 0..pair_count {
                cap.append_i8mm_pair_blocks(
                    active_toks[2 * p],
                    active_toks[2 * p + 1],
                    &mut panel_storage,
                )
                .ok_or("token panel pack must succeed")?;
            }
            let panel_refs: Vec<&[Pq2I8mmPairBlock]> = (0..pair_count)
                .map(|p| &panel_storage[p * block_count..(p + 1) * block_count])
                .collect();

            for fused in [false, true] {
                let mut got = [[f32::NAN; 8]; 8];
                let ok = if fused {
                    cap.dot_scaled_8x_tokens_with_panels::<true>(
                        row_refs,
                        active_toks,
                        &panel_refs,
                        &mut got,
                    )
                } else {
                    cap.dot_scaled_8x_tokens_with_panels::<false>(
                        row_refs,
                        active_toks,
                        &panel_refs,
                        &mut got,
                    )
                };
                ok.ok_or("dot_scaled_8x_tokens_with_panels must succeed")?;

                for (r, got_row) in got.iter().enumerate() {
                    for (t, act) in active_toks.iter().enumerate() {
                        let expected = if fused {
                            scalar_pq2_row::<true>(row_refs[r], act)
                        } else {
                            scalar_pq2_row::<false>(row_refs[r], act)
                        }
                        .ok_or("scalar token must be finite")?;
                        assert_eq!(
                            got_row[t].to_bits(),
                            expected.to_bits(),
                            "PQ2 token mismatch (fused={fused}, blocks={block_count}, toks={tok_count}, row={r}, tok={t})"
                        );
                    }
                    for &unused in &got_row[tok_count..] {
                        assert_eq!(unused.to_bits(), 0);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn pq2_i8mm_stream_unaligned_order_and_last_lane_overflow() -> Result<(), &'static str> {
    let Some(cap) = Pq2Dotprod::detect() else {
        return Ok(());
    };
    // Use irregular scale mantissas to distinguish the fused and split
    // roundings, and force unaligned loads through a complete 5,120-wide row.
    let (mut rows, mut acts) = make_pq2_fixture(40, 27);
    for row in &mut rows {
        row.insert(0, 0xa5);
    }
    for token in &mut acts {
        for (block, act) in token.iter_mut().enumerate() {
            act.scale = if block.is_multiple_of(2) {
                0.123_456_7
            } else {
                -0.987_654_3
            };
        }
    }
    let rows = rows.each_ref().map(|row| &row[1..]);
    let chunks: [[&[Pq2Activation]; 8]; 2] =
        std::array::from_fn(|c| std::array::from_fn(|t| acts[c * 8 + t].as_slice()));
    for n in [1, 2] {
        check_pq2_chunks_for_count::<false>(cap, rows, &chunks[..n], 40)?;
        check_pq2_chunks_for_count::<true>(cap, rows, &chunks[..n], 40)?;
    }

    // Every operand and scale is finite. Only the last token and final row
    // overflow at the last block.
    for count in [2, 3, 4, 5, 6, 7, 8, 16] {
        let mut tokens: [[Pq2Activation; 9]; 16] = std::array::from_fn(|_| {
            std::array::from_fn(|_| Pq2Activation {
                scale: 1.0,
                values: [1; 128],
                sum: 128,
            })
        });
        tokens[count - 1][8].scale = f32::MAX;
        let refs = tokens.each_ref().map(<[Pq2Activation; 9]>::as_slice);
        let refs = &refs[..count];
        let mut panels = Vec::new();
        for [left, right] in refs.as_chunks::<2>().0 {
            cap.append_i8mm_pair_blocks(left, right, &mut panels)
                .ok_or("valid panel inputs")?;
        }
        let prepared = cap
            .prepare_prefill(refs, Some(&panels))
            .ok_or("valid prefill")?;
        let mut weights = [[0_u8; 34 * 9]; 8];
        weights[7][34 * 8..34 * 8 + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        let row_refs = weights.each_ref().map(<[u8; 34 * 9]>::as_slice);
        assert!(prepared.dot_rows::<16, true>(row_refs).is_none());
        assert!(prepared.dot_rows::<16, false>(row_refs).is_none());
        weights[7].fill(0);
        let row_refs = weights.each_ref().map(<[u8; 34 * 9]>::as_slice);
        assert!(prepared.dot_rows::<16, true>(row_refs).is_some());
    }
    Ok(())
}

#[test]
fn pq2_i8mm_stream_preserves_wrapping_corrections_before_float_conversion()
-> Result<(), &'static str> {
    let Some(cap) = Pq2Dotprod::detect().filter(|cap| cap.has_i8mm()) else {
        return Ok(());
    };
    let (rows, mut acts) = make_pq2_fixture(9, 41);
    let rows = rows.each_ref().map(Vec::as_slice);
    for (index, token) in acts.iter_mut().enumerate() {
        for (k, block) in token.iter_mut().enumerate() {
            // The sum is supplied by the caller. Exercise wrap in both
            // directions, including an odd final token on a partial tile.
            let positive = (index + k).is_multiple_of(2);
            block.sum = if positive { i32::MIN } else { i32::MAX };
            block.values.fill(if positive { i8::MAX } else { i8::MIN });
            block.scale = if positive { 0.123_456_7 } else { -0.987_654_3 };
        }
    }
    let refs: Vec<_> = acts.iter().map(Vec::as_slice).collect();
    let mut panels = Vec::new();
    for [left, right] in refs.as_chunks::<2>().0 {
        cap.append_i8mm_pair_blocks(left, right, &mut panels)
            .ok_or("valid correction panel")?;
    }
    for count in [2, 3, 4, 5, 6, 7, 8, 13, 16] {
        let prepared = cap
            .prepare_prefill(&refs[..count], Some(&panels[..(count / 2) * 9]))
            .ok_or("valid corrected tokens")?;
        let fused = prepared.dot_rows::<16, true>(rows).ok_or("fused")?;
        let split = prepared.dot_rows::<16, false>(rows).ok_or("split")?;
        for (r, row) in rows.iter().enumerate() {
            for (t, token) in refs[..count].iter().enumerate() {
                let a = scalar_pq2_row::<true>(row, token).ok_or("finite fused")?;
                let b = scalar_pq2_row::<false>(row, token).ok_or("finite split")?;
                assert_eq!(fused[r][t].to_bits(), a.to_bits());
                assert_eq!(split[r][t].to_bits(), b.to_bits());
            }
            for value in fused[r][count..].iter().chain(&split[r][count..]) {
                assert_eq!(value.to_bits(), 0);
            }
        }
    }
    Ok(())
}

#[test]
fn ptq1_pinned_i8mm_chunks_zero_ulp_parity() -> Result<(), &'static str> {
    let Some(cap) = Ptq1Dotprod::detect() else {
        return Ok(());
    };

    for (seed, &block_count) in BLOCK_COUNTS.iter().enumerate() {
        let q8_len = block_count * 4;
        let (rows, acts) = make_ptq1_fixture(block_count, seed + 7);
        let row_refs: [&[u8]; 8] = std::array::from_fn(|r| rows[r].as_slice());
        let chunk_slices: [[&[Q8ActivationBlock]; 8]; 8] = std::array::from_fn(|c| {
            std::array::from_fn(|t| acts[(c * 5 + t) % acts.len()].as_slice())
        });

        for &chunks_len in &CHUNK_COUNTS {
            let active = &chunk_slices[..chunks_len];
            let mut packed = Vec::new();
            for chunk in active {
                for p in 0..4 {
                    cap.append_pinned_i8mm_pair_blocks(chunk[2 * p], chunk[2 * p + 1], &mut packed)
                        .ok_or("append_pinned_i8mm_pair_blocks must succeed")?;
                }
            }
            let panel_chunks: Vec<[&[Ptq1PinnedI8mmPairBlock]; 4]> = (0..chunks_len)
                .map(|c| {
                    std::array::from_fn(|p| {
                        let start = (c * 4 + p) * q8_len;
                        &packed[start..start + q8_len]
                    })
                })
                .collect();

            let mut actual = vec![[[f32::NAN; 8]; 8]; chunks_len];
            cap.dot_scaled_8x8_chunks_with_pinned_panels(
                row_refs,
                active,
                &panel_chunks,
                &mut actual,
            )
            .ok_or("dot_scaled_8x8_chunks_with_pinned_panels must succeed")?;

            for (c, (chunk, got_chunk)) in active.iter().zip(&actual).enumerate() {
                for (t, act) in chunk.iter().enumerate() {
                    for r in 0..8 {
                        let expected = scalar_ptq1_pinned_row(row_refs[r], act)
                            .ok_or("scalar ptq1 must be finite")?;
                        assert_eq!(
                            got_chunk[r][t].to_bits(),
                            expected.to_bits(),
                            "PTQ1 pinned mismatch (blocks={block_count}, chunks={chunks_len}, c={c}, row={r}, tok={t})"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn pq2_i8mm_signed_zeros_and_nonfinite_scales() -> Result<(), &'static str> {
    let Some(pq2) = Pq2Dotprod::detect() else {
        return Ok(());
    };
    let block_count = 9_usize;
    let (mut rows, mut acts) = make_pq2_fixture(block_count, 31);
    for row in &mut rows {
        for blk in 0..block_count {
            let off = blk * 34;
            row[off..off + 2].copy_from_slice(&0x8000_u16.to_le_bytes());
        }
    }
    for act_vec in &mut acts {
        for act in act_vec {
            act.scale = -0.0_f32;
            act.values = [0_i8; 128];
            act.sum = 0;
        }
    }
    let row_refs: [&[u8]; 8] = std::array::from_fn(|r| rows[r].as_slice());
    let chunk_slices: [[&[Pq2Activation]; 8]; 2] =
        std::array::from_fn(|c| std::array::from_fn(|t| acts[c * 8 + t].as_slice()));
    check_pq2_chunks_for_count::<false>(pq2, row_refs, &chunk_slices, block_count)?;
    check_pq2_chunks_for_count::<true>(pq2, row_refs, &chunk_slices, block_count)?;

    let mut panel_storage = Vec::new();
    for chunk in &chunk_slices {
        for p in 0..4 {
            pq2.append_i8mm_pair_blocks(chunk[2 * p], chunk[2 * p + 1], &mut panel_storage)
                .ok_or("pack must succeed")?;
        }
    }
    let panel_chunks: [[&[Pq2I8mmPairBlock]; 4]; 2] = std::array::from_fn(|c| {
        std::array::from_fn(|p| {
            let start = (c * 4 + p) * block_count;
            &panel_storage[start..start + block_count]
        })
    });
    let prepared = pq2
        .prepare_scaled_chunks(&chunk_slices)
        .ok_or("prepare must succeed")?;

    for bad_f16 in [0x7e00_u16, 0x7c00, 0xfc00] {
        for (bad_row, bad_blk) in [(0, 0), (3, 4), (5, 7), (7, 8)] {
            let mut bad_rows = rows.clone();
            bad_rows[bad_row][bad_blk * 34..bad_blk * 34 + 2]
                .copy_from_slice(&bad_f16.to_le_bytes());
            let bad_refs: [&[u8]; 8] = std::array::from_fn(|r| bad_rows[r].as_slice());
            let mut out = [[[0.0_f32; 8]; 8]; 2];
            assert!(
                prepared
                    .dot_scaled_8x8_chunks_with_panels::<true>(bad_refs, &panel_chunks, &mut out)
                    .is_none()
            );
            assert!(
                prepared
                    .dot_scaled_8x8_chunks_with_panels::<false>(bad_refs, &panel_chunks, &mut out)
                    .is_none()
            );
        }
    }
    Ok(())
}

#[test]
fn ptq1_pinned_i8mm_signed_zeros_and_nonfinite_scales() -> Result<(), &'static str> {
    let Some(ptq1) = Ptq1Dotprod::detect() else {
        return Ok(());
    };
    let block_count = 9_usize;
    let q8_len = block_count * 4;
    let (rows, mut acts) = make_ptq1_fixture(block_count, 43);
    for act_vec in &mut acts {
        for act in act_vec {
            act.scale = -0.0_f32;
            act.values = [0_i8; 32];
        }
    }
    let chunk_slices: [[&[Q8ActivationBlock]; 8]; 2] =
        std::array::from_fn(|c| std::array::from_fn(|t| acts[c * 8 + t].as_slice()));
    let mut packed = Vec::new();
    for chunk in &chunk_slices {
        for p in 0..4 {
            ptq1.append_pinned_i8mm_pair_blocks(chunk[2 * p], chunk[2 * p + 1], &mut packed)
                .ok_or("ptq1 pack must succeed")?;
        }
    }
    let panel_chunks: [[&[Ptq1PinnedI8mmPairBlock]; 4]; 2] = std::array::from_fn(|c| {
        std::array::from_fn(|p| {
            let start = (c * 4 + p) * q8_len;
            &packed[start..start + q8_len]
        })
    });

    let mut zero_rows = rows.clone();
    for row in &mut zero_rows {
        for blk in 0..block_count {
            row[blk * 28 + 26..blk * 28 + 28].copy_from_slice(&0x8000_u16.to_le_bytes());
        }
    }
    let zero_refs: [&[u8]; 8] = std::array::from_fn(|r| zero_rows[r].as_slice());
    let mut out = [[[f32::NAN; 8]; 8]; 2];
    ptq1.dot_scaled_8x8_chunks_with_pinned_panels(
        zero_refs,
        &chunk_slices,
        &panel_chunks,
        &mut out,
    )
    .ok_or("ptq1 signed zero run must succeed")?;
    for (c, (chunk, got_chunk)) in chunk_slices.iter().zip(&out).enumerate() {
        for (t, act) in chunk.iter().enumerate() {
            for r in 0..8 {
                let expected = scalar_ptq1_pinned_row(zero_refs[r], act).ok_or("scalar finite")?;
                assert_eq!(
                    got_chunk[r][t].to_bits(),
                    expected.to_bits(),
                    "PTQ1 signed-zero mismatch (c={c}, r={r}, t={t})"
                );
            }
        }
    }

    for bad_f16 in [0x7e00_u16, 0x7c00, 0xfc00] {
        for (bad_row, bad_blk) in [(0, 0), (3, 4), (5, 7), (7, 8)] {
            let mut bad_rows = rows.clone();
            let off = bad_blk * 28 + 26;
            bad_rows[bad_row][off..off + 2].copy_from_slice(&bad_f16.to_le_bytes());
            let bad_refs: [&[u8]; 8] = std::array::from_fn(|r| bad_rows[r].as_slice());
            let mut bad_out1 = [[[0.0_f32; 8]; 8]; 1];
            assert!(
                ptq1.dot_scaled_8x8_chunks_with_pinned_panels(
                    bad_refs,
                    &chunk_slices[..1],
                    &panel_chunks[..1],
                    &mut bad_out1,
                )
                .is_none()
            );
            let mut bad_out2 = [[[0.0_f32; 8]; 8]; 2];
            assert!(
                ptq1.dot_scaled_8x8_chunks_with_pinned_panels(
                    bad_refs,
                    &chunk_slices,
                    &panel_chunks,
                    &mut bad_out2,
                )
                .is_none()
            );
        }
    }
    Ok(())
}

fn scalar_q8_row(row: &[u8], activation: &[Q8ActivationBlock]) -> Option<f32> {
    let mut sum = 0.0_f32;
    for (bytes, act) in row.as_chunks::<34>().0.iter().zip(activation) {
        let row_scale = half_to_float(u16::from_le_bytes([bytes[0], bytes[1]]));
        if !row_scale.is_finite() || !act.scale.is_finite() {
            return None;
        }
        let mut dot = 0_i32;
        for (&w, &a) in bytes[2..].iter().zip(&act.values) {
            dot += i32::from(i8::from_ne_bytes([w])) * i32::from(a);
        }
        let d = row_scale * act.scale;
        let dot_f = f32::from(i16::try_from(dot).ok().unwrap_or(0));
        #[expect(
            clippy::suboptimal_flops,
            reason = "Q8_0 contract uses separate multiply and add rounding."
        )]
        {
            sum += d * dot_f;
        }
    }
    sum.is_finite().then_some(sum)
}

fn check_pq2_n9_for_count<const FUSED: bool>(
    pq2: Pq2Dotprod,
    block_count: usize,
    seed: usize,
) -> Result<(), &'static str> {
    let (rows, acts) = make_pq2_fixture(block_count, seed);
    let row_refs: [&[u8]; 8] = std::array::from_fn(|r| rows[r].as_slice());
    let tok_refs: [&[Pq2Activation]; 9] = std::array::from_fn(|t| acts[t].as_slice());
    let mut panels = Vec::new();
    let prepared = pq2
        .prepare_prefill_packing(&tok_refs, &mut panels)
        .ok_or("PQ2 N=9 prepare_prefill_packing must succeed")?;
    let got9 = prepared
        .dot_rows::<9, FUSED>(row_refs)
        .ok_or("PQ2 N=9 dot_rows::<9> must succeed")?;
    let got16 = prepared
        .dot_rows::<16, FUSED>(row_refs)
        .ok_or("PQ2 N=9 dot_rows::<16> must succeed")?;
    let got64 = prepared
        .dot_rows::<64, FUSED>(row_refs)
        .ok_or("PQ2 N=9 dot_rows::<64> must succeed")?;
    for r in 0..8 {
        for (t, tok) in tok_refs.iter().enumerate() {
            let expected = scalar_pq2_row::<FUSED>(row_refs[r], tok).ok_or("scalar finite")?;
            assert_eq!(
                got9[r][t].to_bits(),
                expected.to_bits(),
                "PQ2 N=9 stride 9 mismatch (FUSED={FUSED}, blocks={block_count}, r={r}, t={t})"
            );
            assert_eq!(got16[r][t].to_bits(), expected.to_bits());
            assert_eq!(got64[r][t].to_bits(), expected.to_bits());
        }
        for t in 9..16 {
            assert_eq!(got16[r][t].to_bits(), 0.0_f32.to_bits());
        }
        for t in 9..64 {
            assert_eq!(got64[r][t].to_bits(), 0.0_f32.to_bits());
        }
    }
    assert!(prepared.dot_rows::<8, FUSED>(row_refs).is_none());
    let mut bad_rows = rows;
    bad_rows[7][(block_count - 1) * 34..(block_count - 1) * 34 + 2]
        .copy_from_slice(&0x7c00_u16.to_le_bytes());
    let bad_refs: [&[u8]; 8] = std::array::from_fn(|r| bad_rows[r].as_slice());
    assert!(prepared.dot_rows::<9, FUSED>(bad_refs).is_none());
    assert!(prepared.dot_rows::<16, FUSED>(bad_refs).is_none());
    if pq2.has_i8mm() {
        assert_eq!(panels.len(), 4 * block_count);
    }
    Ok(())
}

#[test]
fn pq2_n9_single_pass_and_n16_zero_spill_packing_parity() -> Result<(), &'static str> {
    let Some(pq2) = Pq2Dotprod::detect() else {
        return Ok(());
    };
    for &block_count in &BLOCK_COUNTS {
        check_pq2_n9_for_count::<false>(pq2, block_count, 53 + block_count)?;
        check_pq2_n9_for_count::<true>(pq2, block_count, 61 + block_count)?;

        let (rows, acts) = make_pq2_fixture(block_count, 71 + block_count);
        let row_refs: [&[u8]; 8] = std::array::from_fn(|r| rows[r].as_slice());
        let tok_refs: [&[Pq2Activation]; 16] = std::array::from_fn(|t| acts[t].as_slice());
        let mut panels = Vec::new();
        let prepared = pq2
            .prepare_prefill_packing(&tok_refs, &mut panels)
            .ok_or("PQ2 N=16 prepare_prefill_packing must succeed")?;
        for fused in [false, true] {
            let got = if fused {
                prepared.dot_rows::<16, true>(row_refs)
            } else {
                prepared.dot_rows::<16, false>(row_refs)
            }
            .ok_or("PQ2 N=16 dot_rows must succeed")?;
            for r in 0..8 {
                for (t, tok) in tok_refs.iter().enumerate() {
                    let expected = if fused {
                        scalar_pq2_row::<true>(row_refs[r], tok)
                    } else {
                        scalar_pq2_row::<false>(row_refs[r], tok)
                    }
                    .ok_or("scalar finite")?;
                    assert_eq!(
                        got[r][t].to_bits(),
                        expected.to_bits(),
                        "PQ2 N=16 mismatch (fused={fused}, blocks={block_count}, r={r}, t={t})"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn ptq1_and_q8_prepare_prefill_packing_zero_ulp_parity() -> Result<(), &'static str> {
    if let Some(ptq1) = Ptq1Dotprod::detect() {
        let block_count = 9_usize;
        let q8_len = block_count * 4;
        let (rows, acts) = make_ptq1_fixture(block_count, 83);
        let row_refs: [&[u8]; 8] = std::array::from_fn(|r| rows[r].as_slice());
        let refs: Vec<&[Q8ActivationBlock]> = acts.iter().map(Vec::as_slice).collect();
        let mut panels: Vec<Ptq1PinnedI8mmPairBlock> = Vec::new();
        for count in [1, 2, 7, 8, 9, 15, 16] {
            let active = &refs[..count];
            let packed = ptq1
                .prepare_prefill_packing(active, &mut panels)
                .ok_or("PTQ1 prepare_prefill_packing must succeed")?;
            let got_pinned = packed
                .dot_rows::<16, true>(row_refs)
                .ok_or("PTQ1 pinned dot_rows must succeed")?;
            let got_source = packed
                .dot_rows::<16, false>(row_refs)
                .ok_or("PTQ1 source dot_rows must succeed")?;
            let ref_tile = ptq1
                .prepare_prefill(active, None)
                .ok_or("PTQ1 reference prepare_prefill must succeed")?;
            let exp_source = ref_tile
                .dot_rows::<16, false>(row_refs)
                .ok_or("PTQ1 reference source dot_rows must succeed")?;
            for r in 0..8 {
                for (t, tok) in active.iter().enumerate() {
                    let expected =
                        scalar_ptq1_pinned_row(row_refs[r], tok).ok_or("scalar finite")?;
                    assert_eq!(got_pinned[r][t].to_bits(), expected.to_bits());
                    assert_eq!(got_source[r][t].to_bits(), exp_source[r][t].to_bits());
                }
                for t in count..16 {
                    assert_eq!(got_pinned[r][t].to_bits(), 0.0_f32.to_bits());
                    assert_eq!(got_source[r][t].to_bits(), 0.0_f32.to_bits());
                }
            }
            if ptq1.has_i8mm() && count >= 2 {
                assert_eq!(panels.len(), (count / 2) * q8_len);
            } else {
                assert!(panels.is_empty());
            }
        }
        let saved = panels.len();
        let bad_tok = vec![
            Q8ActivationBlock {
                scale: f32::INFINITY,
                values: [0; 32],
            };
            q8_len
        ];
        assert!(
            ptq1.prepare_prefill_packing(&[refs[0], bad_tok.as_slice()], &mut panels)
                .is_none()
        );
        assert_eq!(panels.len(), saved);
    }

    if let Some(q8) = Q8Dotprod::detect() {
        let block_count = 17_usize;
        let rows: [Vec<u8>; 8] = std::array::from_fn(|r| {
            let mut row = vec![0_u8; block_count * 34];
            for blk in 0..block_count {
                let off = blk * 34;
                let s = 0x3800_u16.to_le_bytes();
                row[off] = s[0];
                row[off + 1] = s[1];
                for i in 0..32 {
                    let val = i8::from_ne_bytes([
                        u8::try_from((r * 13 + blk * 7 + i * 5) % 9).unwrap_or(0)
                    ]) - 4;
                    row[off + 2 + i] = val.to_ne_bytes()[0];
                }
            }
            row
        });
        let acts: Vec<Vec<Q8ActivationBlock>> = (0..16_usize)
            .map(|t| {
                (0..block_count)
                    .map(|blk| Q8ActivationBlock {
                        scale: if t == 0 { -0.0 } else { 0.25 },
                        values: std::array::from_fn(|i| {
                            i8::from_ne_bytes([
                                u8::try_from((t * 11 + blk * 3 + i * 7) % 11).unwrap_or(0)
                            ]) - 5
                        }),
                    })
                    .collect()
            })
            .collect();
        let row_refs: [&[u8]; 8] = std::array::from_fn(|r| rows[r].as_slice());
        let refs: Vec<&[Q8ActivationBlock]> = acts.iter().map(Vec::as_slice).collect();
        let mut panels: Vec<Q8I8mmPairBlock> = Vec::new();
        for count in [1, 2, 7, 8, 9, 15, 16] {
            let active = &refs[..count];
            let packed = q8
                .prepare_prefill_packing(active, &mut panels)
                .ok_or("Q8 prepare_prefill_packing must succeed")?;
            let got = packed
                .dot_rows::<16>(row_refs)
                .ok_or("Q8 dot_rows must succeed")?;
            for r in 0..8 {
                for (t, tok) in active.iter().enumerate() {
                    let expected = scalar_q8_row(row_refs[r], tok).ok_or("scalar finite")?;
                    assert_eq!(got[r][t].to_bits(), expected.to_bits());
                }
                for t in count..16 {
                    assert_eq!(got[r][t].to_bits(), 0.0_f32.to_bits());
                }
            }
            if q8.has_i8mm() && count >= 2 {
                assert_eq!(panels.len(), (count / 2) * block_count);
            } else {
                assert!(panels.is_empty());
            }
        }
        let saved = panels.len();
        let bad_tok = vec![
            Q8ActivationBlock {
                scale: f32::NAN,
                values: [0; 32],
            };
            block_count
        ];
        assert!(
            q8.prepare_prefill_packing(&[refs[0], bad_tok.as_slice()], &mut panels)
                .is_none()
        );
        assert_eq!(panels.len(), saved);
    }
    Ok(())
}

#[test]
fn ptq1_16rows_pinned_sve_ktiled_zero_ulp_parity() -> Result<(), &'static str> {
    let Some(ptq1) = Ptq1Dotprod::detect() else {
        return Ok(());
    };
    for block_count in [1_usize, 2, 15, 16, 17, 31, 32, 33, 40] {
        let (rows_a, acts) = make_ptq1_fixture(block_count, 97 + block_count);
        let (rows_b, _) = make_ptq1_fixture(block_count, 131 + block_count);
        let rows16: [Vec<u8>; 16] = std::array::from_fn(|r| {
            if r < 8 {
                rows_a[r].clone()
            } else {
                rows_b[r - 8].clone()
            }
        });
        let row_refs16: [&[u8]; 16] = std::array::from_fn(|r| rows16[r].as_slice());
        let packed_act: Vec<Ptq1Activation> = (0..block_count)
            .map(|blk| {
                let base = blk * 4;
                let scales = std::array::from_fn(|g| acts[0][base + g].scale);
                let groups: [&[i8; 32]; 4] = std::array::from_fn(|g| &acts[0][base + g].values);
                Ptq1Activation::from_groups(scales, groups)
            })
            .collect();
        let prepared = ptq1
            .prepare_packed(&packed_act)
            .ok_or("PTQ1 prepare_packed must succeed")?;
        let got = prepared
            .dot_scaled_rows::<16, true>(row_refs16)
            .ok_or("PTQ1 16-row packed pinned must succeed")?;
        for r in 0..16 {
            let expected =
                scalar_ptq1_pinned_row(row_refs16[r], &acts[0]).ok_or("scalar finite")?;
            assert_eq!(
                got[r].to_bits(),
                expected.to_bits(),
                "PTQ1 16-row mismatch (sve={}, blocks={block_count}, r={r})",
                ptq1.has_sve()
            );
        }
        if block_count >= 17 {
            for (bad_row, bad_blk) in [(0, 0), (7, 15), (8, 16), (15, block_count - 1)] {
                let mut bad_rows = rows16.clone();
                let off = bad_blk * 28 + 26;
                bad_rows[bad_row][off..off + 2].copy_from_slice(&0x7c00_u16.to_le_bytes());
                let bad_refs: [&[u8]; 16] = std::array::from_fn(|r| bad_rows[r].as_slice());
                assert!(prepared.dot_scaled_rows::<16, true>(bad_refs).is_none());
            }
        }
    }
    Ok(())
}
