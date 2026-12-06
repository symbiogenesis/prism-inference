//! Direct controls for private GDN staging, independent of SIMD dispatch fallback.

use super::super::{ChunkTokenInput, StateStepInput, dot_scalar, scalar_add_scaled};
use crate::{Result, invalid};

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn values(count: usize) -> Vec<f32> {
    let mut seed = 0x9e37_79b9_u32;
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f32::from_bits((seed & 0x807f_ffff) | 0x3d00_0000)
        })
        .collect()
}

fn mutable_rows<const ROWS: usize>(state: &mut [f32], width: usize) -> Result<[&mut [f32]; ROWS]> {
    state
        .chunks_exact_mut(width)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| invalid("invalid test row geometry"))
}

fn oracle_row(
    state: &mut [f32],
    inputs: &[ChunkTokenInput<'_>],
    row: usize,
    stride: usize,
    output: &mut [f32],
) -> Result<()> {
    for (token, input) in inputs.iter().enumerate() {
        for element in &mut *state {
            *element *= input.decay;
        }
        let dot = dot_scalar(state, input.key)?;
        let delta = (input.value[row] - dot) * input.beta;
        scalar_add_scaled(state, input.key, delta)?;
        output[token * stride + row] = dot_scalar(state, input.query)? * 0.125;
    }
    Ok(())
}

#[test]
fn pinned_gdn_temporal_pipeline_fuses_distinct_tokens_and_preserves_group_bits() -> Result<()> {
    for width in [16, 128, 144, 256] {
        let previous = values(8 * width);
        let mut key = values(3 * width);
        key.rotate_left(width / 2);
        let mut query = values(3 * width);
        query.reverse();
        let value = values(3 * width);
        let inputs: Vec<_> = key
            .chunks_exact(width)
            .zip(query.chunks_exact(width))
            .zip(value.chunks_exact(width))
            .enumerate()
            .map(|(token, ((key, query), value))| ChunkTokenInput {
                query,
                key,
                value,
                decay: [0.875, -0.0, 0.625][token],
                beta: [0.625, -0.25, 1.0][token],
            })
            .collect();
        let source = std::array::from_fn(|row| &previous[row * width..(row + 1) * width]);
        let mut expected = previous.clone();
        let mut expected_output = vec![-7.0; 3 * width];
        for (row, state) in expected.chunks_exact_mut(width).enumerate() {
            oracle_row(state, &inputs, row, width, &mut expected_output)?;
        }
        let mut actual = vec![-5.0; previous.len()];
        let mut output = vec![-7.0; 3 * width];
        assert!(super::step_eight_rows_tokens_from(
            source,
            mutable_rows(&mut actual, width)?,
            &inputs,
            0,
            width,
            0.125,
            &mut output,
        ));
        assert_eq!(bits(&actual), bits(&expected));
        assert_eq!(bits(&output), bits(&expected_output));
        let mut in_place = previous.clone();
        assert!(super::step_eight_rows_tokens_in_place(
            mutable_rows(&mut in_place, width)?,
            &inputs,
            0,
        ));
        assert_eq!(bits(&in_place), bits(&expected));

        // Refuse a late query or next-key failure before any external state
        // or output changes. A late value failure in the last row exercises
        // the same boundary after the earlier pairs have completed.
        for failure in 0..3 {
            let mut poisoned = vec![0.0; width];
            let mut bad = inputs.clone();
            match failure {
                0 => {
                    poisoned[width - 1] = f32::NAN;
                    bad[2].query = &poisoned;
                }
                1 => {
                    poisoned[width - 1] = f32::NAN;
                    bad[2].key = &poisoned;
                }
                _ => {
                    poisoned[7] = f32::NAN;
                    bad[2].value = &poisoned;
                }
            }
            let mut actual = vec![-5.0; previous.len()];
            let mut output = vec![-7.0; 3 * width];
            assert!(!super::step_eight_rows_tokens_from(
                source,
                mutable_rows(&mut actual, width)?,
                &bad,
                0,
                width,
                0.125,
                &mut output,
            ));
            assert_eq!(bits(&actual), bits(&vec![-5.0; previous.len()]));
            assert_eq!(bits(&output), bits(&vec![-7.0; 3 * width]));
            let mut in_place = previous.clone();
            assert!(!super::step_eight_rows_tokens_in_place(
                mutable_rows(&mut in_place, width)?,
                &bad,
                0,
            ));
            assert_eq!(bits(&in_place), bits(&previous));
        }
    }
    Ok(())
}

fn decode_oracle(
    state: &mut [f32],
    key: &[f32],
    query: &[f32],
    decay: f32,
    value: f32,
    beta: f32,
) -> Result<f32> {
    for element in &mut *state {
        *element *= decay;
    }
    let dot = dot_scalar(state, key)?;
    let delta = (value - dot) * beta;
    scalar_add_scaled(state, key, delta)?;
    dot_scalar(state, query)
}

#[test]
fn x1_provisional_gdn_native_path_matches_independent_rows_without_fallback() -> Result<()> {
    let neon = fearless_simd::Level::baseline()
        .as_neon()
        .ok_or_else(|| invalid("baseline NEON was unavailable"))?;
    for width in [16, 112, 128, 144, 240, 256] {
        let previous = values(8 * width);
        let key = values(width);
        let mut query = values(width);
        query.reverse();
        let mut expected = previous.clone();
        let mut expected_output = [0.0; 8];
        for (state, output) in expected.chunks_exact_mut(width).zip(&mut expected_output) {
            *output = decode_oracle(state, &key, &query, 0.875, 0.125, 0.625)?;
        }
        let mut actual = vec![f32::NAN; previous.len()];
        let output = super::step_eight_rows_into(
            neon,
            std::array::from_fn(|row| &previous[row * width..(row + 1) * width]),
            &mut mutable_rows(&mut actual, width)?,
            &key,
            &query,
            0.875,
            [0.125; 8],
            0.625,
        )
        .ok_or_else(|| invalid("provisional native path declined finite supported rows"))?;
        assert_eq!(bits(&actual), bits(&expected));
        assert_eq!(output.map(f32::to_bits), expected_output.map(f32::to_bits));
    }
    Ok(())
}

#[test]
fn x1_provisional_gdn_native_late_failure_rejects_dirty_rows() -> Result<()> {
    let neon = fearless_simd::Level::baseline()
        .as_neon()
        .ok_or_else(|| invalid("baseline NEON was unavailable"))?;
    let width = 128;
    let previous = values(8 * width);
    let frozen = bits(&previous);
    let key = values(width);
    let query = values(width);
    let source = std::array::from_fn(|row| &previous[row * width..(row + 1) * width]);
    let mut actual = vec![f32::NAN; previous.len()];
    let mut inputs = [0.125; 8];
    inputs[7] = f32::NAN;
    assert!(
        super::step_eight_rows_into(
            neon,
            source,
            &mut mutable_rows(&mut actual, width)?,
            &key,
            &query,
            0.875,
            inputs,
            0.625,
        )
        .is_none()
    );
    // A completed first update phase is still only disposable scratch.
    assert!(actual[..4 * width].iter().all(|value| value.is_finite()));
    assert_eq!(bits(&previous), frozen);
    let mut expected = previous.clone();
    let mut expected_output = [0.0; 8];
    for (state, output) in expected.chunks_exact_mut(width).zip(&mut expected_output) {
        *output = decode_oracle(state, &key, &query, 0.875, 0.125, 0.625)?;
    }
    assert_eq!(bits(&actual[..4 * width]), bits(&expected[..4 * width]));
    let output = super::step_eight_rows_into(
        neon,
        source,
        &mut mutable_rows(&mut actual, width)?,
        &key,
        &query,
        0.875,
        [0.125; 8],
        0.625,
    )
    .ok_or_else(|| invalid("native retry declined valid source rows"))?;
    assert_eq!(bits(&actual), bits(&expected));
    assert_eq!(output.map(f32::to_bits), expected_output.map(f32::to_bits));
    assert_eq!(bits(&previous), frozen);
    Ok(())
}

#[test]
fn pinned_gdn_decode_capacities_match_independent_scalar_bits() -> Result<()> {
    for width in [16, 112, 128, 144, 240, 256] {
        let mut previous = values(width);
        previous[0] = -0.0;
        previous[1] = f32::from_bits(1);
        previous[2] = -f32::MIN_POSITIVE;
        let key = values(width);
        let mut query = values(width);
        query.reverse();
        for (decay, value, beta) in [
            (0.875, 0.125, 0.625),
            (0.0, -0.0, 0.0),
            (-0.0, 0.125, -0.0),
            (-0.25, -0.25, 1.0),
        ] {
            let mut expected = previous.clone();
            let expected_output = decode_oracle(&mut expected, &key, &query, decay, value, beta)?;
            let mut actual = vec![-5.0; width];
            let actual_output =
                super::step_row_from(&previous, &mut actual, &key, &query, decay, value, beta)
                    .ok_or_else(|| invalid("baseline NEON decode was not selected"))??;
            assert_eq!(bits(&actual), bits(&expected));
            assert_eq!(actual_output.to_bits(), expected_output.to_bits());
            let mut in_place = previous.clone();
            let in_place_output =
                super::step_row_in_place(&mut in_place, &key, &query, decay, value, beta)
                    .ok_or_else(|| invalid("baseline NEON decode was not selected"))??;
            assert_eq!(bits(&in_place), bits(&expected));
            assert_eq!(in_place_output.to_bits(), expected_output.to_bits());
        }
    }
    Ok(())
}

#[test]
fn pinned_gdn_decode_capacities_preserve_failure_and_refusal_bits() -> Result<()> {
    for width in [16, 128, 144, 256] {
        for failure in 0..3 {
            let previous = values(width);
            let mut key = values(width);
            let mut query = values(width);
            let value = if failure == 1 { f32::MAX } else { 0.125 };
            match failure {
                0 => key[width - 1] = f32::NAN,
                1 => key[width / 2] = 2.0,
                _ => query[width - 1] = f32::NAN,
            }
            let mut expected = previous.clone();
            assert!(decode_oracle(&mut expected, &key, &query, 0.875, value, 1.0).is_err());
            let mut actual = vec![-5.0; width];
            let result =
                super::step_row_from(&previous, &mut actual, &key, &query, 0.875, value, 1.0)
                    .ok_or_else(|| invalid("baseline NEON decode was not selected"))?;
            assert!(result.is_err());
            assert_eq!(bits(&actual), bits(&expected));
            let mut in_place = previous;
            let result = super::step_row_in_place(&mut in_place, &key, &query, 0.875, value, 1.0)
                .ok_or_else(|| invalid("baseline NEON decode was not selected"))?;
            assert!(result.is_err());
            assert_eq!(bits(&in_place), bits(&expected));
        }
    }
    for width in [0, 1, 15, 17, 127, 129, 255, 257, 272] {
        let previous = values(width);
        let key = values(width);
        let query = values(width);
        let mut actual = vec![-5.0; width];
        let original = bits(&actual);
        assert!(
            super::step_row_from(&previous, &mut actual, &key, &query, 0.875, 0.125, 0.625)
                .is_none()
        );
        assert_eq!(bits(&actual), original);
        assert!(super::step_row_in_place(&mut actual, &key, &query, 0.875, 0.125, 0.625).is_none());
        assert_eq!(bits(&actual), original);
    }
    Ok(())
}

fn grouped_decode(
    previous: &[f32],
    state: &mut [f32],
    rows: usize,
    width: usize,
    key: &[f32],
    query: &[f32],
    token_values: &[f32],
) -> Result<Option<Vec<f32>>> {
    Ok(if rows == 4 {
        super::step_four_rows_from(
            std::array::from_fn(|row| &previous[row * width..(row + 1) * width]),
            mutable_rows(state, width)?,
            key,
            query,
            0.875,
            std::array::from_fn(|row| token_values[row]),
            0.625,
        )
        .map(Vec::from)
    } else {
        super::step_eight_rows_from(
            std::array::from_fn(|row| &previous[row * width..(row + 1) * width]),
            mutable_rows(state, width)?,
            key,
            query,
            0.875,
            std::array::from_fn(|row| token_values[row]),
            0.625,
        )
        .map(Vec::from)
    })
}

#[test]
fn pinned_gdn_grouped_decode_capacities_match_independent_scalar_bits() -> Result<()> {
    for width in [16, 128, 144, 256] {
        let key = values(width);
        let mut query = values(width);
        query.reverse();
        for rows in [4, 8] {
            let mut previous = values(width * rows);
            previous[0] = -0.0;
            previous[1] = f32::from_bits(1);
            let token_values = values(rows);
            let mut expected = previous.clone();
            let expected_output = expected
                .chunks_exact_mut(width)
                .zip(&token_values)
                .map(|(state, &value)| decode_oracle(state, &key, &query, 0.875, value, 0.625))
                .collect::<Result<Vec<_>>>()?;
            let mut actual = vec![-5.0; width * rows];
            let actual_output = grouped_decode(
                &previous,
                &mut actual,
                rows,
                width,
                &key,
                &query,
                &token_values,
            )?
            .ok_or_else(|| invalid("baseline NEON grouped decode was not selected"))?;
            assert_eq!(bits(&actual), bits(&expected));
            assert_eq!(bits(&actual_output), bits(&expected_output));
        }
    }
    Ok(())
}

#[test]
fn pinned_gdn_grouped_decode_capacities_keep_failure_atomic() -> Result<()> {
    for width in [128, 144] {
        for rows in [4, 8] {
            for failure in 0..3 {
                let previous = values(width * rows);
                let mut key = values(width);
                let mut query = values(width);
                let mut token_values = values(rows);
                match failure {
                    0 => key[width - 1] = f32::NAN,
                    1 => {
                        token_values[rows - 1] = f32::MAX;
                        key[width / 2] = 2.0;
                    }
                    _ => query[width - 1] = f32::NAN,
                }
                let mut actual = vec![-5.0; width * rows];
                let original = bits(&actual);
                assert!(
                    grouped_decode(
                        &previous,
                        &mut actual,
                        rows,
                        width,
                        &key,
                        &query,
                        &token_values,
                    )?
                    .is_none()
                );
                assert_eq!(bits(&actual), original);
            }
        }
    }
    for width in [129, 272] {
        for rows in [4, 8] {
            let previous = values(width * rows);
            let key = values(width);
            let query = values(width);
            let token_values = values(rows);
            let mut actual = vec![-5.0; width * rows];
            let original = bits(&actual);
            assert!(
                grouped_decode(
                    &previous,
                    &mut actual,
                    rows,
                    width,
                    &key,
                    &query,
                    &token_values,
                )?
                .is_none()
            );
            assert_eq!(bits(&actual), original);
        }
    }
    Ok(())
}

fn grouped_from(
    previous: &[f32],
    state: &mut [f32],
    rows: usize,
    width: usize,
    inputs: &[ChunkTokenInput<'_>],
    output: &mut [f32],
) -> Result<bool> {
    Ok(if rows == 4 {
        super::step_four_rows_tokens_from(
            std::array::from_fn(|row| &previous[row * width..(row + 1) * width]),
            mutable_rows(state, width)?,
            inputs,
            0,
            width,
            0.125,
            output,
        )
    } else {
        super::step_eight_rows_tokens_from(
            std::array::from_fn(|row| &previous[row * width..(row + 1) * width]),
            mutable_rows(state, width)?,
            inputs,
            0,
            width,
            0.125,
            output,
        )
    })
}

fn grouped_in_place(
    state: &mut [f32],
    rows: usize,
    width: usize,
    inputs: &[ChunkTokenInput<'_>],
) -> Result<bool> {
    Ok(if rows == 4 {
        super::step_four_rows_tokens_in_place(mutable_rows(state, width)?, inputs, 0)
    } else {
        super::step_eight_rows_tokens_in_place(mutable_rows(state, width)?, inputs, 0)
    })
}

#[test]
fn pinned_gdn_grouped_finite_masks_keep_late_failures_atomic() -> Result<()> {
    for width in [128, 144, 256] {
        for rows in [4, 8] {
            for failure_row in [0, rows - 1] {
                for failure_lane in [0, width - 1] {
                    for failure in 0..4 {
                        let mut previous = vec![0.25; width * rows];
                        let key = vec![0.0; width];
                        let query = vec![0.125; width];
                        let token_values = vec![0.125; width];
                        let mut failing_key = key.clone();
                        let mut failing_query = query.clone();
                        let mut failing_values = token_values.clone();
                        match failure {
                            0 => failing_key[failure_lane] = f32::NAN,
                            1 => {
                                // Finite decay and key dot; the update overflows
                                // only in the selected row and vector lane.
                                failing_key[failure_lane] = 4.0;
                                failing_values[failure_row] = f32::MAX;
                            }
                            2 => {
                                // Decay remains finite; the key dot overflows.
                                previous[failure_row * width + failure_lane] = f32::MAX;
                                failing_key[failure_lane] = 4.0;
                            }
                            _ => failing_query.fill(f32::MAX),
                        }
                        let mut decode_state = vec![-5.0; width * rows];
                        let untouched = bits(&decode_state);
                        assert!(
                            grouped_decode(
                                &previous,
                                &mut decode_state,
                                rows,
                                width,
                                &failing_key,
                                &failing_query,
                                &failing_values,
                            )?
                            .is_none()
                        );
                        assert_eq!(bits(&decode_state), untouched);

                        for count in [1, 8, 32] {
                            let ordinary = ChunkTokenInput {
                                query: &query,
                                key: &key,
                                value: &token_values,
                                decay: 1.0,
                                beta: 0.625,
                            };
                            let mut inputs = vec![ordinary; count];
                            inputs[count - 1] = ChunkTokenInput {
                                query: &failing_query,
                                key: &failing_key,
                                value: &failing_values,
                                ..ordinary
                            };
                            let mut state = vec![-5.0; width * rows];
                            let mut output = vec![-3.0; width * count];
                            let original_output = bits(&output);
                            assert!(!grouped_from(
                                &previous,
                                &mut state,
                                rows,
                                width,
                                &inputs,
                                &mut output,
                            )?);
                            assert_eq!(bits(&state), untouched);
                            assert_eq!(bits(&output), original_output);
                            let mut in_place = previous.clone();
                            assert!(!grouped_in_place(&mut in_place, rows, width, &inputs)?);
                            assert_eq!(bits(&in_place), bits(&previous));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn pinned_gdn_grouped_finite_masks_replay_original_row_failure_bits() -> Result<()> {
    for width in [128, 144] {
        for rows in [4, 8] {
            for failure_row in [0, rows - 1] {
                let previous = values(width * rows);
                let query = values(width);
                let key = values(width);
                let token_values = values(width);
                let mut failing_key = key.clone();
                failing_key[width - 1] = 4.0;
                let mut failing_values = token_values.clone();
                failing_values[failure_row] = f32::MAX;
                let ordinary = ChunkTokenInput {
                    query: &query,
                    key: &key,
                    value: &token_values,
                    decay: 0.875,
                    beta: 0.625,
                };
                let inputs = [
                    ordinary,
                    ordinary,
                    ChunkTokenInput {
                        key: &failing_key,
                        value: &failing_values,
                        ..ordinary
                    },
                ];
                let mut expected = vec![-5.0; width * rows];
                let mut expected_output = vec![-3.0; width * inputs.len()];
                let mut failed = false;
                for row in 0..rows {
                    let range = row * width..(row + 1) * width;
                    expected[range.clone()].copy_from_slice(&previous[range.clone()]);
                    if oracle_row(
                        &mut expected[range],
                        &inputs,
                        row,
                        width,
                        &mut expected_output,
                    )
                    .is_err()
                    {
                        failed = true;
                        break;
                    }
                }
                assert!(failed);
                let mut actual = vec![-5.0; width * rows];
                let mut actual_output = vec![-3.0; width * inputs.len()];
                let result = if rows == 4 {
                    super::super::step_four_rows_tokens_from(
                        std::array::from_fn(|row| &previous[row * width..(row + 1) * width]),
                        mutable_rows(&mut actual, width)?,
                        &inputs,
                        0,
                        width,
                        0.125,
                        &mut actual_output,
                    )
                } else {
                    super::super::step_eight_rows_tokens_from(
                        std::array::from_fn(|row| &previous[row * width..(row + 1) * width]),
                        mutable_rows(&mut actual, width)?,
                        &inputs,
                        0,
                        width,
                        0.125,
                        &mut actual_output,
                    )
                };
                assert!(result.is_err());
                assert_eq!(bits(&actual), bits(&expected));
                assert_eq!(bits(&actual_output), bits(&expected_output));
            }
        }
    }
    Ok(())
}

#[test]
fn pinned_gdn_staged_rows_match_independent_scalar_bits() -> Result<()> {
    for width in [16, 64, 112, 128, 144, 240, 256] {
        let query = values(width);
        let mut key = values(width);
        key.reverse();
        let mut token_values = values(width);
        token_values[0] = -0.0;
        for count in [0, 1, 3, 8, 16, 32, 64] {
            let inputs: Vec<ChunkTokenInput<'_>> = (0..count)
                .map(|token| ChunkTokenInput {
                    query: &query,
                    key: &key,
                    value: &token_values,
                    decay: [0.875, -0.0, 0.5, -0.25][token % 4],
                    beta: [0.625, 0.0, -0.0, 0.375][token % 4],
                })
                .collect();
            for rows in [4, 8] {
                let previous = values(width * rows);
                let mut expected = previous.clone();
                let mut expected_output = vec![-3.0; width * count];
                for (row, state) in expected.chunks_exact_mut(width).enumerate() {
                    oracle_row(state, &inputs, row, width, &mut expected_output)?;
                }
                let mut actual = vec![-5.0; width * rows];
                let mut actual_output = vec![-3.0; width * count];
                assert!(grouped_from(
                    &previous,
                    &mut actual,
                    rows,
                    width,
                    &inputs,
                    &mut actual_output,
                )?);
                assert_eq!(bits(&actual), bits(&expected));
                assert_eq!(bits(&actual_output), bits(&expected_output));
                let mut in_place = previous;
                assert!(grouped_in_place(&mut in_place, rows, width, &inputs)?);
                assert_eq!(bits(&in_place), bits(&expected));
            }
        }
    }
    Ok(())
}

#[test]
fn pinned_gdn_staged_group_failure_keeps_destinations_untouched() -> Result<()> {
    for width in [128, 144] {
        let query = values(width);
        let key = values(width);
        let token_values = values(width);
        for rows in [4, 8] {
            for failure in 0..3 {
                let mut failing_query = query.clone();
                let mut failing_key = key.clone();
                let mut failing_values = token_values.clone();
                match failure {
                    0 => failing_key[width - 1] = f32::NAN,
                    1 => {
                        failing_values[rows - 1] = f32::MAX;
                        failing_key[21] = 2.0;
                    }
                    _ => failing_query[width - 1] = f32::NAN,
                }
                let ordinary = ChunkTokenInput {
                    query: &query,
                    key: &key,
                    value: &token_values,
                    decay: 0.875,
                    beta: 0.625,
                };
                let inputs = [
                    ordinary,
                    ordinary,
                    ChunkTokenInput {
                        query: &failing_query,
                        key: &failing_key,
                        value: &failing_values,
                        beta: 1.0,
                        ..ordinary
                    },
                ];
                let previous = values(width * rows);
                let mut state = vec![-5.0; width * rows];
                let original_state = bits(&state);
                let mut output = vec![-3.0; width * inputs.len()];
                let original_output = bits(&output);
                assert!(!grouped_from(
                    &previous,
                    &mut state,
                    rows,
                    width,
                    &inputs,
                    &mut output,
                )?);
                assert_eq!(bits(&state), original_state);
                assert_eq!(bits(&output), original_output);
                let mut in_place = previous.clone();
                assert!(!grouped_in_place(&mut in_place, rows, width, &inputs)?);
                assert_eq!(bits(&in_place), bits(&previous));
            }
        }
    }
    Ok(())
}

#[test]
fn pinned_gdn_staged_single_row_retains_late_failure_bits() -> Result<()> {
    for width in [16, 128, 144, 256] {
        for failure in 0..3 {
            let previous = values(width);
            let query = values(width);
            let key = values(width);
            let token_values = values(width);
            let mut failing_query = query.clone();
            let mut failing_key = key.clone();
            let mut failing_values = token_values.clone();
            match failure {
                0 => failing_key[width - 1] = f32::NAN,
                1 => {
                    failing_values[0] = f32::MAX;
                    failing_key[width / 2] = 2.0;
                }
                _ => failing_query[width - 1] = f32::NAN,
            }
            let ordinary = ChunkTokenInput {
                query: &query,
                key: &key,
                value: &token_values,
                decay: 0.875,
                beta: 0.625,
            };
            let inputs = [
                ordinary,
                ordinary,
                ChunkTokenInput {
                    query: &failing_query,
                    key: &failing_key,
                    value: &failing_values,
                    beta: 1.0,
                    ..ordinary
                },
            ];
            let mut expected = previous.clone();
            let mut expected_output = vec![-3.0; width * inputs.len()];
            assert!(oracle_row(&mut expected, &inputs, 0, width, &mut expected_output).is_err());
            let mut actual = vec![-5.0; width];
            let mut actual_output = vec![-3.0; width * inputs.len()];
            let result = super::step_row_tokens_from(
                &previous,
                &mut actual,
                &inputs,
                0,
                width,
                0.125,
                &mut actual_output,
            )
            .ok_or_else(|| invalid("baseline NEON control was not selected"))?;
            assert!(result.is_err());
            assert_eq!(bits(&actual), bits(&expected));
            assert_eq!(bits(&actual_output), bits(&expected_output));
        }
    }
    Ok(())
}

#[test]
fn pinned_gdn_multitoken_single_row_capacities_match_independent_scalar_bits() -> Result<()> {
    for width in [16, 112, 128, 144, 240, 256] {
        let key = values(width);
        let mut query = values(width);
        query.reverse();
        let token_values = [-0.0];
        for count in [0, 1, 3, 8, 16, 32, 64] {
            let inputs: Vec<ChunkTokenInput<'_>> = (0..count)
                .map(|token| ChunkTokenInput {
                    query: &query,
                    key: &key,
                    value: &token_values,
                    decay: [0.875, -0.0, 0.5, -0.25][token % 4],
                    beta: [0.625, 0.0, -0.0, 0.375][token % 4],
                })
                .collect();
            let mut previous = values(width);
            previous[0] = -0.0;
            previous[1] = f32::from_bits(1);
            let mut expected = previous.clone();
            let mut expected_output = vec![-3.0; count * 3];
            oracle_row(&mut expected, &inputs, 0, 3, &mut expected_output)?;
            let mut actual = vec![-5.0; width];
            let mut actual_output = vec![-3.0; count * 3];
            super::step_row_tokens_from(
                &previous,
                &mut actual,
                &inputs,
                0,
                3,
                0.125,
                &mut actual_output,
            )
            .ok_or_else(|| invalid("baseline NEON multi-token control was not selected"))??;
            assert_eq!(bits(&actual), bits(&expected));
            assert_eq!(bits(&actual_output), bits(&expected_output));
        }
    }
    Ok(())
}

#[test]
fn pinned_gdn_multitoken_capacities_preserve_refusal() -> Result<()> {
    for width in [1, 15, 17, 127, 129, 255, 257, 272] {
        let previous = values(width);
        let mut actual = vec![-5.0; width];
        let before = bits(&actual);
        let mut output = [-3.0; 3];
        assert!(
            super::step_row_tokens_from(&previous, &mut actual, &[], 0, 1, 0.125, &mut output,)
                .is_none()
        );
        assert_eq!(bits(&actual), before);
        assert_eq!(output, [-3.0; 3]);
        for rows in [4, 8] {
            let previous = values(width * rows);
            let mut actual = vec![-5.0; width * rows];
            let before = bits(&actual);
            assert!(!grouped_from(
                &previous,
                &mut actual,
                rows,
                width,
                &[],
                &mut output,
            )?);
            assert_eq!(bits(&actual), before);
            assert!(!grouped_in_place(&mut actual, rows, width, &[])?);
            assert_eq!(bits(&actual), before);
            assert_eq!(output, [-3.0; 3]);
        }
    }
    for width in [128, 144] {
        let key = values(width);
        let query = values(width);
        let token_values = values(width);
        let inputs = [ChunkTokenInput {
            query: &query,
            key: &key,
            value: &token_values,
            decay: 0.875,
            beta: 0.625,
        }; 65];
        for rows in [4, 8] {
            let previous = values(width * rows);
            let mut actual = vec![-5.0; width * rows];
            let before = bits(&actual);
            let mut output = vec![-3.0; 65 * width];
            let before_output = bits(&output);
            assert!(!grouped_from(
                &previous,
                &mut actual,
                rows,
                width,
                &inputs,
                &mut output,
            )?);
            assert_eq!(bits(&actual), before);
            assert!(!grouped_in_place(&mut actual, rows, width, &inputs)?);
            assert_eq!(bits(&actual), before);
            assert_eq!(bits(&output), before_output);
        }
    }
    Ok(())
}

#[test]
fn x1_gdn_four_row_phases_keep_eight_row_temporal_bits() -> Result<()> {
    for width in [16, 112, 128, 144, 256] {
        let mut actual = values(width * 8);
        actual[0] = -0.0;
        actual[4 * width] = f32::from_bits(1);
        actual[7 * width] = -f32::MIN_POSITIVE;
        let mut expected = actual.clone();
        let mut key = values(width);
        let mut query = values(width);
        query.reverse();
        for token in 0..8 {
            key.rotate_left(1);
            query.rotate_right(1);
            let decay = [0.875, -0.0, -0.25, 1.0][token % 4];
            let beta = [0.625, 0.0, -0.0, 0.375][token % 4];
            let token_values: [f32; 8] =
                std::array::from_fn(|row| if row == token { -0.0 } else { key[row % width] });
            let expected_output = expected
                .chunks_exact_mut(width)
                .zip(token_values)
                .map(|(state, value)| decode_oracle(state, &key, &query, decay, value, beta))
                .collect::<Result<Vec<_>>>()?;
            let previous = actual;
            actual = vec![-5.0; width * 8];
            let output = super::step_eight_rows_from(
                std::array::from_fn(|row| &previous[row * width..(row + 1) * width]),
                mutable_rows(&mut actual, width)?,
                &key,
                &query,
                decay,
                token_values,
                beta,
            )
            .ok_or_else(|| invalid("four-row GDN arithmetic phases were not selected"))?;
            assert_eq!(bits(&actual), bits(&expected));
            assert_eq!(bits(&output), bits(&expected_output));
        }
    }
    Ok(())
}

#[test]
fn x1_gdn_second_four_row_phase_keeps_atomic_refusal_and_scalar_failure_bits() -> Result<()> {
    for width in [16, 128, 144, 256] {
        for failing_row in [4, 7] {
            for failure in 0..3 {
                let mut previous = vec![0.0; width * 8];
                let mut key = vec![0.0; width];
                let mut query = vec![0.0; width];
                let mut token_values = [0.0; 8];
                match failure {
                    0 => {
                        previous[(failing_row + 1) * width - 1] = f32::MAX;
                        key[width - 1] = 4.0;
                    }
                    1 => {
                        token_values[failing_row] = f32::MAX;
                        key[width - 1] = 4.0;
                    }
                    _ => {
                        token_values[failing_row] = 1.0;
                        key.fill(1.0);
                        query.fill(f32::MAX);
                    }
                }
                let previous_rows =
                    std::array::from_fn(|row| &previous[row * width..(row + 1) * width]);
                let mut state = vec![-5.0; width * 8];
                let untouched = bits(&state);
                assert!(
                    super::step_eight_rows_from(
                        previous_rows,
                        mutable_rows(&mut state, width)?,
                        &key,
                        &query,
                        1.0,
                        token_values,
                        1.0,
                    )
                    .is_none()
                );
                assert_eq!(bits(&state), untouched);

                // The public parent replays every row from immutable previous
                // state after refusal. Compare the exact finite prefix, failing
                // row and untouched later rows with independent scalar steps.
                let mut expected = state.clone();
                let mut failed = false;
                for (row, target) in expected.chunks_exact_mut(width).enumerate() {
                    target.copy_from_slice(previous_rows[row]);
                    if decode_oracle(target, &key, &query, 1.0, token_values[row], 1.0).is_err() {
                        failed = true;
                        break;
                    }
                }
                assert!(failed);
                assert!(
                    super::super::step_eight_rows_from(
                        previous_rows,
                        mutable_rows(&mut state, width)?,
                        &key,
                        &query,
                        1.0,
                        token_values,
                        1.0,
                    )
                    .is_err()
                );
                assert_eq!(bits(&state), bits(&expected));
            }
        }
    }
    Ok(())
}

#[test]
fn x1_gdn_prefill_four_row_phases_match_scalar_and_repeated_decode_bits() -> Result<()> {
    for width in [16, 112, 128, 144, 256] {
        for count in [1, 2, 7, 32, 64] {
            let keys: Vec<_> = (0..count)
                .map(|token| {
                    let mut key = values(width);
                    key.rotate_left(token % width);
                    key
                })
                .collect();
            let queries: Vec<_> = (0..count)
                .map(|token| {
                    let mut query = values(width);
                    query.rotate_right((token + 1) % width);
                    query
                })
                .collect();
            let token_values: Vec<_> = (0..count)
                .map(|token| {
                    let mut value = values(8);
                    value[token % 8] = -0.0;
                    value
                })
                .collect();
            let inputs: Vec<_> = (0..count)
                .map(|token| ChunkTokenInput {
                    key: &keys[token],
                    query: &queries[token],
                    value: &token_values[token],
                    decay: [0.875, -0.0, -0.25, 1.0][token % 4],
                    beta: [0.625, 0.0, -0.0, 0.375][token % 4],
                })
                .collect();
            let mut previous = values(width * 8);
            previous[0] = -0.0;
            previous[4 * width] = f32::from_bits(1);
            previous[8 * width - 1] = -f32::MIN_POSITIVE;
            let mut expected = previous.clone();
            let mut expected_output = vec![-3.0; count * width];
            for (row, state) in expected.chunks_exact_mut(width).enumerate() {
                oracle_row(state, &inputs, row, width, &mut expected_output)?;
            }
            let mut repeated = previous.clone();
            for (token, input) in inputs.iter().enumerate() {
                let before = repeated;
                repeated = vec![-5.0; width * 8];
                let output = super::step_eight_rows_from(
                    std::array::from_fn(|row| &before[row * width..(row + 1) * width]),
                    mutable_rows(&mut repeated, width)?,
                    input.key,
                    input.query,
                    input.decay,
                    std::array::from_fn(|row| input.value[row]),
                    input.beta,
                )
                .ok_or_else(|| invalid("eight-row decode control refused"))?;
                let expected = &expected_output[token * width..token * width + 8];
                assert_eq!(bits(&output.map(|value| value * 0.125)), bits(expected));
            }
            assert_eq!(bits(&repeated), bits(&expected));
            let mut actual = vec![-5.0; width * 8];
            let mut output = vec![-3.0; count * width];
            assert!(grouped_from(
                &previous,
                &mut actual,
                8,
                width,
                &inputs,
                &mut output
            )?);
            assert_eq!(bits(&actual), bits(&expected));
            assert_eq!(bits(&output), bits(&expected_output));
            let mut in_place = previous;
            assert!(grouped_in_place(&mut in_place, 8, width, &inputs)?);
            assert_eq!(bits(&in_place), bits(&expected));
        }
    }
    Ok(())
}

#[test]
fn x1_gdn_prefill_second_phase_late_failure_keeps_all_destinations_untouched() -> Result<()> {
    for width in [16, 128, 144, 256] {
        for failing_row in [4, 7] {
            for failing_token in [0, 2, 6] {
                for failure in 0..3 {
                    let count = 7;
                    let mut previous = vec![0.0; width * 8];
                    let mut keys = vec![vec![0.0; width]; count];
                    let mut queries = vec![vec![0.0; width]; count];
                    let mut token_values = vec![[0.0; 8]; count];
                    match failure {
                        0 => {
                            previous[(failing_row + 1) * width - 1] = f32::MAX;
                            keys[failing_token][width - 1] = 4.0;
                        }
                        1 => {
                            token_values[failing_token][failing_row] = f32::MAX;
                            keys[failing_token][width - 1] = 4.0;
                        }
                        _ => {
                            token_values[failing_token][failing_row] = 1.0;
                            keys[failing_token].fill(1.0);
                            queries[failing_token].fill(f32::MAX);
                        }
                    }
                    let inputs: Vec<_> = (0..count)
                        .map(|token| ChunkTokenInput {
                            key: &keys[token],
                            query: &queries[token],
                            value: &token_values[token],
                            decay: 1.0,
                            beta: if token == failing_token { 1.0 } else { 0.0 },
                        })
                        .collect();
                    let mut oracle =
                        previous[failing_row * width..(failing_row + 1) * width].to_vec();
                    assert!(
                        oracle_row(
                            &mut oracle,
                            &inputs,
                            failing_row,
                            width,
                            &mut vec![-3.0; count * width]
                        )
                        .is_err()
                    );
                    let mut actual = vec![-5.0; width * 8];
                    let untouched = bits(&actual);
                    let mut output = vec![-3.0; count * width];
                    let untouched_output = bits(&output);
                    assert!(!grouped_from(
                        &previous,
                        &mut actual,
                        8,
                        width,
                        &inputs,
                        &mut output
                    )?);
                    assert_eq!(bits(&actual), untouched);
                    assert_eq!(bits(&output), untouched_output);
                    let mut in_place = previous.clone();
                    assert!(!grouped_in_place(&mut in_place, 8, width, &inputs)?);
                    assert_eq!(bits(&in_place), bits(&previous));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn pinned_gdn_dot_pair_four_and_eight_rows_match_scalar_zero_ulp() -> Result<()> {
    for width in [1, 15, 16, 17, 32, 64, 128, 131] {
        let mut raw_states = values(width * 8);
        let mut first = values(width);
        let mut second = values(width);
        for (i, elem) in raw_states.iter_mut().enumerate() {
            if i % 5 == 0 {
                *elem = -*elem;
            }
        }
        raw_states[0] = -0.0;
        first[width - 1] = -first[width - 1];
        second[0] = f32::from_bits(1);

        let rows8: [&[f32]; 8] = std::array::from_fn(|r| &raw_states[r * width..(r + 1) * width]);
        let rows4: [&[f32]; 4] = [rows8[0], rows8[1], rows8[2], rows8[3]];

        let pairs4 = super::dot_pair_four_rows(rows4, &first, &second)
            .ok_or_else(|| invalid("baseline NEON was unavailable"))?;
        for (r, &row) in rows4.iter().enumerate() {
            let exp0 = dot_scalar(row, &first)?;
            let exp1 = dot_scalar(row, &second)?;
            assert_eq!(
                pairs4[r].0.to_bits(),
                exp0.to_bits(),
                "4-row width={width} r={r}"
            );
            assert_eq!(
                pairs4[r].1.to_bits(),
                exp1.to_bits(),
                "4-row width={width} r={r}"
            );
        }

        let pairs8 = super::dot_pair_eight_rows(rows8, &first, &second)
            .ok_or_else(|| invalid("baseline NEON was unavailable"))?;
        for (r, &row) in rows8.iter().enumerate() {
            let exp0 = dot_scalar(row, &first)?;
            let exp1 = dot_scalar(row, &second)?;
            assert_eq!(
                pairs8[r].0.to_bits(),
                exp0.to_bits(),
                "8-row width={width} r={r}"
            );
            assert_eq!(
                pairs8[r].1.to_bits(),
                exp1.to_bits(),
                "8-row width={width} r={r}"
            );
        }
    }
    Ok(())
}

#[test]
fn pinned_gdn_neon_state_only_four_rows_matches_scalar_zero_ulp() -> Result<()> {
    for width in [32_usize, 64, 128, 131] {
        let mut previous = values(width * 4);
        previous[0] = -0.0;
        previous[2 * width] = f32::from_bits(1);
        previous[4 * width - 1] = -f32::MIN_POSITIVE;
        let prev_rows: [&[f32]; 4] = std::array::from_fn(|r| &previous[r * width..(r + 1) * width]);
        for count in [1_usize, 2, 4, 16, 32] {
            let keys: Vec<Vec<f32>> = (0..count)
                .map(|t| {
                    let mut key = values(width);
                    key.rotate_left(t % width);
                    key
                })
                .collect();
            let token_vals: Vec<Vec<f32>> = (0..count)
                .map(|t| {
                    let mut v = values(6);
                    v[t % 6] = -0.0;
                    v
                })
                .collect();
            let inputs: Vec<StateStepInput<'_>> = (0..count)
                .map(|t| StateStepInput {
                    key: &keys[t],
                    value: &token_vals[t],
                    decay: [0.875, 0.0, -0.0, -0.25, 1.0][t % 5],
                    beta: [0.625, 0.375, 0.0, -0.0, 0.5][t % 5],
                })
                .collect();
            let row = 2_usize;
            let mut expected = previous.clone();
            for input in &inputs {
                for (sub, state_row) in expected.chunks_exact_mut(width).enumerate() {
                    for elem in &mut *state_row {
                        *elem *= input.decay;
                    }
                    let dot_k = dot_scalar(state_row, input.key)?;
                    let delta = (input.value[row + sub] - dot_k) * input.beta;
                    scalar_add_scaled(state_row, input.key, delta)?;
                }
            }
            let mut actual = vec![f32::NAN; width * 4];
            assert!(super::step_four_rows_state_only_tokens_from(
                prev_rows,
                mutable_rows(&mut actual, width)?,
                &inputs,
                row,
            ));
            assert_eq!(
                bits(&actual),
                bits(&expected),
                "width={width} count={count}"
            );
        }
    }
    Ok(())
}

#[test]
fn pinned_gdn_neon_state_only_rejects_nonfinite_and_masked_overflow() -> Result<()> {
    for width in [32_usize, 131] {
        for overflow_idx in [0_usize, width - 1] {
            let previous = vec![0.0_f32; width * 4];
            let prev_rows: [&[f32]; 4] =
                std::array::from_fn(|r| &previous[r * width..(r + 1) * width]);
            let mut k0 = vec![0.0_f32; width];
            k0[overflow_idx] = f32::MAX;
            let k1 = vec![0.0_f32; width];
            let vals = [0.0_f32, 0.0, 4.0, 0.0];
            let masked_inputs = [
                StateStepInput {
                    key: &k0,
                    value: &vals,
                    decay: 1.0,
                    beta: 1.0,
                },
                StateStepInput {
                    key: &k1,
                    value: &vals,
                    decay: 0.0,
                    beta: 1.0,
                },
            ];
            let mut actual = vec![-3.0_f32; width * 4];
            assert!(!super::step_four_rows_state_only_tokens_from(
                prev_rows,
                mutable_rows(&mut actual, width)?,
                &masked_inputs,
                0,
            ));

            // Single-token overflow on the final token must also fail.
            assert!(!super::step_four_rows_state_only_tokens_from(
                prev_rows,
                mutable_rows(&mut actual, width)?,
                &masked_inputs[..1],
                0,
            ));

            // Non-finite `dot_k` via `previous` must fail even with `decay == 0.0`.
            let mut bad_prev = previous.clone();
            bad_prev[overflow_idx] = f32::INFINITY;
            let bad_prev_rows: [&[f32]; 4] =
                std::array::from_fn(|r| &bad_prev[r * width..(r + 1) * width]);
            let zero_inputs = [StateStepInput {
                key: &k1,
                value: &[0.0_f32; 4],
                decay: 0.0,
                beta: 1.0,
            }];
            assert!(!super::step_four_rows_state_only_tokens_from(
                bad_prev_rows,
                mutable_rows(&mut actual, width)?,
                &zero_inputs,
                0,
            ));
        }
    }
    Ok(())
}

#[test]
fn pinned_gdn_neon_dot_pair_eight_rows_tokens_matches_single_zero_ulp() -> Result<()> {
    for width in [4_usize, 15, 16, 32, 64, 128, 131] {
        let mut state_buf = values(width * 8);
        state_buf[0] = -0.0;
        state_buf[width - 1] = f32::from_bits(1);
        state_buf[7 * width] = -f32::MIN_POSITIVE;
        let states: [&[f32]; 8] = std::array::from_fn(|r| &state_buf[r * width..(r + 1) * width]);
        let keys: Vec<Vec<f32>> = (0..32)
            .map(|t| {
                let mut v = values(width);
                v.rotate_left(t % width);
                v[0] = if t % 2 == 0 { -0.0 } else { 0.0 };
                v
            })
            .collect();
        let queries: Vec<Vec<f32>> = (0..32)
            .map(|t| {
                let mut v = values(width);
                v.rotate_right((t * 3 + 1) % width);
                v[width - 1] = -f32::from_bits(1);
                v
            })
            .collect();
        let all_pairs: Vec<(&[f32], &[f32])> = keys
            .iter()
            .zip(&queries)
            .map(|(k, q)| (k.as_slice(), q.as_slice()))
            .collect();
        for count in [1_usize, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32] {
            let mut key_dots = [[f32::NAN; 8]; 32];
            let mut query_dots = [[f32::NAN; 8]; 32];
            assert!(super::dot_pair_eight_rows_token_major(
                states,
                &all_pairs[..count],
                &mut key_dots,
                &mut query_dots,
            ));
            for token in 0..count {
                let single = super::dot_pair_eight_rows(states, &keys[token], &queries[token])
                    .ok_or_else(|| invalid("baseline NEON was unavailable"))?;
                for row in 0..8 {
                    let scalar_k = dot_scalar(states[row], &keys[token])?;
                    let scalar_q = dot_scalar(states[row], &queries[token])?;
                    assert_eq!(
                        key_dots[token][row].to_bits(),
                        single[row].0.to_bits(),
                        "k vs single mismatch width={width} count={count} tok={token} row={row}"
                    );
                    assert_eq!(
                        query_dots[token][row].to_bits(),
                        single[row].1.to_bits(),
                        "q vs single mismatch width={width} count={count} tok={token} row={row}"
                    );
                    assert_eq!(
                        key_dots[token][row].to_bits(),
                        scalar_k.to_bits(),
                        "k vs scalar mismatch width={width} count={count} tok={token} row={row}"
                    );
                    assert_eq!(
                        query_dots[token][row].to_bits(),
                        scalar_q.to_bits(),
                        "q vs scalar mismatch width={width} count={count} tok={token} row={row}"
                    );
                }
            }
        }
    }
    Ok(())
}
