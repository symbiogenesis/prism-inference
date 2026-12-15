//! Disposable GDN decode state, independent arithmetic and retry controls.

use super::{
    ChunkTokenInput, dot_scalar, scalar_add_scaled, step_eight_rows_from,
    step_eight_rows_provisional, step_row_tokens_from, try_step_head_provisional,
    try_step_head_tokens_provisional,
};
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

fn rows<const ROWS: usize>(state: &mut [f32], width: usize) -> Result<[&mut [f32]; ROWS]> {
    state
        .chunks_exact_mut(width)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| invalid("invalid test row geometry"))
}

fn oracle(
    previous: &[f32],
    key: &[f32],
    query: &[f32],
    decay: f32,
    input: [f32; 8],
    beta: f32,
) -> Result<(Vec<f32>, [f32; 8])> {
    let mut state = previous.to_vec();
    let mut outputs = [0.0; 8];
    for ((state, value), output) in state
        .chunks_exact_mut(key.len())
        .zip(input)
        .zip(&mut outputs)
    {
        for element in &mut *state {
            *element *= decay;
        }
        let delta = (value - dot_scalar(state, key)?) * beta;
        scalar_add_scaled(state, key, delta)?;
        *output = dot_scalar(state, query)?;
    }
    Ok((state, outputs))
}

#[test]
fn x1_provisional_gdn_decode_matches_scalar_bits_across_reused_deltas() -> Result<()> {
    for width in [1, 15, 16, 112, 128, 144, 240, 256, 257] {
        let mut committed = values(8 * width);
        committed[0] = -0.0;
        committed[1] = f32::from_bits(1);
        committed[2] = -f32::MIN_POSITIVE;
        let key = values(width);
        let mut query = values(width);
        query.reverse();
        let mut destination = vec![f32::NAN; committed.len()];
        for (decay, value, beta) in [
            (0.875, 0.125, 0.625),
            (0.0, -0.0, 0.0),
            (-0.0, 0.125, -0.0),
            (-0.25, -0.25, 1.0),
        ] {
            let input = [value; 8];
            let before = bits(&committed);
            let (expected, expected_output) = oracle(&committed, &key, &query, decay, input, beta)?;
            let previous = std::array::from_fn(|row| &committed[row * width..(row + 1) * width]);
            let actual_output = step_eight_rows_provisional(
                previous,
                rows(&mut destination, width)?,
                &key,
                &query,
                decay,
                input,
                beta,
            )?;
            assert_eq!(bits(&committed), before);
            assert_eq!(bits(&destination), bits(&expected));
            assert_eq!(
                actual_output.map(f32::to_bits),
                expected_output.map(f32::to_bits)
            );
            std::mem::swap(&mut committed, &mut destination);
        }
    }
    Ok(())
}

#[test]
fn x1_provisional_gdn_late_failure_keeps_source_and_retries_dirty_delta() -> Result<()> {
    for width in [15, 128, 256, 257] {
        let committed = values(8 * width);
        let before = bits(&committed);
        let key = values(width);
        let query = values(width);
        let previous = std::array::from_fn(|row| &committed[row * width..(row + 1) * width]);
        let mut actual = vec![-5.0; committed.len()];
        let mut control = actual.clone();
        let mut bad_values = [0.125; 8];
        bad_values[7] = f32::NAN;
        let error = step_eight_rows_provisional(
            previous,
            rows(&mut actual, width)?,
            &key,
            &query,
            0.875,
            bad_values,
            0.625,
        )
        .err()
        .ok_or_else(|| invalid("late provisional failure was accepted"))?;
        let expected_error = step_eight_rows_from(
            previous,
            rows(&mut control, width)?,
            &key,
            &query,
            0.875,
            bad_values,
            0.625,
        )
        .err()
        .ok_or_else(|| invalid("late defensive failure was accepted"))?;
        assert_eq!(error.to_string(), expected_error.to_string());
        assert_eq!(bits(&committed), before);
        let (expected, expected_output) =
            oracle(&committed, &key, &query, 0.875, [0.125; 8], 0.625)?;
        let output = step_eight_rows_provisional(
            previous,
            rows(&mut actual, width)?,
            &key,
            &query,
            0.875,
            [0.125; 8],
            0.625,
        )?;
        assert_eq!(bits(&actual), bits(&expected));
        assert_eq!(output.map(f32::to_bits), expected_output.map(f32::to_bits));
        assert_eq!(bits(&committed), before);
    }
    Ok(())
}

#[test]
fn x1_provisional_gdn_query_reduction_rejects_each_nonfinite_state_lane() -> Result<()> {
    for width in [128, 256] {
        let committed = vec![0.0; 8 * width];
        let before = bits(&committed);
        let previous = std::array::from_fn(|row| &committed[row * width..(row + 1) * width]);
        for position in 0..width {
            let mut key = vec![0.0; width];
            key[position] = 2.0;
            let query_value =
                [0.0, -0.0, f32::from_bits(1), -f32::from_bits(1), 0.25][position % 5];
            let query = vec![query_value; width];
            for row in [0, 3, 4, 7] {
                let mut bad_values = [0.125; 8];
                bad_values[row] = f32::MAX;
                let mut destination = vec![f32::NAN; committed.len()];
                let error = step_eight_rows_provisional(
                    previous,
                    rows(&mut destination, width)?,
                    &key,
                    &query,
                    0.875,
                    bad_values,
                    0.625,
                )
                .err()
                .ok_or_else(|| invalid("nonfinite provisional state was accepted"))?;
                let expected_error = oracle(&committed, &key, &query, 0.875, bad_values, 0.625)
                    .err()
                    .ok_or_else(|| invalid("scalar accepted nonfinite GDN state"))?;
                assert_eq!(error.to_string(), expected_error.to_string());
                assert_eq!(bits(&committed), before);
                let input = [0.125; 8];
                let (expected_state, expected_output) =
                    oracle(&committed, &key, &query, 0.875, input, 0.625)?;
                let output = step_eight_rows_provisional(
                    previous,
                    rows(&mut destination, width)?,
                    &key,
                    &query,
                    0.875,
                    input,
                    0.625,
                )?;
                assert_eq!(bits(&destination), bits(&expected_state));
                assert_eq!(output.map(f32::to_bits), expected_output.map(f32::to_bits));
            }
        }
    }
    Ok(())
}

#[test]
fn x1_provisional_gdn_geometry_rejects_before_destination_changes() -> Result<()> {
    let width = 128;
    let committed = values(8 * width);
    let key = values(width);
    let query = values(width - 1);
    let mut actual = vec![-5.0; committed.len()];
    let before = bits(&actual);
    assert!(
        step_eight_rows_provisional(
            std::array::from_fn(|row| &committed[row * width..(row + 1) * width]),
            rows(&mut actual, width)?,
            &key,
            &query,
            0.875,
            [0.125; 8],
            0.625,
        )
        .is_err()
    );
    assert_eq!(bits(&actual), before);
    Ok(())
}

#[test]
fn x2_provisional_head_matches_scalar_bits_and_preserves_failure_boundaries() -> Result<()> {
    for width in [128, 256] {
        let row_count = 24;
        let committed = values(row_count * width);
        let committed_bits = bits(&committed);
        let key = values(width);
        let mut query = values(width);
        query.reverse();
        let value = values(row_count);
        let scale = 0.088_388_346;
        let input = ChunkTokenInput {
            query: &query,
            key: &key,
            value: &value,
            decay: 0.875,
            beta: 0.625,
        };
        let mut expected = committed.clone();
        let mut expected_output = vec![0.0; row_count];
        for ((state, &value), output) in expected
            .chunks_exact_mut(width)
            .zip(&value)
            .zip(&mut expected_output)
        {
            for element in &mut *state {
                *element *= input.decay;
            }
            let delta = (value - dot_scalar(state, &key)?) * input.beta;
            scalar_add_scaled(state, &key, delta)?;
            *output = dot_scalar(state, &query)? * scale;
        }
        let mut state = vec![-5.0; committed.len()];
        let mut output = vec![-7.0; row_count];
        let Some(result) =
            try_step_head_provisional(&committed, &mut state, input, scale, &mut output)
        else {
            // Feature-disabled and non-ARM targets retain the graph's old path.
            assert_eq!(bits(&state), bits(&vec![-5.0; committed.len()]));
            assert_eq!(bits(&output), bits(&vec![-7.0; row_count]));
            continue;
        };
        result?;
        assert_eq!(bits(&state), bits(&expected));
        assert_eq!(bits(&output), bits(&expected_output));
        assert_eq!(bits(&committed), committed_bits);

        let mut bad_values = value.clone();
        bad_values[15] = f32::NAN;
        state.fill(-5.0);
        output.fill(-7.0);
        let error = try_step_head_provisional(
            &committed,
            &mut state,
            ChunkTokenInput {
                value: &bad_values,
                ..input
            },
            scale,
            &mut output,
        )
        .ok_or_else(|| invalid("eligible native head unexpectedly unavailable"))?
        .err()
        .ok_or_else(|| invalid("late head failure was accepted"))?;
        let mut control = vec![-5.0; width * 8];
        let mut bad_group = [0.0; 8];
        bad_group.copy_from_slice(&bad_values[8..16]);
        let expected_error = step_eight_rows_from(
            std::array::from_fn(|row| &committed[(8 + row) * width..(9 + row) * width]),
            rows(&mut control, width)?,
            &key,
            &query,
            input.decay,
            bad_group,
            input.beta,
        )
        .err()
        .ok_or_else(|| invalid("defensive late head failure was accepted"))?;
        assert_eq!(error.to_string(), expected_error.to_string());
        assert_eq!(bits(&output[..8]), bits(&expected_output[..8]));
        assert_eq!(bits(&output[8..]), bits(&[-7.0; 16]));
        assert!(
            state[16 * width..]
                .iter()
                .all(|value| value.to_bits() == (-5.0_f32).to_bits())
        );
        assert_eq!(bits(&committed), committed_bits);

        try_step_head_provisional(&committed, &mut state, input, scale, &mut output)
            .ok_or_else(|| invalid("eligible native head unexpectedly unavailable"))??;
        assert_eq!(bits(&state), bits(&expected));
        assert_eq!(bits(&output), bits(&expected_output));
    }
    Ok(())
}

#[test]
fn x2_provisional_head_geometry_rejects_before_mutation_and_keeps_fallback() -> Result<()> {
    let width = 128;
    let committed = values(8 * width);
    let key = values(width);
    let query = values(width - 1);
    let value = [0.125; 8];
    let input = ChunkTokenInput {
        query: &query,
        key: &key,
        value: &value,
        decay: 0.875,
        beta: 0.625,
    };
    let mut state = vec![-5.0; committed.len()];
    let before = bits(&state);
    let mut output = [-7.0; 8];
    assert!(
        try_step_head_provisional(&committed, &mut state, input, 0.125, &mut output)
            .ok_or_else(|| invalid("malformed admitted head did not reject"))?
            .is_err()
    );
    assert_eq!(bits(&state), before);
    assert_eq!(bits(&output), bits(&[-7.0; 8]));
    for input in [
        ChunkTokenInput {
            key: &key[..127],
            ..input
        },
        ChunkTokenInput {
            value: &value[..7],
            ..input
        },
    ] {
        assert!(
            try_step_head_provisional(&committed, &mut state, input, 0.125, &mut output).is_none()
        );
        assert_eq!(bits(&state), before);
        assert_eq!(bits(&output), bits(&[-7.0; 8]));
    }
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verify 128-col single-pass GDN bit parity across row counts and all nonfinite rejection paths."
)]
fn gdn_step_single_pass_128_matches_scalar_zero_ulp_and_rejects_nonfinite() -> Result<()> {
    const WIDTH: usize = 128;
    for row_count in [16_usize, 128] {
        let mut committed = values(row_count * WIDTH);
        committed[0] = -0.0;
        committed[1] = f32::from_bits(1);
        committed[WIDTH + 1] = -f32::MIN_POSITIVE;
        let committed_bits = bits(&committed);
        let key = values(WIDTH);
        let mut query = values(WIDTH);
        query.reverse();
        let value = values(row_count);
        let scale = 0.088_388_346;
        let input = ChunkTokenInput {
            query: &query,
            key: &key,
            value: &value,
            decay: 0.9553,
            beta: 0.3781,
        };
        let mut expected = committed.clone();
        let mut expected_output = vec![0.0_f32; row_count];
        for ((state_row, &val), out_slot) in expected
            .chunks_exact_mut(WIDTH)
            .zip(&value)
            .zip(&mut expected_output)
        {
            for elem in &mut *state_row {
                *elem *= input.decay;
            }
            let delta = (val - dot_scalar(state_row, &key)?) * input.beta;
            scalar_add_scaled(state_row, &key, delta)?;
            *out_slot = dot_scalar(state_row, &query)? * scale;
        }
        let mut state = vec![-5.0_f32; committed.len()];
        let mut output = vec![-7.0_f32; row_count];
        if let Some(result) =
            try_step_head_provisional(&committed, &mut state, input, scale, &mut output)
        {
            result?;
            assert_eq!(bits(&state), bits(&expected));
            assert_eq!(bits(&output), bits(&expected_output));
            assert_eq!(bits(&committed), committed_bits);
        }

        // Inject nonfinite state/query/value in group 1 (row 15) and verify group 0 boundary + retry.
        let mut bad_committed = committed.clone();
        bad_committed[15 * WIDTH + WIDTH - 1] = f32::MAX;
        let mut zero_key = vec![0.0_f32; WIDTH];
        zero_key[WIDTH - 1] = 2.0;
        let zero_query = vec![0.0_f32; WIDTH];
        let mut bad_values = value.clone();
        bad_values[15] = f32::MAX;
        state.fill(-5.0);
        output.fill(-7.0);
        if let Some(result) = try_step_head_provisional(
            &bad_committed,
            &mut state,
            ChunkTokenInput {
                query: &zero_query,
                key: &zero_key,
                value: &bad_values,
                decay: 1.0,
                beta: 1.0,
            },
            scale,
            &mut output,
        ) {
            assert!(result.is_err());
            assert!(
                output[..8]
                    .iter()
                    .all(|v| v.to_bits() != (-7.0_f32).to_bits())
            );
            assert!(
                output[8..]
                    .iter()
                    .all(|v| v.to_bits() == (-7.0_f32).to_bits())
            );
            assert!(
                state[16 * WIDTH..]
                    .iter()
                    .all(|v| v.to_bits() == (-5.0_f32).to_bits())
            );
        }
        // Retry cleanly on the dirty buffer using the untouched `committed` source.
        if let Some(result) =
            try_step_head_provisional(&committed, &mut state, input, scale, &mut output)
        {
            result?;
            assert_eq!(bits(&state), bits(&expected));
            assert_eq!(bits(&output), bits(&expected_output));
        }
    }
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verify 128-col temporal register-resident kernel across token counts, overflow, and direct wrapper."
)]
fn gdn_temporal_128_provisional_matches_scalar_across_tokens_and_overflow() -> Result<()> {
    const WIDTH: usize = 128;
    let mut previous = values(WIDTH * WIDTH);
    previous[0] = -0.0;
    previous[1] = f32::from_bits(1);
    previous[WIDTH + 1] = -f32::MIN_POSITIVE;
    let previous_bits = bits(&previous);
    let scale = 0.088_388_346;

    for count in [1_usize, 2, 5, 16, 32, 64] {
        let key_rows = values(count * WIDTH);
        let mut query_rows = key_rows.clone();
        query_rows.reverse();
        let value_rows = values(count * WIDTH);
        let tokens: Vec<ChunkTokenInput<'_>> = key_rows
            .chunks_exact(WIDTH)
            .zip(query_rows.chunks_exact(WIDTH))
            .zip(value_rows.chunks_exact(WIDTH))
            .enumerate()
            .map(|(tok, ((key, query), value))| ChunkTokenInput {
                query,
                key,
                value,
                decay: [0.875, 0.0, -0.0, -0.25][tok % 4],
                beta: [0.625, 0.0, -0.0, 1.0][tok % 4],
            })
            .collect();

        let mut expected_state = previous.clone();
        let mut expected_output = vec![0.0_f32; count * WIDTH];
        for (tok, input) in tokens.iter().enumerate() {
            for (row, state_row) in expected_state.chunks_exact_mut(WIDTH).enumerate() {
                for elem in &mut *state_row {
                    *elem *= input.decay;
                }
                let delta = (input.value[row] - dot_scalar(state_row, input.key)?) * input.beta;
                scalar_add_scaled(state_row, input.key, delta)?;
                expected_output[tok * WIDTH + row] = dot_scalar(state_row, input.query)? * scale;
            }
        }

        let mut state = vec![f32::NAN; previous.len()];
        let mut output = vec![-7.0_f32; count * WIDTH];
        if let Some(result) =
            try_step_head_tokens_provisional(&previous, &mut state, &tokens, scale, &mut output)
        {
            result?;
            assert_eq!(bits(&state), bits(&expected_state));
            assert_eq!(bits(&output), bits(&expected_output));
        }
        assert_eq!(bits(&previous), previous_bits);
    }

    // Intermediate state overflow masked by later `decay == 0.0` + `query == 0.0` must still reject.
    let zeros = vec![0.0_f32; WIDTH];
    let mut key_overflow = zeros.clone();
    key_overflow[WIDTH - 1] = 2.0;
    let good_vals = vec![0.125_f32; WIDTH];
    let mut bad_vals = good_vals.clone();
    bad_vals[15] = f32::MAX;
    let overflow_tokens = [
        ChunkTokenInput {
            query: &zeros,
            key: &zeros,
            value: &good_vals,
            decay: 0.5,
            beta: 1.0,
        },
        ChunkTokenInput {
            query: &zeros,
            key: &key_overflow,
            value: &bad_vals,
            decay: 0.5,
            beta: 1.0,
        },
        ChunkTokenInput {
            query: &zeros,
            key: &zeros,
            value: &good_vals,
            decay: 0.0,
            beta: 1.0,
        },
    ];
    let mut dirty_state = vec![-5.0_f32; previous.len()];
    let mut dirty_output = vec![-7.0_f32; overflow_tokens.len() * WIDTH];
    if let Some(result) = try_step_head_tokens_provisional(
        &vec![0.0_f32; WIDTH * WIDTH],
        &mut dirty_state,
        &overflow_tokens,
        scale,
        &mut dirty_output,
    ) {
        let actual_err = result
            .err()
            .ok_or_else(|| invalid("temporal 128-col overflow was accepted"))?;
        let mut control_row = vec![-5.0_f32; WIDTH];
        let mut control_out = vec![-7.0_f32; overflow_tokens.len() * WIDTH];
        let expected_err = step_row_tokens_from(
            &zeros,
            &mut control_row,
            &overflow_tokens,
            15,
            WIDTH,
            scale,
            &mut control_out,
        )
        .err()
        .ok_or_else(|| invalid("scalar temporal overflow was accepted"))?;
        assert_eq!(actual_err.to_string(), expected_err.to_string());
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc"
    ))]
    {
        let key_refs = [
            zeros.as_slice(),
            key_overflow.as_slice(),
            zeros.as_slice(),
        ];
        let query_refs = [zeros.as_slice(); 3];
        let val_refs = [
            good_vals.as_slice(),
            bad_vals.as_slice(),
            good_vals.as_slice(),
        ];
        let decays = [0.5_f32, 0.5, 0.0];
        let betas = [1.0_f32; 3];
        let mut st = vec![-5.0_f32; WIDTH * WIDTH];
        let mut out = vec![-7.0_f32; 3 * WIDTH];
        assert!(
            bonsai_neon_dot::gdn_step_temporal_head_provisional(
                &previous[..WIDTH * WIDTH - 1],
                &mut st,
                &key_refs,
                &query_refs,
                &decays,
                &val_refs,
                &betas,
                scale,
                &mut out,
            )
            .is_none()
        );
        assert!(st.iter().all(|v| v.to_bits() == (-5.0_f32).to_bits()));
        assert_eq!(
            bonsai_neon_dot::gdn_step_temporal_head_provisional(
                &vec![0.0_f32; WIDTH * WIDTH],
                &mut st,
                &key_refs,
                &query_refs,
                &decays,
                &val_refs,
                &betas,
                scale,
                &mut out,
            ),
            Some(8)
        );
        for tok in 0..3 {
            assert!(
                out[tok * WIDTH + 8..(tok + 1) * WIDTH]
                    .iter()
                    .all(|v| v.to_bits() == (-7.0_f32).to_bits())
            );
        }
    }
    Ok(())
}
