//! Reduced scalar controls for the published Qwen4 mixture-of-experts text decoder.
//!
//! Formulas are from the pinned [Qwen text model] and checked against the
//! [llama.cpp graph]. The fixed inputs and expected outputs use synthetic
//! geometry with hand-derived values. The final test uses those independent
//! scalar operations to check the reduced Prism decoder across its state APIs.
//!
//! [Qwen text model]: https://github.com/huggingface/transformers/blob/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py
//! [llama.cpp graph]: https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/src/models/qwen4exp.cpp

use std::f64::consts::LN_2;

use bonsai_gguf::{Metadata, MetadataValue};
use bonsai_prism_runtime::graph::qwen4_ngram::Qwen4Ngram;
use bonsai_prism_runtime::graph::qwen4_reduced::{CONTEXT_TOKENS, ReducedQwen4};
use bonsai_prism_runtime::{Decoder, Result};

type Pair = [f64; 2];
const RMS_EPSILON: f64 = 1e-6;

fn near(actual: Pair, expected: Pair) {
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "expected {expected:.14}, got {actual:.14}"
        );
    }
}

fn dot<const N: usize>(left: [f64; N], right: [f64; N]) -> f64 {
    left.into_iter().zip(right).map(|(a, b)| a * b).sum()
}

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

fn rms_norm(value: Pair) -> Pair {
    let rms = (dot(value, value) / 2.0 + RMS_EPSILON).sqrt();
    value.map(|component| component / rms)
}

fn softmax<const N: usize>(logits: [f64; N]) -> [f64; N] {
    let max = logits.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let numerators = logits.map(|value| (value - max).exp());
    let denominator: f64 = numerators.iter().sum();
    numerators.map(|value| value / denominator)
}

#[derive(Clone, Copy)]
struct Expert {
    gate: f64,
    up: f64,
    down: Pair,
}

impl Expert {
    fn output(self) -> Pair {
        let activated = self.gate * sigmoid(self.gate) * self.up;
        self.down.map(|weight| weight * activated)
    }
}

#[test]
fn qwen4_reference_routes_top_k_and_adds_the_independent_shared_expert() {
    let router_logits = [LN_2, 6.0_f64.ln(), 3.0_f64.ln()];
    let routed = [
        Expert {
            gate: LN_2,
            up: 9.0,
            down: [-1.0, 100.0],
        },
        Expert {
            gate: LN_2,
            up: 3.0,
            down: [1.0, -1.0],
        },
        Expert {
            gate: LN_2,
            up: 6.0,
            down: [2.0, 1.0],
        },
    ];
    let shared = Expert {
        gate: LN_2,
        up: 6.0,
        down: [-2.0, 1.0],
    };

    let probabilities = softmax(router_logits);
    let mut ranked = [0, 1, 2];
    ranked.sort_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]));
    let selected = [ranked[0], ranked[1]];
    let total: f64 = selected.iter().map(|&expert| probabilities[expert]).sum();
    let weights = selected.map(|expert| probabilities[expert] / total);
    let contributions = selected.map(|expert| routed[expert].output());
    let routed_sum =
        std::array::from_fn(|feature| dot(weights, contributions.map(|expert| expert[feature])));
    let shared_sum = shared.output().map(|value| sigmoid(3.0_f64.ln()) * value);

    // Router masses 2:6:3 yield normalized top-two weights 2:1.
    // SiLU(ln 2) = 2 ln 2 / 3 and sigmoid(ln 3) = 3/4.
    assert_eq!(selected, [1, 2]);
    near(weights, [2.0 / 3.0, 1.0 / 3.0]);
    near(routed_sum, [4.0 * LN_2, 0.0]);
    near(shared_sum, [-6.0 * LN_2, 3.0 * LN_2]);
    near(
        std::array::from_fn(|feature| routed_sum[feature] + shared_sum[feature]),
        [-2.0 * LN_2, 3.0 * LN_2],
    );
}

#[derive(Clone, Copy)]
struct AttentionRow {
    index_key: Pair,
    logit: f64,
    value: Pair,
}

fn sparse_attention(visible: &[AttentionRow], index_queries: [Pair; 2]) -> (Vec<usize>, Pair) {
    // A two-token block and a one-block budget exercise the same indexing
    // arithmetic as the larger model. Rotary embeddings are identity here.
    let (blocks, remainder) = visible.as_chunks::<2>();
    let tail = visible.len() - remainder.len();
    let mut scored = blocks
        .iter()
        .enumerate()
        .map(|(block, rows)| {
            let key = rms_norm(std::array::from_fn(|feature| {
                f64::midpoint(rows[0].index_key[feature], rows[1].index_key[feature])
            }));
            let score = index_queries
                .iter()
                .map(|&query| dot(query, key).max(0.0))
                .sum::<f64>()
                / 2.0_f64.sqrt();
            (block, score)
        })
        .collect::<Vec<_>>();
    scored.sort_by(|&(_, a), &(_, b)| b.total_cmp(&a));
    let selected: Vec<_> = scored
        .iter()
        .take(1)
        .flat_map(|&(block, _)| 2 * block..2 * block + 2)
        .chain(tail..visible.len())
        .collect();

    let max = selected
        .iter()
        .map(|&row| visible[row].logit)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut output = [0.0; 2];
    let mut total = 0.0;
    for &row in &selected {
        let weight = (visible[row].logit - max).exp();
        total += weight;
        for (accumulator, value) in output.iter_mut().zip(visible[row].value) {
            *accumulator = weight.mul_add(value, *accumulator);
        }
    }
    (selected, output.map(|value| value / total))
}

#[test]
fn qwen4_reference_sparse_prefill_decode_and_restored_cache() {
    let queries = [[1.0, -3.0], [0.0, 2.0]];
    let rows = [
        AttentionRow {
            index_key: [3.0, 1.0],
            logit: 10.0 * LN_2,
            value: [-100.0, 7.0],
        },
        AttentionRow {
            index_key: [-1.0, -1.0],
            logit: 10.0 * LN_2,
            value: [200.0, 5.0],
        },
        AttentionRow {
            index_key: [1.0, 4.0],
            logit: 0.0,
            value: [4.0, 8.0],
        },
        AttentionRow {
            index_key: [-1.0, 2.0],
            logit: LN_2,
            value: [8.0, -2.0],
        },
        AttentionRow {
            index_key: [-4.0, 0.0],
            logit: 2.0 * LN_2,
            value: [16.0, 1.0],
        },
        AttentionRow {
            index_key: [-2.0, 0.0],
            logit: 10.0 * LN_2,
            value: [90.0, 70.0],
        },
    ];
    let expected_indices: [&[usize]; 6] = [&[0], &[0, 1], &[0, 1, 2], &[2, 3], &[2, 3, 4], &[2, 3]];
    let expected_output = [
        [-100.0, 7.0],
        [50.0, 6.0],
        [102_404.0 / 2049.0, 12_296.0 / 2049.0],
        [20.0 / 3.0, 4.0 / 3.0],
        [12.0, 8.0 / 7.0],
        [20.0 / 3.0, 4.0 / 3.0],
    ];

    // Every prefill query receives its own causal prefix. The third block's
    // first token is compulsory while in the tail and omitted once pooled.
    let prefill: Vec<_> = (1..=rows.len())
        .map(|length| sparse_attention(&rows[..length], queries))
        .collect();
    for ((selected, output), (indices, expected)) in prefill
        .iter()
        .zip(expected_indices.into_iter().zip(expected_output))
    {
        assert_eq!(selected, indices);
        near(*output, expected);
    }

    let mut cache = rows[..3].to_vec();
    let checkpoint = cache.len();
    cache.push(AttentionRow {
        index_key: [-3.0, -4.0],
        logit: 20.0 * LN_2,
        value: [1000.0, 800.0],
    });
    assert_ne!(sparse_attention(&cache, queries).0, expected_indices[3]);
    cache.truncate(checkpoint);
    for (row, (indices, expected)) in rows[3..].iter().zip(&prefill[3..]) {
        cache.push(*row);
        let (selected, output) = sparse_attention(&cache, queries);
        assert_eq!(&selected, indices);
        near(output, *expected);
    }
}

#[test]
fn qwen4_reference_gated_residuals_mix_and_reinject_per_stream() {
    let streams = [[1.0, -1.0], [2.0, 2.0]];
    let [first, second] = streams.map(rms_norm);
    let normalized = [first[0], first[1], second[0], second[1]];
    let low_rank = dot(normalized, [0.0, 0.0, 2.0, 0.0]) / 2.0;
    let hidden = low_rank * sigmoid(low_rank);
    let mix_weights =
        [[1.0, -1.0], [0.0, 2.0]].map(|row| row.map(|weight| sigmoid(weight * hidden)));
    let mixed = std::array::from_fn(|feature| {
        f64::midpoint(
            first[feature] * mix_weights[0][feature],
            second[feature] * mix_weights[1][feature],
        )
    });
    let injection = [[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -2.0]]
        .map(|row| 2.0 * sigmoid(dot(normalized, row) / 2.0));
    let block_output = [2.0, -3.0];
    let output: [Pair; 2] = std::array::from_fn(|stream| {
        std::array::from_fn(|feature| {
            injection[stream].mul_add(block_output[feature], streams[stream][feature])
        })
    });

    // Unit RMS weights after normalization, rank-one mixing and explicit
    // block output make the two inputs and two residual updates distinguishable.
    near(mixed, [0.587_518_550_960_700_4, 0.243_446_901_213_767]);
    near(
        injection,
        [1.462_116_960_648_201_2, 0.537_882_891_892_965_7],
    );
    near(output[0], [3.924_233_921_296_402_4, -5.386_350_881_944_604]);
    near(output[1], [3.075_765_783_785_931_4, 0.386_351_324_321_103]);
}

fn ngram_metadata(multipliers: Vec<u64>) -> Metadata {
    [
        ("general.architecture", MetadataValue::from("qwen4exp")),
        ("qwen4exp.ple.layers", MetadataValue::from(vec![1_i32])),
        ("qwen4exp.ple.ngram_size", MetadataValue::from(3_u32)),
        ("qwen4exp.ple.heads_per_ngram", MetadataValue::from(2_u32)),
        ("qwen4exp.ple.conv_kernel", MetadataValue::from(4_u32)),
        ("qwen4exp.ple.eos_token_id", MetadataValue::from(9_u32)),
        (
            "qwen4exp.embedding_length_per_layer_input",
            MetadataValue::from(2_u32),
        ),
        (
            "qwen4exp.ple.layer_multipliers",
            MetadataValue::from(multipliers),
        ),
        (
            "qwen4exp.ple.head_offsets",
            MetadataValue::from(vec![0_u64, 11, 24, 41]),
        ),
        (
            "qwen4exp.ple.head_vocab_sizes",
            MetadataValue::from(vec![11_u64, 13, 17, 19]),
        ),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value))
    .collect()
}

#[test]
fn qwen4_reference_ngram_lookup_respects_history_offsets_and_eos() -> Result<()> {
    let layout = Qwen4Ngram::from_metadata(&ngram_metadata(vec![3, 5, 7]), &[true, true], 10)?
        .ok_or_else(|| std::io::Error::other("missing PLE layer"))?;
    assert_eq!(layout.layer(), 1);
    assert_eq!(layout.head_count(), 4);
    assert_eq!(layout.token_history(), 2);
    assert_eq!(layout.convolution_history(), 9);
    assert_eq!(layout.minimum_table_dimensions(), [2, 60]);
    layout.validate_table_dimensions(&[2, 64])?;
    assert!(layout.validate_table_dimensions(&[2, 59]).is_err());
    assert!(layout.validate_table_dimensions(&[4, 60]).is_err());
    assert!(layout.validate_table_dimensions(&[2, 60, 1]).is_err());

    let tokens = [2, 4, 9, 6, 8, 3];
    let expected = [
        [10, 15, 27, 42],
        [6, 17, 30, 41],
        [4, 13, 25, 42],
        [8, 22, 24, 41],
        [6, 17, 30, 41],
        [0, 18, 35, 52],
    ];
    let mut rows = [0; 4];
    for (index, (&token, expected)) in tokens.iter().zip(expected).enumerate() {
        layout.rows_into(token, &tokens[..index], &mut rows)?;
        assert_eq!(rows, expected);
    }

    // EOS itself uses its predecessors. The next token matches an empty window.
    layout.rows_into(6, &[], &mut rows)?;
    assert_eq!(rows, expected[3]);
    assert!(layout.rows_into(2, &[], &mut [0; 3]).is_err());
    Ok(())
}

#[test]
fn qwen4_ngram_tile_preserves_gather_order_and_history() -> Result<()> {
    use std::fs::File;
    use std::io::Write;

    use bonsai_native_hash::mmap::MappedReadOnlyFile;
    use bonsai_prism_runtime::kernels;

    struct Fixture(std::path::PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let layout = Qwen4Ngram::from_metadata(&ngram_metadata(vec![3, 5, 7]), &[true, true], 10)?
        .ok_or_else(|| std::io::Error::other("missing PLE layer"))?;
    let values = (0_u16..120).map(f32::from).collect::<Vec<_>>();
    let table = super::weight("per_layer_token_embd.weight", &[2, 60], &values);
    let tokens = [2, 4, 9, 6, 8, 3];
    let mut scalar = [[0; 4]; 6];
    for (i, row) in scalar.iter_mut().enumerate() {
        layout.rows_into(tokens[i], &tokens[..i], row)?;
    }
    for split in 0..tokens.len() {
        let mut rows = [[0; 4]; 6];
        let tile = &mut rows[split..];
        assert_eq!(
            layout.prefetch_tile_into(
                &table,
                &tokens[split..],
                &tokens[..split],
                tile.as_flattened_mut()
            )?,
            0
        );
        assert_eq!(tile, &scalar[split..]);
    }

    // A non-page-aligned slice with repeated rows still needs only one hint.
    let path = std::env::temp_dir().join(format!("qwen4-ple-{}.bin", std::process::id()));
    let mut file = File::create_new(&path)?;
    let fixture = Fixture(path);
    file.write_all(&[0; 37])?;
    file.write_all(&table.data)?;
    drop(file);
    let file = File::open(&fixture.0)?;
    if let Some(mapping) = MappedReadOnlyFile::try_map(&file, file.metadata()?.len())? {
        let mut mapped = table.clone();
        mapped.data = mapping.slice(37, table.data.len())?.into();
        let mut rows = [[0; 4]; 6];
        assert_eq!(
            layout.prefetch_tile_into(&mapped, &tokens, &[], rows.as_flattened_mut())?,
            1
        );
        assert_eq!(rows, scalar);
        for &row in rows.as_flattened() {
            assert_eq!(kernels::row(&mapped, row)?, values[2 * row..2 * row + 2]);
        }
    }
    Ok(())
}

#[test]
fn qwen4_ngram_tile_checks_extents_before_writing_rows() -> Result<()> {
    let layout = Qwen4Ngram::from_metadata(&ngram_metadata(vec![3, 5, 7]), &[true, true], 10)?
        .ok_or_else(|| std::io::Error::other("missing PLE layer"))?;
    let mut table = super::weight("per_layer_token_embd.weight", &[2, 60], &[0.0; 120]);
    let mut rows = [usize::MAX; 4];
    assert!(
        layout
            .prefetch_tile_into(&table, &[], &[], &mut [])
            .is_err()
    );
    assert!(
        layout
            .prefetch_tile_into(&table, &[2, 4], &[], &mut rows)
            .is_err()
    );
    assert!(
        layout
            .prefetch_tile_into(&table, &[10], &[], &mut rows)
            .is_err()
    );
    assert!(
        layout
            .prefetch_tile_into(&table, &[2], &[10], &mut rows)
            .is_err()
    );
    assert!(
        layout
            .prefetch_tile_into(&table, &[2; 33], &[], &mut [0; 132])
            .is_err()
    );
    layout.prefetch_tile_into(&table, &[2; 32], &[], &mut [0; 128])?;
    table.dimensions[1] = 61;
    assert!(
        layout
            .prefetch_tile_into(&table, &[2], &[], &mut rows)
            .is_err()
    );
    table.dimensions[1] = 60;
    table.name = "output.weight".into();
    assert!(
        layout
            .prefetch_tile_into(&table, &[2], &[], &mut rows)
            .is_err()
    );
    assert_eq!(rows, [usize::MAX; 4]);
    Ok(())
}

#[test]
fn qwen4_reference_ngram_preserves_unsigned_wrapping_multipliers() -> Result<()> {
    let layout =
        Qwen4Ngram::from_metadata(&ngram_metadata(vec![u64::MAX, 5, 7]), &[true, true], 10)?
            .ok_or_else(|| std::io::Error::other("missing PLE layer"))?;
    let mut rows = [0; 4];
    layout.rows_into(2, &[], &mut rows)?;
    // Wrapping multiplication starts at 0xffff_ffff_ffff_fffe. EOS padding
    // yields bigram and trigram hashes ending in hexadecimal d3 and ec.
    assert_eq!(rows, [4, 21, 39, 57]);
    Ok(())
}

#[test]
fn qwen4_reference_ngram_rejects_partial_and_inconsistent_geometry() -> Result<()> {
    let valid = ngram_metadata(vec![3, 5, 7]);
    let recurrence = [true, true];
    assert!(Qwen4Ngram::from_metadata(&valid, &[true, false], 10).is_err());
    assert!(Qwen4Ngram::from_metadata(&valid, &[true], 10).is_err());
    assert!(Qwen4Ngram::from_metadata(&valid, &recurrence, 9).is_err());

    for (key, malformed) in [
        ("general.architecture", MetadataValue::from("qwen35")),
        ("qwen4exp.ple.layers", MetadataValue::from(vec![0_i32, 1])),
        ("qwen4exp.ple.ngram_size", MetadataValue::from(0_u32)),
        (
            "qwen4exp.ple.heads_per_ngram",
            MetadataValue::from(u64::MAX),
        ),
        ("qwen4exp.ple.conv_kernel", MetadataValue::from(0_u32)),
        (
            "qwen4exp.ple.head_offsets",
            MetadataValue::from(vec![0_u32, 11, 24, 41]),
        ),
        (
            "qwen4exp.ple.head_offsets",
            MetadataValue::from(vec![0_u64, 11, 24, 2_147_483_646]),
        ),
        (
            "qwen4exp.ple.head_vocab_sizes",
            MetadataValue::from(vec![11_u64, 13, 0, 19]),
        ),
        (
            "qwen4exp.ple.layer_multipliers",
            MetadataValue::from(vec![3_u64, 5]),
        ),
    ] {
        let mut mutated = valid.clone();
        mutated.insert(key.to_owned(), malformed);
        assert!(
            Qwen4Ngram::from_metadata(&mutated, &recurrence, 10).is_err(),
            "accepted {key}"
        );
    }

    let mut partial = valid;
    partial.remove("qwen4exp.ple.layers");
    assert!(Qwen4Ngram::from_metadata(&partial, &recurrence, 10).is_err());
    let no_ple = Metadata::from([(
        "general.architecture".to_owned(),
        MetadataValue::from("qwen4exp"),
    )]);
    assert!(Qwen4Ngram::from_metadata(&no_ple, &recurrence, 10)?.is_none());
    Ok(())
}

// This oracle takes hand-resolved PLE inputs to keep n-gram indexing independent
// of the decoder under test. The two streams start with the same enriched input.
#[expect(
    clippy::suboptimal_flops,
    reason = "Keep the independent f64 oracle's separately rounded multiplies and additions."
)]
fn synthetic_hidden(inputs: &[Pair]) -> Pair {
    let normalize_and_mix = |input: Pair| {
        let [horizontal, vertical] = rms_norm(input);
        let rank = horizontal * sigmoid(horizontal);
        [
            horizontal * f64::midpoint(sigmoid(rank), 0.5),
            vertical * f64::midpoint(sigmoid(-rank), sigmoid(2.0 * rank)),
        ]
    };
    let last = inputs[inputs.len() - 1];
    let [attn_x, attn_y] = normalize_and_mix(last);
    let query = rms_norm([attn_x, attn_y]);
    let rows: Vec<AttentionRow> = inputs
        .iter()
        .map(|&input| {
            let index_key = normalize_and_mix(input);
            AttentionRow {
                index_key,
                logit: dot(query, rms_norm(index_key)) / 2.0_f64.sqrt(),
                value: [index_key[1], -index_key[0]],
            }
        })
        .collect();
    let (_, attention) = sparse_attention(
        &rows,
        [rms_norm([attn_x, -attn_y]), rms_norm([attn_y, attn_x])],
    );
    let delta = [
        attention[0] * sigmoid(attn_y),
        attention[1] * sigmoid(attn_x),
    ];
    let [norm_x, norm_y] = rms_norm(last);
    let post_attention = [2.0 * sigmoid(norm_x), 2.0 * sigmoid(-norm_y)]
        .map(|scale| std::array::from_fn(|i| last[i] + scale * delta[i]));

    let [first, second] = post_attention.map(rms_norm);
    let rank = first[1] * sigmoid(first[1]);
    let expert_x = f64::midpoint(first[0] * sigmoid(-rank), second[0] * sigmoid(rank));
    let expert_y = f64::midpoint(first[1] * sigmoid(rank / 2.0), second[1] * sigmoid(-rank));
    let routing_probabilities = softmax([
        expert_x / 2.0 - expert_y,
        expert_x + expert_y,
        expert_y / 2.0 - expert_x,
    ]);
    let mut weighted_experts = [
        (
            routing_probabilities[0],
            Expert {
                gate: expert_x,
                up: expert_y,
                down: [-1.0, 2.0],
            }
            .output(),
        ),
        (
            routing_probabilities[1],
            Expert {
                gate: expert_y,
                up: expert_x - expert_y,
                down: [1.0, -1.0],
            }
            .output(),
        ),
        (
            routing_probabilities[2],
            Expert {
                gate: expert_y - expert_x,
                up: 2.0 * expert_x,
                down: [2.0, 1.0],
            }
            .output(),
        ),
    ];
    weighted_experts.sort_by(|left, right| right.0.total_cmp(&left.0));
    let [(major_weight, major), (minor_weight, minor), _] = weighted_experts;
    let shared = Expert {
        gate: expert_x + expert_y,
        up: expert_y,
        down: [-2.0, 1.0],
    }
    .output();
    let expert: Pair = std::array::from_fn(|i| {
        (major_weight * major[i] + minor_weight * minor[i]) / (major_weight + minor_weight)
            + sigmoid(expert_y) * shared[i]
    });

    let mix_in = [2.0 * sigmoid(-first[1]), 2.0 * sigmoid(second[0])];
    let [first, second] = std::array::from_fn(|stream| {
        rms_norm(std::array::from_fn(|i| {
            post_attention[stream][i] + mix_in[stream] * expert[i]
        }))
    });
    let rank = f64::midpoint(first[0], second[1]);
    let rank = rank * sigmoid(rank);
    [
        f64::midpoint(first[0] * sigmoid(rank), second[0] / 2.0),
        f64::midpoint(first[1] / 2.0, second[1] * sigmoid(-rank)),
    ]
}

#[test]
fn qwen4_reduced_decoder_prefills_decodes_and_restores_a_short_causal_prefix() -> Result<()> {
    let tokens = [2, 4, 9, 6, 8, 3];
    // Token embeddings plus half-gated PLE values from the audited n-gram rows
    // above. In particular token 6 starts with two EOS history entries.
    let inputs = [
        [1.125, -0.75],
        [0.9375, 0.6875],
        [0.375, 0.375],
        [-0.5625, 1.0625],
        [-1.0625, 0.6875],
        [-0.5625, -1.0625],
    ];
    let output_weights = [
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, -0.5],
        [-0.5, -1.0],
        [1.0, 0.5],
        [-1.0, -0.5],
        [-0.5, 1.0],
        [0.5, -1.0],
        [-1.0, 0.5],
        [0.25, 0.5],
    ];
    let check_logits = |logits: &[f32], prefix: usize| {
        let expected =
            output_weights.map(|weight| dot(synthetic_hidden(&inputs[..prefix]), weight));
        assert_eq!(logits.len(), expected.len());
        for (&actual, expected) in logits.iter().zip(expected) {
            assert!(
                (f64::from(actual) - expected).abs() < 1e-6,
                "prefix {prefix}: expected {expected}, got {actual}"
            );
        }
    };

    let mut decoder = ReducedQwen4::default();
    let mut output = Vec::new();
    decoder.ingest_block_and_evaluate_last_into(&tokens[..2], &mut output, &|| Ok(()))?;
    check_logits(&output, 2);
    let checkpoint = decoder.checkpoint()?;
    let mut trajectory = Vec::new();
    for (index, &token) in tokens.iter().enumerate().skip(2) {
        decoder.evaluate_into(token, &mut output)?;
        check_logits(&output, index + 1);
        trajectory.push(
            output
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
        );
    }

    decoder.restore(&checkpoint)?;
    let provisional = decoder.evaluate(7)?;
    assert_ne!(
        provisional
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        trajectory[0]
    );
    decoder.restore(&checkpoint)?;
    for (&token, expected) in tokens[2..].iter().zip(trajectory) {
        decoder.evaluate_into(token, &mut output)?;
        assert!(output.iter().map(|value| value.to_bits()).eq(expected));
    }
    for _ in tokens.len()..CONTEXT_TOKENS {
        decoder.ingest(0)?;
    }
    assert!(decoder.evaluate_into(0, &mut output).is_err());
    let empty: [f32; 0] = [];
    assert_eq!(output, empty);

    decoder.reset()?;
    assert!(decoder.evaluate_into(u32::MAX, &mut output).is_err());
    decoder.ingest_block_and_evaluate_last_into(&tokens, &mut output, &|| Ok(()))?;
    check_logits(&output, tokens.len());
    Ok(())
}

#[test]
fn qwen4_grouped_experts_match_serial_verification_and_rollback() -> Result<()> {
    let tokens = [2, 4, 9, 6, 8, 3, 2, 2];
    let mut serial = ReducedQwen4::default();
    let mut grouped = ReducedQwen4::with_grouped_experts()?;
    let mut output = vec![vec![f32::NAN]; CONTEXT_TOKENS + 1];
    assert_eq!(serial.batched_evaluation_capacity(), 0);
    assert_eq!(grouped.batched_evaluation_capacity(), CONTEXT_TOKENS);
    assert!(
        serial
            .evaluate_batch_into(&tokens, &mut output, &|| Ok(()))
            .is_err()
    );
    assert_eq!(output, Vec::<Vec<f32>>::new());

    let expected = tokens
        .iter()
        .map(|&token| serial.evaluate(token))
        .collect::<Result<Vec<_>>>()?;
    let same_bits = |a: &[f32], b: &[f32]| {
        assert!(
            a.iter()
                .map(|x| x.to_bits())
                .eq(b.iter().map(|x| x.to_bits()))
        );
    };
    let start = grouped.checkpoint()?;
    for width in 1..=CONTEXT_TOKENS {
        grouped.restore(&start)?;
        grouped.evaluate_batch_into(&tokens[..width], &mut output, &|| Ok(()))?;
        assert_eq!(output.len(), width);
        for (row, reference) in output.iter().zip(&expected) {
            same_bits(row, reference);
        }
        if width < CONTEXT_TOKENS {
            same_bits(&grouped.evaluate(tokens[width])?, &expected[width]);
        }
    }

    grouped.reset()?;
    grouped.ingest_block(&tokens[..2], &|| Ok(()))?;
    let prefix = grouped.checkpoint()?;
    grouped.evaluate_batch_into(&[7, 1, 5], &mut output, &|| Ok(()))?;
    grouped.restore(&prefix)?;
    for invalid in [
        &[][..],
        &[6, u32::MAX],
        &tokens[..],
        &[0; CONTEXT_TOKENS + 1],
    ] {
        output.push(vec![f32::NAN]);
        assert!(
            grouped
                .evaluate_batch_into(invalid, &mut output, &|| Ok(()))
                .is_err()
        );
        assert_eq!(output, Vec::<Vec<f32>>::new());
    }

    // Cancel after staging the causal prefix, before loading the first expert.
    let block = &tokens[2..];
    let checks = std::cell::Cell::new(0);
    output.push(vec![f32::NAN]);
    assert!(
        grouped
            .evaluate_batch_into(block, &mut output, &|| {
                checks.set(checks.get() + 1);
                if checks.get() > block.len() + 1 {
                    return Err(std::io::Error::other("cancelled").into());
                }
                Ok(())
            })
            .is_err()
    );
    assert_eq!(output, Vec::<Vec<f32>>::new());
    grouped.evaluate_batch_into(block, &mut output, &|| Ok(()))?;
    assert_eq!(output.len(), block.len());
    for (row, reference) in output.iter().zip(&expected[2..]) {
        same_bits(row, reference);
    }
    Ok(())
}
