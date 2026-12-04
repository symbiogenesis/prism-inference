//! Reduced scalar controls for the published Qwen4 mixture-of-experts text decoder.
//!
//! Formulas are from the pinned [Qwen text model] and checked against the
//! [llama.cpp graph]. The fixed inputs and expected outputs use synthetic
//! geometry with hand-derived values. There are no model weights or production
//! Prism calls here. A future implementation needs to run the same cases through
//! its own graph and state APIs before these cases can establish parity.
//!
//! [Qwen text model]: https://github.com/huggingface/transformers/blob/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py
//! [llama.cpp graph]: https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/src/models/qwen4exp.cpp

use std::f64::consts::LN_2;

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

const EOS: u64 = 9;

fn ngram_rows(previous: &mut [u64; 2], token: u64) -> [u64; 4] {
    // Given two heads per order, with consecutive nonoverlapping sub-tables.
    let [nearest, oldest] = *previous;
    let bigram = (3 * token) ^ (5 * nearest);
    let trigram = bigram ^ (7 * oldest);
    *previous = if token == EOS {
        [EOS; 2]
    } else {
        [token, nearest]
    };
    [
        bigram % 11,
        11 + bigram % 13,
        24 + trigram % 17,
        41 + trigram % 19,
    ]
}

#[test]
fn qwen4_reference_ngram_lookup_respects_history_offsets_and_eos() {
    let tokens = [2, 4, EOS, 6, 8, 3];
    let expected = [
        [10, 15, 27, 42],
        [6, 17, 30, 41],
        [4, 13, 25, 42],
        [8, 22, 24, 41],
        [6, 17, 30, 41],
        [0, 18, 35, 52],
    ];
    let mut history = [EOS; 2];
    for (token, rows) in tokens.into_iter().zip(expected) {
        assert_eq!(ngram_rows(&mut history, token), rows);
    }

    // EOS itself uses its predecessors. The next token starts a fresh window.
    let mut restored = [4, 2];
    for (token, rows) in tokens[2..].iter().zip(&expected[2..]) {
        assert_eq!(&ngram_rows(&mut restored, *token), rows);
    }
    assert_eq!(history, restored);
}
