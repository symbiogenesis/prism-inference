//! Synthetic CPU bring-up for the Qwen 4 indexed-attention text layer.
//!
//! The fixed graph uses two residual streams, one indexed-attention head, and
//! two of three routed experts plus a shared expert. It uses identity rotary
//! embeddings and reduces per-layer embedding (PLE) to hashed lookups and a
//! value projection with constant half-gates and zero convolution weights.
//! The graph has no GGUF intake, recurrent layers, or draft decoding.

use std::array::from_fn;
use std::f32::consts::FRAC_1_SQRT_2;

use super::qwen4_ngram::{HeadRange, NgramRows};
use crate::kernels::silu;
use crate::{Decoder, Result, invalid};

/// Fixed context for the synthetic graph.
pub const CONTEXT_TOKENS: usize = 8;

const EOS: u32 = 9;
const RMS_EPSILON: f32 = 1e-6;
type Pair = [f32; 2];
type Streams = [Pair; 2];

const EMBEDDINGS: [Pair; 10] = [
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

#[derive(Clone, Copy, Default)]
struct AttentionRow {
    index_key: Pair,
    key: Pair,
    value: Pair,
}

#[derive(Clone, Copy)]
struct State {
    rows: [AttentionRow; CONTEXT_TOKENS],
    position: usize,
    history: [u32; 2],
}

impl Default for State {
    fn default() -> Self {
        Self {
            rows: [AttentionRow::default(); CONTEXT_TOKENS],
            position: 0,
            history: [EOS; 2],
        }
    }
}

/// Owned prefix state for the fixed synthetic graph.
#[derive(Clone, Copy)]
pub struct ReducedQwen4Checkpoint(State);

/// Scalar CPU decoder with one synthetic indexed-attention layer.
///
/// Token IDs are indices in a ten-entry synthetic vocabulary. These weights
/// and this cache layout are fixed across instances of this decoder.
#[derive(Default)]
pub struct ReducedQwen4 {
    state: State,
}

impl Decoder for ReducedQwen4 {
    type Checkpoint = ReducedQwen4Checkpoint;

    fn identity(&self) -> &'static str {
        "qwen4-synthetic-indexed-text-v1"
    }

    fn vocab_size(&self) -> usize {
        EMBEDDINGS.len()
    }

    fn checkpoint_bytes(&self) -> usize {
        size_of::<ReducedQwen4Checkpoint>()
    }

    fn reset(&mut self) -> Result<()> {
        self.state = State::default();
        Ok(())
    }

    fn evaluate(&mut self, token: u32) -> Result<Vec<f32>> {
        let mut output = Vec::new();
        self.evaluate_into(token, &mut output)?;
        Ok(output)
    }

    fn evaluate_into(&mut self, token: u32, output: &mut Vec<f32>) -> Result<()> {
        output.clear();
        let embedding = EMBEDDINGS
            .get(usize::try_from(token)?)
            .ok_or_else(|| invalid("token is outside the synthetic Qwen 4 vocabulary"))?;
        if self.state.position == CONTEXT_TOKENS {
            return Err(invalid("synthetic Qwen 4 context is exhausted"));
        }
        output.try_reserve_exact(EMBEDDINGS.len())?;
        let hidden = self.state.step(token, *embedding)?;
        output.extend(EMBEDDINGS.map(|weight| dot(hidden, weight)));
        Ok(())
    }

    fn checkpoint(&self) -> Result<Self::Checkpoint> {
        Ok(ReducedQwen4Checkpoint(self.state))
    }

    fn restore(&mut self, checkpoint: &Self::Checkpoint) -> Result<()> {
        self.state = checkpoint.0;
        Ok(())
    }
}

impl State {
    fn step(&mut self, token: u32, embedding: Pair) -> Result<Pair> {
        let mut rows = [0; 4];
        NGRAM.lookup(token, &self.history, &mut rows)?;
        let lexical = ngram_embedding(rows);
        self.history = [self.history[1], token];
        let mut streams = [from_fn(|feature| embedding[feature] + lexical[feature]); 2];

        let attention_input = GatedResidual::new(streams, &ATTENTION_RESIDUAL);
        let [x, y] = attention_input.mixed;
        let query = rms([x, y]);
        self.rows[self.position] = AttentionRow {
            index_key: [x, y],
            key: query,
            value: [y, -x],
        };
        self.position += 1;
        let visible = &self.rows[..self.position];
        let selected = select_rows(visible, [rms([x, -y]), rms([y, x])]);
        let attended = attend(visible, selected, query);
        let gated = [attended[0] * sigmoid(y), attended[1] * sigmoid(x)];
        streams = attention_input.inject(streams, gated);

        let expert_input = GatedResidual::new(streams, &EXPERT_RESIDUAL);
        streams = expert_input.inject(streams, EXPERTS.forward(expert_input.mixed));

        Ok(mix_streams(streams.map(rms), &OUTPUT_MIX))
    }
}

fn dot<const N: usize>(left: [f32; N], right: [f32; N]) -> f32 {
    left.into_iter().zip(right).map(|(a, b)| a * b).sum()
}

fn rms(value: Pair) -> Pair {
    let scale = dot(value, value).mul_add(0.5, RMS_EPSILON).sqrt();
    value.map(|component| component / scale)
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn softmax<const N: usize>(logits: [f32; N]) -> [f32; N] {
    let max = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let masses = logits.map(|value| (value - max).exp());
    let sum = masses.iter().sum::<f32>();
    masses.map(|mass| mass / sum)
}

// Score complete two-token blocks and carry the unpooled tail separately.
// Stable ties prefer the earliest block, with no effect on causal visibility.
fn select_rows(visible: &[AttentionRow], queries: [Pair; 2]) -> [Option<usize>; 3] {
    let (blocks, unpooled) = visible.as_chunks::<2>();
    let tail = (!unpooled.is_empty()).then_some(visible.len() - unpooled.len());
    let selected = blocks
        .iter()
        .enumerate()
        .map(|(position, block)| {
            let pooled = rms(from_fn(|i| {
                f32::midpoint(block[0].index_key[i], block[1].index_key[i])
            }));
            let score = queries
                .into_iter()
                .map(|query| dot(query, pooled).max(0.0))
                .sum::<f32>()
                * FRAC_1_SQRT_2;
            (position, score)
        })
        .max_by(|(a_index, a_score), (b_index, b_score)| {
            a_score
                .total_cmp(b_score)
                .then_with(|| b_index.cmp(a_index))
        });
    match selected {
        Some((block, _)) => [Some(2 * block), Some(2 * block + 1), tail],
        None => [tail, None, None],
    }
}

fn attend(visible: &[AttentionRow], selected: [Option<usize>; 3], query: Pair) -> Pair {
    let probabilities = softmax(selected.map(|position| {
        position.map_or(f32::NEG_INFINITY, |i| {
            dot(query, visible[i].key) * FRAC_1_SQRT_2
        })
    }));
    let mut result = [0.0; 2];
    for (position, probability) in selected.into_iter().zip(probabilities) {
        if let Some(i) = position {
            for (component, value) in result.iter_mut().zip(visible[i].value) {
                *component = probability.mul_add(value, *component);
            }
        }
    }
    result
}

struct MixWeights {
    down: [f32; 4],
    up: Streams,
}

struct ResidualWeights {
    mix: MixWeights,
    inject: [[f32; 4]; 2],
}

const ATTENTION_RESIDUAL: ResidualWeights = ResidualWeights {
    mix: MixWeights {
        down: [0.0, 0.0, 2.0, 0.0],
        up: [[1.0, -1.0], [0.0, 2.0]],
    },
    inject: [[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -2.0]],
};
const EXPERT_RESIDUAL: ResidualWeights = ResidualWeights {
    mix: MixWeights {
        down: [0.0, 2.0, 0.0, 0.0],
        up: [[-1.0, 0.5], [1.0, -1.0]],
    },
    inject: [[0.0, -2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]],
};
const OUTPUT_MIX: MixWeights = MixWeights {
    down: [1.0, 0.0, 0.0, 1.0],
    up: [[1.0, 0.0], [0.0, -1.0]],
};

const fn flatten_streams([[a, b], [c, d]]: Streams) -> [f32; 4] {
    [a, b, c, d]
}

fn mix_streams(normalized: Streams, weights: &MixWeights) -> Pair {
    let hidden = silu(dot(flatten_streams(normalized), weights.down) * 0.5);
    let [first, second] = normalized;
    let [first_weights, second_weights] = weights
        .up
        .map(|row| row.map(|weight| sigmoid(weight * hidden)));
    from_fn(|i| f32::midpoint(first[i] * first_weights[i], second[i] * second_weights[i]))
}

struct GatedResidual {
    mixed: Pair,
    injection: Pair,
}

impl GatedResidual {
    fn new(streams: Streams, weights: &ResidualWeights) -> Self {
        let normalized = streams.map(rms);
        Self {
            mixed: mix_streams(normalized, &weights.mix),
            injection: weights
                .inject
                .map(|row| 2.0 * sigmoid(dot(flatten_streams(normalized), row) * 0.5)),
        }
    }

    fn inject(&self, streams: Streams, block: Pair) -> Streams {
        from_fn(|s| from_fn(|i| self.injection[s].mul_add(block[i], streams[s][i])))
    }
}

#[derive(Clone, Copy)]
struct Expert {
    gate: Pair,
    up: Pair,
    down: Pair,
}

impl Expert {
    fn forward(self, input: Pair) -> Pair {
        let activation = silu(dot(self.gate, input)) * dot(self.up, input);
        self.down.map(|weight| weight * activation)
    }
}

struct Experts {
    router: [Pair; 3],
    routed: [Expert; 3],
    shared_gate: Pair,
    shared: Expert,
}

const EXPERTS: Experts = Experts {
    router: [[0.5, -1.0], [1.0, 1.0], [-1.0, 0.5]],
    routed: [
        Expert {
            gate: [1.0, 0.0],
            up: [0.0, 1.0],
            down: [-1.0, 2.0],
        },
        Expert {
            gate: [0.0, 1.0],
            up: [1.0, -1.0],
            down: [1.0, -1.0],
        },
        Expert {
            gate: [-1.0, 1.0],
            up: [2.0, 0.0],
            down: [2.0, 1.0],
        },
    ],
    shared_gate: [0.0, 1.0],
    shared: Expert {
        gate: [1.0, 1.0],
        up: [0.0, 1.0],
        down: [-2.0, 1.0],
    },
};

fn route(logits: [f32; 3]) -> ([usize; 2], Pair) {
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let selected = [order[0], order[1]];
    // Renormalizing the top-two full-softmax probabilities is equivalent to
    // softmax over just the selected logits.
    (selected, softmax(selected.map(|i| logits[i])))
}

impl Experts {
    fn forward(&self, input: Pair) -> Pair {
        let (selected, weights) = route(self.router.map(|row| dot(row, input)));
        let routed = selected.map(|i| self.routed[i].forward(input));
        let shared = self.shared.forward(input);
        let shared_gate = sigmoid(dot(self.shared_gate, input));
        from_fn(|i| shared_gate.mul_add(shared[i], dot(weights, [routed[0][i], routed[1][i]])))
    }
}

const NGRAM: NgramRows<'static> = NgramRows {
    eos: EOS,
    heads_per_order: 2,
    multipliers: &[3, 5, 7],
    heads: &[
        HeadRange {
            offset: 0,
            size: 11,
        },
        HeadRange {
            offset: 11,
            size: 13,
        },
        HeadRange {
            offset: 24,
            size: 17,
        },
        HeadRange {
            offset: 41,
            size: 19,
        },
    ],
};

fn ngram_embedding(rows: [usize; 4]) -> Pair {
    const TABLE: [f32; 60] = [
        // Bigram heads.
        0.0, 0.125, 0.0, -0.125, 0.25, 0.0, -0.125, 0.0, 0.125, 0.0, 0.25, 0.0, 0.25, 0.0, 0.125,
        -0.25, 0.0, 0.25, 0.0, -0.125, 0.0, 0.125, 0.0, -0.125, // Trigram heads.
        0.25, 0.0, 0.125, 0.0, 0.0, -0.125, 0.0, 0.25, 0.0, -0.25, 0.0, 0.125, 0.0, 0.0, -0.125,
        0.0, 0.25, 0.125, -0.25, 0.0, 0.125, 0.0, 0.25, 0.0, -0.25, 0.0, 0.25, 0.0, -0.125, 0.0,
        0.125, 0.0, 0.25, 0.0, -0.25, 0.0,
    ];
    let [a, b, c, d] = rows.map(|row| TABLE[row]);
    [f32::midpoint(a, -c), f32::midpoint(b, d)]
}
