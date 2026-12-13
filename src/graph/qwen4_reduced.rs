//! Synthetic CPU bring-up for the Qwen 4 indexed-attention text layer.
//!
//! The fixed graph uses two residual streams, one indexed-attention head, and
//! two of three routed experts plus a shared expert. It uses identity rotary
//! embeddings and reduces per-layer embedding (PLE) to hashed lookups and a
//! value projection with constant half-gates and zero convolution weights.
//! The optional verifier groups routed expert work across candidate tokens.
//! The graph has no GGUF intake, recurrent layers, or proposal generator.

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
    verifier: Vec<VerificationRow>,
}

#[derive(Default)]
struct VerificationRow {
    streams: Streams,
    residual: GatedResidual,
    weights: Pair,
    routed: [Pair; 2],
    logits: [f32; EMBEDDINGS.len()],
}

impl ReducedQwen4 {
    /// Reserve a full synthetic context of verification scratch and logits.
    /// Ordinary single-token evaluation retains the serial expert path.
    ///
    /// # Errors
    /// Returns an allocation error if the verifier cannot be reserved.
    pub fn with_grouped_experts() -> Result<Self> {
        let mut decoder = Self::default();
        decoder.verifier.try_reserve_exact(CONTEXT_TOKENS)?;
        decoder
            .verifier
            .resize_with(CONTEXT_TOKENS, VerificationRow::default);
        Ok(decoder)
    }

    fn verify(
        &mut self,
        tokens: &[u32],
        output: &mut Vec<Vec<f32>>,
        check: &(impl Fn() -> Result<()> + ?Sized),
    ) -> Result<()> {
        if tokens.is_empty()
            || tokens.len() > self.verifier.len()
            || tokens.len() > CONTEXT_TOKENS - self.state.position
        {
            return Err(invalid(
                "invalid or disabled synthetic Qwen 4 verification block",
            ));
        }

        // Only the embedding lookup and attention update sequence state.
        // Stage them causally before grouping this layer's expert work.
        check()?;
        let mut next = self.state;
        let mut indices = [[0; 4]; CONTEXT_TOKENS];
        let indices = &mut indices[..tokens.len()];
        NGRAM.lookup_tile(tokens, &next.history, indices.as_flattened_mut())?;
        let rows = &mut self.verifier[..tokens.len()];
        for ((row, &token), &ids) in rows.iter_mut().zip(tokens).zip(indices.iter()) {
            row.streams = next.attention_step(token, ids)?;
            row.residual = GatedResidual::new(row.streams, &EXPERT_RESIDUAL);
            check()?;
        }
        evaluate_routed(rows, |id| {
            check()?;
            Ok(EXPERTS.routed[id])
        })?;
        for row in rows.iter_mut() {
            let block = EXPERTS.combine(row.residual.mixed, row.weights, row.routed);
            row.logits = project(row.residual.inject(row.streams, block));
            if !row.logits.iter().all(|logit| logit.is_finite()) {
                return Err(invalid("nonfinite synthetic Qwen 4 verification logits"));
            }
            check()?;
        }

        output.truncate(rows.len());
        output.try_reserve_exact(rows.len() - output.len())?;
        output.resize_with(rows.len(), Vec::new);
        for (logits, row) in output.iter_mut().zip(rows) {
            logits.clear();
            logits.try_reserve_exact(EMBEDDINGS.len())?;
            logits.extend(row.logits);
        }
        self.state = next;
        Ok(())
    }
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
        if self.state.position == CONTEXT_TOKENS {
            return Err(invalid("synthetic Qwen 4 context is exhausted"));
        }
        output.try_reserve_exact(EMBEDDINGS.len())?;
        let mut indices = [0; 4];
        NGRAM.lookup(token, &self.state.history, &mut indices)?;
        let streams = self.state.attention_step(token, indices)?;
        let residual = GatedResidual::new(streams, &EXPERT_RESIDUAL);
        output.extend(project(
            residual.inject(streams, EXPERTS.forward(residual.mixed)),
        ));
        Ok(())
    }

    fn batched_evaluation_capacity(&self) -> usize {
        self.verifier.len()
    }

    fn evaluate_batch_into(
        &mut self,
        tokens: &[u32],
        output: &mut Vec<Vec<f32>>,
        check: &(impl Fn() -> Result<()> + ?Sized),
    ) -> Result<()> {
        self.verify(tokens, output, check)
            .inspect_err(|_| output.clear())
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
    fn attention_step(&mut self, token: u32, rows: [usize; 4]) -> Result<Streams> {
        let embedding = EMBEDDINGS
            .get(usize::try_from(token)?)
            .ok_or_else(|| invalid("token is outside the synthetic Qwen 4 vocabulary"))?;
        let lexical = ngram_embedding(rows);
        self.history = [self.history[1], token];
        let streams = [from_fn(|feature| embedding[feature] + lexical[feature]); 2];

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
        Ok(attention_input.inject(streams, gated))
    }
}

fn project(streams: Streams) -> [f32; EMBEDDINGS.len()] {
    let hidden = mix_streams(streams.map(rms), &OUTPUT_MIX);
    EMBEDDINGS.map(|weight| dot(hidden, weight))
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

#[derive(Default)]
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
        self.combine(input, weights, routed)
    }

    fn combine(&self, input: Pair, weights: Pair, routed: [Pair; 2]) -> Pair {
        let shared = self.shared.forward(input);
        let shared_gate = sigmoid(dot(self.shared_gate, input));
        from_fn(|i| shared_gate.mul_add(shared[i], dot(weights, [routed[0][i], routed[1][i]])))
    }
}

// Group weight access only. Each token keeps its own activation, original
// router rank and score, including when two tokens select the same expert.
fn evaluate_routed(
    rows: &mut [VerificationRow],
    mut load: impl FnMut(usize) -> Result<Expert>,
) -> Result<()> {
    let mut jobs = [(0, 0, 0); 2 * CONTEXT_TOKENS];
    let jobs = &mut jobs[..2 * rows.len()];
    for (position, row) in rows.iter_mut().enumerate() {
        let (selected, weights) = route(EXPERTS.router.map(|w| dot(w, row.residual.mixed)));
        row.weights = weights;
        for (rank, id) in selected.into_iter().enumerate() {
            jobs[2 * position + rank] = (id, position, rank);
        }
    }
    jobs.sort_unstable_by_key(|job| job.0);
    for group in jobs.chunk_by(|left, right| left.0 == right.0) {
        let expert = load(group[0].0)?;
        for &(_, position, rank) in group {
            let row = &mut rows[position];
            row.routed[rank] = expert.forward(row.residual.mixed);
        }
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::{EXPERTS, Result, VerificationRow, evaluate_routed};

    #[test]
    fn qwen4_grouped_routes_load_only_distinct_experts() -> Result<()> {
        // The first two inputs share routes but need different activations.
        // Expert 2 enters in second place, then a tie selects 0 before 2.
        let inputs = [[1.0, 0.0], [1.0, 0.25], [0.0, 1.0], [-1.0, -1.0]];
        let routes = [[1_usize, 0], [1, 0], [1, 2], [0, 2]];
        let mut rows: [VerificationRow; 4] = std::array::from_fn(|_| VerificationRow::default());
        for (row, input) in rows.iter_mut().zip(inputs) {
            row.residual.mixed = input;
        }
        for (width, expected) in [(2, [1, 1, 0]), (4, [1, 1, 1])] {
            let mut loads = [0; 3];
            evaluate_routed(&mut rows[..width], |id| {
                loads[id] += 1;
                Ok(EXPERTS.routed[id])
            })?;
            assert_eq!(loads, expected);
            for (row, selected) in rows[..width].iter().zip(routes) {
                let input = row.residual.mixed;
                for (actual, id) in row.routed.into_iter().zip(selected) {
                    let expected = EXPERTS.routed[id].forward(input);
                    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
                }
            }
        }
        Ok(())
    }
}
