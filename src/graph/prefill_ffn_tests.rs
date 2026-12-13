//! Adapter FFN consumer controls against the original separate operations.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bonsai_gguf::MetadataValue;

use super::super::ProjectionScratch;
use super::{
    ActiveAdapters, AdapterScratch, Arithmetic, Evaluation, Geometry, MatvecBackend,
    ProjectionTile, RowParallelism, Tensor, TileReuse, Transforms, project_tile,
    project_tile_ffn_swiglu, try_project_tile_ffn_chain,
};
use crate::{
    Result,
    model::{
        Model,
        lora::{MultiRankAdapter, MultiRankPolicy},
    },
};

fn tensor(name: &str, dimensions: &[usize], values: &[f32]) -> Tensor {
    Tensor {
        name: name.into(),
        dimensions: dimensions.to_vec(),
        kind: 0,
        data: Arc::<[u8]>::from(
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .into(),
    }
}

struct Fixture {
    geometry: Geometry,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    transforms: Transforms,
    adapter: MultiRankAdapter,
}

struct TileResult {
    up: Vec<Vec<f32>>,
    outputs: Vec<Vec<f32>>,
}

impl Fixture {
    fn new(width: usize, block: usize) -> Result<Self> {
        let pattern = [-0.75, -0.0, 0.25, 0.5, -0.125, 1.0, -0.5];
        let values = |length, shift| {
            (0..length)
                .map(|index| pattern[(index + shift) % pattern.len()])
                .collect::<Vec<_>>()
        };
        let gate = tensor("blk.0.ffn_gate.weight", &[2, width], &values(2 * width, 0));
        let up = tensor("blk.0.ffn_up.weight", &[2, width], &values(2 * width, 2));
        let down = tensor("blk.0.ffn_down.weight", &[width, 2], &values(2 * width, 4));
        let base = Model {
            metadata: BTreeMap::from([(
                "general.architecture".into(),
                MetadataValue::from("qwen35"),
            )]),
            tensors: BTreeMap::from([(down.name.clone(), down.clone())]),
            identity: "adapter-ffn-base-control".into(),
        };
        let a = tensor(
            "blk.0.ffn_down.weight.lora_a",
            &[width, 1],
            &values(width, 1),
        );
        let b = tensor("blk.0.ffn_down.weight.lora_b", &[1, 2], &[0.25, -0.5]);
        let factors = Model {
            metadata: BTreeMap::from([
                ("general.architecture".into(), MetadataValue::from("qwen35")),
                ("general.type".into(), MetadataValue::from("adapter")),
                ("adapter.type".into(), MetadataValue::from("lora")),
                ("adapter.lora.alpha".into(), MetadataValue::from(1.0_f32)),
                ("adapter.lora_alpha".into(), MetadataValue::from(1.0_f32)),
            ]),
            tensors: BTreeMap::from([(a.name.clone(), a), (b.name.clone(), b)]),
            identity: "adapter-ffn-factor-control".into(),
        };
        Ok(Self {
            geometry: Geometry {
                embedding: 2,
                feed_forward: width,
                heads: 1,
                kv_heads: 1,
                head: 2,
                rope: 2,
                rope_sections: [1, 0, 0, 0],
                rope_base: 10_000.0,
                epsilon: 0.000_001,
                ssm_head: 2,
                ssm_keys: 1,
                ssm_values: 1,
                convolution: 2,
            },
            transforms: Transforms {
                block,
                weights: BTreeSet::from([down.name.clone()]),
                signs: BTreeMap::from([(
                    width,
                    (0..width)
                        .map(|index| if index % 3 == 0 { -1.0 } else { 1.0 })
                        .collect(),
                )]),
                ..Transforms::default()
            },
            adapter: MultiRankAdapter::from_model(&base, &factors, MultiRankPolicy::AnyLinear)?,
            gate,
            up,
            down,
        })
    }

    fn decode(
        &self,
        arithmetic: Arithmetic,
        workers: usize,
        scale: f32,
        input: &[f32],
        fused: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        // Match Qwen35 graph construction: arithmetic controls both the
        // projection reduction contract and the adapter's original-basis dot.
        // A default scratch would silently compare source-order F32 decode
        // against pinned FMA tiled projection for aligned down weights.
        let mut projection = ProjectionScratch {
            matvec: arithmetic.scratch(MatvecBackend::Scalar),
            ..ProjectionScratch::default()
        };
        projection
            .matvec
            .set_row_parallelism(RowParallelism::new(workers)?);
        let mut adapter_scratch = AdapterScratch::new(
            MatvecBackend::Scalar,
            matches!(arithmetic, Arithmetic::PinnedSwift),
        );
        let mut evaluation = Evaluation {
            geometry: &self.geometry,
            arithmetic,
            transforms: &self.transforms,
            position: 0,
            mrope_positions: [0; 4],
            frequencies_ready: false,
            projection: &mut projection,
            adapters: ActiveAdapters {
                multi_rank: Some(&self.adapter),
                multi_rank_scale: scale,
                ..ActiveAdapters::default()
            },
            adapter_scratch: &mut adapter_scratch,
            executor: None,
        };
        let mut gate = Vec::new();
        let mut up = Vec::new();
        if fused {
            evaluation.project_ffn_swiglu_into(
                &self.gate, &self.up, &self.down, input, &mut gate, &mut up,
            )?;
            assert_eq!(
                evaluation.projection.pre_transformed_len,
                self.transforms
                    .can_block_hadamard(up.len())
                    .then_some(up.len()),
                "decode reuse: width={}, block={}, workers={workers}, scale={scale}",
                self.geometry.feed_forward,
                self.transforms.block,
            );
            assert_eq!(
                evaluation
                    .projection
                    .fusions
                    .adapter_swiglu_hadamard
                    .completed,
                u64::from(self.transforms.can_block_hadamard(up.len())),
                "adapter fusion must identify the branch actually completed"
            );
        } else {
            evaluation.project_group_into([&self.up, &self.gate], input, [&mut up, &mut gate])?;
            arithmetic.swiglu_in_place_with_parallelism(
                &gate,
                &mut up,
                evaluation.projection.matvec.row_parallelism(),
            )?;
        }
        let mut output = Vec::new();
        evaluation.project_into(&self.down, &up, &mut output)?;
        Ok((up, output))
    }

    fn tile(
        &self,
        arithmetic: Arithmetic,
        workers: usize,
        scale: f32,
        inputs: &[Vec<f32>],
        scenario: &str,
    ) -> Result<TileResult> {
        let mut projector = ProjectionTile::with_backend(MatvecBackend::Scalar);
        projector.set_row_parallelism(RowParallelism::new(workers)?);
        let mut projection_scratch = arithmetic.scratch(MatvecBackend::Scalar);
        let mut adapter_scratch = AdapterScratch::new(
            MatvecBackend::Scalar,
            matches!(arithmetic, Arithmetic::PinnedSwift),
        );
        let mut gate = vec![Vec::new(); inputs.len()];
        let mut up = vec![Vec::new(); inputs.len()];
        let mut transformed = vec![Vec::new(); inputs.len()];
        let reuse = project_tile_ffn_swiglu(
            &self.transforms,
            &self.geometry,
            arithmetic,
            ActiveAdapters {
                multi_rank: Some(&self.adapter),
                multi_rank_scale: scale,
                ..ActiveAdapters::default()
            },
            &mut adapter_scratch,
            &mut projection_scratch,
            TileReuse::default(),
            &self.gate,
            &self.up,
            &self.down,
            inputs,
            &mut gate,
            &mut up,
            &mut transformed,
            &mut projector,
            None,
            &|| Ok(()),
        )?;
        assert_eq!(
            reuse.basis.is_some(),
            self.transforms.block >= 16,
            "{scenario}: tile reuse"
        );
        let mut outputs = vec![Vec::new(); inputs.len()];
        let _ = project_tile(
            &self.transforms,
            &self.geometry,
            arithmetic,
            ActiveAdapters {
                multi_rank: Some(&self.adapter),
                multi_rank_scale: scale,
                ..ActiveAdapters::default()
            },
            &mut adapter_scratch,
            &mut projection_scratch,
            reuse,
            &self.down,
            &up,
            &mut outputs,
            &mut transformed,
            &mut projector,
            None,
            &|| Ok(()),
        )?;
        Ok(TileResult { up, outputs })
    }
}

fn same_bits(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: result lengths");
    let mismatch =
        actual
            .iter()
            .zip(expected)
            .enumerate()
            .find_map(|(index, (actual, expected))| {
                (actual.to_bits() != expected.to_bits()).then_some((
                    index,
                    actual.to_bits(),
                    expected.to_bits(),
                ))
            });
    assert!(
        mismatch.is_none(),
        "{context}: first differing (index, actual bits, expected bits) = {mismatch:?}"
    );
}

#[test]
fn adapter_ffn_consumers_retain_original_basis_and_exact_down_correction() -> Result<()> {
    let workers = if cfg!(feature = "parallel-rows") {
        4
    } else {
        1
    };
    for (arithmetic, name) in [
        (Arithmetic::Source, "source"),
        (Arithmetic::PinnedSwift, "pinned"),
    ] {
        for (width, block) in [(32, 16), (4096, 256), (32, 8)] {
            let fixture = Fixture::new(width, block)?;
            for scale in [0.0, 1.3] {
                let scenario = format!(
                    "{name}, width={width}, block={block}, workers={workers}, scale={scale}"
                );
                let inputs = vec![vec![0.75, -0.5], vec![-0.25, 1.0], vec![0.0, -0.0]];
                let expected = inputs
                    .iter()
                    .map(|input| fixture.decode(arithmetic, workers, scale, input, false))
                    .collect::<Result<Vec<_>>>()?;
                for (token, (input, (expected_up, expected_output))) in
                    inputs.iter().zip(&expected).enumerate()
                {
                    let (up, output) = fixture.decode(arithmetic, workers, scale, input, true)?;
                    same_bits(
                        &up,
                        expected_up,
                        &format!("{scenario}: decode token {token} up"),
                    );
                    same_bits(
                        &output,
                        expected_output,
                        &format!("{scenario}: decode token {token} down output"),
                    );
                }

                let TileResult { up, outputs } =
                    fixture.tile(arithmetic, workers, scale, &inputs, &scenario)?;
                for (token, ((up, output), (expected_up, expected_output))) in
                    up.iter().zip(&outputs).zip(&expected).enumerate()
                {
                    same_bits(
                        up,
                        expected_up,
                        &format!("{scenario}: tile token {token} up"),
                    );
                    same_bits(
                        output,
                        expected_output,
                        &format!("{scenario}: tile token {token} down output"),
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn adapter_ffn_preparation_rejects_invalid_geometry_and_never_replays_failed_swiglu() -> Result<()>
{
    for (arithmetic, name) in [
        (Arithmetic::Source, "source"),
        (Arithmetic::PinnedSwift, "pinned"),
    ] {
        let gate = vec![0.5; 32];
        let original_up = vec![0.25; 32];
        for (gate, block, signs) in [
            (&gate[..31], 16, None),
            (&gate[..], 0, None),
            (&gate[..], 32, Some(&gate[..31])),
        ] {
            let mut up = original_up.clone();
            let mut transformed = vec![42.0];
            assert!(
                arithmetic
                    .swiglu_hadamard_preserving_up_into(
                        gate,
                        &mut up,
                        block,
                        signs,
                        &RowParallelism::default(),
                        &mut transformed,
                    )
                    .is_err()
            );
            same_bits(
                &up,
                &original_up,
                &format!("{name}: invalid block {block} up"),
            );
            assert_eq!(transformed.len(), 0);
        }
        let mut up = original_up.clone();
        let mut signs = vec![1.0; 32];
        signs[0] = f32::INFINITY;
        let mut expected = original_up[..16].to_vec();
        arithmetic.swiglu_in_place(&gate[..16], &mut expected)?;
        let mut transformed = Vec::new();
        assert!(
            arithmetic
                .swiglu_hadamard_preserving_up_into(
                    &gate,
                    &mut up,
                    16,
                    Some(&signs),
                    &RowParallelism::default(),
                    &mut transformed,
                )
                .is_err_and(
                    |error| error.to_string() == "Hadamard requires a finite power-of-two block"
                )
        );
        same_bits(
            &up[..16],
            &expected,
            &format!("{name}: failed first block up"),
        );
        same_bits(
            &up[16..],
            &original_up[16..],
            &format!("{name}: untouched later block up"),
        );
        assert_eq!(transformed.len(), 0);
    }
    Ok(())
}

fn pq2_tensor(name: &str, seed: u8) -> Tensor {
    let mut block = [0_u8; 34];
    block[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    for (index, byte) in block[2..].iter_mut().enumerate() {
        *byte = match (usize::from(seed) + index) % 4 {
            0 => 0xaa,
            1 => 0x00,
            2 => 0x56,
            _ => 0x91,
        };
    }
    Tensor {
        name: name.into(),
        dimensions: vec![128, 128],
        kind: 142,
        data: Arc::<[u8]>::from(block.repeat(128)).into(),
    }
}

fn ffn_transforms(down_name: &str) -> Transforms {
    Transforms {
        block: 32,
        weights: BTreeSet::from([down_name.to_owned()]),
        signs: BTreeMap::from([(128, vec![1.0; 128])]),
        ..Transforms::default()
    }
}

const fn as_executor(
    exec: &mut RecordingFfnExecutor,
) -> &mut dyn crate::kernels::Pq2ProjectionExecutor {
    exec
}

struct RecordingFfnExecutor {
    arithmetic: Arithmetic,
    transforms: Transforms,
    geometry: Geometry,
    allow_chain_lora: bool,
    chain_calls: usize,
    swiglu_calls: usize,
    project_calls: usize,
}

impl RecordingFfnExecutor {
    fn cpu_matvec(&self, tensor: &Tensor, activation: &[f32], output: &mut Vec<f32>) -> Result<()> {
        let mut scratch = self.arithmetic.scratch(MatvecBackend::Scalar);
        scratch
            .prepare(tensor, activation)?
            .matvec_into(tensor, output)
    }
}

impl crate::kernels::Pq2ProjectionExecutor for RecordingFfnExecutor {
    fn identity(&self) -> &'static str {
        "recording-ffn-test-executor"
    }

    fn supports(&self, _tensor: &Tensor) -> bool {
        false
    }

    fn supports_tile_tokens(&self) -> bool {
        true
    }

    fn project(
        &mut self,
        _tensor: &Tensor,
        _activation: &[crate::kernels::Q8KBlock],
        _fused: bool,
        _output: &mut Vec<f32>,
    ) -> Result<()> {
        Err(crate::invalid("unexpected quantized submission"))
    }

    fn supports_f32(&self, tensor: &Tensor) -> bool {
        tensor.kind == 142
    }

    fn project_f32(
        &mut self,
        tensor: &Tensor,
        activation: &[f32],
        _pinned: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.project_calls += 1;
        self.cpu_matvec(tensor, activation, output)
    }

    fn supports_f32_ffn_swiglu(&self, gate: &Tensor, up: &Tensor) -> bool {
        gate.kind == 142 && up.kind == 142
    }

    fn project_f32_ffn_swiglu(
        &mut self,
        gate: &Tensor,
        up: &Tensor,
        activation: &[f32],
        _pinned: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.swiglu_calls += 1;
        let mut gate_out = Vec::new();
        self.cpu_matvec(gate, activation, &mut gate_out)?;
        self.cpu_matvec(up, activation, output)?;
        self.arithmetic.swiglu_in_place(&gate_out, output)
    }

    fn supports_f32_ffn_chain(&self, tensors: [&Tensor; 3]) -> bool {
        tensors.iter().all(|tensor| tensor.kind == 142)
    }

    fn project_f32_ffn_chain(
        &mut self,
        [gate, up, down]: [&Tensor; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        pinned: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.chain_calls += 1;
        let mut mid = Vec::new();
        let mut gate_out = Vec::new();
        self.cpu_matvec(gate, activation, &mut gate_out)?;
        self.cpu_matvec(up, activation, &mut mid)?;
        self.arithmetic.swiglu_in_place(&gate_out, &mut mid)?;
        let _ = (hadamard_block_size, pinned);
        let mut rotated = Vec::new();
        let down_input = if self.transforms.basis(down).0 {
            self.transforms
                .transform_into(down, &mid, &self.geometry, &mut rotated)?;
            rotated.as_slice()
        } else {
            mid.as_slice()
        };
        self.cpu_matvec(down, down_input, output)?;
        if let Some(residual) = residual {
            super::super::add_finite(output, residual, "test ffn chain")?;
        }
        Ok(())
    }

    fn supports_f32_ffn_chain_lora(&self, _tensors: [&Tensor; 3]) -> bool {
        false
    }

    fn project_f32_ffn_chain_lora(
        &mut self,
        _tensors: [&Tensor; 3],
        _activation: &[f32],
        _residual: Option<&[f32]>,
        _hadamard_block_size: Option<u32>,
        _lora_a: &[f32],
        _pinned: bool,
        _output: &mut Vec<f32>,
    ) -> Result<f32> {
        Err(crate::invalid(
            "ffn_chain_lora unused after RankOneAdapter removal",
        ))
    }
}

struct Pq2FfnFixture {
    geometry: Geometry,
    transforms: Transforms,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    down_adapter: MultiRankAdapter,
    attn_adapter: MultiRankAdapter,
}

impl Pq2FfnFixture {
    fn new() -> Result<Self> {
        let gate = pq2_tensor("blk.0.ffn_gate.weight", 0);
        let up = pq2_tensor("blk.0.ffn_up.weight", 1);
        let down = pq2_tensor("blk.0.ffn_down.weight", 2);
        let attn_out = pq2_tensor("blk.0.attn_output.weight", 3);
        let adapter_for = |target: &Tensor| -> Result<MultiRankAdapter> {
            let base = Model {
                metadata: BTreeMap::from([(
                    "general.architecture".into(),
                    MetadataValue::from("qwen35"),
                )]),
                tensors: BTreeMap::from([(target.name.clone(), target.clone())]),
                identity: "pq2-adapter-base".into(),
            };
            let a_vals: Vec<f32> = (0..128)
                .map(|i| if i % 3 == 0 { 0.125 } else { -0.0625 })
                .collect();
            let b_vals: Vec<f32> = (0..128)
                .map(|i| if i % 2 == 0 { 0.25 } else { -0.125 })
                .collect();
            let a = tensor(&format!("{}.lora_a", target.name), &[128, 1], &a_vals);
            let b = tensor(&format!("{}.lora_b", target.name), &[1, 128], &b_vals);
            let factors = Model {
                metadata: BTreeMap::from([
                    ("general.architecture".into(), MetadataValue::from("qwen35")),
                    ("general.type".into(), MetadataValue::from("adapter")),
                    ("adapter.type".into(), MetadataValue::from("lora")),
                    ("adapter.lora.alpha".into(), MetadataValue::from(1.0_f32)),
                    ("adapter.lora_alpha".into(), MetadataValue::from(1.0_f32)),
                ]),
                tensors: BTreeMap::from([(a.name.clone(), a), (b.name.clone(), b)]),
                identity: "pq2-adapter-factors".into(),
            };
            MultiRankAdapter::from_model(&base, &factors, MultiRankPolicy::AnyLinear)
        };
        Ok(Self {
            geometry: Geometry {
                embedding: 128,
                feed_forward: 128,
                heads: 1,
                kv_heads: 1,
                head: 128,
                rope: 64,
                rope_sections: [32, 0, 0, 0],
                rope_base: 10_000.0,
                epsilon: 0.000_001,
                ssm_head: 128,
                ssm_keys: 1,
                ssm_values: 1,
                convolution: 4,
            },
            transforms: ffn_transforms(&down.name),
            down_adapter: adapter_for(&down)?,
            attn_adapter: adapter_for(&attn_out)?,
            gate,
            up,
            down,
        })
    }

    fn executor(&self, arithmetic: Arithmetic) -> RecordingFfnExecutor {
        RecordingFfnExecutor {
            arithmetic,
            transforms: ffn_transforms(&self.down.name),
            geometry: self.geometry.clone(),
            allow_chain_lora: false,
            chain_calls: 0,
            swiglu_calls: 0,
            project_calls: 0,
        }
    }

    fn run_decode(
        &self,
        arithmetic: Arithmetic,
        adapter: Option<&MultiRankAdapter>,
        scale: f32,
        input: &[f32],
        residual: &[f32],
        executor: Option<&mut RecordingFfnExecutor>,
    ) -> Result<(Vec<f32>, crate::graph::fusion::FusionStatistics)> {
        let mut projection = ProjectionScratch {
            matvec: arithmetic.scratch(MatvecBackend::Scalar),
            ..ProjectionScratch::default()
        };
        let mut adapter_scratch = AdapterScratch::new(
            MatvecBackend::Scalar,
            matches!(arithmetic, Arithmetic::PinnedSwift),
        );
        let mut evaluation = Evaluation {
            geometry: &self.geometry,
            arithmetic,
            transforms: &self.transforms,
            position: 0,
            mrope_positions: [0; 4],
            frequencies_ready: false,
            projection: &mut projection,
            adapters: ActiveAdapters {
                multi_rank: adapter,
                multi_rank_scale: scale,
                ..ActiveAdapters::default()
            },
            adapter_scratch: &mut adapter_scratch,
            executor: executor.map(as_executor),
        };
        let mut output = Vec::new();
        if !evaluation.try_project_ffn_chain_into(
            &self.gate,
            &self.up,
            &self.down,
            input,
            Some(residual),
            &mut output,
        )? {
            let mut gate_out = Vec::new();
            let mut up_out = Vec::new();
            evaluation.project_ffn_swiglu_into(
                &self.gate,
                &self.up,
                &self.down,
                input,
                &mut gate_out,
                &mut up_out,
            )?;
            evaluation.project_into(&self.down, &up_out, &mut output)?;
            output
                .iter_mut()
                .zip(residual)
                .for_each(|(out, res)| *out += *res);
        }
        let stats = evaluation.projection.fusions;
        Ok((output, stats))
    }

    fn run_tile(
        &self,
        arithmetic: Arithmetic,
        adapter: Option<&MultiRankAdapter>,
        scale: f32,
        inputs: &[Vec<f32>],
        residuals: &[Vec<f32>],
        mut executor: Option<&mut RecordingFfnExecutor>,
    ) -> Result<Vec<Vec<f32>>> {
        let mut projector = ProjectionTile::with_backend(MatvecBackend::Scalar);
        let mut projection_scratch = arithmetic.scratch(MatvecBackend::Scalar);
        let mut adapter_scratch = AdapterScratch::new(
            MatvecBackend::Scalar,
            matches!(arithmetic, Arithmetic::PinnedSwift),
        );
        let mut outputs = vec![Vec::new(); inputs.len()];
        let mut transformed = vec![Vec::new(); inputs.len()];
        let mut gate_out = vec![Vec::new(); inputs.len()];
        let mut up_out = vec![Vec::new(); inputs.len()];
        if !try_project_tile_ffn_chain(
            &self.transforms,
            &self.geometry,
            arithmetic,
            ActiveAdapters {
                multi_rank: adapter,
                multi_rank_scale: scale,
                ..ActiveAdapters::default()
            },
            TileReuse::default(),
            [&self.gate, &self.up, &self.down],
            inputs,
            Some(residuals),
            &mut outputs,
            &mut transformed,
            &projector,
            executor.as_deref_mut().map(as_executor),
            &|| Ok(()),
        )? {
            let reuse = project_tile_ffn_swiglu(
                &self.transforms,
                &self.geometry,
                arithmetic,
                ActiveAdapters {
                    multi_rank: adapter,
                    multi_rank_scale: scale,
                    ..ActiveAdapters::default()
                },
                &mut adapter_scratch,
                &mut projection_scratch,
                TileReuse::default(),
                &self.gate,
                &self.up,
                &self.down,
                inputs,
                &mut gate_out,
                &mut up_out,
                &mut transformed,
                &mut projector,
                executor.as_deref_mut().map(as_executor),
                &|| Ok(()),
            )?;
            let _ = project_tile(
                &self.transforms,
                &self.geometry,
                arithmetic,
                ActiveAdapters {
                    multi_rank: adapter,
                    multi_rank_scale: scale,
                    ..ActiveAdapters::default()
                },
                &mut adapter_scratch,
                &mut projection_scratch,
                reuse,
                &self.down,
                &up_out,
                &mut outputs,
                &mut transformed,
                &mut projector,
                executor.map(as_executor),
                &|| Ok(()),
            )?;
            for (out_row, res_row) in outputs.iter_mut().zip(residuals) {
                out_row
                    .iter_mut()
                    .zip(res_row)
                    .for_each(|(out, res)| *out += *res);
            }
        }
        Ok(outputs)
    }
}

fn verify_arithmetic_external_ffn_lora(
    fixture: &Pq2FfnFixture,
    arithmetic: Arithmetic,
    inputs: &[Vec<f32>],
    residuals: &[Vec<f32>],
) -> Result<()> {
    let (expected_zero, _) = fixture.run_decode(
        arithmetic,
        Some(&fixture.down_adapter),
        0.0,
        &inputs[0],
        &residuals[0],
        None,
    )?;
    let mut exec = fixture.executor(arithmetic);
    let (actual_zero, summary_zero) = fixture.run_decode(
        arithmetic,
        Some(&fixture.down_adapter),
        0.0,
        &inputs[0],
        &residuals[0],
        Some(&mut exec),
    )?;
    same_bits(&actual_zero, &expected_zero, "decode scale=0 chain");
    assert_eq!(summary_zero.external_ffn_chain.completed, 1);
    assert_eq!(exec.chain_calls, 1);

    let mut tile_exec = fixture.executor(arithmetic);
    let tile_zero = fixture.run_tile(
        arithmetic,
        Some(&fixture.down_adapter),
        0.0,
        inputs,
        residuals,
        Some(&mut tile_exec),
    )?;
    assert_eq!(tile_exec.chain_calls, 2);
    same_bits(&tile_zero[0], &expected_zero, "tile scale=0 chain");

    let (expected_down, _) = fixture.run_decode(
        arithmetic,
        Some(&fixture.down_adapter),
        1.3,
        &inputs[0],
        &residuals[0],
        None,
    )?;
    let mut exec = fixture.executor(arithmetic);
    let (actual_down, summary_down) = fixture.run_decode(
        arithmetic,
        Some(&fixture.down_adapter),
        1.3,
        &inputs[0],
        &residuals[0],
        Some(&mut exec),
    )?;
    same_bits(&actual_down, &expected_down, "decode down-only swiglu");
    assert_eq!(summary_down.external_ffn_chain.completed, 0);
    assert_eq!(summary_down.external_ffn_swiglu.completed, 1);
    assert_eq!(exec.chain_calls, 0);
    assert_eq!(exec.swiglu_calls, 1);
    assert_eq!(exec.project_calls, 1);

    let mut tile_exec = fixture.executor(arithmetic);
    let tile_down = fixture.run_tile(
        arithmetic,
        Some(&fixture.down_adapter),
        1.3,
        inputs,
        residuals,
        Some(&mut tile_exec),
    )?;
    assert_eq!(tile_exec.chain_calls, 0);
    assert_eq!(tile_exec.swiglu_calls, 2);
    assert_eq!(tile_exec.project_calls, 2);
    same_bits(&tile_down[0], &expected_down, "tile down-only swiglu");

    // Non-FFN adapter (targeting attn_output only) unlocks full FFN chain even at nonzero scale.
    let (expected_attn, _) = fixture.run_decode(
        arithmetic,
        Some(&fixture.attn_adapter),
        1.3,
        &inputs[0],
        &residuals[0],
        None,
    )?;
    let mut exec = fixture.executor(arithmetic);
    let (actual_attn, summary_attn) = fixture.run_decode(
        arithmetic,
        Some(&fixture.attn_adapter),
        1.3,
        &inputs[0],
        &residuals[0],
        Some(&mut exec),
    )?;
    same_bits(&actual_attn, &expected_attn, "decode attn-only lora chain");
    assert_eq!(summary_attn.external_ffn_chain.completed, 1);
    assert_eq!(exec.chain_calls, 1);
    Ok(())
}

#[test]
fn external_ffn_chain_and_swiglu_unlock_for_inactive_and_down_only_lora() -> Result<()> {
    let fixture = Pq2FfnFixture::new()?;
    let input_a: Vec<f32> = (0..128)
        .map(|i| if i % 2 == 0 { 0.375 } else { -0.25 })
        .collect();
    let input_b: Vec<f32> = (0..128)
        .map(|i| if i % 5 == 0 { -0.5 } else { 0.125 })
        .collect();
    let inputs = vec![input_a, input_b];
    let residuals = vec![vec![0.125; 128], vec![-0.25; 128]];
    let untargeted_gate = pq2_tensor("blk.1.ffn_gate.weight", 0);
    let untargeted_up = pq2_tensor("blk.1.ffn_up.weight", 1);
    let untargeted_down = pq2_tensor("blk.1.ffn_down.weight", 2);

    for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
        verify_arithmetic_external_ffn_lora(&fixture, arithmetic, &inputs, &residuals)?;

        let mut proj = ProjectionScratch {
            matvec: arithmetic.scratch(MatvecBackend::Scalar),
            ..ProjectionScratch::default()
        };
        let mut adapter_scratch = AdapterScratch::new(
            MatvecBackend::Scalar,
            matches!(arithmetic, Arithmetic::PinnedSwift),
        );
        let mut untargeted_exec = fixture.executor(arithmetic);
        let mut eval = Evaluation {
            geometry: &fixture.geometry,
            arithmetic,
            transforms: &fixture.transforms,
            position: 0,
            mrope_positions: [0; 4],
            frequencies_ready: false,
            projection: &mut proj,
            adapters: ActiveAdapters {
                multi_rank: Some(&fixture.down_adapter),
                multi_rank_scale: 1.3,
                ..ActiveAdapters::default()
            },
            adapter_scratch: &mut adapter_scratch,
            executor: Some(&mut untargeted_exec),
        };
        let mut out = Vec::new();
        assert!(eval.try_project_ffn_chain_into(
            &untargeted_gate,
            &untargeted_up,
            &untargeted_down,
            &inputs[0],
            Some(&residuals[0]),
            &mut out,
        )?);
        assert_eq!(untargeted_exec.chain_calls, 1);
    }
    Ok(())
}

struct MixedPhaseGateExecutor {
    supports_tiles: bool,
    f32_calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl crate::kernels::Pq2ProjectionExecutor for MixedPhaseGateExecutor {
    fn identity(&self) -> &'static str {
        "mixed-phase-gate-test"
    }

    fn supports(&self, _tensor: &Tensor) -> bool {
        false
    }

    fn supports_f32(&self, tensor: &Tensor) -> bool {
        tensor.kind == 142
    }

    fn supports_tile_tokens(&self) -> bool {
        self.supports_tiles
    }

    fn project(
        &mut self,
        _tensor: &Tensor,
        _activation: &[crate::kernels::Q8KBlock],
        _fused: bool,
        _output: &mut Vec<f32>,
    ) -> Result<()> {
        Err(crate::invalid("unexpected Q8_K call"))
    }

    fn project_f32(
        &mut self,
        tensor: &Tensor,
        activation: &[f32],
        pinned: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.f32_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut scratch = if pinned {
            crate::kernels::MatvecScratch::with_pinned_backend(MatvecBackend::Scalar)
        } else {
            crate::kernels::MatvecScratch::with_backend(MatvecBackend::Scalar)
        };
        scratch
            .prepare(tensor, activation)?
            .matvec_into(tensor, output)
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Build a complete 128-wide single-layer full-attention + FFN PQ2 fixture"
)]
fn pq2_tiled_graph_fixture() -> Model {
    let mut metadata = BTreeMap::new();
    for (key, value) in [
        ("general.architecture", MetadataValue::from("qwen35")),
        ("qwen35.block_count", MetadataValue::from(1_u32)),
        ("qwen35.context_length", MetadataValue::from(32_u32)),
        ("qwen35.embedding_length", MetadataValue::from(128_u32)),
        ("qwen35.feed_forward_length", MetadataValue::from(128_u32)),
        ("qwen35.attention.head_count", MetadataValue::from(1_u32)),
        ("qwen35.attention.head_count_kv", MetadataValue::from(1_u32)),
        ("qwen35.attention.key_length", MetadataValue::from(128_u32)),
        (
            "qwen35.attention.value_length",
            MetadataValue::from(128_u32),
        ),
        ("qwen35.rope.dimension_count", MetadataValue::from(64_u32)),
        ("qwen35.rope.freq_base", MetadataValue::from(10_000.0_f32)),
        (
            "qwen35.attention.layer_norm_rms_epsilon",
            MetadataValue::from(1e-6_f32),
        ),
        ("qwen35.full_attention_interval", MetadataValue::from(1_u32)),
        ("qwen35.ssm.state_size", MetadataValue::from(1_u32)),
        ("qwen35.ssm.group_count", MetadataValue::from(1_u32)),
        ("qwen35.ssm.time_step_rank", MetadataValue::from(1_u32)),
        ("qwen35.ssm.inner_size", MetadataValue::from(1_u32)),
        ("qwen35.ssm.conv_kernel", MetadataValue::from(2_u32)),
    ] {
        metadata.insert(key.to_owned(), value);
    }
    metadata.insert(
        "qwen35.rope.dimension_sections".to_owned(),
        MetadataValue::from(vec![32_u32, 0, 0, 0]),
    );
    metadata.insert(
        "qwen35.attention.recurrent_layers".to_owned(),
        MetadataValue::from(vec![false]),
    );
    let f32_tensor = |name: &str, dimensions: &[usize], val: f32| -> Tensor {
        let len: usize = dimensions.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|idx| if idx % 2 == 0 { val } else { -val * 0.5 })
            .collect();
        tensor(name, dimensions, &vals)
    };
    let pq2_rect = |name: &str, cols: usize, rows: usize, seed: u8| -> Tensor {
        let mut block = [0_u8; 34];
        block[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
        for (idx, byte) in block[2..].iter_mut().enumerate() {
            *byte = u8::try_from((idx * 17 + usize::from(seed)) % 256).unwrap_or(0);
        }
        Tensor {
            name: name.to_owned(),
            dimensions: vec![cols, rows],
            kind: 142,
            data: Arc::<[u8]>::from(block.repeat((cols / 128) * rows)).into(),
        }
    };
    let tensors = BTreeMap::from([
        (
            "token_embd.weight".to_owned(),
            f32_tensor("token_embd.weight", &[128, 2], 0.25),
        ),
        (
            "output.weight".to_owned(),
            f32_tensor("output.weight", &[128, 2], -0.25),
        ),
        (
            "output_norm.weight".to_owned(),
            tensor("output_norm.weight", &[128], &vec![1.0_f32; 128]),
        ),
        (
            "blk.0.attn_norm.weight".to_owned(),
            tensor("blk.0.attn_norm.weight", &[128], &vec![1.0_f32; 128]),
        ),
        (
            "blk.0.post_attention_norm.weight".to_owned(),
            tensor(
                "blk.0.post_attention_norm.weight",
                &[128],
                &vec![1.0_f32; 128],
            ),
        ),
        (
            "blk.0.attn_q.weight".to_owned(),
            pq2_rect("blk.0.attn_q.weight", 128, 256, 1),
        ),
        (
            "blk.0.attn_k.weight".to_owned(),
            pq2_rect("blk.0.attn_k.weight", 128, 128, 2),
        ),
        (
            "blk.0.attn_v.weight".to_owned(),
            pq2_rect("blk.0.attn_v.weight", 128, 128, 3),
        ),
        (
            "blk.0.attn_output.weight".to_owned(),
            pq2_rect("blk.0.attn_output.weight", 128, 128, 4),
        ),
        (
            "blk.0.attn_q_norm.weight".to_owned(),
            tensor("blk.0.attn_q_norm.weight", &[128], &vec![1.0_f32; 128]),
        ),
        (
            "blk.0.attn_k_norm.weight".to_owned(),
            tensor("blk.0.attn_k_norm.weight", &[128], &vec![1.0_f32; 128]),
        ),
        (
            "blk.0.ffn_up.weight".to_owned(),
            pq2_rect("blk.0.ffn_up.weight", 128, 128, 5),
        ),
        (
            "blk.0.ffn_gate.weight".to_owned(),
            pq2_rect("blk.0.ffn_gate.weight", 128, 128, 6),
        ),
        (
            "blk.0.ffn_down.weight".to_owned(),
            pq2_rect("blk.0.ffn_down.weight", 128, 128, 7),
        ),
    ]);
    Model {
        metadata,
        tensors,
        identity: "pq2-mixed-phase-tile-gate".to_owned(),
    }
}

#[test]
fn mixed_phase_tile_gate_skips_decode_executor_on_tiled_ingest_block_and_keeps_decode() -> Result<()>
{
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::Decoder as _;

    let mut cpu_ref = super::super::Qwen35::new(pq2_tiled_graph_fixture(), 32)?;
    let cpu_scratch = cpu_ref.tiled_prefill_scratch_bytes(8)?;
    cpu_ref = cpu_ref.with_tiled_prefill(8, cpu_scratch)?;
    cpu_ref.ingest_block(&[0, 1, 0, 1], &|| Ok(()))?;
    let mut cpu_logits = Vec::new();
    cpu_ref.evaluate_finite_into(1, &mut cpu_logits)?;

    // Single-token decode executor (supports_tile_tokens = false) must NOT be called during
    // tiled ingest_block, while evaluate_finite_into MUST still use the executor.
    let mut mixed = super::super::Qwen35::new(pq2_tiled_graph_fixture(), 32)?;
    let mixed_scratch = mixed.tiled_prefill_scratch_bytes(8)?;
    mixed = mixed.with_tiled_prefill(8, mixed_scratch)?;
    let mixed_calls = Arc::new(AtomicUsize::new(0));
    mixed.set_projection_executor(Some(Box::new(MixedPhaseGateExecutor {
        supports_tiles: false,
        f32_calls: Arc::clone(&mixed_calls),
    })));
    mixed.ingest_block(&[0, 1, 0, 1], &|| Ok(()))?;
    assert_eq!(mixed_calls.load(Ordering::Relaxed), 0);
    assert_eq!(mixed.tiled_prefill_statistics().completed_tokens, 4);
    assert!(mixed.tiled_prefill_statistics().packed_projections > 0);
    let mut mixed_logits = Vec::new();
    mixed.evaluate_finite_into(1, &mut mixed_logits)?;
    assert!(mixed_calls.load(Ordering::Relaxed) > 0);
    same_bits(&mixed_logits, &cpu_logits, "mixed-phase decode parity");

    // Verify supports_tile_tokens=true runs the external executor during ingest_block.
    let mut tile_exec_check = super::super::Qwen35::new(pq2_tiled_graph_fixture(), 32)?;
    let tile_scratch = tile_exec_check.tiled_prefill_scratch_bytes(8)?;
    tile_exec_check = tile_exec_check.with_tiled_prefill(8, tile_scratch)?;
    let tile_calls = Arc::new(AtomicUsize::new(0));
    tile_exec_check.set_projection_executor(Some(Box::new(MixedPhaseGateExecutor {
        supports_tiles: true,
        f32_calls: Arc::clone(&tile_calls),
    })));
    tile_exec_check.ingest_block(&[0, 1], &|| Ok(()))?;
    assert!(tile_calls.load(Ordering::Relaxed) > 0);
    assert_eq!(
        tile_exec_check.tiled_prefill_statistics().completed_tokens,
        2
    );
    assert_eq!(
        tile_exec_check
            .tiled_prefill_statistics()
            .packed_projections,
        0
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies zero-scale bypass, nonzero SwiGLU retention, CPU fallback parity, and tiled prefill parity together."
)]
fn multi_rank_npu_friendly_keeps_chain_at_zero_and_swiglu_at_nonzero_and_matches_stacked_orca_bits()
-> Result<()> {
    let fixture = Pq2FfnFixture::new()?;
    let base = Model {
        metadata: BTreeMap::from([("general.architecture".into(), MetadataValue::from("qwen35"))]),
        tensors: BTreeMap::from([(fixture.down.name.clone(), fixture.down.clone())]),
        identity: "pq2-multi-rank-base".into(),
    };
    let a_vals: Vec<f32> = (0..128 * 2)
        .map(|i| match i % 5 {
            0 => 0.125,
            1 => -0.0625,
            2 => 0.03125,
            3 => -0.125,
            _ => 0.0625,
        })
        .collect();
    let b_vals: Vec<f32> = (0..2 * 128)
        .map(|i| match i % 4 {
            0 => 0.25,
            1 => -0.125,
            2 => 0.0625,
            _ => -0.03125,
        })
        .collect();
    let f16_bytes = |vals: &[f32]| -> crate::model::TensorBytes {
        vals.iter()
            .flat_map(|v| crate::kernels::half_bits(*v).to_le_bytes())
            .collect::<Vec<_>>()
            .into()
    };
    let mr_model = Model {
        metadata: BTreeMap::from([
            ("general.architecture".into(), MetadataValue::from("qwen35")),
            ("general.type".into(), MetadataValue::from("adapter")),
            ("adapter.type".into(), MetadataValue::from("lora")),
            ("adapter.lora.alpha".into(), MetadataValue::from(4.0_f32)),
            ("adapter.lora_alpha".into(), MetadataValue::from(4.0_f32)),
        ]),
        tensors: BTreeMap::from([
            (
                format!("{}.lora_a", fixture.down.name),
                Tensor {
                    name: format!("{}.lora_a", fixture.down.name),
                    dimensions: vec![128, 2],
                    kind: 1,
                    data: f16_bytes(&a_vals),
                },
            ),
            (
                format!("{}.lora_b", fixture.down.name),
                Tensor {
                    name: format!("{}.lora_b", fixture.down.name),
                    dimensions: vec![2, 128],
                    kind: 1,
                    data: f16_bytes(&b_vals),
                },
            ),
        ]),
        identity: "f".repeat(64),
    };
    let multi_rank = MultiRankAdapter::from_model(&base, &mr_model, MultiRankPolicy::NpuFriendly)?;

    let inputs: Vec<Vec<f32>> = vec![
        (0..128)
            .map(|i| if i % 2 == 0 { 0.375 } else { -0.25 })
            .collect(),
        (0..128)
            .map(|i| if i % 3 == 0 { -0.5 } else { 0.125 })
            .collect(),
    ];
    let residuals: Vec<Vec<f32>> = vec![vec![0.125; 128], vec![-0.25; 128]];

    let run_decode_stacked = |arithmetic: Arithmetic,
                              mr_scale: f32,
                              mut executor: Option<&mut RecordingFfnExecutor>|
     -> Result<(Vec<f32>, crate::graph::fusion::FusionStatistics)> {
        let mut projection = ProjectionScratch {
            matvec: arithmetic.scratch(MatvecBackend::Scalar),
            ..ProjectionScratch::default()
        };
        let mut adapter_scratch = AdapterScratch::new(
            MatvecBackend::Scalar,
            matches!(arithmetic, Arithmetic::PinnedSwift),
        );
        let mut evaluation = Evaluation {
            geometry: &fixture.geometry,
            arithmetic,
            transforms: &fixture.transforms,
            position: 0,
            mrope_positions: [0; 4],
            frequencies_ready: false,
            projection: &mut projection,
            adapters: ActiveAdapters {
                multi_rank: Some(&multi_rank),
                multi_rank_scale: mr_scale,
                ..ActiveAdapters::default()
            },
            adapter_scratch: &mut adapter_scratch,
            executor: executor.as_deref_mut().map(as_executor),
        };
        let mut output = Vec::new();
        if !evaluation.try_project_ffn_chain_into(
            &fixture.gate,
            &fixture.up,
            &fixture.down,
            &inputs[0],
            Some(&residuals[0]),
            &mut output,
        )? {
            let mut gate_out = Vec::new();
            let mut up_out = Vec::new();
            evaluation.project_ffn_swiglu_into(
                &fixture.gate,
                &fixture.up,
                &fixture.down,
                &inputs[0],
                &mut gate_out,
                &mut up_out,
            )?;
            evaluation.project_into(&fixture.down, &up_out, &mut output)?;
            output
                .iter_mut()
                .zip(&residuals[0])
                .for_each(|(out, res)| *out += *res);
        }
        Ok((output, evaluation.projection.fusions))
    };

    for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
        // 1. At DaisyRose scale 0.0, external_ffn_chain stays fused and matches base bit-for-bit.
        let mut base_exec = fixture.executor(arithmetic);
        base_exec.allow_chain_lora = true;
        let (base_only, base_stats) = fixture.run_decode(
            arithmetic,
            None,
            0.0,
            &inputs[0],
            &residuals[0],
            Some(&mut base_exec),
        )?;
        let mut zero_exec = fixture.executor(arithmetic);
        zero_exec.allow_chain_lora = true;
        let (stacked_zero, zero_stats) = run_decode_stacked(arithmetic, 0.0, Some(&mut zero_exec))?;
        assert_eq!(base_stats.external_ffn_chain.completed, 1);
        assert_eq!(zero_stats.external_ffn_chain.completed, 1);
        assert_eq!(zero_stats.external_ffn_swiglu.completed, 0);
        assert_eq!(zero_exec.chain_calls, 1);
        assert_eq!(zero_exec.swiglu_calls, 0);
        same_bits(&stacked_zero, &base_only, "DaisyRose=0 bypass");

        // 2. At DaisyRose scale 0.5, chain falls back while external_ffn_swiglu remains fused,
        //    and matches CPU fallback + tiled prefill bit-for-bit.
        let mut active_exec = fixture.executor(arithmetic);
        active_exec.allow_chain_lora = true;
        let (stacked_active, active_stats) =
            run_decode_stacked(arithmetic, 0.5, Some(&mut active_exec))?;
        assert_eq!(active_stats.external_ffn_chain.completed, 0);
        assert_eq!(active_stats.external_ffn_swiglu.completed, 1);
        assert_eq!(active_exec.chain_calls, 0);
        assert_eq!(active_exec.swiglu_calls, 1);
        assert_ne!(
            stacked_active
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            base_only
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );

        let (cpu_active, _) = run_decode_stacked(arithmetic, 0.5, None)?;
        same_bits(
            &stacked_active,
            &cpu_active,
            "stacked DaisyRose=0.5 decode vs CPU",
        );

        // Tiled prefill parity against single-token decode.
        let mut projector = ProjectionTile::with_backend(MatvecBackend::Scalar);
        let mut projection_scratch = arithmetic.scratch(MatvecBackend::Scalar);
        let mut adapter_scratch = AdapterScratch::new(
            MatvecBackend::Scalar,
            matches!(arithmetic, Arithmetic::PinnedSwift),
        );
        let mut tiled_exec = fixture.executor(arithmetic);
        let adapters = ActiveAdapters {
            multi_rank: Some(&multi_rank),
            multi_rank_scale: 0.5,
            ..ActiveAdapters::default()
        };
        let mut outputs = vec![Vec::new(); inputs.len()];
        let mut transformed = vec![Vec::new(); inputs.len()];
        let mut gate_out = vec![Vec::new(); inputs.len()];
        let mut up_out = vec![Vec::new(); inputs.len()];
        assert!(!try_project_tile_ffn_chain(
            &fixture.transforms,
            &fixture.geometry,
            arithmetic,
            adapters,
            TileReuse::default(),
            [&fixture.gate, &fixture.up, &fixture.down],
            &inputs,
            Some(&residuals),
            &mut outputs,
            &mut transformed,
            &projector,
            Some(as_executor(&mut tiled_exec)),
            &|| Ok(()),
        )?);
        let reuse = project_tile_ffn_swiglu(
            &fixture.transforms,
            &fixture.geometry,
            arithmetic,
            adapters,
            &mut adapter_scratch,
            &mut projection_scratch,
            TileReuse::default(),
            &fixture.gate,
            &fixture.up,
            &fixture.down,
            &inputs,
            &mut gate_out,
            &mut up_out,
            &mut transformed,
            &mut projector,
            Some(as_executor(&mut tiled_exec)),
            &|| Ok(()),
        )?;
        assert_eq!(tiled_exec.chain_calls, 0);
        assert_eq!(tiled_exec.swiglu_calls, inputs.len());
        let _ = project_tile(
            &fixture.transforms,
            &fixture.geometry,
            arithmetic,
            adapters,
            &mut adapter_scratch,
            &mut projection_scratch,
            reuse,
            &fixture.down,
            &up_out,
            &mut outputs,
            &mut transformed,
            &mut projector,
            Some(as_executor(&mut tiled_exec)),
            &|| Ok(()),
        )?;
        for (out_row, res_row) in outputs.iter_mut().zip(&residuals) {
            out_row
                .iter_mut()
                .zip(res_row)
                .for_each(|(out, res)| *out += *res);
        }
        same_bits(
            &outputs[0],
            &stacked_active,
            "stacked DaisyRose=0.5 tiled[0] vs decode",
        );
    }
    Ok(())
}

fn pq2_rect(name: &str, cols: usize, rows: usize, seed: u8) -> Tensor {
    let mut block = [0_u8; 34];
    block[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    for (index, byte) in block[2..].iter_mut().enumerate() {
        *byte = match (usize::from(seed) + index) % 4 {
            0 => 0xaa,
            1 => 0x00,
            2 => 0x56,
            _ => 0x91,
        };
    }
    Tensor {
        name: name.to_owned(),
        dimensions: vec![cols, rows],
        kind: 142,
        data: Arc::<[u8]>::from(block.repeat((cols / 128) * rows)).into(),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Constructs a complete 4-layer hybrid PQ2 + Hadamard test fixture for FFN fusion tests."
)]
fn build_sparse_heterogeneous_four_layer_pq2_model() -> Model {
    let mut metadata = BTreeMap::from([
        (
            "general.architecture".to_owned(),
            MetadataValue::from("qwen35"),
        ),
        ("qwen35.block_count".to_owned(), MetadataValue::from(4_u32)),
        (
            "qwen35.context_length".to_owned(),
            MetadataValue::from(32_u32),
        ),
        (
            "qwen35.embedding_length".to_owned(),
            MetadataValue::from(128_u32),
        ),
        (
            "qwen35.feed_forward_length".to_owned(),
            MetadataValue::from(128_u32),
        ),
        (
            "qwen35.attention.head_count".to_owned(),
            MetadataValue::from(1_u32),
        ),
        (
            "qwen35.attention.head_count_kv".to_owned(),
            MetadataValue::from(1_u32),
        ),
        (
            "qwen35.attention.key_length".to_owned(),
            MetadataValue::from(128_u32),
        ),
        (
            "qwen35.attention.value_length".to_owned(),
            MetadataValue::from(128_u32),
        ),
        (
            "qwen35.rope.dimension_count".to_owned(),
            MetadataValue::from(64_u32),
        ),
        (
            "qwen35.rope.freq_base".to_owned(),
            MetadataValue::from(10_000.0_f32),
        ),
        (
            "qwen35.attention.layer_norm_rms_epsilon".to_owned(),
            MetadataValue::from(1e-6_f32),
        ),
        (
            "qwen35.full_attention_interval".to_owned(),
            MetadataValue::from(4_u32),
        ),
        (
            "qwen35.ssm.state_size".to_owned(),
            MetadataValue::from(128_u32),
        ),
        (
            "qwen35.ssm.group_count".to_owned(),
            MetadataValue::from(1_u32),
        ),
        (
            "qwen35.ssm.time_step_rank".to_owned(),
            MetadataValue::from(1_u32),
        ),
        (
            "qwen35.ssm.inner_size".to_owned(),
            MetadataValue::from(128_u32),
        ),
        (
            "qwen35.ssm.conv_kernel".to_owned(),
            MetadataValue::from(4_u32),
        ),
        (
            "qwen35.rope.dimension_sections".to_owned(),
            MetadataValue::from(vec![32_u32, 0, 0, 0]),
        ),
        (
            "qwen35.attention.recurrent_layers".to_owned(),
            MetadataValue::from(vec![true, true, true, false]),
        ),
        (
            "prism.hadamard.version".to_owned(),
            MetadataValue::from(1_u32),
        ),
        (
            "prism.hadamard.block_size".to_owned(),
            MetadataValue::from(32_u32),
        ),
        (
            "prism.hadamard.transform".to_owned(),
            MetadataValue::from("normalized-sylvester-walsh-hadamard"),
        ),
        (
            "prism.hadamard.axis".to_owned(),
            MetadataValue::from("input-last-dimension"),
        ),
        (
            "prism.hadamard.sign_mode".to_owned(),
            MetadataValue::from("explicit"),
        ),
        (
            "prism.hadamard.sign_widths".to_owned(),
            MetadataValue::from(vec![128_u32]),
        ),
        (
            "prism.hadamard.sign_values".to_owned(),
            MetadataValue::from(vec![1_i32; 128]),
        ),
    ]);
    let hadamard_weights = vec![
        "blk.0.ffn_down.weight",
        "blk.1.ffn_down.weight",
        "blk.2.ffn_down.weight",
        "blk.3.ffn_down.weight",
        "blk.0.ssm_out.weight",
        "blk.1.ssm_out.weight",
        "blk.2.ssm_out.weight",
        "blk.3.attn_output.weight",
    ];
    metadata.insert(
        "prism.hadamard.weight_names".to_owned(),
        MetadataValue::from(hadamard_weights),
    );

    let f32_pattern = |name: &str, dims: &[usize], val: f32| -> Tensor {
        let len: usize = dims.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|idx| if idx % 2 == 0 { val } else { -val * 0.5 })
            .collect();
        tensor(name, dims, &vals)
    };
    let mut tensors = BTreeMap::from([
        (
            "token_embd.weight".to_owned(),
            f32_pattern("token_embd.weight", &[128, 4], 0.25),
        ),
        (
            "output.weight".to_owned(),
            f32_pattern("output.weight", &[128, 4], -0.25),
        ),
        (
            "output_norm.weight".to_owned(),
            tensor("output_norm.weight", &[128], &vec![1.0_f32; 128]),
        ),
    ]);
    for layer in 0..4_usize {
        let p = format!("blk.{layer}");
        let seed_base = u8::try_from(layer * 16).unwrap_or(0);
        tensors.insert(
            format!("{p}.attn_norm.weight"),
            tensor(&format!("{p}.attn_norm.weight"), &[128], &vec![1.0; 128]),
        );
        tensors.insert(
            format!("{p}.post_attention_norm.weight"),
            tensor(
                &format!("{p}.post_attention_norm.weight"),
                &[128],
                &vec![1.0; 128],
            ),
        );
        tensors.insert(
            format!("{p}.ffn_up.weight"),
            pq2_rect(&format!("{p}.ffn_up.weight"), 128, 128, seed_base + 1),
        );
        tensors.insert(
            format!("{p}.ffn_gate.weight"),
            pq2_rect(&format!("{p}.ffn_gate.weight"), 128, 128, seed_base + 2),
        );
        tensors.insert(
            format!("{p}.ffn_down.weight"),
            pq2_rect(&format!("{p}.ffn_down.weight"), 128, 128, seed_base + 3),
        );
        if layer < 3 {
            tensors.insert(
                format!("{p}.attn_qkv.weight"),
                pq2_rect(&format!("{p}.attn_qkv.weight"), 128, 384, seed_base + 4),
            );
            tensors.insert(
                format!("{p}.attn_gate.weight"),
                pq2_rect(&format!("{p}.attn_gate.weight"), 128, 128, seed_base + 5),
            );
            tensors.insert(
                format!("{p}.ssm_conv1d.weight"),
                f32_pattern(&format!("{p}.ssm_conv1d.weight"), &[4, 384], 0.125),
            );
            tensors.insert(
                format!("{p}.ssm_dt.bias"),
                tensor(&format!("{p}.ssm_dt.bias"), &[1], &[0.125]),
            );
            tensors.insert(
                format!("{p}.ssm_a"),
                tensor(&format!("{p}.ssm_a"), &[1], &[-0.25]),
            );
            tensors.insert(
                format!("{p}.ssm_beta.weight"),
                f32_pattern(&format!("{p}.ssm_beta.weight"), &[128, 1], 0.0625),
            );
            tensors.insert(
                format!("{p}.ssm_alpha.weight"),
                f32_pattern(&format!("{p}.ssm_alpha.weight"), &[128, 1], -0.0625),
            );
            tensors.insert(
                format!("{p}.ssm_norm.weight"),
                tensor(&format!("{p}.ssm_norm.weight"), &[128], &vec![1.0; 128]),
            );
            tensors.insert(
                format!("{p}.ssm_out.weight"),
                pq2_rect(&format!("{p}.ssm_out.weight"), 128, 128, seed_base + 6),
            );
        } else {
            tensors.insert(
                format!("{p}.attn_q.weight"),
                pq2_rect(&format!("{p}.attn_q.weight"), 128, 256, seed_base + 4),
            );
            tensors.insert(
                format!("{p}.attn_k.weight"),
                pq2_rect(&format!("{p}.attn_k.weight"), 128, 128, seed_base + 5),
            );
            tensors.insert(
                format!("{p}.attn_v.weight"),
                pq2_rect(&format!("{p}.attn_v.weight"), 128, 128, seed_base + 6),
            );
            tensors.insert(
                format!("{p}.attn_output.weight"),
                pq2_rect(&format!("{p}.attn_output.weight"), 128, 128, seed_base + 7),
            );
            tensors.insert(
                format!("{p}.attn_q_norm.weight"),
                tensor(&format!("{p}.attn_q_norm.weight"), &[128], &vec![1.0; 128]),
            );
            tensors.insert(
                format!("{p}.attn_k_norm.weight"),
                tensor(&format!("{p}.attn_k_norm.weight"), &[128], &vec![1.0; 128]),
            );
        }
    }
    Model {
        metadata,
        tensors,
        identity: "four-layer-sparse-heterogeneous-pq2".to_owned(),
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Keep measured split, cancellation rollback, and fresh state comparison in one fixture"
)]
fn split_prefill_checkpoint_restores_complete_hybrid_state_after_cancelled_reuse() -> Result<()> {
    use super::super::{KvCachePolicy, Qwen35, StateComponent};
    use crate::runtime::{
        Cancellation, Generation, GenerationPhase, GenerationTimings, Limits, Prefill,
        PrefixCapturePhase, Runtime, greedy,
    };
    use crate::sampling::Sampler;

    #[derive(Clone, Debug, Default, Eq, PartialEq)]
    struct ObservedLogits(Vec<Vec<u32>>);

    impl Sampler for ObservedLogits {
        fn sample(&mut self, logits: &[f32]) -> Result<u32> {
            self.0
                .push(logits.iter().map(|value| value.to_bits()).collect());
            greedy(logits)
        }
    }

    let make_runtime = |tiled, checkpoints| -> Result<Runtime<Qwen35>> {
        let mut model = build_sparse_heterogeneous_four_layer_pq2_model();
        let embedding = "token_embd.weight";
        let values: Vec<f32> = (0..512)
            .map(|index| match (index + index / 128) % 5 {
                0 => 0.25,
                1 => -0.125,
                2 => 0.0625,
                3 => -0.0625,
                _ => 0.125,
            })
            .collect();
        model
            .tensors
            .insert(embedding.to_owned(), tensor(embedding, &[128, 4], &values));
        let mut graph = Qwen35::with_adapters_and_kv(
            model,
            32,
            64 * 1024 * 1024,
            MatvecBackend::Scalar,
            None,
            KvCachePolicy::F16,
        )?;
        if tiled {
            let scratch = graph.tiled_prefill_scratch_bytes(8)?;
            graph = graph.with_tiled_prefill(8, scratch)?;
        }
        Runtime::new(
            graph,
            Limits {
                context_tokens: 32,
                checkpoints,
                checkpoint_bytes: 8 * 1024 * 1024,
            },
        )
    };
    let state = |graph: &Qwen35| -> Result<Vec<(usize, StateComponent, Vec<u32>)>> {
        let mut rows = Vec::new();
        graph.visit_state(&mut |layer, component, values| {
            rows.push((
                layer,
                component,
                values.iter().map(|value| value.to_bits()).collect(),
            ));
            Ok(())
        })?;
        Ok(rows)
    };
    let original = [1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
    let edited = [1, 2, 3, 2, 1, 2, 3, 0, 1, 2, 3];
    let original_cancel = Cancellation::default();
    let options = Generation {
        max_tokens: 2,
        stop_tokens: Vec::new(),
    };
    let prefill = Prefill { block_tokens: 8 };
    let mut runtime = make_runtime(true, 4)?;
    runtime.set_prefix_boundary_hint(Some(3));
    runtime.set_retain_prompt_end(true);
    let mut timings = GenerationTimings::default();
    runtime.generate_sampled_until_with_timings(
        &original,
        &options,
        prefill,
        &original_cancel,
        None,
        &mut ObservedLogits::default(),
        &mut timings,
        |_| Ok(()),
    )?;
    assert_eq!(
        timings
            .prefix_capture(PrefixCapturePhase::Interior)
            .completed_calls,
        1
    );
    assert_eq!(
        timings
            .prefix_capture(PrefixCapturePhase::PromptEnd)
            .completed_calls,
        1
    );
    assert_eq!(runtime.checkpoint_count(), 2);
    assert!(runtime.has_prompt_end_checkpoint());
    assert!(runtime.decoder().tiled_prefill_statistics().completed_tiles >= 2);
    let committed_tokens = runtime.tokens().to_vec();
    let committed_state = state(runtime.decoder())?;

    let cancelled = Cancellation::default();
    let mut sampler = ObservedLogits::default();
    let result = runtime.generate_sampled_until_with_timings(
        &edited,
        &options,
        prefill,
        &cancelled,
        None,
        &mut sampler,
        &mut timings,
        |_| {
            cancelled.cancel();
            Ok(())
        },
    );
    assert!(result.is_err());
    assert_eq!(timings.reused_tokens, Some(3));
    assert_eq!(
        timings
            .phase(GenerationPhase::RollbackRestore)
            .completed_calls,
        1
    );
    assert_eq!(runtime.tokens(), committed_tokens);
    assert_eq!(state(runtime.decoder())?, committed_state);
    assert_eq!(runtime.checkpoint_count(), 2);
    assert_eq!(sampler.0, Vec::<Vec<u32>>::new());

    let retry = runtime.generate_sampled(
        &edited,
        &options,
        prefill,
        &original_cancel,
        &mut sampler,
        |_| Ok(()),
    )?;
    assert_eq!(retry.reused_tokens, 3);
    let mut fresh = make_runtime(false, 0)?;
    let mut reference = ObservedLogits::default();
    fresh.generate_sampled(
        &edited,
        &options,
        Prefill { block_tokens: 1 },
        &original_cancel,
        &mut reference,
        |_| Ok(()),
    )?;
    assert_eq!(runtime.tokens(), fresh.tokens());
    assert_eq!(sampler, reference);
    let restored_state = state(runtime.decoder())?;
    assert_ne!(restored_state, committed_state);
    assert_eq!(restored_state, state(fresh.decoder())?);
    Ok(())
}

fn build_sparse_heterogeneous_adapters(base: &Model) -> Result<MultiRankAdapter> {
    let f16_bytes = |vals: &[f32]| -> crate::model::TensorBytes {
        vals.iter()
            .flat_map(|v| crate::kernels::half_bits(*v).to_le_bytes())
            .collect::<Vec<_>>()
            .into()
    };
    let mut mr_tensors = BTreeMap::new();
    // blk.1.ffn_down.weight and blk.2.ffn_down.weight are omitted intentionally!
    for (idx, (target, in_f, out_f, rank)) in [
        ("blk.0.ffn_down.weight", 128_usize, 128_usize, 2_usize),
        ("blk.3.ffn_down.weight", 128, 128, 4),
        ("blk.3.attn_q.weight", 128, 256, 4),
        ("blk.3.attn_k.weight", 128, 128, 4),
        ("blk.3.attn_v.weight", 128, 128, 4),
        ("blk.3.attn_output.weight", 128, 128, 4),
    ]
    .into_iter()
    .enumerate()
    {
        let a_vals: Vec<f32> = (0..in_f * rank)
            .map(|i| match (i + idx) % 5 {
                0 => 0.125,
                1 => -0.0625,
                2 => 0.03125,
                3 => -0.125,
                _ => 0.0625,
            })
            .collect();
        let b_vals: Vec<f32> = (0..rank * out_f)
            .map(|i| match (i + idx) % 4 {
                0 => 0.25,
                1 => -0.125,
                2 => 0.0625,
                _ => -0.03125,
            })
            .collect();
        mr_tensors.insert(
            format!("{target}.lora_a"),
            Tensor {
                name: format!("{target}.lora_a"),
                dimensions: vec![in_f, rank],
                kind: 1,
                data: f16_bytes(&a_vals),
            },
        );
        mr_tensors.insert(
            format!("{target}.lora_b"),
            Tensor {
                name: format!("{target}.lora_b"),
                dimensions: vec![rank, out_f],
                kind: 1,
                data: f16_bytes(&b_vals),
            },
        );
    }
    let mr_model = Model {
        metadata: BTreeMap::from([
            ("general.architecture".into(), MetadataValue::from("qwen35")),
            ("general.type".into(), MetadataValue::from("adapter")),
            ("adapter.type".into(), MetadataValue::from("lora")),
            ("adapter.lora.alpha".into(), MetadataValue::from(4.0_f32)),
            ("adapter.lora_alpha".into(), MetadataValue::from(4.0_f32)),
        ]),
        tensors: mr_tensors,
        identity: "d".repeat(64),
    };
    let multi_rank = MultiRankAdapter::from_model(base, &mr_model, MultiRankPolicy::NpuFriendly)?;
    assert_eq!(multi_rank.max_rank(), 4);
    assert!(!multi_rank.has_target("blk.1.ffn_down.weight"));
    Ok(multi_rank)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates a single layer FFN decode with explicit executor and stacked adapters."
)]
fn eval_layer_ffn_decode(
    geometry: &Geometry,
    transforms: &Transforms,
    arithmetic: Arithmetic,
    tensors: [&Tensor; 3],
    adapters: ActiveAdapters<'_>,
    input: &[f32],
    residual: Option<&[f32]>,
    executor: Option<&mut RecordingFfnExecutor>,
) -> Result<(Vec<f32>, crate::graph::fusion::FusionStatistics)> {
    let mut projection = ProjectionScratch {
        matvec: arithmetic.scratch(MatvecBackend::Scalar),
        ..ProjectionScratch::default()
    };
    let mut adapter_scratch = AdapterScratch::new(
        MatvecBackend::Scalar,
        matches!(arithmetic, Arithmetic::PinnedSwift),
    );
    let mut evaluation = Evaluation {
        geometry,
        arithmetic,
        transforms,
        position: 0,
        mrope_positions: [0; 4],
        frequencies_ready: false,
        projection: &mut projection,
        adapters,
        adapter_scratch: &mut adapter_scratch,
        executor: executor.map(as_executor),
    };
    let mut output = Vec::new();
    let [gate, up, down] = tensors;
    if !evaluation.try_project_ffn_chain_into(gate, up, down, input, residual, &mut output)? {
        let mut gate_out = Vec::new();
        let mut up_out = Vec::new();
        evaluation.project_ffn_swiglu_into(gate, up, down, input, &mut gate_out, &mut up_out)?;
        evaluation.project_into(down, &up_out, &mut output)?;
        if let Some(res) = residual {
            output.iter_mut().zip(res).for_each(|(out, r)| *out += *r);
        }
    }
    Ok((output, evaluation.projection.fusions))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates tiled FFN prefill with explicit executor and stacked adapters."
)]
fn eval_layer_ffn_tile(
    geometry: &Geometry,
    transforms: &Transforms,
    arithmetic: Arithmetic,
    tensors: [&Tensor; 3],
    adapters: ActiveAdapters<'_>,
    inputs: &[Vec<f32>],
    residuals: &[Vec<f32>],
    executor: &mut RecordingFfnExecutor,
) -> Result<Vec<Vec<f32>>> {
    let [gate, up, down] = tensors;
    let mut projector = ProjectionTile::with_backend(MatvecBackend::Scalar);
    let mut projection_scratch = arithmetic.scratch(MatvecBackend::Scalar);
    let mut adapter_scratch = AdapterScratch::new(
        MatvecBackend::Scalar,
        matches!(arithmetic, Arithmetic::PinnedSwift),
    );
    let mut outputs = vec![Vec::new(); inputs.len()];
    let mut transformed = vec![Vec::new(); inputs.len()];
    let mut gate_out = vec![Vec::new(); inputs.len()];
    let mut up_out = vec![Vec::new(); inputs.len()];
    assert!(!try_project_tile_ffn_chain(
        transforms,
        geometry,
        arithmetic,
        adapters,
        TileReuse::default(),
        tensors,
        inputs,
        Some(residuals),
        &mut outputs,
        &mut transformed,
        &projector,
        Some(as_executor(executor)),
        &|| Ok(()),
    )?);
    let reuse = project_tile_ffn_swiglu(
        transforms,
        geometry,
        arithmetic,
        adapters,
        &mut adapter_scratch,
        &mut projection_scratch,
        TileReuse::default(),
        gate,
        up,
        down,
        inputs,
        &mut gate_out,
        &mut up_out,
        &mut transformed,
        &mut projector,
        Some(as_executor(executor)),
        &|| Ok(()),
    )?;
    assert_eq!(executor.chain_calls, 0);
    assert_eq!(executor.swiglu_calls, inputs.len());
    let _ = project_tile(
        transforms,
        geometry,
        arithmetic,
        adapters,
        &mut adapter_scratch,
        &mut projection_scratch,
        reuse,
        down,
        &up_out,
        &mut outputs,
        &mut transformed,
        &mut projector,
        Some(as_executor(executor)),
        &|| Ok(()),
    )?;
    for (out_row, res_row) in outputs.iter_mut().zip(residuals) {
        out_row
            .iter_mut()
            .zip(res_row)
            .for_each(|(out, res)| *out += *res);
    }
    Ok(outputs)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies per-layer omitted chain retention, targeted SwiGLU retention, 0-ULP decode/tiled parity, and full 4-layer graph execution for sparse heterogeneous MultiRankAdapter."
)]
fn sparse_heterogeneous_multi_rank_keeps_omitted_chain_lora_and_matches_zero_ulp_decode_and_tiled()
-> Result<()> {
    use crate::Decoder as _;
    use crate::graph::{KvCachePolicy, Qwen35};

    let base_model = build_sparse_heterogeneous_four_layer_pq2_model();
    let multi_rank = build_sparse_heterogeneous_adapters(&base_model)?;
    let geometry = Geometry {
        embedding: 128,
        feed_forward: 128,
        heads: 1,
        kv_heads: 1,
        head: 128,
        rope: 64,
        rope_sections: [32, 0, 0, 0],
        rope_base: 10_000.0,
        epsilon: 1e-6,
        ssm_head: 128,
        ssm_keys: 1,
        ssm_values: 1,
        convolution: 4,
    };
    let transforms = Transforms::read(&base_model, &geometry, 4, 4)?;
    let inputs: Vec<Vec<f32>> = vec![
        (0..128)
            .map(|i| if i % 2 == 0 { 0.375 } else { -0.25 })
            .collect(),
        (0..128)
            .map(|i| if i % 3 == 0 { -0.5 } else { 0.125 })
            .collect(),
    ];
    let residuals: Vec<Vec<f32>> = vec![vec![0.125; 128], vec![-0.25; 128]];

    for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
        // 1. blk.1 (omitted from MultiRankAdapter) retains fused external_ffn_chain_lora even at scale=0.5!
        let blk1_tensors = [
            &base_model.tensors["blk.1.ffn_gate.weight"],
            &base_model.tensors["blk.1.ffn_up.weight"],
            &base_model.tensors["blk.1.ffn_down.weight"],
        ];
        let mut blk1_exec = RecordingFfnExecutor {
            arithmetic,
            transforms: Transforms::read(&base_model, &geometry, 4, 4)?,
            geometry: geometry.clone(),
            allow_chain_lora: true,
            chain_calls: 0,
            swiglu_calls: 0,
            project_calls: 0,
        };
        let (blk1_active, blk1_stats) = eval_layer_ffn_decode(
            &geometry,
            &transforms,
            arithmetic,
            blk1_tensors,
            ActiveAdapters {
                multi_rank: Some(&multi_rank),
                multi_rank_scale: 0.5,
                ..ActiveAdapters::default()
            },
            &inputs[0],
            None,
            Some(&mut blk1_exec),
        )?;
        assert_eq!(blk1_stats.external_ffn_chain.completed, 1);
        assert_eq!(blk1_stats.external_ffn_swiglu.completed, 0);
        assert_eq!(blk1_exec.chain_calls, 1);
        assert_eq!(blk1_exec.swiglu_calls, 0);
        let (blk1_cpu_oracle, _) = eval_layer_ffn_decode(
            &geometry,
            &transforms,
            arithmetic,
            blk1_tensors,
            ActiveAdapters::default(),
            &inputs[0],
            None,
            None,
        )?;
        same_bits(
            &blk1_active,
            &blk1_cpu_oracle,
            "blk.1 omitted MultiRank retains chain with 0-ULP parity",
        );

        // 2. Targeted ffn_down layers (blk.0 rank 2, blk.3 rank 4) keep chain at scale=0.0
        //    and keep external_ffn_swiglu fused at scale=0.5 (0-ULP vs CPU decode & tiled prefill).
        for layer_idx in [0_usize, 3] {
            let layer_tensors = [
                &base_model.tensors[&format!("blk.{layer_idx}.ffn_gate.weight")],
                &base_model.tensors[&format!("blk.{layer_idx}.ffn_up.weight")],
                &base_model.tensors[&format!("blk.{layer_idx}.ffn_down.weight")],
            ];
            let mut base_exec = RecordingFfnExecutor {
                arithmetic,
                transforms: Transforms::read(&base_model, &geometry, 4, 4)?,
                geometry: geometry.clone(),
                allow_chain_lora: true,
                chain_calls: 0,
                swiglu_calls: 0,
                project_calls: 0,
            };
            let (base_only, base_stats) = eval_layer_ffn_decode(
                &geometry,
                &transforms,
                arithmetic,
                layer_tensors,
                ActiveAdapters::default(),
                &inputs[0],
                Some(&residuals[0]),
                Some(&mut base_exec),
            )?;
            let mut zero_exec = RecordingFfnExecutor {
                arithmetic,
                transforms: Transforms::read(&base_model, &geometry, 4, 4)?,
                geometry: geometry.clone(),
                allow_chain_lora: true,
                chain_calls: 0,
                swiglu_calls: 0,
                project_calls: 0,
            };
            let (stacked_zero, zero_stats) = eval_layer_ffn_decode(
                &geometry,
                &transforms,
                arithmetic,
                layer_tensors,
                ActiveAdapters {
                    multi_rank: Some(&multi_rank),
                    multi_rank_scale: 0.0,
                    ..ActiveAdapters::default()
                },
                &inputs[0],
                Some(&residuals[0]),
                Some(&mut zero_exec),
            )?;
            assert_eq!(base_stats.external_ffn_chain.completed, 1);
            assert_eq!(zero_stats.external_ffn_chain.completed, 1);
            same_bits(
                &stacked_zero,
                &base_only,
                &format!("blk.{layer_idx} scale=0.0 matches base 0-ULP"),
            );

            let active_adapters = ActiveAdapters {
                multi_rank: Some(&multi_rank),
                multi_rank_scale: 0.5,
                ..ActiveAdapters::default()
            };
            let mut active_exec = RecordingFfnExecutor {
                arithmetic,
                transforms: Transforms::read(&base_model, &geometry, 4, 4)?,
                geometry: geometry.clone(),
                allow_chain_lora: true,
                chain_calls: 0,
                swiglu_calls: 0,
                project_calls: 0,
            };
            let (stacked_active, active_stats) = eval_layer_ffn_decode(
                &geometry,
                &transforms,
                arithmetic,
                layer_tensors,
                active_adapters,
                &inputs[0],
                Some(&residuals[0]),
                Some(&mut active_exec),
            )?;
            assert_eq!(active_stats.external_ffn_chain.completed, 0);
            assert_eq!(active_stats.external_ffn_swiglu.completed, 1);
            assert_eq!(active_exec.chain_calls, 0);
            assert_eq!(active_exec.swiglu_calls, 1);
            assert_eq!(active_exec.project_calls, 1);
            let (cpu_oracle, _) = eval_layer_ffn_decode(
                &geometry,
                &transforms,
                arithmetic,
                layer_tensors,
                active_adapters,
                &inputs[0],
                Some(&residuals[0]),
                None,
            )?;
            same_bits(
                &stacked_active,
                &cpu_oracle,
                &format!("blk.{layer_idx} scale=0.5 decode vs CPU oracle"),
            );
            let mut tile_exec = RecordingFfnExecutor {
                arithmetic,
                transforms: Transforms::read(&base_model, &geometry, 4, 4)?,
                geometry: geometry.clone(),
                allow_chain_lora: true,
                chain_calls: 0,
                swiglu_calls: 0,
                project_calls: 0,
            };
            let tiled = eval_layer_ffn_tile(
                &geometry,
                &transforms,
                arithmetic,
                layer_tensors,
                active_adapters,
                &inputs,
                &residuals,
                &mut tile_exec,
            )?;
            same_bits(
                &tiled[0],
                &cpu_oracle,
                &format!("blk.{layer_idx} scale=0.5 tiled[0] vs CPU oracle"),
            );
        }
    }

    // 3. Full 4-layer Qwen35 graph verification (scale=0.0 bit-exact with Orca-only,
    //    scale=0.5 mixed chain_lora=2 + swiglu=2 fusion counts, and 0-ULP tiled vs CPU decode).
    let make_graph = |mr: Option<(MultiRankAdapter, f32)>| -> Result<Qwen35> {
        let m = build_sparse_heterogeneous_four_layer_pq2_model();
        Qwen35::with_adapters_and_kv(
            m,
            32,
            64 * 1024 * 1024,
            MatvecBackend::Scalar,
            mr,
            KvCachePolicy::F16,
        )
    };
    let make_exec = |allow_chain_lora: bool| -> Result<RecordingFfnExecutor> {
        Ok(RecordingFfnExecutor {
            arithmetic: Arithmetic::Source,
            transforms: Transforms::read(&base_model, &geometry, 4, 4)?,
            geometry: geometry.clone(),
            allow_chain_lora,
            chain_calls: 0,
            swiglu_calls: 0,
            project_calls: 0,
        })
    };

    let mut orca_graph = make_graph(None)?;
    orca_graph.set_projection_executor(Some(Box::new(make_exec(true)?)));
    let orca_logits = orca_graph.evaluate(0)?;

    let mut zero_graph = make_graph(Some((multi_rank.clone(), 0.0)))?;
    zero_graph.set_projection_executor(Some(Box::new(make_exec(true)?)));
    let zero_logits = zero_graph.evaluate(0)?;
    assert_eq!(
        zero_graph.fusion_statistics().external_ffn_chain.completed,
        4
    );
    assert_eq!(
        zero_graph.fusion_statistics().external_ffn_swiglu.completed,
        0
    );
    same_bits(
        &zero_logits,
        &orca_logits,
        "4-layer graph scale=0.0 vs Orca-only",
    );

    let mut active_graph = make_graph(Some((multi_rank.clone(), 0.5)))?;
    active_graph.set_projection_executor(Some(Box::new(make_exec(true)?)));
    let _ = active_graph.evaluate(0)?;
    assert_eq!(
        active_graph
            .fusion_statistics()
            .external_ffn_chain
            .completed,
        2
    );
    assert_eq!(
        active_graph
            .fusion_statistics()
            .external_ffn_swiglu
            .completed,
        2
    );

    let mut cpu_seq = make_graph(Some((multi_rank.clone(), 0.5)))?;
    cpu_seq.ingest(0)?;
    cpu_seq.ingest(1)?;
    let seq_logits = cpu_seq.evaluate(2)?;

    let mut cpu_tiled = make_graph(Some((multi_rank, 0.5)))?;
    let scratch = cpu_tiled.tiled_prefill_scratch_bytes(8)?;
    cpu_tiled = cpu_tiled.with_tiled_prefill(8, scratch)?;
    cpu_tiled.ingest_block(&[0, 1], &|| Ok(()))?;
    let tiled_logits = cpu_tiled.evaluate(2)?;
    same_bits(
        &tiled_logits,
        &seq_logits,
        "4-layer graph scale=0.5 tiled prefill vs CPU decode",
    );

    // 4. ResidualProjection with external FFN chain passes residual=None, keeps all 4 layers on
    //    external_ffn_chain when MultiRank is inactive, and matches CPU decode/tiled prefill 0-ULP.
    let emb = geometry.embedding;
    let raw_dir: Vec<f32> = (0..emb)
        .map(|i| if i % 4 == 0 { 1.0 } else { -0.5 })
        .collect();
    let norm = raw_dir.iter().map(|v| v * v).sum::<f32>().sqrt();
    let dir_bytes: Vec<u8> = raw_dir
        .iter()
        .flat_map(|&v| (v / norm).to_le_bytes())
        .collect();
    let rp_dir = crate::model::lora::ResidualProjection::from_bytes(&dir_bytes, emb)?;
    let rp_cfg = crate::model::lora::ResidualProjectionConfig {
        alpha: 1.0,
        norm_preserving: true,
        layer_min: None,
        layer_max: None,
        sites: crate::model::lora::ResidualProjectionSites::ALL,
        threshold: None,
    };

    let mut rp_exec_graph = make_graph(None)?.with_residual_projection(rp_dir.clone(), rp_cfg)?;
    rp_exec_graph.set_projection_executor(Some(Box::new(make_exec(true)?)));
    rp_exec_graph.ingest(0)?;
    rp_exec_graph.ingest(1)?;
    let rp_exec_logits = rp_exec_graph.evaluate(2)?;
    assert_eq!(
        rp_exec_graph
            .fusion_statistics()
            .external_ffn_chain
            .completed,
        10
    );

    let mut rp_cpu_graph = make_graph(None)?.with_residual_projection(rp_dir.clone(), rp_cfg)?;
    rp_cpu_graph.ingest(0)?;
    rp_cpu_graph.ingest(1)?;
    let rp_cpu_logits = rp_cpu_graph.evaluate(2)?;
    same_bits(
        &rp_exec_logits,
        &rp_cpu_logits,
        "ResidualProjection external_ffn_chain (residual=None) vs CPU decode",
    );

    let mut rp_tiled = make_graph(None)?.with_residual_projection(rp_dir, rp_cfg)?;
    let rp_scratch = rp_tiled.tiled_prefill_scratch_bytes(8)?;
    rp_tiled = rp_tiled.with_tiled_prefill(8, rp_scratch)?;
    rp_tiled.ingest_block(&[0, 1], &|| Ok(()))?;
    let rp_tiled_logits = rp_tiled.evaluate(2)?;
    same_bits(
        &rp_tiled_logits,
        &rp_cpu_logits,
        "ResidualProjection tiled prefill vs CPU decode",
    );
    Ok(())
}

#[derive(Clone, Copy)]
struct WriterBasisTargetSpec {
    name: &'static str,
    out_features: usize,
    rank: usize,
}

const FIVE_FAMILY_SPECS: [WriterBasisTargetSpec; 5] = [
    WriterBasisTargetSpec {
        name: "blk.3.ffn_down.weight",
        out_features: 128,
        rank: 2,
    },
    WriterBasisTargetSpec {
        name: "blk.3.attn_q.weight",
        out_features: 256,
        rank: 3,
    },
    WriterBasisTargetSpec {
        name: "blk.3.attn_k.weight",
        out_features: 128,
        rank: 4,
    },
    WriterBasisTargetSpec {
        name: "blk.3.attn_v.weight",
        out_features: 128,
        rank: 2,
    },
    WriterBasisTargetSpec {
        name: "blk.3.attn_output.weight",
        out_features: 128,
        rank: 3,
    },
];

fn five_family_hadamard_metadata(sign_ints: Vec<i32>) -> BTreeMap<String, MetadataValue> {
    let weight_names: Vec<&str> = FIVE_FAMILY_SPECS.iter().map(|spec| spec.name).collect();
    BTreeMap::from([
        (
            "general.architecture".to_owned(),
            MetadataValue::from("qwen35"),
        ),
        ("qwen35.block_count".to_owned(), MetadataValue::from(4_u32)),
        (
            "qwen35.context_length".to_owned(),
            MetadataValue::from(32_u32),
        ),
        (
            "qwen35.embedding_length".to_owned(),
            MetadataValue::from(128_u32),
        ),
        (
            "qwen35.feed_forward_length".to_owned(),
            MetadataValue::from(128_u32),
        ),
        (
            "qwen35.attention.head_count".to_owned(),
            MetadataValue::from(2_u32),
        ),
        (
            "qwen35.attention.head_count_kv".to_owned(),
            MetadataValue::from(1_u32),
        ),
        (
            "qwen35.attention.key_length".to_owned(),
            MetadataValue::from(128_u32),
        ),
        (
            "qwen35.attention.value_length".to_owned(),
            MetadataValue::from(128_u32),
        ),
        (
            "qwen35.rope.dimension_count".to_owned(),
            MetadataValue::from(64_u32),
        ),
        (
            "qwen35.rope.freq_base".to_owned(),
            MetadataValue::from(10_000.0_f32),
        ),
        (
            "qwen35.attention.layer_norm_rms_epsilon".to_owned(),
            MetadataValue::from(1e-6_f32),
        ),
        (
            "qwen35.full_attention_interval".to_owned(),
            MetadataValue::from(4_u32),
        ),
        (
            "prism.hadamard.version".to_owned(),
            MetadataValue::from(1_u32),
        ),
        (
            "prism.hadamard.tied_output".to_owned(),
            MetadataValue::from(false),
        ),
        (
            "prism.hadamard.block_size".to_owned(),
            MetadataValue::from(32_u32),
        ),
        (
            "prism.hadamard.transform".to_owned(),
            MetadataValue::from("normalized-sylvester-walsh-hadamard"),
        ),
        (
            "prism.hadamard.axis".to_owned(),
            MetadataValue::from("input-last-dimension"),
        ),
        (
            "prism.hadamard.sign_mode".to_owned(),
            MetadataValue::from("explicit"),
        ),
        (
            "prism.hadamard.sign_widths".to_owned(),
            MetadataValue::from(vec![128_u32]),
        ),
        (
            "prism.hadamard.sign_values".to_owned(),
            MetadataValue::from(sign_ints),
        ),
        (
            "prism.hadamard.inverse_weight_names".to_owned(),
            MetadataValue::from(vec!["token_embd.weight"]),
        ),
        (
            "prism.hadamard.weight_names".to_owned(),
            MetadataValue::from(weight_names),
        ),
    ])
}

fn build_five_family_hadamard_base_model() -> (Model, Geometry, Vec<f32>) {
    const WIDTH: usize = 128;
    const BLOCK: usize = 32;
    let sign_ints: Vec<i32> = (0..WIDTH)
        .map(|idx| {
            if idx.is_multiple_of(3) || idx % 7 == 2 {
                -1
            } else {
                1
            }
        })
        .collect();
    let sign_floats: Vec<f32> = sign_ints
        .iter()
        .map(|&s| if s < 0 { -1.0 } else { 1.0 })
        .collect();
    let metadata = five_family_hadamard_metadata(sign_ints);
    let mut tensors = BTreeMap::from([
        (
            "token_embd.weight".to_owned(),
            tensor("token_embd.weight", &[WIDTH, 4], &vec![0.25_f32; WIDTH * 4]),
        ),
        (
            "output.weight".to_owned(),
            tensor("output.weight", &[WIDTH, 4], &vec![-0.25_f32; WIDTH * 4]),
        ),
    ]);
    for (idx, spec) in FIVE_FAMILY_SPECS.iter().enumerate() {
        let seed = u8::try_from(idx * 11 + 3).unwrap_or(1);
        tensors.insert(
            spec.name.to_owned(),
            pq2_rect(spec.name, WIDTH, spec.out_features, seed),
        );
    }
    let model = Model {
        metadata,
        tensors,
        identity: "five-family-hadamard-writer-basis-base".to_owned(),
    };
    let geometry = Geometry {
        embedding: WIDTH,
        feed_forward: WIDTH,
        heads: 2,
        kv_heads: 1,
        head: WIDTH,
        rope: 64,
        rope_sections: [32, 0, 0, 0],
        rope_base: 10_000.0,
        epsilon: 1e-6,
        ssm_head: WIDTH,
        ssm_keys: 1,
        ssm_values: 1,
        convolution: 4,
    };
    debug_assert_eq!(BLOCK, 32);
    (model, geometry, sign_floats)
}

struct WriterBasisFactors {
    a: Vec<f32>,
    b: Vec<f32>,
}

fn build_five_family_adapter(
    base: &Model,
    use_f16: bool,
    alpha: f32,
) -> Result<(MultiRankAdapter, Vec<WriterBasisFactors>)> {
    const IN_FEATURES: usize = 128;
    const A_PATTERN: [f32; 7] = [0.25, -0.5, 0.375, -0.125, 0.5, -0.25, 0.125];
    const B_PATTERN: [f32; 5] = [0.5, -0.25, 0.375, -0.5, 0.125];

    let encode_f16 = |vals: &[f32]| -> crate::model::TensorBytes {
        vals.iter()
            .flat_map(|v| crate::kernels::half_bits(*v).to_le_bytes())
            .collect::<Vec<_>>()
            .into()
    };
    let encode_f32 = |vals: &[f32]| -> crate::model::TensorBytes {
        vals.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
            .into()
    };

    let mut tensors = BTreeMap::new();
    let mut factors = Vec::with_capacity(FIVE_FAMILY_SPECS.len());
    for (idx, spec) in FIVE_FAMILY_SPECS.iter().enumerate() {
        let a_raw: Vec<f32> = (0..IN_FEATURES * spec.rank)
            .map(|i| A_PATTERN[(i * 3 + idx * 5) % A_PATTERN.len()])
            .collect();
        let b_raw: Vec<f32> = (0..spec.rank * spec.out_features)
            .map(|i| B_PATTERN[(i * 7 + idx * 3) % B_PATTERN.len()])
            .collect();
        let (a_data, b_data, a_exact, b_exact) = if use_f16 {
            let a_exact: Vec<f32> = a_raw
                .iter()
                .map(|&v| bonsai_ternary::half_to_float(crate::kernels::half_bits(v)))
                .collect();
            let b_exact: Vec<f32> = b_raw
                .iter()
                .map(|&v| bonsai_ternary::half_to_float(crate::kernels::half_bits(v)))
                .collect();
            (encode_f16(&a_raw), encode_f16(&b_raw), a_exact, b_exact)
        } else {
            (encode_f32(&a_raw), encode_f32(&b_raw), a_raw, b_raw)
        };
        let kind = u32::from(use_f16);
        tensors.insert(
            format!("{}.lora_a", spec.name),
            Tensor {
                name: format!("{}.lora_a", spec.name),
                dimensions: vec![IN_FEATURES, spec.rank],
                kind,
                data: a_data,
            },
        );
        tensors.insert(
            format!("{}.lora_b", spec.name),
            Tensor {
                name: format!("{}.lora_b", spec.name),
                dimensions: vec![spec.rank, spec.out_features],
                kind,
                data: b_data,
            },
        );
        factors.push(WriterBasisFactors {
            a: a_exact,
            b: b_exact,
        });
    }
    let model = Model {
        metadata: BTreeMap::from([
            ("general.architecture".into(), MetadataValue::from("qwen35")),
            ("general.type".into(), MetadataValue::from("adapter")),
            ("adapter.type".into(), MetadataValue::from("lora")),
            ("adapter.lora.alpha".into(), MetadataValue::from(alpha)),
            ("adapter.lora_alpha".into(), MetadataValue::from(alpha)),
        ]),
        tensors,
        identity: if use_f16 {
            "five-family-f16-adapter".into()
        } else {
            "five-family-f32-adapter".into()
        },
    };
    let adapter = MultiRankAdapter::from_model(base, &model, MultiRankPolicy::NpuFriendly)?;
    Ok((adapter, factors))
}

fn apply_block_hadamard_signs(input: &[f32], block: usize, signs: &[f32]) -> Result<Vec<f32>> {
    let mut output = vec![0.0_f32; input.len()];
    for ((in_blk, sign_blk), out_blk) in input
        .chunks_exact(block)
        .zip(signs.chunks_exact(block))
        .zip(output.chunks_exact_mut(block))
    {
        crate::kernels::hadamard_into(in_blk, Some(sign_blk), out_blk)?;
    }
    Ok(output)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates the independent mathematical LoRA reference on explicit inputs."
)]
fn eval_lora_reference(
    a_vals: &[f32],
    b_vals: &[f32],
    in_features: usize,
    out_features: usize,
    rank: usize,
    alpha: f32,
    scale: f32,
    input: &[f32],
) -> Result<Vec<f32>> {
    let effective_scale = scale * (alpha / f32::from(u16::try_from(rank)?));
    let mut hidden = vec![0.0_f32; rank];
    for (r_idx, slot) in hidden.iter_mut().enumerate() {
        let row = &a_vals[r_idx * in_features..(r_idx + 1) * in_features];
        let mut acc = 0.0_f32;
        for (&a, &x) in row.iter().zip(input) {
            acc = f32::mul_add(a, x, acc);
        }
        *slot = acc * effective_scale;
    }
    let mut out = vec![0.0_f32; out_features];
    for (o_idx, slot) in out.iter_mut().enumerate() {
        let row = &b_vals[o_idx * rank..(o_idx + 1) * rank];
        let mut acc = 0.0_f32;
        for (&b, &h) in row.iter().zip(&hidden) {
            acc = f32::mul_add(b, h, acc);
        }
        *slot = acc;
    }
    Ok(out)
}

fn eval_single_projection(
    geometry: &Geometry,
    transforms: &Transforms,
    arithmetic: Arithmetic,
    backend: MatvecBackend,
    adapters: ActiveAdapters<'_>,
    tensor: &Tensor,
    input: &[f32],
) -> Result<Vec<f32>> {
    let mut projection = ProjectionScratch {
        matvec: arithmetic.scratch(backend),
        ..ProjectionScratch::default()
    };
    let mut adapter_scratch =
        AdapterScratch::new(backend, matches!(arithmetic, Arithmetic::PinnedSwift));
    let mut evaluation = Evaluation {
        geometry,
        arithmetic,
        transforms,
        position: 0,
        mrope_positions: [0; 4],
        frequencies_ready: false,
        projection: &mut projection,
        adapters,
        adapter_scratch: &mut adapter_scratch,
        executor: None,
    };
    let mut output = Vec::new();
    evaluation.project_into(tensor, input, &mut output)?;
    Ok(output)
}

fn eval_tiled_projection(
    geometry: &Geometry,
    transforms: &Transforms,
    arithmetic: Arithmetic,
    backend: MatvecBackend,
    adapters: ActiveAdapters<'_>,
    tensor: &Tensor,
    inputs: &[Vec<f32>],
) -> Result<Vec<Vec<f32>>> {
    let mut projector = ProjectionTile::with_backend(backend);
    let mut projection_scratch = arithmetic.scratch(backend);
    let mut adapter_scratch =
        AdapterScratch::new(backend, matches!(arithmetic, Arithmetic::PinnedSwift));
    let mut outputs = vec![Vec::new(); inputs.len()];
    let mut transformed = vec![Vec::new(); inputs.len()];
    let _ = project_tile(
        transforms,
        geometry,
        arithmetic,
        adapters,
        &mut adapter_scratch,
        &mut projection_scratch,
        TileReuse::default(),
        tensor,
        inputs,
        &mut outputs,
        &mut transformed,
        &mut projector,
        None,
        &|| Ok(()),
    )?;
    Ok(outputs)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Verifies unrotated LoRA delta parity and rotated-input discrimination for one token."
)]
fn assert_writer_basis_token_delta(
    label: &str,
    geometry: &Geometry,
    transforms: &Transforms,
    signs: &[f32],
    spec: WriterBasisTargetSpec,
    factors: &WriterBasisFactors,
    alpha: f32,
    input: &[f32],
    base_decode: &[f32],
    active_decode: &[f32],
) -> Result<()> {
    let delta: Vec<f32> = active_decode
        .iter()
        .zip(base_decode)
        .map(|(y, b)| y - b)
        .collect();
    let unrotated_ref = eval_lora_reference(
        &factors.a,
        &factors.b,
        geometry.embedding,
        spec.out_features,
        spec.rank,
        alpha,
        1.0,
        input,
    )?;
    let max_unrotated_err = delta
        .iter()
        .zip(&unrotated_ref)
        .fold(0.0_f32, |m, (d, r)| m.max((d - r).abs()));
    assert!(
        max_unrotated_err <= 1e-4,
        "{label}: delta disagreed with unrotated reference (max_err={max_unrotated_err})"
    );

    let rotated_input = apply_block_hadamard_signs(input, transforms.block, signs)?;
    let rotated_ref = eval_lora_reference(
        &factors.a,
        &factors.b,
        geometry.embedding,
        spec.out_features,
        spec.rank,
        alpha,
        1.0,
        &rotated_input,
    )?;
    let max_rotated_diff = delta
        .iter()
        .zip(&rotated_ref)
        .fold(0.0_f32, |m, (d, r)| m.max((d - r).abs()));
    assert!(
        max_rotated_diff > 1e-2,
        "{label}: delta failed to distinguish unrotated vs rotated input (diff={max_rotated_diff})"
    );
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Verifies zero-scale bit-exactness, unrotated delta, and tiled parity for one target."
)]
fn assert_writer_basis_target(
    base_model: &Model,
    geometry: &Geometry,
    transforms: &Transforms,
    signs: &[f32],
    arithmetic: Arithmetic,
    backend: MatvecBackend,
    adapter: &MultiRankAdapter,
    spec: WriterBasisTargetSpec,
    factors: &WriterBasisFactors,
    alpha: f32,
    inputs: &[Vec<f32>],
) -> Result<()> {
    let tensor = &base_model.tensors[spec.name];
    let zero_adapters = ActiveAdapters {
        multi_rank: Some(adapter),
        multi_rank_scale: 0.0,
        ..ActiveAdapters::default()
    };
    let active_adapters = ActiveAdapters {
        multi_rank: Some(adapter),
        multi_rank_scale: 1.0,
        ..ActiveAdapters::default()
    };
    let base_tiled = eval_tiled_projection(
        geometry,
        transforms,
        arithmetic,
        backend,
        ActiveAdapters::default(),
        tensor,
        inputs,
    )?;
    let zero_tiled = eval_tiled_projection(
        geometry,
        transforms,
        arithmetic,
        backend,
        zero_adapters,
        tensor,
        inputs,
    )?;
    let active_tiled = eval_tiled_projection(
        geometry,
        transforms,
        arithmetic,
        backend,
        active_adapters,
        tensor,
        inputs,
    )?;
    for (tok, input) in inputs.iter().enumerate() {
        let base_decode = eval_single_projection(
            geometry,
            transforms,
            arithmetic,
            backend,
            ActiveAdapters::default(),
            tensor,
            input,
        )?;
        let zero_decode = eval_single_projection(
            geometry,
            transforms,
            arithmetic,
            backend,
            zero_adapters,
            tensor,
            input,
        )?;
        let active_decode = eval_single_projection(
            geometry,
            transforms,
            arithmetic,
            backend,
            active_adapters,
            tensor,
            input,
        )?;
        let arith_name = match arithmetic {
            Arithmetic::Source => "source",
            Arithmetic::PinnedSwift => "pinned",
        };
        let label = format!("{} {arith_name} {backend:?} tok={tok}", spec.name);
        same_bits(&zero_decode, &base_decode, &format!("{label} zero decode"));
        same_bits(
            &zero_tiled[tok],
            &base_tiled[tok],
            &format!("{label} zero tiled"),
        );
        same_bits(
            &active_tiled[tok],
            &active_decode,
            &format!("{label} active tiled vs decode"),
        );
        assert_writer_basis_token_delta(
            &label,
            geometry,
            transforms,
            signs,
            spec,
            factors,
            alpha,
            input,
            &base_decode,
            &active_decode,
        )?;
    }
    Ok(())
}

#[test]
fn multi_rank_writer_basis_uses_unrotated_activations_across_all_five_npu_friendly_families()
-> Result<()> {
    let (base_model, geometry, signs) = build_five_family_hadamard_base_model();
    let transforms = Transforms::read(&base_model, &geometry, 4, 4)?;
    let inputs: Vec<Vec<f32>> = vec![
        (0..geometry.embedding)
            .map(|i| {
                let centered = f32::from(i8::try_from(i % 11).unwrap_or(0) - 5) * 0.125;
                centered + if i.is_multiple_of(4) { 0.5 } else { -0.25 }
            })
            .collect(),
        (0..geometry.embedding)
            .map(|i| {
                let centered = f32::from(i8::try_from(i % 13).unwrap_or(0) - 6) * 0.125;
                centered + if i % 5 == 1 { -0.375 } else { 0.25 }
            })
            .collect(),
    ];
    let alpha = 4.0_f32;
    let f16_bundle = build_five_family_adapter(&base_model, true, alpha)?;
    let f32_bundle = build_five_family_adapter(&base_model, false, alpha)?;

    for (adapter, factors_list) in [&f16_bundle, &f32_bundle] {
        for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
            for backend in [
                MatvecBackend::Scalar,
                MatvecBackend::Auto,
                MatvecBackend::ExperimentalNeon,
            ] {
                for (spec, factors) in FIVE_FAMILY_SPECS.iter().zip(factors_list) {
                    assert_writer_basis_target(
                        &base_model,
                        &geometry,
                        &transforms,
                        &signs,
                        arithmetic,
                        backend,
                        adapter,
                        *spec,
                        factors,
                        alpha,
                        &inputs,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn build_five_family_hadamard_four_layer_pq2_model() -> Model {
    let mut model = build_five_family_unit_sign_four_layer_pq2_model();
    let mixed_signs: Vec<i32> = (0..128_usize)
        .map(|i| if (i * 5 + i / 4) % 3 == 0 { -1 } else { 1 })
        .collect();
    model.metadata.insert(
        "prism.hadamard.sign_values".to_owned(),
        MetadataValue::from(mixed_signs),
    );
    model.identity = "four-layer-five-family-hadamard-pq2".to_owned();
    model
}

fn build_five_family_unit_sign_four_layer_pq2_model() -> Model {
    let mut model = build_sparse_heterogeneous_four_layer_pq2_model();
    model.metadata.insert(
        "prism.hadamard.weight_names".to_owned(),
        MetadataValue::from(vec![
            "blk.0.ffn_down.weight",
            "blk.1.ffn_down.weight",
            "blk.2.ffn_down.weight",
            "blk.3.ffn_down.weight",
            "blk.0.ssm_out.weight",
            "blk.1.ssm_out.weight",
            "blk.2.ssm_out.weight",
            "blk.3.attn_q.weight",
            "blk.3.attn_k.weight",
            "blk.3.attn_v.weight",
            "blk.3.attn_output.weight",
        ]),
    );
    model.identity = "four-layer-five-family-unit-sign-hadamard-pq2".to_owned();
    model
}

fn build_five_family_full_graph_adapter(base: &Model) -> Result<MultiRankAdapter> {
    let f16_bytes = |vals: &[f32]| -> crate::model::TensorBytes {
        vals.iter()
            .flat_map(|v| crate::kernels::half_bits(*v).to_le_bytes())
            .collect::<Vec<_>>()
            .into()
    };
    let mut mr_tensors = BTreeMap::new();
    // blk.1.ffn_down.weight is omitted intentionally to verify sparse heterogeneous coverage
    // alongside all five NPU-friendly target families (ffn_down, attn_q, attn_k, attn_v, attn_output).
    for (idx, (target, in_f, out_f, rank)) in [
        ("blk.0.ffn_down.weight", 128_usize, 128_usize, 2_usize),
        ("blk.2.ffn_down.weight", 128, 128, 3),
        ("blk.3.ffn_down.weight", 128, 128, 2),
        ("blk.3.attn_q.weight", 128, 256, 3),
        ("blk.3.attn_k.weight", 128, 128, 2),
        ("blk.3.attn_v.weight", 128, 128, 4),
        ("blk.3.attn_output.weight", 128, 128, 3),
    ]
    .into_iter()
    .enumerate()
    {
        let a_vals: Vec<f32> = (0..in_f * rank)
            .map(|i| match (i + idx) % 5 {
                0 => 0.125,
                1 => -0.0625,
                2 => 0.03125,
                3 => -0.125,
                _ => 0.0625,
            })
            .collect();
        let b_vals: Vec<f32> = (0..rank * out_f)
            .map(|i| match (i + idx) % 4 {
                0 => 0.25,
                1 => -0.125,
                2 => 0.0625,
                _ => -0.03125,
            })
            .collect();
        mr_tensors.insert(
            format!("{target}.lora_a"),
            Tensor {
                name: format!("{target}.lora_a"),
                dimensions: vec![in_f, rank],
                kind: 1,
                data: f16_bytes(&a_vals),
            },
        );
        mr_tensors.insert(
            format!("{target}.lora_b"),
            Tensor {
                name: format!("{target}.lora_b"),
                dimensions: vec![rank, out_f],
                kind: 1,
                data: f16_bytes(&b_vals),
            },
        );
    }
    let mr_model = Model {
        metadata: BTreeMap::from([
            ("general.architecture".into(), MetadataValue::from("qwen35")),
            ("general.type".into(), MetadataValue::from("adapter")),
            ("adapter.type".into(), MetadataValue::from("lora")),
            ("adapter.lora.alpha".into(), MetadataValue::from(4.0_f32)),
            ("adapter.lora_alpha".into(), MetadataValue::from(4.0_f32)),
        ]),
        tensors: mr_tensors,
        identity: "e".repeat(64),
    };
    MultiRankAdapter::from_model(base, &mr_model, MultiRankPolicy::NpuFriendly)
}

#[test]
fn residual_capture_deferred_ffn_writers_match_unfused_and_keep_external_chain() -> Result<()> {
    use super::super::{KvCachePolicy, Qwen35, ResidualCaptureSite};
    use crate::Decoder as _;

    let make_graph = || {
        Qwen35::with_adapters_and_kv(
            build_sparse_heterogeneous_four_layer_pq2_model(),
            32,
            64 * 1024 * 1024,
            MatvecBackend::Scalar,
            None,
            KvCachePolicy::F16,
        )
    };
    let mut cpu = make_graph()?;
    let mut fused = make_graph()?;
    let geometry = fused.geometry.clone();
    let model = build_sparse_heterogeneous_four_layer_pq2_model();
    fused.set_projection_executor(Some(Box::new(RecordingFfnExecutor {
        arithmetic: Arithmetic::Source,
        transforms: Transforms::read(&model, &geometry, 4, 4)?,
        geometry,
        allow_chain_lora: true,
        chain_calls: 0,
        swiglu_calls: 0,
        project_calls: 0,
    })));
    let capture = |graph: &mut Qwen35| {
        graph.forward_with_residual_capture_at(&[0], &[0, 3], &[0], ResidualCaptureSite::FfnDown)
    };
    assert_eq!(
        capture(&mut cpu)?.to_bytes()?,
        capture(&mut fused)?.to_bytes()?
    );
    assert_eq!(fused.fusion_statistics().external_ffn_chain.completed, 4);
    assert_eq!(
        snapshot_graph_state_bits(&cpu)?,
        snapshot_graph_state_bits(&fused)?
    );
    same_bits(
        &cpu.evaluate(1)?,
        &fused.evaluate(1)?,
        "continuation after writer capture",
    );
    Ok(())
}

fn snapshot_graph_state_bits(
    graph: &super::super::Qwen35,
) -> Result<Vec<(usize, super::super::StateComponent, Vec<u32>)>> {
    let mut rows = Vec::new();
    graph.visit_state(&mut |layer, component, values| {
        rows.push((
            layer,
            component,
            values.iter().map(|value| value.to_bits()).collect(),
        ));
        Ok(())
    })?;
    Ok(rows)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies 5-family Hadamard 4-layer graph zero-scale bit identity, nonzero effect, tiled parity, graph identity, and complete rollback across backends."
)]
fn five_family_hadamard_four_layer_graph_preserves_zero_state_identity_and_rollback() -> Result<()>
{
    use super::super::{KvCachePolicy, Qwen35};
    use crate::Decoder as _;

    let base_model = build_five_family_hadamard_four_layer_pq2_model();
    let adapter = build_five_family_full_graph_adapter(&base_model)?;
    assert_eq!(adapter.max_rank(), 4);
    assert!(!adapter.has_target("blk.1.ffn_down.weight"));
    let expected_bytes: usize = [
        (128_usize, 128_usize, 2_usize),
        (128, 128, 3),
        (128, 128, 2),
        (128, 256, 3),
        (128, 128, 2),
        (128, 128, 4),
        (128, 128, 3),
    ]
    .into_iter()
    .map(|(in_f, out_f, r)| (in_f * r + r * out_f) * 2)
    .sum();
    assert_eq!(adapter.storage_bytes(), expected_bytes);

    for backend in [
        MatvecBackend::Scalar,
        MatvecBackend::Auto,
        MatvecBackend::ExperimentalNeon,
    ] {
        let absent = Qwen35::with_adapters_and_kv(
            build_five_family_hadamard_four_layer_pq2_model(),
            32,
            64 * 1024 * 1024,
            backend,
            None,
            KvCachePolicy::F16,
        )?;
        let zero = Qwen35::with_adapters_and_kv(
            build_five_family_hadamard_four_layer_pq2_model(),
            32,
            64 * 1024 * 1024,
            backend,
            Some((adapter.clone(), 0.0)),
            KvCachePolicy::F16,
        )?;
        let active = Qwen35::with_adapters_and_kv(
            build_five_family_hadamard_four_layer_pq2_model(),
            32,
            64 * 1024 * 1024,
            backend,
            Some((adapter.clone(), 1.0)),
            KvCachePolicy::F16,
        )?;

        assert_ne!(absent.identity(), zero.identity());
        assert!(zero.identity().ends_with(":00000000"));
        assert!(active.identity().ends_with(":3f800000"));
        assert!(zero.identity().contains(":multi-rank-lora-v1:"));

        let mut absent_graph = absent;
        absent_graph.ingest(0)?;
        absent_graph.ingest(1)?;
        let absent_logits = absent_graph.evaluate(2)?;
        let absent_state = snapshot_graph_state_bits(&absent_graph)?;

        let mut zero_graph = zero;
        zero_graph.ingest(0)?;
        zero_graph.ingest(1)?;
        let zero_logits = zero_graph.evaluate(2)?;
        let zero_state = snapshot_graph_state_bits(&zero_graph)?;

        same_bits(
            &zero_logits,
            &absent_logits,
            "5-family zero vs absent logits",
        );
        assert_eq!(zero_state, absent_state);

        let mut active_seq = active;
        active_seq.ingest(0)?;
        active_seq.ingest(1)?;
        let active_seq_logits = active_seq.evaluate(2)?;
        let active_seq_state = snapshot_graph_state_bits(&active_seq)?;
        assert!(active_seq_logits.iter().all(|v| v.is_finite()));
        assert!(
            active_seq_logits
                .iter()
                .zip(&absent_logits)
                .any(|(a, b)| (a - b).abs() > 1e-6),
            "5-family active scale=1.0 must change graph logits"
        );

        let mut active_tiled = Qwen35::with_adapters_and_kv(
            build_five_family_hadamard_four_layer_pq2_model(),
            32,
            64 * 1024 * 1024,
            backend,
            Some((adapter.clone(), 1.0)),
            KvCachePolicy::F16,
        )?;
        let scratch = active_tiled.tiled_prefill_scratch_bytes(8)?;
        active_tiled = active_tiled.with_tiled_prefill(8, scratch)?;
        active_tiled.ingest_block(&[0, 1], &|| Ok(()))?;
        let active_tiled_logits = active_tiled.evaluate(2)?;
        let active_tiled_state = snapshot_graph_state_bits(&active_tiled)?;
        same_bits(
            &active_tiled_logits,
            &active_seq_logits,
            "5-family active tiled vs sequential logits",
        );
        assert_eq!(active_tiled_state, active_seq_state);

        let mut rollback_graph = Qwen35::with_adapters_and_kv(
            build_five_family_hadamard_four_layer_pq2_model(),
            32,
            64 * 1024 * 1024,
            backend,
            Some((adapter.clone(), 1.0)),
            KvCachePolicy::F16,
        )?;
        rollback_graph.ingest(0)?;
        let checkpoint = rollback_graph.checkpoint()?;
        let _provisional = rollback_graph.evaluate(1)?;
        rollback_graph.restore(&checkpoint)?;
        let restored_logits = rollback_graph.evaluate(2)?;
        let restored_state = snapshot_graph_state_bits(&rollback_graph)?;

        let mut fresh_graph = Qwen35::with_adapters_and_kv(
            build_five_family_hadamard_four_layer_pq2_model(),
            32,
            64 * 1024 * 1024,
            backend,
            Some((adapter.clone(), 1.0)),
            KvCachePolicy::F16,
        )?;
        fresh_graph.ingest(0)?;
        let fresh_logits = fresh_graph.evaluate(2)?;
        let fresh_state = snapshot_graph_state_bits(&fresh_graph)?;

        same_bits(
            &restored_logits,
            &fresh_logits,
            "5-family rollback continuation vs fresh logits",
        );
        assert_eq!(restored_state, fresh_state);
    }

    Ok(())
}

type StateBits = Vec<(usize, super::super::StateComponent, Vec<u32>)>;

fn eval_three_tokens_and_snapshot(
    mut graph: super::super::Qwen35,
    executor: Option<Box<dyn crate::kernels::Pq2ProjectionExecutor + Send>>,
) -> Result<(Vec<f32>, StateBits, super::super::FusionStatistics)> {
    use crate::Decoder as _;

    if let Some(exec) = executor {
        graph.set_projection_executor(Some(exec));
    }
    graph.ingest(0)?;
    graph.ingest(1)?;
    let logits = graph.evaluate(2)?;
    let state = snapshot_graph_state_bits(&graph)?;
    let fusions = graph.fusion_statistics();
    Ok((logits, state, fusions))
}

fn verify_five_family_external_ffn_model(
    build_model: fn() -> Model,
    expected_zero: (u64, u64),
    expected_active: (u64, u64),
    label: &str,
) -> Result<()> {
    use super::super::{KvCachePolicy, Qwen35};
    use crate::Decoder as _;

    let base_model = build_model();
    let adapter = build_five_family_full_graph_adapter(&base_model)?;
    let geometry = Geometry {
        embedding: 128,
        feed_forward: 128,
        heads: 1,
        kv_heads: 1,
        head: 128,
        rope: 64,
        rope_sections: [32, 0, 0, 0],
        rope_base: 10_000.0,
        epsilon: 1e-6,
        ssm_head: 128,
        ssm_keys: 1,
        ssm_values: 1,
        convolution: 4,
    };
    let make_exec = || -> Result<Box<dyn crate::kernels::Pq2ProjectionExecutor + Send>> {
        Ok(Box::new(RecordingFfnExecutor {
            arithmetic: Arithmetic::Source,
            transforms: Transforms::read(&base_model, &geometry, 4, 4)?,
            geometry: geometry.clone(),
            allow_chain_lora: true,
            chain_calls: 0,
            swiglu_calls: 0,
            project_calls: 0,
        }))
    };
    let make_graph = |mr: Option<(MultiRankAdapter, f32)>| -> Result<Qwen35> {
        Qwen35::with_adapters_and_kv(
            build_model(),
            32,
            64 * 1024 * 1024,
            MatvecBackend::Scalar,
            mr,
            KvCachePolicy::F16,
        )
    };

    let (absent_cpu_logits, absent_cpu_state, _) =
        eval_three_tokens_and_snapshot(make_graph(None)?, None)?;
    let (zero_exec_logits, zero_exec_state, zero_fusions) = eval_three_tokens_and_snapshot(
        make_graph(Some((adapter.clone(), 0.0)))?,
        Some(make_exec()?),
    )?;
    assert_eq!(zero_fusions.external_ffn_chain.completed, expected_zero.0);
    assert_eq!(zero_fusions.external_ffn_swiglu.completed, expected_zero.1);
    same_bits(
        &zero_exec_logits,
        &absent_cpu_logits,
        &format!("{label} external FFN scale=0.0 vs absent CPU logits"),
    );
    assert_eq!(zero_exec_state, absent_cpu_state);

    let (active_cpu_logits, active_cpu_state, _) =
        eval_three_tokens_and_snapshot(make_graph(Some((adapter.clone(), 1.0)))?, None)?;
    let (active_exec_logits, active_exec_state, active_fusions) = eval_three_tokens_and_snapshot(
        make_graph(Some((adapter.clone(), 1.0)))?,
        Some(make_exec()?),
    )?;
    assert_eq!(
        active_fusions.external_ffn_chain.completed,
        expected_active.0
    );
    assert_eq!(
        active_fusions.external_ffn_swiglu.completed,
        expected_active.1
    );
    same_bits(
        &active_exec_logits,
        &active_cpu_logits,
        &format!("{label} external FFN scale=1.0 vs active CPU logits"),
    );
    assert_eq!(active_exec_state, active_cpu_state);

    let mut rollback_exec = make_graph(Some((adapter.clone(), 1.0)))?;
    rollback_exec.set_projection_executor(Some(make_exec()?));
    rollback_exec.ingest(0)?;
    let checkpoint = rollback_exec.checkpoint()?;
    let _provisional = rollback_exec.evaluate(1)?;
    rollback_exec.restore(&checkpoint)?;
    let restored_logits = rollback_exec.evaluate(2)?;
    let restored_state = snapshot_graph_state_bits(&rollback_exec)?;

    let mut fresh_exec = make_graph(Some((adapter, 1.0)))?;
    fresh_exec.set_projection_executor(Some(make_exec()?));
    fresh_exec.ingest(0)?;
    let fresh_logits = fresh_exec.evaluate(2)?;
    let fresh_state = snapshot_graph_state_bits(&fresh_exec)?;

    same_bits(
        &restored_logits,
        &fresh_logits,
        &format!("{label} external FFN rollback vs fresh logits"),
    );
    assert_eq!(restored_state, fresh_state);
    Ok(())
}

#[test]
fn five_family_hadamard_external_ffn_fusion_preserves_chain_swiglu_and_rollback() -> Result<()> {
    // ingest(0) and ingest(1) run FFN on layers 0..2 (KV-only on layer 3); evaluate(2) runs all 4 layers (3 + 3 + 4 = 10).
    verify_five_family_external_ffn_model(
        build_five_family_hadamard_four_layer_pq2_model,
        (0, 10),
        (0, 10),
        "5-family mixed-sign Hadamard",
    )?;
    verify_five_family_external_ffn_model(
        build_five_family_unit_sign_four_layer_pq2_model,
        (10, 0),
        (3, 7),
        "5-family unit-sign Hadamard",
    )
}
