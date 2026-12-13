//! Unit tests for graph execution, KV cache, state consistency, and trellis parity.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Cursor, Read};
use std::sync::Arc;

use super::{
    Arithmetic, Geometry, KV_PAGE_TOKENS, KvCache, LayerState, MAX_STATE_BYTES, ProjectionScratch,
    Transforms, copy_state, dot, dot_f16, half_to_float, restore_state, rope, rope_frequencies,
    rope_frequencies_mrope,
};
use crate::Result;
use crate::kernels::half_bits;
use crate::model::Tensor;

fn read_gdn_word(input: &mut Cursor<&[u8]>) -> Result<u32> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_gdn_vector(input: &mut Cursor<&[u8]>, width: usize) -> Result<Vec<f32>> {
    (0..width)
        .map(|_| read_gdn_word(input).map(f32::from_bits))
        .collect()
}

#[test]
fn pinned_gdn_arithmetic_matches_independent_native_capture() -> Result<()> {
    // Expected buffers come from the pinned DLL's one-head D128 GDN graph,
    // g=0, beta=1, raw gates disabled. Keep the independent native rounding
    // oracle rather than manufacturing expected values from Rust formulas.
    let bytes = include_bytes!("../../tests/fixtures/swift-gdn-parity.bin");
    let provenance: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/fixtures/swift-gdn-parity.json"))?;
    let hash = const_hex::encode(bonsai_native_hash::hash_bytes(bytes)?);
    assert_eq!(Some(hash.as_str()), provenance["fixture_sha256"].as_str());
    assert_eq!(
        provenance["runtime_commit"].as_str(),
        Some("73bfe6cc485554822f80c473a3c0c4f25e80f41b")
    );
    assert_eq!(
        provenance["ggml_cpu_sha256"].as_str(),
        Some("701b354a38b25e5c6dc57a1559f71cd26b2d0f8d69c1576a0e77a59a4273d2ab")
    );
    let mut input = Cursor::new(bytes.as_slice());
    let mut header = [0; 8];
    input.read_exact(&mut header)?;
    assert_eq!(&header, b"PGDN001\0");
    let dots = read_gdn_word(&mut input)?;
    let rows = read_gdn_word(&mut input)?;
    assert_eq!((dots, rows), (1, 2));
    for _ in 0..dots {
        let width = usize::try_from(read_gdn_word(&mut input)?)?;
        assert_eq!(width, 128);
        let native = read_gdn_word(&mut input)?;
        let first = read_gdn_vector(&mut input, width)?;
        let second = read_gdn_vector(&mut input, width)?;
        assert_eq!(
            Arithmetic::PinnedSwift.gdn_dot(&first, &second)?.to_bits(),
            native
        );
        assert_ne!(
            Arithmetic::Source.gdn_dot(&first, &second)?.to_bits(),
            native
        );
    }
    for _ in 0..rows {
        let width = usize::try_from(read_gdn_word(&mut input)?)?;
        assert_eq!(width, 128);
        let value = f32::from_bits(read_gdn_word(&mut input)?);
        let native = read_gdn_word(&mut input)?;
        let query = read_gdn_vector(&mut input, width)?;
        let key = read_gdn_vector(&mut input, width)?;
        let mut state = read_gdn_vector(&mut input, width)?;
        let expected = read_gdn_vector(&mut input, width)?;
        let mut source = state.clone();
        let delta = value - Arithmetic::PinnedSwift.gdn_dot(&state, &key)?;
        Arithmetic::PinnedSwift.gdn_add_scaled(&mut state, &key, delta)?;
        let scale = 1.0 / 128.0_f32.sqrt();
        assert_eq!(
            (Arithmetic::PinnedSwift.gdn_dot(&state, &query)? * scale).to_bits(),
            native
        );
        assert_eq!(
            state
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        let delta = value - Arithmetic::Source.gdn_dot(&source, &key)?;
        Arithmetic::Source.gdn_add_scaled(&mut source, &key, delta)?;
        assert_ne!(
            (Arithmetic::Source.gdn_dot(&source, &query)? * scale).to_bits(),
            native
        );
    }
    assert_eq!(input.position(), u64::try_from(bytes.len())?);
    Ok(())
}

#[test]
fn decayed_heads_preserve_bits_and_independent_state_across_scratch_reuse() -> Result<()> {
    let values = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::from_bits(3),
        -f32::from_bits(3),
        f32::MAX,
        -f32::MAX,
        f32::from_bits(0x3f80_0001),
        -f32::from_bits(0x3f80_0001),
    ];
    let previous = values.repeat(3);
    let original: Vec<_> = previous.iter().map(|value| value.to_bits()).collect();
    let key = [0.0; 12];
    let mut scratch = vec![f32::NAN; previous.len() + 7];
    let allocation = scratch.as_ptr();
    super::resize_into(previous.len(), &mut scratch)?;
    let arithmetic = Arithmetic::PinnedSwift;
    for decays in [[1.0, 0.5, 0.0], [0.0, 1.0, 0.5]] {
        // Compare the serving path with independent copy-then-scale arithmetic.
        let mut reference = previous.clone();
        for (head, decay) in reference.chunks_exact_mut(values.len()).zip(decays) {
            for element in head {
                *element *= decay;
            }
        }
        for ((head, staged), decay) in previous
            .chunks_exact(values.len())
            .zip(scratch.chunks_exact_mut(values.len()))
            .zip(decays)
        {
            arithmetic.gdn_decay_and_dot_from(head, staged, &key, decay)?;
        }
        assert_eq!(scratch.as_ptr(), allocation);
        assert_eq!(
            scratch
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            reference
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            previous
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            original
        );
    }
    // A later state-validation error may leave provisional scratch dirty;
    // the immutable committed matrix and a subsequent retry remain exact.
    assert!(
        arithmetic
            .gdn_decay_and_dot_from(
                &previous[..values.len()],
                &mut scratch[..values.len()],
                &key,
                f32::MAX,
            )
            .is_err()
    );
    assert_eq!(
        previous
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        original
    );
    for (head, staged) in previous
        .chunks_exact(values.len())
        .zip(scratch.chunks_exact_mut(values.len()))
    {
        arithmetic.gdn_decay_and_dot_from(head, staged, &key, 1.0)?;
    }
    assert_eq!(
        scratch
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        original
    );
    assert_eq!(scratch.as_ptr(), allocation);
    Ok(())
}

fn projection_geometry(width: usize) -> Geometry {
    Geometry {
        embedding: width,
        feed_forward: width,
        heads: 1,
        kv_heads: 1,
        head: width,
        rope: width,
        rope_sections: [width / 2, 0, 0, 0],
        rope_base: 10_000.0,
        epsilon: 0.000_001,
        ssm_head: width / 4,
        ssm_keys: 2,
        ssm_values: 4,
        convolution: 1,
    }
}

fn projection_weight(name: &str, kind: u32, width: usize) -> Tensor {
    let data: Vec<u8> = match kind {
        142 => {
            let mut block = [0x66; 34];
            block[..2].copy_from_slice(&0x3555_u16.to_le_bytes());
            block.repeat(width / 128)
        }
        143 => {
            let mut pq2_block = [0x66_u8; 34];
            pq2_block[..2].copy_from_slice(&0x3555_u16.to_le_bytes());
            let block = bonsai_ternary::pack_ptq(&pq2_block).unwrap_or([0; 28]);
            block.repeat(width / 128)
        }
        8 => {
            let mut block = [1; 34];
            block[..2].copy_from_slice(&0x3555_u16.to_le_bytes());
            block.repeat(width / 32)
        }
        _ => (0..width)
            .flat_map(|index| {
                [0.125_f32, -0.25, 0.5, -1.0, 2.0, -4.0, 0.0, -0.0][index % 8].to_le_bytes()
            })
            .collect(),
    };
    Tensor {
        name: name.to_owned(),
        dimensions: vec![width],
        kind,
        data: Arc::<[u8]>::from(data).into(),
    }
}

#[test]
fn grouped_projection_shares_only_matching_basis_permutation_and_quantizer() -> Result<()> {
    for width in [8, 256] {
        let geometry = projection_geometry(width);
        let kind = if width == 256 { 142 } else { 0 };
        let weights = [
            projection_weight("up.weight", kind, width),
            projection_weight("gate.weight", kind, width),
            projection_weight("blk.0.ssm_out.weight", kind, width),
            projection_weight("plain.weight", kind, width),
        ];
        let mut transforms = Transforms {
            block: 4,
            weights: weights[..3]
                .iter()
                .map(|weight| weight.name.clone())
                .collect::<BTreeSet<_>>(),
            inverse_embedding: false,
            grouped_values: true,
            signs: BTreeMap::from([(
                width,
                (0..width)
                    .map(|index| if index % 3 == 0 { -1.0 } else { 1.0 })
                    .collect(),
            )]),
            ..Transforms::default()
        };
        let input: Vec<f32> = (0..width)
            .map(|index| [127.0, 0.5, 1.5, -63.5, 2.5, -0.5, 4.0, -16.0][index % 8])
            .collect();
        let mut expected = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut independent = ProjectionScratch::default();
        for (weight, output) in weights.iter().zip(&mut expected) {
            transforms.project_into(weight, &input, &geometry, output, &mut independent)?;
        }
        let mut actual = [
            vec![f32::NAN],
            vec![f32::NAN],
            vec![f32::NAN],
            vec![f32::NAN],
        ];
        let mut scratch = ProjectionScratch::default();
        transforms.project_group_into(
            weights.each_ref(),
            &input,
            &geometry,
            actual.each_mut(),
            &mut scratch,
        )?;
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(expected.iter().map(|value| value.to_bits()))
            );
        }
        assert_eq!(scratch.transforms, 2);
        assert_eq!(scratch.matvec.preparation_count(), 3);
        assert_eq!(independent.transforms, 3);
        assert_eq!(independent.matvec.preparation_count(), 4);

        // Same basis is still insufficient for PQ2 Q8_K vs legacy Q8_0.
        if width == 256 {
            transforms.grouped_values = false;
            let legacy = projection_weight("gate.weight", 8, width);
            let before = scratch.matvec.preparation_count();
            let transforms_before = scratch.transforms;
            let [first, second, ..] = &mut actual;
            transforms.project_group_into(
                [&weights[0], &legacy],
                &input,
                &geometry,
                [first, second],
                &mut scratch,
            )?;
            assert_eq!(scratch.matvec.preparation_count() - before, 2);
            assert_eq!(scratch.transforms - transforms_before, 1);
            transforms.project_into(
                &legacy,
                &input,
                &geometry,
                &mut expected[1],
                &mut independent,
            )?;
            assert!(
                actual[1]
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(expected[1].iter().map(|value| value.to_bits()))
            );
        }
    }
    Ok(())
}

#[test]
fn grouped_projection_failure_clears_all_siblings_and_reprepares() -> Result<()> {
    let geometry = projection_geometry(8);
    let first = projection_weight("first", 0, 8);
    let mut second = projection_weight("second", 0, 8);
    second.data = Arc::<[u8]>::from(f32::NAN.to_le_bytes().repeat(8)).into();
    let transforms = Transforms::default();
    let mut scratch = ProjectionScratch::default();
    let mut output = [vec![1.0], vec![2.0]];
    assert!(
        transforms
            .project_group_into(
                [&first, &second],
                &[1.0; 8],
                &geometry,
                output.each_mut(),
                &mut scratch
            )
            .is_err()
    );
    assert!(output.iter().all(Vec::is_empty));
    assert_eq!(scratch.matvec.preparation_count(), 1);
    transforms.project_group_into(
        [&first, &first],
        &[-1.0; 8],
        &geometry,
        output.each_mut(),
        &mut scratch,
    )?;
    assert_eq!(scratch.matvec.preparation_count(), 2);
    assert_eq!(output[0], output[1]);
    assert_eq!(output[0].len(), 1);
    Ok(())
}

struct F32OnlyExecutor {
    offloaded_names: BTreeSet<String>,
    allow_group: bool,
    f32_calls: usize,
    f32_group_calls: usize,
}

impl crate::kernels::Pq2ProjectionExecutor for F32OnlyExecutor {
    fn identity(&self) -> &'static str {
        "f32-only-test"
    }
    fn supports(&self, _tensor: &Tensor) -> bool {
        false
    }
    fn supports_f32(&self, tensor: &Tensor) -> bool {
        self.offloaded_names.contains(&tensor.name)
    }
    fn supports_f32_group(&self, tensors: &[&Tensor]) -> bool {
        self.allow_group
            && matches!(tensors.len(), 2 | 3)
            && tensors.iter().all(|tensor| self.supports_f32(tensor))
    }
    fn project(
        &mut self,
        _tensor: &Tensor,
        _activation: &[crate::kernels::Q8KBlock],
        _pinned_accumulation: bool,
        _output: &mut Vec<f32>,
    ) -> Result<()> {
        Err(crate::invalid("unexpected Q8_K executor call"))
    }
    fn project_f32(
        &mut self,
        tensor: &Tensor,
        activation: &[f32],
        _pinned_accumulation: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.f32_calls += 1;
        let mut cpu_scratch = crate::kernels::MatvecScratch::default();
        crate::kernels::matvec_into(tensor, activation, output, &mut cpu_scratch)
    }
    fn project_f32_group(
        &mut self,
        tensors: &[&Tensor],
        activation: &[f32],
        _pinned_accumulation: bool,
        outputs: &mut [&mut Vec<f32>],
    ) -> Result<()> {
        self.f32_group_calls += 1;
        let mut cpu_scratch = crate::kernels::MatvecScratch::default();
        for (tensor, output) in tensors.iter().zip(outputs.iter_mut()) {
            crate::kernels::matvec_into(tensor, activation, output, &mut cpu_scratch)?;
        }
        Ok(())
    }
}

#[test]
fn grouped_projection_skips_cpu_q8k_quantization_when_all_pq2_siblings_use_f32_executor()
-> Result<()> {
    let width = 256;
    let geometry = projection_geometry(width);
    let qkv = projection_weight("blk.0.attn_qkv.weight", 142, width);
    let gate = projection_weight("blk.0.attn_gate.weight", 142, width);
    let bf16 = |name: &str, bits: u16| Tensor {
        name: name.to_owned(),
        dimensions: vec![width],
        kind: 30,
        data: Arc::<[u8]>::from(bits.to_le_bytes().repeat(width)).into(),
    };
    let (beta, alpha) = (
        bf16("blk.0.ssm_beta.weight", 0x3f80),
        bf16("blk.0.ssm_alpha.weight", 0x3f00),
    );
    let transforms = Transforms {
        block: 4,
        weights: BTreeSet::from([
            qkv.name.clone(),
            gate.name.clone(),
            beta.name.clone(),
            alpha.name.clone(),
        ]),
        inverse_embedding: false,
        grouped_values: false,
        signs: BTreeMap::from([(width, vec![1.0; width])]),
        ..Transforms::default()
    };
    let input: Vec<f32> = (0..width)
        .map(|index| [1.0, -0.5, 0.25, -0.125][index % 4])
        .collect();

    // 1. All PQ2 siblings offloaded via supports_f32 + BF16 siblings on CPU:
    // Q8_K quantization is skipped completely while BF16 activations are prepared.
    let mut executor = F32OnlyExecutor {
        offloaded_names: BTreeSet::from([qkv.name.clone(), gate.name.clone()]),
        allow_group: false,
        f32_calls: 0,
        f32_group_calls: 0,
    };
    let mut outputs = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut scratch = ProjectionScratch::default();
    let mut executor_opt: Option<&mut dyn crate::kernels::Pq2ProjectionExecutor> =
        Some(&mut executor);
    transforms.project_group_into_with_executor(
        [&qkv, &gate, &beta, &alpha],
        &input,
        &geometry,
        outputs.each_mut(),
        &mut scratch,
        &mut executor_opt,
    )?;
    assert_eq!(executor.f32_calls, 2);
    assert_eq!(executor.f32_group_calls, 0);
    assert_eq!(scratch.transforms, 1);
    assert_eq!(scratch.matvec.preparation_count(), 2);
    assert_eq!(scratch.matvec.statistics().matrix_successes, 2);

    // 2. Partial PQ2 offload (qkv on f32 executor, gate on CPU):
    // Q8_K quantization is performed once so the CPU sibling succeeds.
    let mut partial_executor = F32OnlyExecutor {
        offloaded_names: BTreeSet::from([qkv.name.clone()]),
        allow_group: true,
        f32_calls: 0,
        f32_group_calls: 0,
    };
    let mut partial_outputs = [Vec::new(), Vec::new()];
    let mut partial_scratch = ProjectionScratch::default();
    let mut partial_opt: Option<&mut dyn crate::kernels::Pq2ProjectionExecutor> =
        Some(&mut partial_executor);
    transforms.project_group_into_with_executor(
        [&qkv, &gate],
        &input,
        &geometry,
        partial_outputs.each_mut(),
        &mut partial_scratch,
        &mut partial_opt,
    )?;
    assert_eq!(partial_executor.f32_calls, 1);
    assert_eq!(partial_executor.f32_group_calls, 0);
    assert_eq!(partial_scratch.matvec.preparation_count(), 1);
    assert_eq!(partial_scratch.matvec.statistics().matrix_successes, 1);
    assert_eq!(partial_outputs, [outputs[0].clone(), outputs[1].clone()]);
    Ok(())
}

#[test]
fn grouped_projection_batches_compatible_pq2_prefix_with_f32_group_executor() -> Result<()> {
    let width = 256;
    let geometry = projection_geometry(width);
    let qkv = projection_weight("blk.0.attn_qkv.weight", 142, width);
    let gate = projection_weight("blk.0.attn_gate.weight", 142, width);
    let bf16 = |name: &str, bits: u16| Tensor {
        name: name.to_owned(),
        dimensions: vec![width],
        kind: 30,
        data: Arc::<[u8]>::from(bits.to_le_bytes().repeat(width)).into(),
    };
    let (beta, alpha) = (
        bf16("blk.0.ssm_beta.weight", 0x3f80),
        bf16("blk.0.ssm_alpha.weight", 0x3f00),
    );
    let transforms = Transforms {
        block: 4,
        weights: BTreeSet::from([
            qkv.name.clone(),
            gate.name.clone(),
            beta.name.clone(),
            alpha.name.clone(),
        ]),
        inverse_embedding: false,
        grouped_values: false,
        signs: BTreeMap::from([(width, vec![1.0; width])]),
        ..Transforms::default()
    };
    let input: Vec<f32> = (0..width)
        .map(|index| [1.0, -0.5, 0.25, -0.125][index % 4])
        .collect();
    let mut expected = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut cpu_scratch = ProjectionScratch::default();
    transforms.project_group_into(
        [&qkv, &gate, &beta, &alpha],
        &input,
        &geometry,
        expected.each_mut(),
        &mut cpu_scratch,
    )?;

    let mut grouped_executor = F32OnlyExecutor {
        offloaded_names: BTreeSet::from([qkv.name.clone(), gate.name.clone()]),
        allow_group: true,
        f32_calls: 0,
        f32_group_calls: 0,
    };
    let mut grouped_outputs = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut grouped_scratch = ProjectionScratch::default();
    let mut grouped_opt: Option<&mut dyn crate::kernels::Pq2ProjectionExecutor> =
        Some(&mut grouped_executor);
    transforms.project_group_into_with_executor(
        [&qkv, &gate, &beta, &alpha],
        &input,
        &geometry,
        grouped_outputs.each_mut(),
        &mut grouped_scratch,
        &mut grouped_opt,
    )?;
    assert_eq!(grouped_executor.f32_calls, 0);
    assert_eq!(grouped_executor.f32_group_calls, 1);
    assert_eq!(grouped_scratch.transforms, 1);
    assert_eq!(grouped_scratch.matvec.preparation_count(), 2);
    assert_eq!(grouped_scratch.matvec.statistics().matrix_successes, 2);
    assert_eq!(grouped_outputs, expected);
    Ok(())
}

#[test]
fn grouped_projection_admits_ptq1_and_mixed_pq2_ptq1_on_f32_executor() -> Result<()> {
    let width = 256;
    let geometry = projection_geometry(width);
    let q_pq2 = projection_weight("blk.0.attn_q.weight", 142, width);
    let k_ptq1 = projection_weight("blk.0.attn_k.weight", 143, width);
    let v_ptq1 = projection_weight("blk.0.attn_v.weight", 143, width);
    let transforms = Transforms {
        block: 4,
        weights: BTreeSet::from([q_pq2.name.clone(), k_ptq1.name.clone(), v_ptq1.name.clone()]),
        signs: BTreeMap::from([(width, vec![1.0; width])]),
        ..Transforms::default()
    };
    let input: Vec<f32> = (0..width)
        .map(|index| [1.0, -0.5, 0.25, -0.125][index % 4])
        .collect();
    let mut expected = [Vec::new(), Vec::new(), Vec::new()];
    let mut cpu_scratch = ProjectionScratch::default();
    transforms.project_group_into(
        [&q_pq2, &k_ptq1, &v_ptq1],
        &input,
        &geometry,
        expected.each_mut(),
        &mut cpu_scratch,
    )?;

    // Uniform PTQ1 group batches via supports_f32_group without CPU Q8_0 quantization.
    let mut ptq1_group = F32OnlyExecutor {
        offloaded_names: BTreeSet::from([k_ptq1.name.clone(), v_ptq1.name.clone()]),
        allow_group: true,
        f32_calls: 0,
        f32_group_calls: 0,
    };
    let mut ptq1_outputs = [Vec::new(), Vec::new()];
    let mut ptq1_scratch = ProjectionScratch::default();
    let mut ptq1_opt: Option<&mut dyn crate::kernels::Pq2ProjectionExecutor> =
        Some(&mut ptq1_group);
    transforms.project_group_into_with_executor(
        [&k_ptq1, &v_ptq1],
        &input,
        &geometry,
        ptq1_outputs.each_mut(),
        &mut ptq1_scratch,
        &mut ptq1_opt,
    )?;
    assert_eq!(ptq1_group.f32_calls, 0);
    assert_eq!(ptq1_group.f32_group_calls, 1);
    assert_eq!(ptq1_scratch.matvec.statistics().matrix_successes, 0);
    assert_eq!(ptq1_outputs, [expected[1].clone(), expected[2].clone()]);

    // Mixed [PQ2, PTQ1, PTQ1] batches all three siblings in one F32 group.
    let mut mixed_group = F32OnlyExecutor {
        offloaded_names: BTreeSet::from([
            q_pq2.name.clone(),
            k_ptq1.name.clone(),
            v_ptq1.name.clone(),
        ]),
        allow_group: true,
        f32_calls: 0,
        f32_group_calls: 0,
    };
    let mut mixed_outputs = [Vec::new(), Vec::new(), Vec::new()];
    let mut mixed_scratch = ProjectionScratch::default();
    let mut mixed_opt: Option<&mut dyn crate::kernels::Pq2ProjectionExecutor> =
        Some(&mut mixed_group);
    transforms.project_group_into_with_executor(
        [&q_pq2, &k_ptq1, &v_ptq1],
        &input,
        &geometry,
        mixed_outputs.each_mut(),
        &mut mixed_scratch,
        &mut mixed_opt,
    )?;
    assert_eq!(mixed_group.f32_calls, 0);
    assert_eq!(mixed_group.f32_group_calls, 1);
    assert_eq!(mixed_scratch.matvec.statistics().matrix_successes, 0);
    assert_eq!(mixed_outputs, expected);

    // Partial PTQ1 offload falls back to CPU for unclaimed siblings.
    let mut partial_ptq1 = F32OnlyExecutor {
        offloaded_names: BTreeSet::from([k_ptq1.name.clone()]),
        allow_group: true,
        f32_calls: 0,
        f32_group_calls: 0,
    };
    let mut partial_outputs = [Vec::new(), Vec::new()];
    let mut partial_scratch = ProjectionScratch::default();
    let mut partial_opt: Option<&mut dyn crate::kernels::Pq2ProjectionExecutor> =
        Some(&mut partial_ptq1);
    transforms.project_group_into_with_executor(
        [&k_ptq1, &v_ptq1],
        &input,
        &geometry,
        partial_outputs.each_mut(),
        &mut partial_scratch,
        &mut partial_opt,
    )?;
    assert_eq!(partial_ptq1.f32_calls, 1);
    assert_eq!(partial_ptq1.f32_group_calls, 0);
    assert_eq!(partial_scratch.matvec.statistics().matrix_successes, 1);
    assert_eq!(partial_outputs, [expected[1].clone(), expected[2].clone()]);
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end 0-ULP parity test across mixed PQ2/Q8_0/F16 contract groups."
)]
fn x1_mixed_contract_group_reuses_same_basis_transform_once_with_zero_ulp_parity() -> Result<()> {
    let width = 256_usize;
    let geometry = projection_geometry(width);
    let qkv = projection_weight("blk.0.attn_qkv.weight", 142, width);
    let gate = projection_weight("blk.0.attn_gate.weight", 142, width);
    let alpha = projection_weight("blk.0.ssm_alpha.weight", 8, width);
    let beta = Tensor {
        name: "blk.0.ssm_beta.weight".to_owned(),
        dimensions: vec![width],
        kind: 30,
        data: Arc::<[u8]>::from(
            (0..width)
                .flat_map(|idx| [0x3f80_u16, 0xc000, 0x3e80, 0xbd00][idx % 4].to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .into(),
    };
    let ssm_out = projection_weight("blk.0.ssm_out.weight", 142, width);
    let beta_f32 = projection_weight("blk.0.post_beta.weight", 0, width);
    let transforms = Transforms {
        block: 128,
        weights: BTreeSet::from([
            qkv.name.clone(),
            gate.name.clone(),
            beta.name.clone(),
            alpha.name.clone(),
            ssm_out.name.clone(),
            beta_f32.name.clone(),
        ]),
        inverse_embedding: false,
        grouped_values: true,
        signs: BTreeMap::new(),
        ..Transforms::default()
    };
    let input: Vec<f32> = (0..width)
        .map(|idx| [1.25, -0.75, 0.5, -2.0, 0.125, -0.375][idx % 6])
        .collect();

    // 1. Four-sibling mixed-contract `[qkv, gate, beta, alpha]` transforms once.
    let mut expected4 = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut ind4 = ProjectionScratch::default();
    for (weight, out) in [&qkv, &gate, &beta, &alpha].into_iter().zip(&mut expected4) {
        transforms.project_into(weight, &input, &geometry, out, &mut ind4)?;
    }
    assert_eq!(ind4.transforms, 4);
    let mut actual4 = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut scratch4 = ProjectionScratch::default();
    transforms.project_group_into(
        [&qkv, &gate, &beta, &alpha],
        &input,
        &geometry,
        actual4.each_mut(),
        &mut scratch4,
    )?;
    assert_eq!(scratch4.transforms, 1);
    for (actual, expected) in actual4.iter().zip(&expected4) {
        assert_eq!(
            actual.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            expected
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );
    }

    // 2. Three-sibling mixed-contract `[qkv, beta, alpha]` transforms once.
    let mut expected3 = [Vec::new(), Vec::new(), Vec::new()];
    let mut ind3 = ProjectionScratch::default();
    for (weight, out) in [&qkv, &beta, &alpha].into_iter().zip(&mut expected3) {
        transforms.project_into(weight, &input, &geometry, out, &mut ind3)?;
    }
    assert_eq!(ind3.transforms, 3);
    let mut actual3 = [Vec::new(), Vec::new(), Vec::new()];
    let mut scratch3 = ProjectionScratch::default();
    transforms.project_group_into(
        [&qkv, &beta, &alpha],
        &input,
        &geometry,
        actual3.each_mut(),
        &mut scratch3,
    )?;
    assert_eq!(scratch3.transforms, 1);
    for (actual, expected) in actual3.iter().zip(&expected3) {
        assert_eq!(
            actual.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            expected
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );
    }

    // 3. Interleaved `basis.1 == true` (`ssm_out.weight`) invalidates shared basis cache.
    let mut expected_interleaved = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut ind_int = ProjectionScratch::default();
    for (weight, out) in [&qkv, &ssm_out, &beta_f32, &alpha]
        .into_iter()
        .zip(&mut expected_interleaved)
    {
        transforms.project_into(weight, &input, &geometry, out, &mut ind_int)?;
    }
    let mut actual_interleaved = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut scratch_int = ProjectionScratch::default();
    transforms.project_group_into(
        [&qkv, &ssm_out, &beta_f32, &alpha],
        &input,
        &geometry,
        actual_interleaved.each_mut(),
        &mut scratch_int,
    )?;
    assert_eq!(scratch_int.transforms, 3);
    for (actual, expected) in actual_interleaved.iter().zip(&expected_interleaved) {
        assert_eq!(
            actual.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            expected
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

fn assert_state_bits_eq(expected: &[LayerState], actual: &[LayerState]) {
    assert_eq!(expected.len(), actual.len());
    for (expected, actual) in expected.iter().zip(actual) {
        match (expected, actual) {
            (
                LayerState::Full { keys, values },
                LayerState::Full {
                    keys: actual_keys,
                    values: actual_values,
                },
            ) => {
                assert!(keys.tokens().eq(actual_keys.tokens()));
                assert!(values.tokens().eq(actual_values.tokens()));
            }
            (
                LayerState::Recurrent {
                    convolution,
                    matrix,
                },
                LayerState::Recurrent {
                    convolution: actual_convolution,
                    matrix: actual_matrix,
                },
            ) => {
                assert!(
                    convolution
                        .iter()
                        .map(|value| value.to_bits())
                        .eq(actual_convolution.iter().map(|value| value.to_bits()))
                );
                assert!(
                    matrix
                        .iter()
                        .map(|value| value.to_bits())
                        .eq(actual_matrix.iter().map(|value| value.to_bits()))
                );
            }
            _ => assert_eq!(
                std::mem::discriminant(expected),
                std::mem::discriminant(actual)
            ),
        }
    }
}

#[test]
fn packed_cache_roundtrip_preserves_every_finite_binary16_value() {
    for bits in 0..=u16::MAX {
        if bits & 0x7c00 != 0x7c00 {
            assert_eq!(half_bits(half_to_float(bits)), bits);
        }
    }
}

#[test]
fn packed_cache_dot_preserves_product_rounding_and_wide_accumulation() {
    // Promoting operands before multiplication changes the first result;
    // accumulating products in f32 loses the middle unit in the second.
    assert_eq!(
        dot_f16(&[f32::from_bits(0x3f80_0001), -1.0], &[0x3c01; 2]).to_bits(),
        0x3400_0000
    );
    assert_eq!(
        dot_f16(&[16_777_216.0, 1.0, -16_777_216.0], &[0x3c00; 3]).to_bits(),
        1.0_f32.to_bits()
    );
    let bits = [0x8000, 0x0001, 0x03ff, 0x0400, 0x7bff, 0xfbff];
    let expanded = bits.map(half_to_float);
    let query = [-0.0, 0.25, -0.5, 1.0, 0.5, -0.5];
    assert_eq!(
        dot_f16(&query, &bits).to_bits(),
        dot(&query, &expanded).to_bits()
    );
}

fn check_original_attention_gates(
    geometry: &Geometry,
    layer: &super::FullAttention,
    projected: &[f32],
    original_values: &[f32],
    expected: &[f32],
    arithmetic: Arithmetic,
    workers: usize,
) -> Result<()> {
    let mut projection = ProjectionScratch::default();
    projection
        .matvec
        .set_row_parallelism(crate::kernels::RowParallelism::new(workers)?);
    let transforms = Transforms::default();
    let mut adapter = crate::model::lora::Scratch::default();
    let mut evaluation = super::Evaluation {
        geometry,
        arithmetic,
        transforms: &transforms,
        position: 0,
        mrope_positions: [0; 4],
        frequencies_ready: false,
        projection: &mut projection,
        adapters: super::ActiveAdapters::default(),
        adapter_scratch: &mut adapter,
        executor: None,
    };
    let kv_width = geometry.kv_heads * geometry.head;
    assert_eq!(original_values.len(), kv_width);
    let mut keys = KvCache::new(kv_width, 2)?;
    let mut values = KvCache::new(kv_width, 2)?;
    let mut scratch = super::AttentionScratch::default();
    let mut key = vec![0.0; kv_width];
    let mut value = original_values.to_vec();
    // A failed rounding attempt must not publish attended output
    // or append state; reuse the same scratch for the valid retry.
    value[0] = 70_000.0;
    assert!(
        evaluation
            .full_attention_state(
                layer,
                projected,
                &mut key,
                &mut value,
                &mut keys,
                &mut values,
                &mut scratch.query,
                &mut scratch.scores,
                &mut scratch.packed_probs,
                &mut scratch.frequencies,
                &mut scratch.attended,
            )
            .is_err_and(|error| error.to_string() == "nonfinite values in binary16 value cache")
    );
    let empty: [f32; 0] = [];
    assert_eq!(scratch.attended, empty);
    assert_eq!(scratch.gate, empty);
    assert_eq!(keys.tokens().count(), 0);
    assert_eq!(values.tokens().count(), 0);
    let mut value = original_values.to_vec();
    evaluation.full_attention_state(
        layer,
        projected,
        &mut key,
        &mut value,
        &mut keys,
        &mut values,
        &mut scratch.query,
        &mut scratch.scores,
        &mut scratch.packed_probs,
        &mut scratch.frequencies,
        &mut scratch.attended,
    )?;
    assert_eq!(scratch.gate, empty);
    assert!(
        scratch
            .attended
            .iter()
            .map(|value| value.to_bits())
            .eq(expected.iter().map(|value| value.to_bits()))
    );
    Ok(())
}

#[test]
fn full_attention_reads_original_interleaved_gates_across_worker_groups() -> Result<()> {
    // Pinned Swift RoPE admits 256-channel heads and 64 rotary channels;
    // use its real 24-query/4-KV geometry instead of a source-only tiny head.
    let mut geometry = projection_geometry(256);
    geometry.heads = 24;
    geometry.kv_heads = 4;
    geometry.rope = 64;
    geometry.rope_sections = [11, 11, 10, 0];
    geometry.rope_base = 10_000_000.0;
    let layer = super::FullAttention {
        query: projection_weight("q", 0, geometry.head),
        key: projection_weight("k", 0, geometry.head),
        value: projection_weight("v", 0, geometry.head),
        output: projection_weight("out", 0, geometry.head),
        query_norm: vec![1.0; geometry.head],
        key_norm: vec![1.0; geometry.head],
    };
    let mut projected = vec![0.0_f32; geometry.query_gate_width()];
    let mut expected_gates = Vec::new();
    for (head, pair) in projected.chunks_exact_mut(2 * geometry.head).enumerate() {
        for (channel, gate) in pair[geometry.head..].iter_mut().enumerate() {
            *gate = [-4.0, -1.0, 0.0, 1.0, 4.0][(head + channel) % 5];
            expected_gates.push(*gate);
        }
    }
    let value_pattern = [0.25, -0.5, 1.0, 2.0, -0.25, 0.5, -1.0, -2.0];
    let original_values: Vec<f32> = (0..geometry.kv_heads * geometry.head)
        .map(|index| value_pattern[(index + index / geometry.head) % value_pattern.len()])
        .collect();
    // With zero Q/K and no prior tokens, attention has exactly unit
    // probability. Independently apply each head's known gate to its KV
    // head's rounded values; this exercises complete six-head groups in
    // pinned decode and inherited grouped/tail workers in source order.
    let expected: Vec<f32> = expected_gates
        .iter()
        .enumerate()
        .map(|(index, &gate)| {
            let head = index / geometry.head;
            let kv = head / (geometry.heads / geometry.kv_heads);
            let value = half_to_float(half_bits(
                original_values[kv * geometry.head + index % geometry.head],
            ));
            value * (1.0 / (1.0 + (-gate).exp()))
        })
        .collect();
    #[cfg(feature = "parallel-rows")]
    let worker_counts = [1, 2, 3, 4, 7, 18];
    #[cfg(not(feature = "parallel-rows"))]
    let worker_counts = [1];
    for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
        for workers in worker_counts {
            check_original_attention_gates(
                &geometry,
                &layer,
                &projected,
                &original_values,
                &expected,
                arithmetic,
                workers,
            )?;
        }
    }
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end 0-ULP attention group and packed 4-head test across GQA ratios and workers."
)]
fn x1_full_attention_group_and_packed_four_head_preserve_serial_bits_across_workers() -> Result<()>
{
    for (heads, kv_heads) in [(24_usize, 4_usize), (16_usize, 4_usize)] {
        let mut geometry = projection_geometry(256);
        geometry.heads = heads;
        geometry.kv_heads = kv_heads;
        geometry.rope = 64;
        geometry.rope_sections = [11, 11, 10, 0];
        geometry.rope_base = 10_000_000.0;
        let layer = super::FullAttention {
            query: projection_weight("q", 0, geometry.head),
            key: projection_weight("k", 0, geometry.head),
            value: projection_weight("v", 0, geometry.head),
            output: projection_weight("out", 0, geometry.head),
            query_norm: vec![1.0; geometry.head],
            key_norm: vec![1.0; geometry.head],
        };
        let kv_width = kv_heads * geometry.head;
        let history_tokens = 17_usize;
        let mut projected = vec![0.0_f32; geometry.query_gate_width()];
        for (head, pair) in projected.chunks_exact_mut(2 * geometry.head).enumerate() {
            for (ch, slot) in pair[..geometry.head].iter_mut().enumerate() {
                *slot = [-0.5_f32, 0.25, -0.125, 0.75][(head + ch) % 4];
            }
            for (ch, gate) in pair[geometry.head..].iter_mut().enumerate() {
                *gate = [-2.0_f32, -0.5, 0.0, 0.5, 2.0][(head + ch) % 5];
            }
        }
        let current_key: Vec<f32> = (0..kv_width)
            .map(|i| [0.25_f32, -0.5, 0.125, -0.25][i % 4])
            .collect();
        let current_value: Vec<f32> = (0..kv_width)
            .map(|i| [0.5_f32, -0.25, 1.0, -0.5][i % 4])
            .collect();
        let run_once = |workers: usize| -> Result<Vec<f32>> {
            let mut projection = ProjectionScratch::default();
            projection
                .matvec
                .set_row_parallelism(crate::kernels::RowParallelism::new(workers)?);
            let transforms = Transforms::default();
            let mut adapter = crate::model::lora::Scratch::default();
            let mut evaluation = super::Evaluation {
                geometry: &geometry,
                arithmetic: Arithmetic::PinnedSwift,
                transforms: &transforms,
                position: history_tokens,
                mrope_positions: [history_tokens, history_tokens, history_tokens, 0],
                frequencies_ready: false,
                projection: &mut projection,
                adapters: super::ActiveAdapters::default(),
                adapter_scratch: &mut adapter,
                executor: None,
            };
            let mut keys = KvCache::new(kv_width, 32)?;
            let mut values = KvCache::new(kv_width, 32)?;
            for step in 0..history_tokens {
                keys.reserve_append()?;
                values.reserve_append()?;
                let row_k: Vec<f32> = (0..kv_width)
                    .map(|i| [-0.5_f32, 0.25, 0.75, -0.125][(step * 3 + i) % 4])
                    .collect();
                let row_v: Vec<f32> = (0..kv_width)
                    .map(|i| [0.125_f32, -0.5, 0.25, -1.0][(step * 5 + i) % 4])
                    .collect();
                keys.append(&row_k);
                values.append(&row_v);
            }
            let mut scratch = super::AttentionScratch::default();
            let mut key = current_key.clone();
            let mut value = current_value.clone();
            evaluation.full_attention_state(
                &layer,
                &projected,
                &mut key,
                &mut value,
                &mut keys,
                &mut values,
                &mut scratch.query,
                &mut scratch.scores,
                &mut scratch.packed_probs,
                &mut scratch.frequencies,
                &mut scratch.attended,
            )?;
            Ok(scratch.attended)
        };
        let serial = run_once(1)?;
        #[cfg(feature = "parallel-rows")]
        let worker_counts = [1, 4, 6, 8, 12];
        #[cfg(not(feature = "parallel-rows"))]
        let worker_counts = [1];
        for workers in worker_counts {
            let actual = run_once(workers)?;
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                serial.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "heads={heads}, kv_heads={kv_heads}, workers={workers}",
            );
        }
    }
    // Also compare attend_group::<6>, attend_group::<3>, attend_group::<2> directly
    // against attention_six::attend on one full 6-head KV group.
    let mut geometry = projection_geometry(256);
    geometry.heads = 6;
    geometry.kv_heads = 1;
    geometry.rope = 64;
    let width = geometry.kv_heads * geometry.head;
    let mut keys = KvCache::new(width, 32)?;
    let mut values = KvCache::new(width, 32)?;
    for step in 0..17_usize {
        keys.reserve_append()?;
        values.reserve_append()?;
        let k: Vec<f32> = (0..width)
            .map(|i| [0.25_f32, -0.5, 0.5][(step + i) % 3])
            .collect();
        let v: Vec<f32> = (0..width)
            .map(|i| [-0.25_f32, 0.75, -0.5][(step + i) % 3])
            .collect();
        keys.append(&k);
        values.append(&v);
    }
    let queries: Vec<f32> = (0..geometry.heads * geometry.head)
        .map(|i| [-0.5_f32, 0.25, 0.125, -0.25][i % 4])
        .collect();
    let projected: Vec<f32> = (0..geometry.query_gate_width())
        .map(|i| [-1.0_f32, -0.25, 0.0, 0.5, 1.5][i % 5])
        .collect();
    let cur_k = vec![0.5_f32; width];
    let cur_v = vec![-0.25_f32; width];
    let scale = 1.0 / 16.0;
    let score_len = 18;
    let mut oracle = vec![0.0_f32; geometry.heads * geometry.head];
    let mut oracle_scores = vec![0.0_f32; 6 * score_len];
    super::attention_six::attend(
        &geometry,
        0,
        &queries,
        &projected,
        &keys,
        &values,
        &cur_k,
        &cur_v,
        &mut oracle,
        &mut oracle_scores,
        scale,
    )?;
    let mut out6 = vec![0.0_f32; 6 * geometry.head];
    let mut s6 = vec![0.0_f32; 6 * score_len];
    let mut p6 = vec![[0_u16; 6]; score_len];
    super::attention_six::attend_group::<6>(
        &geometry, 0, &queries, &projected, &keys, &values, &cur_k, &cur_v, &mut out6, &mut s6,
        &mut p6, scale,
    )?;
    assert_eq!(
        out6.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        oracle.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );
    for chunk in 0..2 {
        let mut out3 = vec![0.0_f32; 3 * geometry.head];
        let mut s3 = vec![0.0_f32; 3 * score_len];
        let mut p3 = vec![[0_u16; 3]; score_len];
        super::attention_six::attend_group::<3>(
            &geometry,
            chunk * 3,
            &queries,
            &projected,
            &keys,
            &values,
            &cur_k,
            &cur_v,
            &mut out3,
            &mut s3,
            &mut p3,
            scale,
        )?;
        let start = chunk * 3 * geometry.head;
        assert_eq!(
            out3.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            oracle[start..start + 3 * geometry.head]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );
    }
    for chunk in 0..3 {
        let mut out2 = vec![0.0_f32; 2 * geometry.head];
        let mut s2 = vec![0.0_f32; 2 * score_len];
        let mut p2 = vec![[0_u16; 2]; score_len];
        super::attention_six::attend_group::<2>(
            &geometry,
            chunk * 2,
            &queries,
            &projected,
            &keys,
            &values,
            &cur_k,
            &cur_v,
            &mut out2,
            &mut s2,
            &mut p2,
            scale,
        )?;
        let start = chunk * 2 * geometry.head;
        assert_eq!(
            out2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            oracle[start..start + 2 * geometry.head]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );
    }
    Ok(())
}

#[test]
fn validate_tensor_dimensions_checks_swift_payload_bounds() -> Result<()> {
    let valid = Tensor {
        name: "dim-check".to_owned(),
        dimensions: vec![128, 2],
        kind: 142,
        data: Arc::<[u8]>::from(vec![0_u8; 2 * 34]).into(),
    };
    crate::kernels::validate_tensor_dimensions(&valid)?;

    let bad_len = Tensor {
        data: Arc::<[u8]>::from(vec![0_u8; 2 * 34 - 1]).into(),
        ..valid
    };
    assert!(crate::kernels::validate_tensor_dimensions(&bad_len).is_err());

    let bad_cols = Tensor {
        name: "bad-cols".to_owned(),
        dimensions: vec![127, 2],
        kind: 142,
        data: Arc::<[u8]>::from(vec![0_u8; 68]).into(),
    };
    assert!(crate::kernels::validate_tensor_dimensions(&bad_cols).is_err());
    Ok(())
}

#[test]
fn decode_head_unit_balances_workers_across_x1_and_x2() {
    // Verified X1 (8 workers -> 3) and X2 (6 workers -> 2) Swift head_unit selection.
    assert_eq!(super::decode_head_unit(24, 6, 1, true), 6);
    assert_eq!(super::decode_head_unit(24, 6, 4, true), 6);
    assert_eq!(super::decode_head_unit(24, 6, 6, true), 2);
    assert_eq!(super::decode_head_unit(24, 6, 8, true), 3);
    assert_eq!(super::decode_head_unit(24, 6, 12, true), 2);
    assert_eq!(super::decode_head_unit(24, 6, 6, false), 1);
    assert_eq!(super::decode_head_unit(16, 4, 6, true), 1);
}

#[test]
fn paged_cache_copy_shares_only_sealed_payload_and_copies_exact_recurrent_bits() -> Result<()> {
    let bits = [0x8000, 0x0001, 0x03ff, 0x0400, 0x7bff, 0xfbff];
    let values = bits.map(half_to_float);
    let mut cache = KvCache::new(bits.len(), 3 * KV_PAGE_TOKENS)?;
    for _ in 0..=KV_PAGE_TOKENS {
        cache.reserve_append()?;
        cache.append(&values);
    }
    assert_eq!(cache.pages.len(), 1);
    assert_eq!(cache.tail, bits);
    let mut states = vec![
        LayerState::Full {
            keys: cache.copy()?,
            values: cache,
        },
        LayerState::Recurrent {
            convolution: vec![-0.0, f32::from_bits(1)],
            matrix: vec![f32::MIN_POSITIVE, f32::MAX],
        },
    ];
    let checkpoint = copy_state(&states)?;
    let expected = copy_state(&states)?;
    assert_state_bits_eq(&states, &checkpoint);
    if let (
        LayerState::Full { keys, values },
        LayerState::Full {
            keys: saved_keys,
            values: saved_values,
        },
    ) = (&mut states[0], &checkpoint[0])
    {
        assert!(Arc::ptr_eq(&keys.pages[0], &saved_keys.pages[0]));
        assert!(Arc::ptr_eq(&values.pages[0], &saved_values.pages[0]));
        assert_ne!(keys.tail.as_ptr(), saved_keys.tail.as_ptr());
        assert_ne!(values.tail.as_ptr(), saved_values.tail.as_ptr());
        // Each snapshot charges all shared payloads conservatively.
        assert_eq!(keys.bytes(), saved_keys.bytes());
        assert!(keys.bytes() >= (KV_PAGE_TOKENS + 1) * bits.len() * size_of::<u16>());
        keys.tail[0] = 0;
        values.tail[1] = 0;
        keys.clear();
    }
    if let LayerState::Recurrent {
        convolution,
        matrix,
    } = &mut states[1]
    {
        convolution[0] = 1.0;
        matrix[0] = 0.0;
    }
    assert_state_bits_eq(&expected, &checkpoint);
    Ok(())
}

fn restore_fixture() -> Result<Vec<LayerState>> {
    let mut cache = KvCache::new(2, 3 * KV_PAGE_TOKENS)?;
    for _ in 0..=KV_PAGE_TOKENS {
        cache.reserve_append()?;
        cache.append(&[-0.0, half_to_float(1)]);
    }
    Ok(vec![
        LayerState::Recurrent {
            convolution: vec![-0.0, f32::from_bits(1)],
            matrix: vec![f32::MIN_POSITIVE, f32::MAX],
        },
        LayerState::Full {
            keys: cache.copy()?,
            values: cache,
        },
    ])
}

#[test]
fn checkpoint_restore_reuses_recurrent_storage_and_preserves_independent_bits() -> Result<()> {
    let mut states = restore_fixture()?;
    let checkpoint = copy_state(&states)?;
    let expected = copy_state(&states)?;
    let mut storage = Vec::new();
    for state in &mut states {
        match state {
            LayerState::Recurrent {
                convolution,
                matrix,
            } => {
                storage.push((convolution.as_ptr(), convolution.capacity()));
                storage.push((matrix.as_ptr(), matrix.capacity()));
                convolution.fill(1.0);
                matrix.fill(2.0);
            }
            LayerState::Full { keys, values } => {
                keys.clear();
                values.clear();
            }
        }
    }
    restore_state(&mut states, &checkpoint, KvCache::copy)?;
    assert_state_bits_eq(&expected, &states);
    assert_state_bits_eq(&expected, &checkpoint);
    if let LayerState::Recurrent {
        convolution,
        matrix,
    } = &mut states[0]
    {
        assert_eq!(storage[0], (convolution.as_ptr(), convolution.capacity()));
        assert_eq!(storage[1], (matrix.as_ptr(), matrix.capacity()));
        convolution[0] = 3.0;
        matrix[0] = 4.0;
    }
    if let (
        LayerState::Full { keys, values },
        LayerState::Full {
            keys: saved_keys,
            values: saved_values,
        },
    ) = (&mut states[1], &checkpoint[1])
    {
        assert!(Arc::ptr_eq(&keys.pages[0], &saved_keys.pages[0]));
        assert!(Arc::ptr_eq(&values.pages[0], &saved_values.pages[0]));
        assert_ne!(keys.tail.as_ptr(), saved_keys.tail.as_ptr());
        assert_ne!(values.tail.as_ptr(), saved_values.tail.as_ptr());
        keys.tail[0] = 0;
        values.tail[0] = 0;
    }
    assert_state_bits_eq(&expected, &checkpoint);
    restore_state(&mut states, &checkpoint, KvCache::copy)?;
    assert_state_bits_eq(&expected, &states);
    Ok(())
}

#[test]
fn checkpoint_restore_staging_failure_leaves_all_live_payloads_unchanged() -> Result<()> {
    let mut states = restore_fixture()?;
    let mut checkpoint = copy_state(&states)?;
    if let LayerState::Recurrent {
        convolution,
        matrix,
    } = &mut checkpoint[0]
    {
        convolution.fill(1.0);
        matrix.fill(2.0);
    }
    let expected = copy_state(&states)?;
    let mut copies = 0;
    let result = restore_state(&mut states, &checkpoint, |cache| {
        copies += 1;
        if copies == 2 {
            return Err(std::io::Error::other("injected KV staging allocation failure").into());
        }
        cache.copy()
    });
    assert!(result.is_err());
    assert_eq!(copies, 2);
    assert_state_bits_eq(&expected, &states);

    // A malformed later layer likewise cannot partially restore the earlier
    // recurrent payload, even though that payload needs no allocation.
    checkpoint[1] = LayerState::Recurrent {
        convolution: vec![0.0],
        matrix: vec![0.0],
    };
    assert!(restore_state(&mut states, &checkpoint, KvCache::copy).is_err());
    assert_state_bits_eq(&expected, &states);
    assert!(restore_state(&mut states, &checkpoint[..1], KvCache::copy).is_err());
    assert_state_bits_eq(&expected, &states);

    // Complete KV staging before discovering a later recurrent size
    // mismatch; neither the earlier cache nor any recurrent bits change.
    states.swap(0, 1);
    let expected = copy_state(&states)?;
    let mut checkpoint = copy_state(&states)?;
    if let LayerState::Full { keys, values } = &mut checkpoint[0] {
        keys.tail[0] = 0x3c00;
        values.tail[0] = 0x3c00;
    }
    if let LayerState::Recurrent { convolution, .. } = &mut checkpoint[1] {
        convolution.push(0.0);
    }
    assert!(restore_state(&mut states, &checkpoint, KvCache::copy).is_err());
    assert_state_bits_eq(&expected, &states);
    Ok(())
}

#[test]
fn text_imrope_uses_zero_fourth_position_for_unbalanced_sections() -> Result<()> {
    let geometry = Geometry {
        embedding: 12,
        feed_forward: 12,
        heads: 1,
        kv_heads: 1,
        head: 12,
        rope: 12,
        rope_sections: [4, 1, 1, 0],
        rope_base: 10_000.0,
        epsilon: 0.000_001,
        ssm_head: 1,
        ssm_keys: 1,
        ssm_values: 1,
        convolution: 1,
    };
    let mut input = [0.0; 12];
    input[0] = 1.0;
    input[4] = 1.0;
    input[10] = 2.0;
    let mut frequencies = Vec::new();
    rope_frequencies(&geometry, 3, &mut frequencies)?;
    rope(&mut input, &geometry, &frequencies)?;
    // Sector four is outside the height section, so [p,p,p,0] selects 0.
    assert_eq!(input[4].to_bits(), 1.0_f32.to_bits());
    assert_eq!(input[10].to_bits(), 2.0_f32.to_bits());
    assert!((input[0] - 3.0_f32.cos()).abs() < 0.000_001);
    assert!((input[6] - 3.0_f32.sin()).abs() < 0.000_001);
    Ok(())
}

#[test]
fn imrope_routes_temporal_height_width_sectors_and_matches_text_bits() -> Result<()> {
    let geometry = Geometry {
        embedding: 12,
        feed_forward: 12,
        heads: 1,
        kv_heads: 1,
        head: 12,
        rope: 12,
        rope_sections: [2, 1, 1, 0],
        rope_base: 10_000.0,
        epsilon: 0.000_001,
        ssm_head: 1,
        ssm_keys: 1,
        ssm_values: 1,
        convolution: 1,
    };
    let mut text_freqs = Vec::new();
    let mut mrope_text_freqs = Vec::new();
    for pos in [0, 3, 17] {
        rope_frequencies(&geometry, pos, &mut text_freqs)?;
        rope_frequencies_mrope(&geometry, [pos, pos, pos, 0], &mut mrope_text_freqs)?;
        assert_eq!(text_freqs.len(), mrope_text_freqs.len());
        for ((lc, ls), (rc, rs)) in text_freqs.iter().zip(&mrope_text_freqs) {
            assert_eq!(lc.to_bits(), rc.to_bits());
            assert_eq!(ls.to_bits(), rs.to_bits());
        }
    }

    let mut freqs = Vec::new();
    rope_frequencies_mrope(&geometry, [3, 7, 11, 0], &mut freqs)?;
    let scale = 10_000.0_f32.powf(-2.0 / 12.0);
    // Pair 0 (sector t, < 3 * 2): 3.0
    // Pair 1 (sector h, < 3 * 1): 7.0 * scale
    // Pair 2 (sector w, < 3 * 1): 11.0 * scale^2
    // Pair 3 (sector t, < 3 * 2): 3.0 * scale^3
    // Pair 4 (sector h, >= 3 * 1): fallback 0.0
    // Pair 5 (sector w, >= 3 * 1): fallback 0.0
    let expected_angles = [
        3.0_f32,
        7.0_f32 * scale,
        11.0_f32 * scale * scale,
        3.0_f32 * scale * scale * scale,
        0.0_f32,
        0.0_f32,
    ];
    assert_eq!(freqs.len(), expected_angles.len());
    for (&(cos_v, sin_v), expected_angle) in freqs.iter().zip(expected_angles) {
        assert!((cos_v - expected_angle.cos()).abs() < 1e-6);
        assert!((sin_v - expected_angle.sin()).abs() < 1e-6);
    }
    Ok(())
}

#[derive(serde::Deserialize)]
struct RopeCapture {
    runtime_commit: String,
    ggml_cpu_sha256: String,
    head: usize,
    rotary_dimensions: usize,
    sections: [usize; 4],
    freq_base_bits: u32,
    input_bits: Vec<u32>,
    cases: Vec<RopeCase>,
}

#[derive(serde::Deserialize)]
struct RopeCase {
    position: usize,
    native_bits: Vec<u32>,
}

#[derive(serde::Deserialize)]
struct RopeCoefficients {
    runtime_commit: String,
    runtime_dll_sha256: BTreeMap<String, String>,
    cases: Vec<RopeCoefficientCase>,
}

#[derive(serde::Deserialize)]
struct RopeCoefficientCase {
    position: usize,
    cosine_bits: Vec<u32>,
    sine_bits: Vec<u32>,
}

fn pinned_rope_captures() -> Result<(RopeCapture, RopeCoefficients)> {
    let capture: RopeCapture = serde_json::from_str(include_str!(
        "../../tests/fixtures/swift-attention-rope.json"
    ))?;
    let coefficients = include_str!("../../tests/fixtures/swift-rope-basis.json");
    // Git may check text fixtures out with CRLF. Pin the captured contents
    // with LF normalization while preserving every numeric oracle word.
    let normalized = coefficients.replace("\r\n", "\n");
    let hash = const_hex::encode(bonsai_native_hash::hash_bytes(normalized.as_bytes())?);
    assert_eq!(
        hash,
        "e58b3c96b6ce704361d7a397775817959793e2a6cbaa78598e8a07075548ae93"
    );
    let coefficients: RopeCoefficients = serde_json::from_str(coefficients)?;
    assert_eq!(
        capture.runtime_commit,
        "73bfe6cc485554822f80c473a3c0c4f25e80f41b"
    );
    assert_eq!(
        capture.ggml_cpu_sha256,
        "701b354a38b25e5c6dc57a1559f71cd26b2d0f8d69c1576a0e77a59a4273d2ab"
    );
    assert_eq!(coefficients.runtime_commit, capture.runtime_commit);
    assert_eq!(
        coefficients.runtime_dll_sha256.get("ggml-cpu.dll"),
        Some(&capture.ggml_cpu_sha256)
    );
    assert_eq!(capture.cases.len(), coefficients.cases.len());
    Ok((capture, coefficients))
}

fn captured_rope_geometry(capture: &RopeCapture) -> Geometry {
    let mut geometry = projection_geometry(capture.head);
    geometry.rope = capture.rotary_dimensions;
    geometry.rope_sections = capture.sections;
    geometry.rope_base = f32::from_bits(capture.freq_base_bits);
    geometry
}

#[test]
fn pinned_attention_out_of_place_rope_matches_native_and_keeps_source_path() -> Result<()> {
    let (capture, coefficients) = pinned_rope_captures()?;
    let geometry = captured_rope_geometry(&capture);
    let input = capture
        .input_bits
        .iter()
        .copied()
        .map(f32::from_bits)
        .collect::<Vec<_>>();
    for (case, coefficient) in capture.cases.iter().zip(&coefficients.cases) {
        assert_eq!(case.position, coefficient.position);
        assert_eq!(coefficient.cosine_bits.len(), geometry.rope / 2);
        assert_eq!(coefficient.sine_bits.len(), geometry.rope / 2);
        // These are fresh native basis-vector outputs, independent of the
        // host's powf/sin/cos implementations. The full native output oracle
        // remains bit-exact on every host that checks the FMA arithmetic.
        let frequencies = coefficient
            .cosine_bits
            .iter()
            .zip(&coefficient.sine_bits)
            .map(|(&cosine, &sine)| (f32::from_bits(cosine), f32::from_bits(sine)))
            .collect::<Vec<_>>();
        let mut pinned = input.clone();
        crate::kernels::pinned_attention::rope(
            &mut pinned,
            geometry.head,
            geometry.rope,
            &frequencies,
        )?;
        assert_eq!(
            pinned.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            case.native_bits,
            "position {}",
            case.position
        );
        let mut source = input.clone();
        Arithmetic::Source.attention_rope(&mut source, &geometry, &frequencies)?;
        let mut baseline = input.clone();
        rope(&mut baseline, &geometry, &frequencies)?;
        assert!(
            source
                .iter()
                .zip(&baseline)
                .all(|(source, baseline)| source.to_bits() == baseline.to_bits())
        );
        assert_ne!(
            source.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            case.native_bits
        );
    }
    Ok(())
}

#[test]
#[cfg(all(target_arch = "aarch64", target_os = "windows", target_env = "msvc"))]
fn pinned_attention_rope_target_frequencies_and_full_rotation_match_native() -> Result<()> {
    let (capture, coefficients) = pinned_rope_captures()?;
    let geometry = captured_rope_geometry(&capture);
    let input = capture
        .input_bits
        .iter()
        .copied()
        .map(f32::from_bits)
        .collect::<Vec<_>>();
    for (case, coefficient) in capture.cases.iter().zip(&coefficients.cases) {
        assert_eq!(case.position, coefficient.position);
        let mut frequencies = Vec::new();
        rope_frequencies(&geometry, case.position, &mut frequencies)?;
        assert_eq!(
            frequencies
                .iter()
                .map(|&(cosine, _)| cosine.to_bits())
                .collect::<Vec<_>>(),
            coefficient.cosine_bits,
            "native target cosine coefficients at position {}",
            case.position
        );
        assert_eq!(
            frequencies
                .iter()
                .map(|&(_, sine)| sine.to_bits())
                .collect::<Vec<_>>(),
            coefficient.sine_bits,
            "native target sine coefficients at position {}",
            case.position
        );
        let mut pinned = input.clone();
        crate::kernels::pinned_attention::rope(
            &mut pinned,
            geometry.head,
            geometry.rope,
            &frequencies,
        )?;
        assert_eq!(
            pinned.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            case.native_bits,
            "native target full rotation at position {}",
            case.position
        );
    }
    Ok(())
}

fn pinned_rope_inplace_capture() -> Result<Cursor<&'static [u8]>> {
    let bytes = include_bytes!("../../tests/fixtures/swift-rope-inplace.bin");
    let provenance: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/fixtures/swift-rope-inplace.json"))?;
    let hash = const_hex::encode(bonsai_native_hash::hash_bytes(bytes)?);
    assert_eq!(Some(hash.as_str()), provenance["fixture_sha256"].as_str());
    assert_eq!(
        hash,
        "efda5a7620adad6ac1735357bb20d6ea8663092164d9a3d221afa2822226fbc1"
    );
    assert_eq!(
        provenance["runtime_commit"].as_str(),
        Some("73bfe6cc485554822f80c473a3c0c4f25e80f41b")
    );
    assert_eq!(
        provenance["runtime_dll_sha256"]["ggml-cpu.dll"].as_str(),
        Some("701b354a38b25e5c6dc57a1559f71cd26b2d0f8d69c1576a0e77a59a4273d2ab")
    );
    let mut input = Cursor::new(bytes.as_slice());
    let mut magic = [0; 8];
    input.read_exact(&mut magic)?;
    assert_eq!(&magic, b"SWROPIP1");
    assert_eq!(read_gdn_word(&mut input)?, 3);
    Ok(input)
}

#[test]
fn pinned_attention_inplace_rope_matches_native_and_fp16_boundary() -> Result<()> {
    let (capture, coefficients) = pinned_rope_captures()?;
    let geometry = captured_rope_geometry(&capture);
    let original = capture
        .input_bits
        .iter()
        .copied()
        .map(f32::from_bits)
        .collect::<Vec<_>>();
    let mut input = pinned_rope_inplace_capture()?;
    for coefficient in &coefficients.cases {
        assert_eq!(
            usize::try_from(read_gdn_word(&mut input)?)?,
            coefficient.position
        );
        let native = read_gdn_vector(&mut input, 64)?;
        let frequencies = coefficient
            .cosine_bits
            .iter()
            .zip(&coefficient.sine_bits)
            .map(|(&cosine, &sine)| (f32::from_bits(cosine), f32::from_bits(sine)))
            .collect::<Vec<_>>();
        let mut actual = original.clone();
        Arithmetic::PinnedSwift.attention_rope(&mut actual, &geometry, &frequencies)?;
        let mut expected = original.clone();
        expected[..64].copy_from_slice(&native);
        assert_eq!(
            actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            expected.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            "in-place position {}",
            coefficient.position
        );
    }
    assert_eq!(read_gdn_word(&mut input)?, 42);
    let pair = usize::try_from(read_gdn_word(&mut input)?)?;
    assert_eq!(pair, 19);
    let first = f32::from_bits(read_gdn_word(&mut input)?);
    let second = f32::from_bits(read_gdn_word(&mut input)?);
    let cosine = f32::from_bits(read_gdn_word(&mut input)?);
    let sine = f32::from_bits(read_gdn_word(&mut input)?);
    let native = [read_gdn_word(&mut input)?, read_gdn_word(&mut input)?];
    let separate = [read_gdn_word(&mut input)?, read_gdn_word(&mut input)?];
    let native_half = read_gdn_word(&mut input)?;
    let mut frequencies = vec![(1.0, 0.0); 32];
    frequencies[pair] = (cosine, sine);
    let mut actual = vec![0.0; 256];
    actual[pair] = first;
    actual[pair + 32] = second;
    let mut out_of_place = actual.clone();
    Arithmetic::PinnedSwift.attention_rope(&mut actual, &geometry, &frequencies)?;
    crate::kernels::pinned_attention::rope(&mut out_of_place, 256, 64, &frequencies)?;
    assert_eq!(
        [actual[pair].to_bits(), actual[pair + 32].to_bits()],
        native
    );
    assert_eq!(
        [
            out_of_place[pair].to_bits(),
            out_of_place[pair + 32].to_bits()
        ],
        separate
    );
    assert_eq!(
        u32::from(half_bits(actual[pair])) | (u32::from(half_bits(actual[pair + 32])) << 16),
        native_half
    );
    assert_ne!(half_bits(actual[pair]), half_bits(out_of_place[pair]));
    assert_eq!(input.position(), u64::try_from(input.get_ref().len())?);
    Ok(())
}

#[test]
fn attention_value_tiles_preserve_strided_oracle_bits_across_cache_pages() -> Result<()> {
    let width = 71;
    let tile_width = crate::kernels::pinned_attention::VALUE_TILE;
    let cases = [0_u16, 0x8000, 1, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0xfbff];
    for history in [
        0, 1, 14, 15, 16, 17, 63, 64, 65, 127, 128, 129, 254, 255, 256, 257, 8191,
    ] {
        let mut cache = KvCache::new(width, history + 1)?;
        for position in 0..history {
            let values: Vec<f32> = (0..width)
                .map(|dimension| half_to_float(cases[(position + dimension) % cases.len()]))
                .collect();
            cache.reserve_append()?;
            cache.append(&values);
        }
        let current: Vec<f32> = (0..width)
            .map(|dimension| half_to_float(cases[(history + dimension) % cases.len()]))
            .collect();
        for weights in [[0.5_f32, -0.25, 0.125, 0.0, -0.0], [-0.0; 5]] {
            let probabilities: Vec<f32> = (0..=history)
                .map(|position| weights[position % weights.len()])
                .collect();
            for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
                let mut actual = vec![f32::NAN; width];
                for (tile, output) in actual.chunks_mut(tile_width).enumerate() {
                    let offset = tile * tile_width;
                    arithmetic.attention_value_tile(
                        &cache,
                        &current[offset..offset + output.len()],
                        offset,
                        &probabilities,
                        output,
                    )?;
                }
                for (dimension, actual) in actual.into_iter().enumerate() {
                    let expected = arithmetic.attention_values(
                        &cache,
                        current[dimension],
                        dimension,
                        &probabilities,
                    )?;
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "history {history}, channel {dimension}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn paged_cache_iteration_keeps_flat_f16_dot_and_weighted_sum_order() -> Result<()> {
    let mut cache = KvCache::new(3, 3 * KV_PAGE_TOKENS)?;
    let mut flat = Vec::new();
    for position in 0..=2 * KV_PAGE_TOKENS {
        let values = match position % 3 {
            0 => [65_504.0, -0.0, 1.0],
            1 => [0.000_061_035_156, 0.5, -65_504.0],
            _ => [-65_504.0, -0.25, 0.000_061_035_156],
        };
        cache.reserve_append()?;
        cache.append(&values);
        flat.extend(values.map(half_bits));
    }
    let query = [1.000_000_1, -0.5, 0.25];
    assert!(
        cache
            .tokens()
            .map(|token| dot_f16(&query, token).to_bits())
            .eq(flat
                .as_chunks::<3>()
                .0
                .iter()
                .map(|token| dot_f16(&query, token).to_bits()))
    );
    for dimension in 0..3 {
        let weighted = |token: &[u16], index: usize| {
            let probability = [0.5, -0.25, 0.125][index % 3];
            f64::from(probability * half_to_float(token[dimension]))
        };
        let paged = cache
            .tokens()
            .enumerate()
            .map(|(index, token)| weighted(token, index))
            .sum::<f64>();
        let contiguous = flat
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .map(|(index, token)| weighted(token, index))
            .sum::<f64>();
        assert_eq!(paged.to_bits(), contiguous.to_bits());
    }
    Ok(())
}

#[test]
fn paged_cache_growth_seals_without_payload_copy_and_remains_context_bounded() -> Result<()> {
    let width = 3;
    let context = 2 * KV_PAGE_TOKENS + 5;
    let mut cache = KvCache::new(width, context)?;
    for position in 0..context {
        cache.reserve_append()?;
        let prepared_pointer = cache.tail.as_ptr();
        cache.append(&[1.0; 3]);
        assert_eq!(cache.len, (position + 1) * width);
        assert_eq!(cache.tokens().count(), position + 1);
        assert!(cache.tokens().all(|token| token == [0x3c00; 3]));
        assert!(cache.tail.capacity() <= width * KV_PAGE_TOKENS);
        let allocated = cache
            .pages
            .iter()
            .map(|page| page.capacity())
            .sum::<usize>()
            + cache.tail.capacity();
        assert!(allocated <= width * context);
        if cache.tail.is_empty() {
            let sealed = cache
                .pages
                .last()
                .ok_or_else(|| crate::invalid("missing sealed page"))?;
            assert_eq!(sealed.as_ptr(), prepared_pointer);
        }
    }
    let saved = cache.copy()?;
    assert!(cache.reserve_append().is_err());
    assert!(cache.tokens().eq(saved.tokens()));
    assert_eq!(cache.pages.len(), 3);
    assert_eq!(cache.pages[2].len(), 5 * width);
    assert_eq!(cache.tail, Vec::<u16>::new());
    cache.clear();
    cache.reserve_append()?;
    cache.append(&[-1.0; 3]);
    assert_eq!(cache.tokens().collect::<Vec<_>>(), vec![&[0xbc00; 3][..]]);
    assert!(saved.tokens().all(|token| token == [0x3c00; 3]));
    assert!(KvCache::new(usize::MAX, 2).is_err());
    assert!(KvCache::new(1, MAX_STATE_BYTES).is_err());
    assert!(KvCache::new(0, 1).is_err());

    assert_eq!(super::kv_request_reserve_tokens(512, 128, 2048), 640);
    assert_eq!(super::kv_request_reserve_tokens(2000, 500, 2048), 2048);
    assert_eq!(super::kv_request_reserve_tokens(usize::MAX, 16, 4096), 4096);
    let mut reserved_cache = KvCache::new(width, context)?;
    reserved_cache.reserve_request_pages(context + 32, 64);
    assert!(reserved_cache.tail.capacity() <= width * KV_PAGE_TOKENS);
    assert!(reserved_cache.pages.capacity() >= 3);
    let restore_empty = reserved_cache.copy()?;
    reserved_cache.validate_restore(&restore_empty, None)?;
    Ok(())
}

#[test]
fn restore_state_rejects_malformed_partition_width_and_mismatched_key_value_lengths() -> Result<()>
{
    let mut live = restore_fixture()?;
    let baseline = copy_state(&live)?;

    if let LayerState::Recurrent {
        convolution,
        matrix,
    } = &mut live[0]
    {
        convolution.fill(9.0);
        matrix.fill(-7.0);
    }
    if let LayerState::Full { keys, values } = &mut live[1] {
        keys.clear();
        values.clear();
    }
    let mutated = copy_state(&live)?;

    assert!(super::restore_state_in_place(&mut live, &baseline, KV_PAGE_TOKENS + 2).is_err());
    assert_state_bits_eq(&mutated, &live);

    let mut malformed_tail = copy_state(&baseline)?;
    if let LayerState::Full { keys, .. } = &mut malformed_tail[1] {
        keys.tail.pop();
    }
    assert!(restore_state(&mut live, &malformed_tail, KvCache::copy).is_err());
    assert!(super::restore_state_in_place(&mut live, &malformed_tail, KV_PAGE_TOKENS + 1).is_err());
    assert_state_bits_eq(&mutated, &live);

    let mut mismatched_kv = copy_state(&baseline)?;
    if let LayerState::Full { values, .. } = &mut mismatched_kv[1] {
        values.clear();
    }
    assert!(restore_state(&mut live, &mismatched_kv, KvCache::copy).is_err());
    assert!(super::restore_state_in_place(&mut live, &mismatched_kv, KV_PAGE_TOKENS + 1).is_err());
    assert_state_bits_eq(&mutated, &live);

    let mut wrong_width = copy_state(&baseline)?;
    if let LayerState::Full { keys, .. } = &mut wrong_width[1] {
        keys.width += 1;
    }
    assert!(restore_state(&mut live, &wrong_width, KvCache::copy).is_err());
    assert!(super::restore_state_in_place(&mut live, &wrong_width, KV_PAGE_TOKENS + 1).is_err());
    assert_state_bits_eq(&mutated, &live);

    let full_context = KV_PAGE_TOKENS + 5;
    let mut full_cache = KvCache::new(2, full_context)?;
    for step in 0..full_context {
        let value = f32::from(u8::try_from(step % 16)?);
        full_cache.reserve_append()?;
        full_cache.append(&[value, -value]);
    }
    let mut full_states = vec![LayerState::Full {
        keys: full_cache.copy()?,
        values: full_cache.copy()?,
    }];
    let mut live_full = vec![LayerState::Full {
        keys: KvCache::new(2, full_context)?,
        values: KvCache::new(2, full_context)?,
    }];
    super::restore_state_in_place(&mut live_full, &full_states, full_context)?;
    assert_state_bits_eq(&full_states, &live_full);

    if let LayerState::Full { keys, .. } = &mut full_states[0] {
        keys.tail.push(0);
    }
    assert!(super::restore_state_in_place(&mut live_full, &full_states, full_context).is_err());
    Ok(())
}

#[test]
fn kv_cache_copy_into_and_restore_in_place_reuse_capacities() -> Result<()> {
    let mut source = KvCache::new(2, 3 * KV_PAGE_TOKENS)?;
    for step in 0..(KV_PAGE_TOKENS + 3) {
        let value = f32::from(u8::try_from(step % 64)?);
        source.reserve_append()?;
        source.append(&[value, value + 0.5]);
    }
    let mut recycled = source.copy()?;
    for step in 0..5 {
        let value = f32::from(u8::try_from(step + 10)?);
        source.reserve_append()?;
        source.append(&[value, -value]);
    }
    let prev_tail_cap = recycled.tail.capacity();
    source.copy_into(&mut recycled)?;
    assert_eq!(recycled.len, source.len);
    assert!(recycled.tail.capacity() >= prev_tail_cap);
    assert!(Arc::ptr_eq(&source.pages[0], &recycled.pages[0]));
    assert!(
        source
            .tokens()
            .map(<[u16]>::to_vec)
            .eq(recycled.tokens().map(<[u16]>::to_vec))
    );

    let mut live = KvCache::new(2, 3 * KV_PAGE_TOKENS)?;
    live.reserve_append()?;
    live.append(&[-1.0, -2.0]);
    live.restore_in_place(&recycled)?;
    assert!(Arc::ptr_eq(&live.pages[0], &recycled.pages[0]));
    assert!(
        live.tokens()
            .map(<[u16]>::to_vec)
            .eq(source.tokens().map(<[u16]>::to_vec))
    );

    let live_states = restore_fixture()?;
    let mut scratch_states = copy_state(&live_states)?;
    let (conv_ptr, conv_cap, mat_ptr, mat_cap) = match &scratch_states[0] {
        LayerState::Recurrent {
            convolution,
            matrix,
        } => (
            convolution.as_ptr(),
            convolution.capacity(),
            matrix.as_ptr(),
            matrix.capacity(),
        ),
        LayerState::Full { .. } => return Err(crate::invalid("expected recurrent test state")),
    };
    if let LayerState::Recurrent {
        convolution,
        matrix,
    } = &mut scratch_states[0]
    {
        convolution.fill(-4.0);
        matrix.fill(5.0);
    }
    super::copy_state_into(&live_states, &mut scratch_states)?;
    assert_state_bits_eq(&live_states, &scratch_states);
    if let LayerState::Recurrent {
        convolution,
        matrix,
    } = &scratch_states[0]
    {
        assert_eq!(convolution.as_ptr(), conv_ptr);
        assert_eq!(convolution.capacity(), conv_cap);
        assert_eq!(matrix.as_ptr(), mat_ptr);
        assert_eq!(matrix.capacity(), mat_cap);
    }
    Ok(())
}

mod state_consistency_and_gate_tests {
    use std::cell::Cell;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use bonsai_gguf::MetadataValue;

    use super::super::{
        KV_PAGE_TOKENS, KvCache, KvCachePolicy, LayerState, Qwen35, recurrent_decay,
    };
    use crate::kv_quant::HEAD_DIM;
    use crate::model::{Model, Tensor};
    use crate::{Decoder, Result, invalid};

    fn weight(name: &str, dimensions: &[usize], values: &[f32]) -> Tensor {
        Tensor {
            name: name.to_owned(),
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

    fn recurrent_metadata() -> BTreeMap<String, MetadataValue> {
        BTreeMap::from([
            (
                "general.architecture".to_owned(),
                MetadataValue::from("qwen35"),
            ),
            ("qwen35.block_count".to_owned(), MetadataValue::from(1_u32)),
            (
                "qwen35.context_length".to_owned(),
                MetadataValue::from(16_u32),
            ),
            (
                "qwen35.embedding_length".to_owned(),
                MetadataValue::from(2_u32),
            ),
            (
                "qwen35.feed_forward_length".to_owned(),
                MetadataValue::from(2_u32),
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
                MetadataValue::from(2_u32),
            ),
            (
                "qwen35.attention.value_length".to_owned(),
                MetadataValue::from(2_u32),
            ),
            (
                "qwen35.attention.layer_norm_rms_epsilon".to_owned(),
                MetadataValue::from(1e-6_f32),
            ),
            (
                "qwen35.rope.dimension_count".to_owned(),
                MetadataValue::from(2_u32),
            ),
            (
                "qwen35.rope.dimension_sections".to_owned(),
                MetadataValue::from(vec![1_u32, 0, 0, 0]),
            ),
            (
                "qwen35.rope.freq_base".to_owned(),
                MetadataValue::from(10_000.0_f32),
            ),
            (
                "qwen35.ssm.state_size".to_owned(),
                MetadataValue::from(2_u32),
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
                MetadataValue::from(2_u32),
            ),
            (
                "qwen35.ssm.conv_kernel".to_owned(),
                MetadataValue::from(2_u32),
            ),
            (
                "qwen35.full_attention_interval".to_owned(),
                MetadataValue::from(1_u32),
            ),
            (
                "qwen35.attention.recurrent_layers".to_owned(),
                MetadataValue::from(vec![true]),
            ),
        ])
    }

    fn recurrent_fixture(ssm_a: f32) -> Model {
        let metadata = recurrent_metadata();
        let mut tensors = BTreeMap::new();
        let mut insert = |name: &str, dimensions: &[usize], values: &[f32]| {
            tensors.insert(name.to_owned(), weight(name, dimensions, values));
        };
        insert("token_embd.weight", &[2, 2], &[0.75, -0.5, -0.25, 1.0]);
        insert("output.weight", &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        insert("output_norm.weight", &[2], &[1.0, 1.0]);
        insert("blk.0.attn_norm.weight", &[2], &[1.0, 1.0]);
        insert("blk.0.post_attention_norm.weight", &[2], &[1.0, 1.0]);
        insert("blk.0.ffn_up.weight", &[2, 2], &[0.5, -0.25, 0.25, 0.5]);
        insert("blk.0.ffn_gate.weight", &[2, 2], &[0.25, 0.5, -0.5, 0.25]);
        insert("blk.0.ffn_down.weight", &[2, 2], &[0.5, 0.0, 0.0, 0.5]);
        insert(
            "blk.0.attn_qkv.weight",
            &[2, 6],
            &[
                0.5, -0.25, 0.25, 0.75, -0.5, 0.25, -0.25, 0.5, 0.75, -0.5, 0.25, 0.5,
            ],
        );
        insert("blk.0.attn_gate.weight", &[2, 2], &[1.0, 0.25, -0.25, 1.0]);
        insert(
            "blk.0.ssm_conv1d.weight",
            &[2, 6],
            &[
                0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0,
            ],
        );
        insert("blk.0.ssm_dt.bias", &[1], &[0.25]);
        insert("blk.0.ssm_a", &[1], &[ssm_a]);
        insert("blk.0.ssm_beta.weight", &[2, 1], &[0.5, -0.25]);
        insert("blk.0.ssm_alpha.weight", &[2, 1], &[-0.25, 0.5]);
        insert("blk.0.ssm_norm.weight", &[2], &[1.0, 1.0]);
        insert("blk.0.ssm_out.weight", &[2, 2], &[1.0, -0.25, 0.25, 1.0]);
        Model {
            metadata,
            tensors,
            identity: "graph-state-consistency-fixture".to_owned(),
        }
    }

    fn assert_recurrent_states_bit_eq(left: &[LayerState], right: &[LayerState]) -> Result<()> {
        assert_eq!(left.len(), right.len());
        for (l, r) in left.iter().zip(right) {
            let (
                LayerState::Recurrent {
                    convolution: lc,
                    matrix: lm,
                },
                LayerState::Recurrent {
                    convolution: rc,
                    matrix: rm,
                },
            ) = (l, r)
            else {
                return Err(invalid("expected recurrent state"));
            };
            assert_eq!(lc.len(), rc.len());
            assert_eq!(lm.len(), rm.len());
            assert!(lc.iter().zip(rc).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(lm.iter().zip(rm).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        Ok(())
    }

    #[test]
    fn rejects_positive_ssm_a_and_guards_gate_overflow() -> Result<()> {
        assert!(Qwen35::new(recurrent_fixture(0.5), 8).is_err());
        assert!(Qwen35::new(recurrent_fixture(1e-6), 8).is_err());
        assert!(Qwen35::new(recurrent_fixture(-1.0), 8).is_ok());
        assert!(Qwen35::new(recurrent_fixture(0.0), 8).is_ok());

        assert!(recurrent_decay(0.0, 0.0, 0.1).is_err());
        assert!(recurrent_decay(f32::NAN, 0.0, -1.0).is_err());

        let zero_decay = recurrent_decay(90.0, 10.0, 0.0)?;
        assert_eq!(zero_decay.to_bits(), 1.0_f32.to_bits());
        let zero_decay_inf = recurrent_decay(f32::MAX, f32::MAX, 0.0)?;
        assert_eq!(zero_decay_inf.to_bits(), 1.0_f32.to_bits());

        let large_linear = recurrent_decay(88.0, 4.0, -0.5)?;
        assert!(large_linear.is_finite() && (0.0..=1.0).contains(&large_linear));
        let overflow_linear = recurrent_decay(f32::MAX, f32::MAX, -1.0)?;
        assert_eq!(overflow_linear.to_bits(), 0.0_f32.to_bits());
        Ok(())
    }

    #[test]
    fn failed_tile_marks_decoder_inconsistent_until_restore() -> Result<()> {
        let base = Qwen35::new(recurrent_fixture(-0.5), 8)?;
        let scratch = base.tiled_prefill_scratch_bytes(8)?;
        let mut decoder = base.with_tiled_prefill(8, scratch)?;
        let clean_base = Qwen35::new(recurrent_fixture(-0.5), 8)?;
        let clean_scratch = clean_base.tiled_prefill_scratch_bytes(8)?;
        let mut clean = clean_base.with_tiled_prefill(8, clean_scratch)?;

        // 1. Fail mid-tile on the very first tile (`position == 0`).
        let checks = Cell::new(0_usize);
        let fail_mid_tile = || {
            let count = checks.get() + 1;
            checks.set(count);
            if count >= 6 {
                return Err(invalid("injected mid-tile failure"));
            }
            Ok(())
        };
        assert!(decoder.ingest_block(&[0, 1], &fail_mid_tile).is_err());
        assert!(!decoder.state_consistent);
        assert_eq!(decoder.position, 0);
        assert!(decoder.evaluate(0).is_err());
        assert!(decoder.ingest_block(&[0], &|| Ok(())).is_err());
        assert!(decoder.checkpoint().is_err());
        let mut recycled = clean.checkpoint()?;
        assert!(decoder.checkpoint_into(&mut recycled).is_err());

        // Explicit reset must clear layer state even though position remained 0.
        decoder.reset()?;
        assert!(decoder.state_consistent);
        assert_eq!(decoder.position, 0);
        assert_eq!(decoder.evaluate(0)?, clean.evaluate(0)?);

        // 2. Fail mid-tile after committed token `[0]`, then restore checkpoint.
        let saved = decoder.checkpoint()?;
        checks.set(0);
        assert!(decoder.ingest_block(&[0, 1], &fail_mid_tile).is_err());
        assert!(!decoder.state_consistent);
        assert_eq!(decoder.position, 1);
        assert!(decoder.evaluate(1).is_err());
        assert!(decoder.checkpoint().is_err());

        decoder.restore(&saved)?;
        assert!(decoder.state_consistent);
        assert_eq!(decoder.position, 1);
        assert_eq!(decoder.evaluate(1)?, clean.evaluate(1)?);
        Ok(())
    }

    #[test]
    fn recurrent_state_only_and_narrow_final_match_full_state_and_skip_gate() -> Result<()> {
        let mut full = Qwen35::new(recurrent_fixture(-0.5), 8)?;
        let mut state_only = Qwen35::new(recurrent_fixture(-0.5), 8)?;
        state_only.narrow_last_layer = true;
        // Poison stale `scratch.gate`; state-only mode must neither read nor rely on it.
        state_only.workspace.attention_scratch.gate = vec![f32::NAN; 2];

        for token in [0_u32, 1_u32] {
            let _ = full.evaluate(token)?;
            state_only.ingest(token)?;
        }
        assert_recurrent_states_bit_eq(&full.state, &state_only.state)?;

        let tiled_base = Qwen35::new(recurrent_fixture(-0.5), 8)?;
        let scratch = tiled_base.tiled_prefill_scratch_bytes(8)?;
        let mut tiled_narrow = tiled_base.with_tiled_prefill(8, scratch)?;
        tiled_narrow.narrow_last_layer = true;
        if let Some(tile) = tiled_narrow.tiled_prefill.as_mut() {
            tile.poison_gate_and_attended(2);
        }
        tiled_narrow.ingest_block(&[0, 1], &|| Ok(()))?;
        assert_recurrent_states_bit_eq(&full.state, &tiled_narrow.state)?;
        Ok(())
    }

    #[test]
    fn kv_cache_truncate_to_restores_exact_page_and_tail_boundaries() -> Result<()> {
        let width = HEAD_DIM;
        let context = KV_PAGE_TOKENS * 2 + 5;
        let mut f16_cache = KvCache::new(width, context)?;
        let mut packed_cache =
            KvCache::with_policy(width, context, KvCachePolicy::Rotated4, true, true)?;
        let total_tokens = KV_PAGE_TOKENS + 3;
        let mut expected_rows = Vec::new();
        for step in 0..total_tokens {
            let row: Vec<f32> = (0..width)
                .map(|idx| {
                    #[expect(
                        clippy::as_conversions,
                        clippy::cast_precision_loss,
                        reason = "Bounded test fixture indices convert cleanly to f32."
                    )]
                    let value = ((step * 17 + idx) as f32) * 0.01;
                    value
                })
                .collect();
            f16_cache.prepare_append(&row)?;
            f16_cache.append(&row);
            let encoded = f16_cache
                .tokens()
                .last()
                .ok_or_else(|| invalid("missing appended KV row"))?
                .to_vec();
            expected_rows.push(encoded);
            packed_cache.prepare_append(&row)?;
            packed_cache.append(&row);
        }

        // Out-of-bounds truncation rejects without mutating cached length.
        assert!(f16_cache.truncate_to(total_tokens + 1).is_err());
        assert!(packed_cache.truncate_to(total_tokens + 1).is_err());
        assert_eq!(f16_cache.len / width, total_tokens);
        assert_eq!(packed_cache.len / width, total_tokens);

        // Truncating across the page boundary (67 -> 64 -> 63 -> 0) restores valid partitions.
        for target in [KV_PAGE_TOKENS, KV_PAGE_TOKENS - 1, 0] {
            f16_cache.truncate_to(target)?;
            packed_cache.truncate_to(target)?;
            assert_eq!(f16_cache.len / width, target);
            assert_eq!(packed_cache.len / width, target);
            assert_eq!(f16_cache.tokens().count(), target);
            for (actual, expected) in f16_cache.tokens().zip(&expected_rows[..target]) {
                assert_eq!(actual, expected.as_slice());
            }
            assert!(f16_cache.validate_restore(&f16_cache, Some(target)).is_ok());
            assert!(
                packed_cache
                    .validate_restore(&packed_cache, Some(target))
                    .is_ok()
            );
        }
        Ok(())
    }

    fn full_attention_fixture() -> Model {
        let mut metadata = recurrent_metadata();
        metadata.insert(
            "qwen35.context_length".to_owned(),
            MetadataValue::from(32_u32),
        );
        metadata.insert(
            "qwen35.embedding_length".to_owned(),
            MetadataValue::from(4_u32),
        );
        metadata.insert(
            "qwen35.feed_forward_length".to_owned(),
            MetadataValue::from(4_u32),
        );
        metadata.insert(
            "qwen35.attention.key_length".to_owned(),
            MetadataValue::from(6_u32),
        );
        metadata.insert(
            "qwen35.attention.value_length".to_owned(),
            MetadataValue::from(6_u32),
        );
        metadata.insert(
            "qwen35.rope.dimension_count".to_owned(),
            MetadataValue::from(6_u32),
        );
        metadata.insert(
            "qwen35.rope.dimension_sections".to_owned(),
            MetadataValue::from(vec![1_u32, 1, 1, 0]),
        );
        metadata.insert(
            "qwen35.attention.recurrent_layers".to_owned(),
            MetadataValue::from(vec![false]),
        );
        let mut tensors = BTreeMap::new();
        let fill = |len: usize, seed: f32| -> Vec<f32> {
            (0..len)
                .map(|idx| {
                    let pat = [0.25_f32, -0.125, 0.5, -0.25, 0.375, -0.5][idx % 6];
                    seed.mul_add(0.0625, pat)
                })
                .collect()
        };
        let mut insert = |name: &str, dimensions: &[usize], values: Vec<f32>| {
            tensors.insert(name.to_owned(), weight(name, dimensions, &values));
        };
        insert("token_embd.weight", &[4, 2], fill(8, 1.0));
        insert("output.weight", &[4, 2], fill(8, -1.0));
        insert("output_norm.weight", &[4], vec![1.0; 4]);
        insert("blk.0.attn_norm.weight", &[4], vec![1.0; 4]);
        insert("blk.0.post_attention_norm.weight", &[4], vec![1.0; 4]);
        insert("blk.0.attn_q.weight", &[4, 12], fill(48, 0.5));
        insert("blk.0.attn_k.weight", &[4, 6], fill(24, -0.5));
        insert("blk.0.attn_v.weight", &[4, 6], fill(24, 0.25));
        insert("blk.0.attn_output.weight", &[6, 4], fill(24, -0.25));
        insert("blk.0.attn_q_norm.weight", &[6], vec![1.0; 6]);
        insert("blk.0.attn_k_norm.weight", &[6], vec![1.0; 6]);
        insert("blk.0.ffn_up.weight", &[4, 4], fill(16, 0.5));
        insert("blk.0.ffn_gate.weight", &[4, 4], fill(16, -0.5));
        insert("blk.0.ffn_down.weight", &[4, 4], fill(16, 0.25));
        Model {
            metadata,
            tensors,
            identity: "graph-full-attention-image-fixture".to_owned(),
        }
    }

    #[test]
    fn evaluate_image_chunk_tracks_positions_checkpoint_and_tiled_text_tail() -> Result<()> {
        let mut decoder = Qwen35::new(full_attention_fixture(), 32)?;
        let tiled_base = Qwen35::new(full_attention_fixture(), 32)?;
        let tiled_scratch = tiled_base.tiled_prefill_scratch_bytes(8)?;
        let mut tiled = tiled_base.with_tiled_prefill(8, tiled_scratch)?;

        for model in [&mut decoder, &mut tiled] {
            model.ingest(0)?;
            model.ingest(1)?;
            assert_eq!(model.position, 2);
            assert_eq!(model.mrope_position(), 2);
        }

        // Ingest a 2x3 patch grid (6 KV tokens, MRoPE advances by max(2, 3) = 3).
        let embeddings: Vec<f32> = (0..(6 * 4))
            .map(|idx| [0.5_f32, -0.25, 0.75, -0.125][idx % 4])
            .collect();
        let mut image_logits = Vec::new();
        decoder.evaluate_image_chunk(&embeddings, 2, 3, Some(&mut image_logits), &|| Ok(()))?;
        assert_eq!(image_logits.len(), decoder.vocab_size());
        assert!(image_logits.iter().all(|value| value.is_finite()));
        assert_eq!(decoder.position, 8);
        assert_eq!(decoder.mrope_position(), 5);

        tiled.evaluate_image_chunk(&embeddings, 2, 3, None, &|| Ok(()))?;
        assert_eq!(tiled.position, 8);
        assert_eq!(tiled.mrope_position(), 5);

        let saved = decoder.checkpoint()?;
        let mut recycled = decoder.checkpoint()?;

        // Subsequent text advances both `position` and `mrope_position` from distinct bases.
        decoder.ingest_block(&[0, 1], &|| Ok(()))?;
        tiled.ingest_block(&[0, 1], &|| Ok(()))?;
        assert_eq!(decoder.position, 10);
        assert_eq!(decoder.mrope_position(), 7);
        assert_eq!(tiled.position, 10);
        assert_eq!(tiled.mrope_position(), 7);

        let mut untiled_after = Vec::new();
        let mut tiled_after = Vec::new();
        decoder.evaluate_into(0, &mut untiled_after)?;
        tiled.evaluate_into(0, &mut tiled_after)?;
        assert!(
            untiled_after
                .iter()
                .map(|value| value.to_bits())
                .eq(tiled_after.iter().map(|value| value.to_bits()))
        );

        // Checkpoint / checkpoint_into / restore preserve mismatched (position, mrope_position).
        decoder.checkpoint_into(&mut recycled)?;
        let mut third_step = Vec::new();
        decoder.evaluate_into(1, &mut third_step)?;
        decoder.restore(&recycled)?;
        assert_eq!(decoder.position, 11);
        assert_eq!(decoder.mrope_position(), 8);
        let mut replayed = Vec::new();
        decoder.evaluate_into(1, &mut replayed)?;
        assert!(
            third_step
                .iter()
                .map(|value| value.to_bits())
                .eq(replayed.iter().map(|value| value.to_bits()))
        );

        decoder.restore(&saved)?;
        assert_eq!(decoder.position, 8);
        assert_eq!(decoder.mrope_position(), 5);

        decoder.reset()?;
        assert_eq!(decoder.position, 0);
        assert_eq!(decoder.mrope_position(), 0);
        Ok(())
    }

    #[test]
    fn evaluate_image_chunk_rolls_back_on_cancellation_and_invalid_inputs() -> Result<()> {
        let mut decoder = Qwen35::new(recurrent_fixture(-0.5), 16)?;
        let mut clean = Qwen35::new(recurrent_fixture(-0.5), 16)?;
        decoder.ingest(0)?;
        clean.ingest(0)?;

        // Invalid inputs must reject before mutating position, mrope_position or state.
        let mut logits = vec![1.0_f32; 2];
        assert!(
            decoder
                .evaluate_image_chunk(&[0.5, -0.5], 0, 1, Some(&mut logits), &|| Ok(()))
                .is_err()
        );
        let empty: &[f32] = &[];
        assert_eq!(logits, empty);
        assert!(
            decoder
                .evaluate_image_chunk(&[0.5], 1, 1, None, &|| Ok(()))
                .is_err()
        );
        assert!(
            decoder
                .evaluate_image_chunk(&[f32::NAN, 0.5], 1, 1, None, &|| Ok(()))
                .is_err()
        );
        let oversized = vec![0.25_f32; 16 * 2];
        assert!(
            decoder
                .evaluate_image_chunk(&oversized, 4, 4, None, &|| Ok(()))
                .is_err()
        );
        assert_eq!(decoder.position, 1);
        assert_eq!(decoder.mrope_position(), 1);
        assert!(decoder.state_consistent);

        // Cancel partway through a 2x2 image chunk and verify full rollback.
        let patches = vec![0.25_f32, -0.5, 0.75, -0.25, -0.5, 0.25, 0.125, 0.5];
        let checks = Cell::new(0_usize);
        let cancel_mid_chunk = || {
            let count = checks.get() + 1;
            checks.set(count);
            if count >= 4 {
                return Err(invalid("injected mid-chunk cancellation"));
            }
            Ok(())
        };
        let mut partial_logits = vec![0.0_f32; 2];
        assert!(
            decoder
                .evaluate_image_chunk(&patches, 2, 2, Some(&mut partial_logits), &cancel_mid_chunk)
                .is_err()
        );
        assert_eq!(partial_logits, empty);
        assert!(decoder.state_consistent);
        assert_eq!(decoder.position, 1);
        assert_eq!(decoder.mrope_position(), 1);
        assert_recurrent_states_bit_eq(&decoder.state, &clean.state)?;
        assert_eq!(decoder.evaluate(1)?, clean.evaluate(1)?);
        Ok(())
    }
}

#[derive(Default)]
struct ClaimFfnOnlyExecutor {
    released: Vec<crate::model::TensorBytes>,
    released_f32_calls: Option<Arc<std::sync::atomic::AtomicUsize>>,
}

impl crate::kernels::Pq2ProjectionExecutor for ClaimFfnOnlyExecutor {
    fn identity(&self) -> &'static str {
        "claim-ffn-only-test"
    }

    fn supports(&self, _tensor: &Tensor) -> bool {
        false
    }

    fn supports_f32(&self, tensor: &Tensor) -> bool {
        matches!(tensor.kind, crate::kernels::PQ2 | crate::kernels::PTQ1)
            && tensor.name.contains(".ffn_")
    }

    fn project(
        &mut self,
        _tensor: &Tensor,
        _activation: &[crate::kernels::Q8KBlock],
        _fused: bool,
        _output: &mut Vec<f32>,
    ) -> Result<()> {
        Err(crate::invalid("not invoked in host-weight release test"))
    }

    fn project_f32(
        &mut self,
        tensor: &Tensor,
        _activation: &[f32],
        _pinned: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        let &[_, rows] = tensor.dimensions.as_slice() else {
            return Err(crate::invalid("expected rank-2 tensor"));
        };
        if tensor.data.is_empty()
            && self.has_released_host_weight(tensor)
            && let Some(counter) = &self.released_f32_calls
        {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        output.clear();
        output.resize(rows, 0.25);
        Ok(())
    }

    fn release_host_weight_binding(
        &mut self,
        previous_tensor: &Tensor,
        released_data: &crate::model::TensorBytes,
    ) -> bool {
        if self.supports_f32(previous_tensor)
            && released_data.is_empty()
            && !released_data.is_mapped()
        {
            self.released.push(released_data.clone());
            true
        } else {
            false
        }
    }

    fn has_released_host_weight(&self, tensor: &Tensor) -> bool {
        tensor.data.is_empty()
            && self.supports_f32(tensor)
            && self
                .released
                .iter()
                .any(|token| crate::model::TensorBytes::ptr_eq(token, &tensor.data))
    }
}

struct NoReleaseExecutor;

impl crate::kernels::Pq2ProjectionExecutor for NoReleaseExecutor {
    fn identity(&self) -> &'static str {
        "no-host-release-test"
    }

    fn supports(&self, _tensor: &Tensor) -> bool {
        false
    }

    fn supports_f32(&self, tensor: &Tensor) -> bool {
        matches!(tensor.kind, crate::kernels::PQ2 | crate::kernels::PTQ1)
            && tensor.name.contains(".ffn_")
    }

    fn project(
        &mut self,
        _tensor: &Tensor,
        _activation: &[crate::kernels::Q8KBlock],
        _fused: bool,
        _output: &mut Vec<f32>,
    ) -> Result<()> {
        Err(crate::invalid("not invoked"))
    }
}

struct MappedWeightBinGuard {
    path: std::path::PathBuf,
}

impl Drop for MappedWeightBinGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Build a complete 128-wide file-mapped PQ2 attention+FFN model fixture"
)]
fn build_mapped_pq2_release_fixture() -> Result<(super::Model, Option<MappedWeightBinGuard>, usize)>
{
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut metadata = BTreeMap::new();
    for (key, value) in [
        ("general.architecture", super::MetadataValue::from("qwen35")),
        ("qwen35.block_count", super::MetadataValue::from(1_u32)),
        ("qwen35.context_length", super::MetadataValue::from(32_u32)),
        (
            "qwen35.embedding_length",
            super::MetadataValue::from(128_u32),
        ),
        (
            "qwen35.feed_forward_length",
            super::MetadataValue::from(128_u32),
        ),
        (
            "qwen35.attention.head_count",
            super::MetadataValue::from(1_u32),
        ),
        (
            "qwen35.attention.head_count_kv",
            super::MetadataValue::from(1_u32),
        ),
        (
            "qwen35.attention.key_length",
            super::MetadataValue::from(128_u32),
        ),
        (
            "qwen35.attention.value_length",
            super::MetadataValue::from(128_u32),
        ),
        (
            "qwen35.rope.dimension_count",
            super::MetadataValue::from(64_u32),
        ),
        (
            "qwen35.rope.freq_base",
            super::MetadataValue::from(10_000.0_f32),
        ),
        (
            "qwen35.attention.layer_norm_rms_epsilon",
            super::MetadataValue::from(1e-6_f32),
        ),
        (
            "qwen35.full_attention_interval",
            super::MetadataValue::from(1_u32),
        ),
        ("qwen35.ssm.state_size", super::MetadataValue::from(1_u32)),
        ("qwen35.ssm.group_count", super::MetadataValue::from(1_u32)),
        (
            "qwen35.ssm.time_step_rank",
            super::MetadataValue::from(1_u32),
        ),
        ("qwen35.ssm.inner_size", super::MetadataValue::from(1_u32)),
        ("qwen35.ssm.conv_kernel", super::MetadataValue::from(2_u32)),
    ] {
        metadata.insert(key.to_owned(), value);
    }
    metadata.insert(
        "qwen35.rope.dimension_sections".to_owned(),
        super::MetadataValue::from(vec![32_u32, 0, 0, 0]),
    );
    metadata.insert(
        "qwen35.attention.recurrent_layers".to_owned(),
        super::MetadataValue::from(vec![false]),
    );
    let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "SwiftBonsai-GraphReleaseMapped-{}-{id}.bin",
        std::process::id()
    ));
    let mut block = [0x55_u8; 34];
    block[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    let pq2_128x128 = block.repeat(128);
    let pq2_128x256 = block.repeat(256);
    let mut blob = Vec::with_capacity(pq2_128x256.len() + pq2_128x128.len() * 6);
    blob.extend_from_slice(&pq2_128x256);
    for _ in 0..6 {
        blob.extend_from_slice(&pq2_128x128);
    }
    std::fs::write(&path, &blob)?;
    let file = std::fs::File::open(&path)?;
    let mapped =
        bonsai_native_hash::mmap::MappedReadOnlyFile::try_map(&file, u64::try_from(blob.len())?)?;
    drop(file);
    let guard = Some(MappedWeightBinGuard { path });
    let mut offset = 0_usize;
    let mut pq2_tensor = |name: &str, dims: &[usize]| -> Result<Tensor> {
        let cols = dims[0];
        let rows = dims[1];
        let len = (cols / 128) * rows * 34;
        let data = if let Some(file_map) = &mapped {
            crate::model::TensorBytes::from(file_map.slice(offset, len)?)
        } else {
            crate::model::TensorBytes::from(Arc::<[u8]>::from(&blob[offset..offset + len]))
        };
        offset += len;
        Ok(Tensor {
            name: name.to_owned(),
            dimensions: dims.to_vec(),
            kind: crate::kernels::PQ2,
            data,
        })
    };
    let f32_vec = |name: &str, dims: &[usize], val: f32| -> Tensor {
        let len: usize = dims.iter().product();
        let bytes: Vec<u8> = vec![val; len]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        Tensor {
            name: name.to_owned(),
            dimensions: dims.to_vec(),
            kind: 0,
            data: Arc::<[u8]>::from(bytes).into(),
        }
    };
    let tensors = BTreeMap::from([
        (
            "token_embd.weight".to_owned(),
            f32_vec("token_embd.weight", &[128, 2], 0.25),
        ),
        (
            "output.weight".to_owned(),
            f32_vec("output.weight", &[128, 2], -0.25),
        ),
        (
            "output_norm.weight".to_owned(),
            f32_vec("output_norm.weight", &[128], 1.0),
        ),
        (
            "blk.0.attn_norm.weight".to_owned(),
            f32_vec("blk.0.attn_norm.weight", &[128], 1.0),
        ),
        (
            "blk.0.post_attention_norm.weight".to_owned(),
            f32_vec("blk.0.post_attention_norm.weight", &[128], 1.0),
        ),
        (
            "blk.0.attn_q_norm.weight".to_owned(),
            f32_vec("blk.0.attn_q_norm.weight", &[128], 1.0),
        ),
        (
            "blk.0.attn_k_norm.weight".to_owned(),
            f32_vec("blk.0.attn_k_norm.weight", &[128], 1.0),
        ),
        (
            "blk.0.attn_q.weight".to_owned(),
            pq2_tensor("blk.0.attn_q.weight", &[128, 256])?,
        ),
        (
            "blk.0.attn_k.weight".to_owned(),
            pq2_tensor("blk.0.attn_k.weight", &[128, 128])?,
        ),
        (
            "blk.0.attn_v.weight".to_owned(),
            pq2_tensor("blk.0.attn_v.weight", &[128, 128])?,
        ),
        (
            "blk.0.attn_output.weight".to_owned(),
            pq2_tensor("blk.0.attn_output.weight", &[128, 128])?,
        ),
        (
            "blk.0.ffn_up.weight".to_owned(),
            pq2_tensor("blk.0.ffn_up.weight", &[128, 128])?,
        ),
        (
            "blk.0.ffn_gate.weight".to_owned(),
            pq2_tensor("blk.0.ffn_gate.weight", &[128, 128])?,
        ),
        (
            "blk.0.ffn_down.weight".to_owned(),
            pq2_tensor("blk.0.ffn_down.weight", &[128, 128])?,
        ),
    ]);
    let expected_ffn_bytes = if mapped.is_some() {
        3 * pq2_128x128.len()
    } else {
        0
    };
    Ok((
        super::Model {
            metadata,
            tensors,
            identity: "graph-mapped-release-fixture".to_owned(),
        },
        guard,
        expected_ffn_bytes,
    ))
}

#[test]
fn release_executor_resident_host_weights_deduplicates_mapped_and_refuses_tiled_or_absent()
-> Result<()> {
    let (model, guard, expected_ffn_bytes) = build_mapped_pq2_release_fixture()?;
    let mut decoder = super::Qwen35::new(model, 32)?;
    // Drop order: decoder must drop before guard removes the backing file on Windows.
    let _guard = guard;

    // 1. Refuses without an installed projection executor.
    assert!(decoder.release_executor_resident_host_weights().is_err());

    // 2. Refuses when CPU tiled prefill is enabled, leaving mapped slices untouched.
    let (tiled_model, tiled_guard, _) = build_mapped_pq2_release_fixture()?;
    let _tiled_guard = tiled_guard;
    let mut tiled = super::Qwen35::new(tiled_model, 32)?;
    let scratch = tiled.tiled_prefill_scratch_bytes(8)?;
    tiled = tiled.with_tiled_prefill(8, scratch)?;
    tiled.set_projection_executor(Some(Box::new(ClaimFfnOnlyExecutor::default())));
    assert!(tiled.release_executor_resident_host_weights().is_err());
    assert_eq!(tiled.layers[0].up.data.is_mapped(), cfg!(windows));
    drop(tiled);

    // 3. Releases only mapped weights claimed by the installed executor.
    decoder.set_projection_executor(Some(Box::new(ClaimFfnOnlyExecutor::default())));
    let released = decoder.release_executor_resident_host_weights()?;
    assert_eq!(released, expected_ffn_bytes);
    assert!(!decoder.layers[0].up.data.is_mapped());
    assert!(decoder.layers[0].up.data.is_empty());
    assert!(!decoder.layers[0].gate.data.is_mapped());
    assert!(!decoder.layers[0].down.data.is_mapped());
    if let super::Attention::Full(full) = &decoder.layers[0].attention {
        assert_eq!(full.query.data.is_mapped(), cfg!(windows));
        assert!(!full.query.data.is_empty());
    } else {
        return Err(crate::invalid("expected full attention layer"));
    }
    assert_eq!(decoder.release_executor_resident_host_weights()?, 0);
    drop(decoder);
    Ok(())
}

#[cfg(feature = "parallel-rows")]
#[test]
fn qwen35_set_row_parallelism_propagates_to_adapter_scratch() -> Result<()> {
    let (model, guard, _) = build_mapped_pq2_release_fixture()?;
    let _guard = guard;
    let mut decoder = super::Qwen35::new(model, 32)?;
    assert_eq!(decoder.row_workers(), 1);
    assert_eq!(decoder.workspace.adapter.row_workers(), 1);

    decoder.set_row_parallelism(crate::kernels::RowParallelism::new(4)?);
    assert_eq!(decoder.row_workers(), 4);
    assert_eq!(decoder.workspace.adapter.row_workers(), 4);

    crate::Decoder::reset(&mut decoder)?;
    assert_eq!(decoder.row_workers(), 4);
    assert_eq!(decoder.workspace.adapter.row_workers(), 4);
    drop(decoder);
    Ok(())
}

#[test]
fn release_executor_resident_host_weights_releases_mapped_ptq1_and_pq2_weights() -> Result<()> {
    let (mut model, guard, _) = build_mapped_pq2_release_fixture()?;
    let _guard = guard;
    let ptq1_block = bonsai_ternary::pack_ptq(&{
        let mut blk = [0x55_u8; 34];
        blk[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
        blk
    })?;
    let ptq1_128x128 = ptq1_block.repeat(128);
    let path = std::env::temp_dir().join(format!(
        "SwiftBonsai-GraphReleasePtq1-{}.bin",
        std::process::id()
    ));
    let mut blob = Vec::with_capacity(ptq1_128x128.len() * 3);
    for _ in 0..3 {
        blob.extend_from_slice(&ptq1_128x128);
    }
    std::fs::write(&path, &blob)?;
    let file = std::fs::File::open(&path)?;
    let mapped =
        bonsai_native_hash::mmap::MappedReadOnlyFile::try_map(&file, u64::try_from(blob.len())?)?;
    drop(file);
    let _ptq1_guard = MappedWeightBinGuard { path };
    let mut expected_ffn_bytes = 0_usize;
    for (idx, name) in [
        "blk.0.attn_k.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
    ]
    .into_iter()
    .enumerate()
    {
        let offset = idx * ptq1_128x128.len();
        let data = if let Some(file_map) = &mapped {
            crate::model::TensorBytes::from(file_map.slice(offset, ptq1_128x128.len())?)
        } else {
            crate::model::TensorBytes::from(Arc::<[u8]>::from(
                &blob[offset..offset + ptq1_128x128.len()],
            ))
        };
        model.tensors.insert(
            name.to_owned(),
            Tensor {
                name: name.to_owned(),
                dimensions: vec![128, 128],
                kind: crate::kernels::PTQ1,
                data,
            },
        );
    }
    if let Some(gate) = model.tensors.get("blk.0.ffn_gate.weight")
        && gate.data.is_mapped()
    {
        expected_ffn_bytes += gate.data.len();
    }
    if mapped.is_some() {
        expected_ffn_bytes += 2 * ptq1_128x128.len();
    }
    let mut decoder = super::Qwen35::new(model, 32)?;
    decoder.set_projection_executor(Some(Box::new(ClaimFfnOnlyExecutor::default())));
    let released = decoder.release_executor_resident_host_weights()?;
    assert_eq!(released, expected_ffn_bytes);
    assert!(!decoder.layers[0].gate.data.is_mapped());
    assert!(!decoder.layers[0].up.data.is_mapped());
    assert!(!decoder.layers[0].down.data.is_mapped());
    if let super::Attention::Full(full) = &decoder.layers[0].attention {
        assert_eq!(full.key.data.is_mapped(), cfg!(windows));
        assert!(!full.key.data.is_empty());
    } else {
        return Err(crate::invalid("expected full attention layer"));
    }
    assert_eq!(decoder.release_executor_resident_host_weights()?, 0);
    drop(decoder);
    Ok(())
}

#[test]
fn release_executor_resident_host_weights_keeps_mapped_slices_for_non_opting_executor() -> Result<()>
{
    let (model, guard, _) = build_mapped_pq2_release_fixture()?;
    let _guard = guard;
    let mut decoder = super::Qwen35::new(model, 32)?;
    decoder.set_projection_executor(Some(Box::new(NoReleaseExecutor)));
    assert_eq!(decoder.release_executor_resident_host_weights()?, 0);
    assert_eq!(decoder.layers[0].gate.data.is_mapped(), cfg!(windows));
    assert!(!decoder.layers[0].gate.data.is_empty());
    assert_eq!(decoder.layers[0].up.data.is_mapped(), cfg!(windows));
    assert!(!decoder.layers[0].up.data.is_empty());
    drop(decoder);
    Ok(())
}

#[test]
fn release_executor_resident_host_weights_evaluates_after_releasing_mapped_weights() -> Result<()> {
    let (baseline_model, baseline_guard, _) = build_mapped_pq2_release_fixture()?;
    let _baseline_guard = baseline_guard;
    let mut baseline = super::Qwen35::new(baseline_model, 32)?;
    baseline.set_projection_executor(Some(Box::new(ClaimFfnOnlyExecutor::default())));
    let baseline_logits = crate::Decoder::evaluate(&mut baseline, 1)?;
    drop(baseline);

    let (model, guard, expected_ffn_bytes) = build_mapped_pq2_release_fixture()?;
    let _guard = guard;
    let mut decoder = super::Qwen35::new(model, 32)?;
    let released_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    decoder.set_projection_executor(Some(Box::new(ClaimFfnOnlyExecutor {
        released: Vec::new(),
        released_f32_calls: Some(Arc::clone(&released_calls)),
    })));
    let released = decoder.release_executor_resident_host_weights()?;
    assert_eq!(released, expected_ffn_bytes);
    if cfg!(windows) {
        assert!(decoder.layers[0].gate.data.is_empty());
        assert!(decoder.layers[0].up.data.is_empty());
        assert!(decoder.layers[0].down.data.is_empty());
    }
    let actual_logits = crate::Decoder::evaluate(&mut decoder, 1)?;
    assert_eq!(actual_logits, baseline_logits);
    if cfg!(windows) {
        assert_eq!(released_calls.load(std::sync::atomic::Ordering::Relaxed), 3);
    }
    drop(decoder);
    Ok(())
}

fn trellis_test_prng_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        out.push(u8::try_from((s >> 24) & 0xff).unwrap_or(0));
    }
    out
}

fn trellis_test_f32_tensor(name: &str, dims: Vec<usize>, values: &[f32]) -> Tensor {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Tensor {
        name: name.to_owned(),
        dimensions: dims,
        kind: 0,
        data: crate::model::TensorBytes::Shared(Arc::from(bytes)),
    }
}

fn trellis_test_f16_tensor(name: &str, len: usize) -> Tensor {
    let mut bytes = Vec::with_capacity(len * 2);
    for i in 0..len {
        let bits: u16 = if i % 2 == 0 { 0x3800 } else { 0x2c00 };
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    Tensor {
        name: name.to_owned(),
        dimensions: vec![len],
        kind: 1,
        data: crate::model::TensorBytes::Shared(Arc::from(bytes)),
    }
}

fn trellis_test_i32_tensor(name: &str, values: &[i32]) -> Tensor {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Tensor {
        name: name.to_owned(),
        dimensions: vec![values.len()],
        kind: crate::kernels::I32,
        data: crate::model::TensorBytes::Shared(Arc::from(bytes)),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Builds matching 4-layer trellis and dequantized F32 Qwen35 test models with banded/unbanded heads."
)]
pub(super) fn build_four_layer_trellis_test_models(
    banded_embed: bool,
) -> Result<(super::Model, super::Model)> {
    use crate::kernels::trellis::{TrellisDesc, TrellisWeight, tests::dequantize_reference};
    use crate::model::Model;
    use bonsai_gguf::{Metadata, MetadataArray, MetadataValue};

    let emb = 32_usize;
    let ffn = 64_usize;
    let head_dim = 256_usize;
    let heads = 1_usize;
    let kv_heads = 1_usize;
    let ssm_groups = 1_usize;
    let ssm_heads = 2_usize;
    let ssm_head_dim = 16_usize;
    let ssm_inner = ssm_heads * ssm_head_dim; // 32
    let conv_kernel = 4_usize;
    let conv_width = ssm_inner + 2 * ssm_groups * ssm_head_dim; // 64
    let vocab = 64_usize;

    let add_coded_matrix = |tensors: &mut BTreeMap<String, Tensor>,
                            metadata: &mut Metadata,
                            dequant_tensors: &mut BTreeMap<String, Tensor>,
                            stem: &str,
                            target_name: &str,
                            bits: usize,
                            k: usize,
                            n: usize,
                            desc_raw: &[i32],
                            with_perms: bool,
                            seed: u64|
     -> Result<()> {
        let weight_name = format!("{stem}.weight");
        let byte_len = (k / 16) * (n / 16) * 32 * bits;
        let w_tensor = Tensor {
            name: weight_name.clone(),
            dimensions: vec![k, n],
            kind: u32::try_from(43 + bits)?,
            data: crate::model::TensorBytes::Shared(Arc::from(trellis_test_prng_bytes(
                byte_len, seed,
            ))),
        };
        let s16_tensor = trellis_test_f16_tensor(&format!("{stem}.trellis_s16"), k / 16);
        let pre_vals: Vec<f32> = (0..k)
            .map(|i| if i % 3 == 0 { 0.0625 } else { -0.03125 })
            .collect();
        let post_vals: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 0.0625 } else { -0.03125 })
            .collect();
        let pre_tensor =
            trellis_test_f32_tensor(&format!("{stem}.trellis_pre"), vec![k], &pre_vals);
        let post_tensor =
            trellis_test_f32_tensor(&format!("{stem}.trellis_post"), vec![n], &post_vals);

        let pin_perm: Vec<i32> = (0..k)
            .rev()
            .map(|i| i32::try_from(i).unwrap_or(0))
            .collect();
        let pout_perm: Vec<i32> = (0..n)
            .map(|i| i32::try_from((i * 3 + 1) % n).unwrap_or(0))
            .collect();
        let pin_opt =
            with_perms.then(|| trellis_test_i32_tensor(&format!("{stem}.trellis_pin"), &pin_perm));
        let pout_opt = (with_perms && !n.is_multiple_of(3))
            .then(|| trellis_test_i32_tensor(&format!("{stem}.trellis_pout"), &pout_perm));

        let desc = TrellisDesc::from_i32_slice(k, n, desc_raw)?;
        let built = TrellisWeight::from_tensors(
            &w_tensor,
            &s16_tensor,
            &pre_tensor,
            &post_tensor,
            pin_opt.as_ref(),
            pout_opt.as_ref(),
            desc,
        )?;
        let dense = dequantize_reference(&built)?;
        dequant_tensors.insert(
            target_name.to_owned(),
            trellis_test_f32_tensor(target_name, vec![k, n], &dense),
        );

        metadata.insert(
            format!("trellis.desc.{stem}"),
            MetadataValue::Array(MetadataArray::I32(desc_raw.to_vec())),
        );
        tensors.insert(weight_name, w_tensor);
        tensors.insert(s16_tensor.name.clone(), s16_tensor);
        tensors.insert(pre_tensor.name.clone(), pre_tensor);
        tensors.insert(post_tensor.name.clone(), post_tensor);
        if let Some(pin) = pin_opt {
            tensors.insert(pin.name.clone(), pin);
        }
        if let Some(pout) = pout_opt {
            tensors.insert(pout.name.clone(), pout);
        }
        Ok(())
    };

    let mut trl_meta = Metadata::new();
    let mut f32_meta = Metadata::new();
    for (k, v) in [
        ("general.architecture", MetadataValue::from("qwen35")),
        ("qwen35.block_count", MetadataValue::from(4_u32)),
        ("qwen35.context_length", MetadataValue::from(64_u32)),
        (
            "qwen35.embedding_length",
            MetadataValue::from(u32::try_from(emb).unwrap_or(0)),
        ),
        (
            "qwen35.feed_forward_length",
            MetadataValue::from(u32::try_from(ffn).unwrap_or(0)),
        ),
        (
            "qwen35.attention.head_count",
            MetadataValue::from(u32::try_from(heads).unwrap_or(0)),
        ),
        (
            "qwen35.attention.head_count_kv",
            MetadataValue::from(u32::try_from(kv_heads).unwrap_or(0)),
        ),
        (
            "qwen35.attention.key_length",
            MetadataValue::from(u32::try_from(head_dim).unwrap_or(0)),
        ),
        (
            "qwen35.attention.value_length",
            MetadataValue::from(u32::try_from(head_dim).unwrap_or(0)),
        ),
        ("qwen35.rope.dimension_count", MetadataValue::from(64_u32)),
        ("qwen35.rope.freq_base", MetadataValue::from(10_000.0_f32)),
        (
            "qwen35.attention.layer_norm_rms_epsilon",
            MetadataValue::from(1e-6_f32),
        ),
        ("qwen35.full_attention_interval", MetadataValue::from(4_u32)),
        (
            "qwen35.ssm.state_size",
            MetadataValue::from(u32::try_from(ssm_head_dim).unwrap_or(0)),
        ),
        (
            "qwen35.ssm.group_count",
            MetadataValue::from(u32::try_from(ssm_groups).unwrap_or(0)),
        ),
        (
            "qwen35.ssm.time_step_rank",
            MetadataValue::from(u32::try_from(ssm_heads).unwrap_or(0)),
        ),
        (
            "qwen35.ssm.inner_size",
            MetadataValue::from(u32::try_from(ssm_inner).unwrap_or(0)),
        ),
        (
            "qwen35.ssm.conv_kernel",
            MetadataValue::from(u32::try_from(conv_kernel).unwrap_or(0)),
        ),
        (
            "qwen35.rope.dimension_sections",
            MetadataValue::Array(MetadataArray::U32(vec![11, 11, 10, 0])),
        ),
    ] {
        trl_meta.insert(k.to_owned(), v.clone());
        f32_meta.insert(k.to_owned(), v);
    }
    trl_meta.insert("trellis.version".to_owned(), MetadataValue::from(1_u32));
    trl_meta.insert(
        "trellis.lm_head_bands".to_owned(),
        MetadataValue::from(2_u32),
    );
    if banded_embed {
        trl_meta.insert("trellis.embed_bands".to_owned(), MetadataValue::from(2_u32));
    }

    let mut trl_tensors = BTreeMap::new();
    let mut f32_tensors = BTreeMap::new();

    if banded_embed {
        let mut e0 = BTreeMap::new();
        let mut e1 = BTreeMap::new();
        add_coded_matrix(
            &mut trl_tensors,
            &mut trl_meta,
            &mut e0,
            "token_embd.band00",
            "band00",
            2,
            emb,
            32,
            &[0, 0, 1, 1, 16, 1, 0],
            false,
            11,
        )?;
        add_coded_matrix(
            &mut trl_tensors,
            &mut trl_meta,
            &mut e1,
            "token_embd.band01",
            "band01",
            3,
            emb,
            32,
            &[0, 0, 1, 2, 1, 1, 0],
            false,
            12,
        )?;
        let gather: Vec<i32> = (0..vocab)
            .map(|i| i32::try_from((vocab - 1) - i).unwrap_or(0))
            .collect();
        trl_tensors.insert(
            "token_embd.vocab_gather".to_owned(),
            trellis_test_i32_tensor("token_embd.vocab_gather", &gather),
        );
        let read_f32 = |t: &Tensor| -> Vec<f32> {
            t.data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let b0f = read_f32(&e0["band00"]);
        let b1f = read_f32(&e1["band01"]);
        let mut dense_emb = vec![0.0_f32; emb * vocab];
        for (tok, &src) in gather.iter().enumerate() {
            let s = usize::try_from(src)?;
            let row = if s < 32 {
                &b0f[s * emb..(s + 1) * emb]
            } else {
                &b1f[(s - 32) * emb..(s - 31) * emb]
            };
            dense_emb[tok * emb..(tok + 1) * emb].copy_from_slice(row);
        }
        f32_tensors.insert(
            "token_embd.weight".to_owned(),
            trellis_test_f32_tensor("token_embd.weight", vec![emb, vocab], &dense_emb),
        );
    } else {
        add_coded_matrix(
            &mut trl_tensors,
            &mut trl_meta,
            &mut f32_tensors,
            "token_embd",
            "token_embd.weight",
            3,
            emb,
            vocab,
            &[0, 0, 1, 1, 16, 1, 0],
            true,
            13,
        )?;
    }

    let mut o0 = BTreeMap::new();
    let mut o1 = BTreeMap::new();
    add_coded_matrix(
        &mut trl_tensors,
        &mut trl_meta,
        &mut o0,
        "output.band00",
        "band00",
        4,
        emb,
        32,
        &[1, 16, 1, 1, 16, 1, 0],
        true,
        21,
    )?;
    add_coded_matrix(
        &mut trl_tensors,
        &mut trl_meta,
        &mut o1,
        "output.band01",
        "band01",
        5,
        emb,
        32,
        &[2, 1, 1, 2, 1, 1, 0],
        true,
        22,
    )?;
    let out_gather: Vec<i32> = (0..vocab)
        .map(|i| i32::try_from((i * 7 + 5) % vocab).unwrap_or(0))
        .collect();
    trl_tensors.insert(
        "output.vocab_gather".to_owned(),
        trellis_test_i32_tensor("output.vocab_gather", &out_gather),
    );
    let read_f32 = |t: &Tensor| -> Vec<f32> {
        t.data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    let o0f = read_f32(&o0["band00"]);
    let o1f = read_f32(&o1["band01"]);
    let mut dense_out = vec![0.0_f32; emb * vocab];
    for (tok, &src) in out_gather.iter().enumerate() {
        let s = usize::try_from(src)?;
        let row = if s < 32 {
            &o0f[s * emb..(s + 1) * emb]
        } else {
            &o1f[(s - 32) * emb..(s - 31) * emb]
        };
        dense_out[tok * emb..(tok + 1) * emb].copy_from_slice(row);
    }
    f32_tensors.insert(
        "output.weight".to_owned(),
        trellis_test_f32_tensor("output.weight", vec![emb, vocab], &dense_out),
    );

    let norm_ones = vec![1.0_f32; emb];
    let out_norm = trellis_test_f32_tensor("output_norm.weight", vec![emb], &norm_ones);
    trl_tensors.insert(out_norm.name.clone(), out_norm.clone());
    f32_tensors.insert(out_norm.name.clone(), out_norm);

    for layer in 0..4_usize {
        let p = format!("blk.{layer}");
        for nname in ["attn_norm.weight", "post_attention_norm.weight"] {
            let full = format!("{p}.{nname}");
            let t = trellis_test_f32_tensor(&full, vec![emb], &norm_ones);
            trl_tensors.insert(full.clone(), t.clone());
            f32_tensors.insert(full, t);
        }
        let bits_ffn = 2 + (layer % 5);
        add_coded_matrix(
            &mut trl_tensors,
            &mut trl_meta,
            &mut f32_tensors,
            &format!("{p}.ffn_up"),
            &format!("{p}.ffn_up.weight"),
            bits_ffn,
            emb,
            ffn,
            &[1, 16, 1, 2, 1, 1, 0],
            true,
            100 + u64::try_from(layer)?,
        )?;
        add_coded_matrix(
            &mut trl_tensors,
            &mut trl_meta,
            &mut f32_tensors,
            &format!("{p}.ffn_gate"),
            &format!("{p}.ffn_gate.weight"),
            3,
            emb,
            ffn,
            &[2, 1, 1, 1, 16, 1, 0],
            false,
            200 + u64::try_from(layer)?,
        )?;
        add_coded_matrix(
            &mut trl_tensors,
            &mut trl_meta,
            &mut f32_tensors,
            &format!("{p}.ffn_down"),
            &format!("{p}.ffn_down.weight"),
            6,
            ffn,
            emb,
            &[0, 0, 1, 2, 1, 1, 0],
            true,
            300 + u64::try_from(layer)?,
        )?;

        if layer < 3 {
            add_coded_matrix(
                &mut trl_tensors,
                &mut trl_meta,
                &mut f32_tensors,
                &format!("{p}.attn_qkv"),
                &format!("{p}.attn_qkv.weight"),
                4,
                emb,
                conv_width,
                &[1, 16, 1, 1, 16, 1, 0],
                false,
                400 + u64::try_from(layer)?,
            )?;
            add_coded_matrix(
                &mut trl_tensors,
                &mut trl_meta,
                &mut f32_tensors,
                &format!("{p}.attn_gate"),
                &format!("{p}.attn_gate.weight"),
                5,
                emb,
                ssm_inner,
                &[0, 0, 1, 1, 16, 1, 0],
                true,
                500 + u64::try_from(layer)?,
            )?;
            add_coded_matrix(
                &mut trl_tensors,
                &mut trl_meta,
                &mut f32_tensors,
                &format!("{p}.ssm_out"),
                &format!("{p}.ssm_out.weight"),
                4,
                ssm_inner,
                emb,
                &[2, 1, 1, 1, 16, 1, 0],
                true,
                600 + u64::try_from(layer)?,
            )?;
            let tiny = trellis_test_f32_tensor(
                &format!("{p}.ssm_beta.weight"),
                vec![emb, ssm_heads],
                &vec![0.05; emb * ssm_heads],
            );
            let alpha_w = trellis_test_f32_tensor(
                &format!("{p}.ssm_alpha.weight"),
                vec![emb, ssm_heads],
                &vec![-0.03; emb * ssm_heads],
            );
            let conv = trellis_test_f32_tensor(
                &format!("{p}.ssm_conv1d.weight"),
                vec![conv_kernel, conv_width],
                &vec![0.125; conv_kernel * conv_width],
            );
            let dt = trellis_test_f32_tensor(
                &format!("{p}.ssm_dt.bias"),
                vec![ssm_heads],
                &vec![0.0; ssm_heads],
            );
            let a_dec = trellis_test_f32_tensor(
                &format!("{p}.ssm_a"),
                vec![ssm_heads],
                &vec![-0.5; ssm_heads],
            );
            let snorm = trellis_test_f32_tensor(
                &format!("{p}.ssm_norm.weight"),
                vec![ssm_head_dim],
                &vec![1.0; ssm_head_dim],
            );
            for t in [tiny, alpha_w, conv, dt, a_dec, snorm] {
                trl_tensors.insert(t.name.clone(), t.clone());
                f32_tensors.insert(t.name.clone(), t);
            }
        } else {
            add_coded_matrix(
                &mut trl_tensors,
                &mut trl_meta,
                &mut f32_tensors,
                &format!("{p}.attn_q"),
                &format!("{p}.attn_q.weight"),
                5,
                emb,
                heads * head_dim * 2,
                &[2, 1, 1, 1, 16, 1, 0],
                true,
                701,
            )?;
            add_coded_matrix(
                &mut trl_tensors,
                &mut trl_meta,
                &mut f32_tensors,
                &format!("{p}.attn_k"),
                &format!("{p}.attn_k.weight"),
                4,
                emb,
                kv_heads * head_dim,
                &[1, 16, 1, 2, 1, 1, 0],
                false,
                702,
            )?;
            add_coded_matrix(
                &mut trl_tensors,
                &mut trl_meta,
                &mut f32_tensors,
                &format!("{p}.attn_v"),
                &format!("{p}.attn_v.weight"),
                3,
                emb,
                kv_heads * head_dim,
                &[0, 0, 1, 0, 0, 1, 0],
                true,
                703,
            )?;
            add_coded_matrix(
                &mut trl_tensors,
                &mut trl_meta,
                &mut f32_tensors,
                &format!("{p}.attn_output"),
                &format!("{p}.attn_output.weight"),
                6,
                heads * head_dim,
                emb,
                &[1, 16, 1, 2, 1, 1, 0],
                true,
                704,
            )?;
            let qn = trellis_test_f32_tensor(
                &format!("{p}.attn_q_norm.weight"),
                vec![head_dim],
                &vec![1.0; head_dim],
            );
            let kn = trellis_test_f32_tensor(
                &format!("{p}.attn_k_norm.weight"),
                vec![head_dim],
                &vec![1.0; head_dim],
            );
            for t in [qn, kn] {
                trl_tensors.insert(t.name.clone(), t.clone());
                f32_tensors.insert(t.name.clone(), t);
            }
        }
    }

    let trl_model = Model {
        identity: "synthetic-trellis-qwen35-model".to_owned(),
        metadata: trl_meta,
        tensors: trl_tensors,
    };
    let f32_model = Model {
        identity: "synthetic-trellis-qwen35-model".to_owned(),
        metadata: f32_meta,
        tensors: f32_tensors,
    };
    Ok((trl_model, f32_model))
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end 4-layer trellis graph test covers decode, prefill, rollback, banded/unbanded heads, and stacked MultiRankAdapter."
)]
fn qwen35_four_layer_trellis_graph_matches_dequantized_f32_with_rotated4_prefill_and_daisyrose()
-> Result<()> {
    use crate::Decoder as _;
    use crate::model::{
        Model,
        lora::{MultiRankAdapter, MultiRankPolicy},
    };
    use bonsai_gguf::{Metadata, MetadataArray, MetadataValue};

    let emb = 32_usize;
    let ffn = 64_usize;
    let head_dim = 256_usize;
    let heads = 1_usize;
    let vocab = 64_usize;

    for banded_embed in [false, true] {
        let (trl_model, f32_model) = build_four_layer_trellis_test_models(banded_embed)?;
        let mut lora_meta = Metadata::new();
        lora_meta.insert(
            "general.architecture".to_owned(),
            MetadataValue::from("qwen35"),
        );
        lora_meta.insert("general.type".to_owned(), MetadataValue::from("adapter"));
        lora_meta.insert("adapter.type".to_owned(), MetadataValue::from("lora"));
        lora_meta.insert(
            "adapter.lora.alpha".to_owned(),
            MetadataValue::from(16.0_f32),
        );
        let mut lora_tensors = BTreeMap::new();
        let a_ffn = trellis_test_f32_tensor(
            "blk.0.ffn_down.weight.lora_a",
            vec![ffn, 4],
            &vec![0.02_f32; ffn * 4],
        );
        let b_ffn = trellis_test_f32_tensor(
            "blk.0.ffn_down.weight.lora_b",
            vec![4, emb],
            &vec![0.03_f32; 4 * emb],
        );
        let a_q = trellis_test_f32_tensor(
            "blk.3.attn_q.weight.lora_a",
            vec![emb, 4],
            &vec![-0.015_f32; emb * 4],
        );
        let b_q = trellis_test_f32_tensor(
            "blk.3.attn_q.weight.lora_b",
            vec![4, heads * head_dim * 2],
            &vec![0.025_f32; 4 * heads * head_dim * 2],
        );
        for t in [a_ffn, b_ffn, a_q, b_q] {
            lora_tensors.insert(t.name.clone(), t);
        }
        let mr_trl = MultiRankAdapter::from_model(
            &trl_model,
            &Model {
                identity: "synthetic-daisyrose-mr".to_owned(),
                metadata: lora_meta.clone(),
                tensors: lora_tensors.clone(),
            },
            MultiRankPolicy::NpuFriendly,
        )?;
        let mr_f32 = MultiRankAdapter::from_model(
            &f32_model,
            &Model {
                identity: "synthetic-daisyrose-mr".to_owned(),
                metadata: lora_meta,
                tensors: lora_tensors,
            },
            MultiRankPolicy::NpuFriendly,
        )?;

        let mut trl_dec = super::Qwen35::with_adapters_and_kv(
            trl_model,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            Some((mr_trl, 1.0)),
            super::KvCachePolicy::Rotated4,
        )?;
        let mut f32_dec = super::Qwen35::with_adapters_and_kv(
            f32_model,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            Some((mr_f32, 1.0)),
            super::KvCachePolicy::Rotated4,
        )?;

        assert!(
            trl_dec
                .identity()
                .contains(":trellis-v1:multi-rank-lora-v1:")
        );
        trl_dec.reset_with_adapter_scales(Some(0.5))?;
        assert!(
            trl_dec
                .identity()
                .contains(":trellis-v1:multi-rank-lora-v1:")
        );
        trl_dec.reset_with_adapter_scales(Some(1.0))?;

        for tok in [3_u32, 17, 45] {
            let got = crate::Decoder::evaluate(&mut trl_dec, tok)?;
            let exp = crate::Decoder::evaluate(&mut f32_dec, tok)?;
            assert_eq!(got.len(), vocab);
            assert_eq!(exp.len(), vocab);
            for (i, (&g, &e)) in got.iter().zip(&exp).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-3,
                    "banded_embed={banded_embed} tok={tok} logit={i}: got={g} vs exp={e}"
                );
            }
        }

        // Checkpoint & rollback invariance
        let cp = trl_dec.checkpoint()?;
        let step_a = crate::Decoder::evaluate(&mut trl_dec, 9)?;
        trl_dec.restore(&cp)?;
        let step_b = crate::Decoder::evaluate(&mut trl_dec, 9)?;
        assert_eq!(step_a, step_b);

        // Tiled prefill state + logits vs sequential decode
        let (trl_model2, _) = build_four_layer_trellis_test_models(banded_embed)?;
        let (trl_model3, _) = build_four_layer_trellis_test_models(banded_embed)?;
        let mut seq_dec = super::Qwen35::with_adapters_and_kv(
            trl_model2,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?;
        let scratch = seq_dec.tiled_prefill_scratch_bytes(8)?;
        let tiled_dec = super::Qwen35::with_adapters_and_kv(
            trl_model3,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_tiled_prefill(8, scratch)?;
        let vscratch = tiled_dec.tiled_verification_scratch_bytes()?;
        let mut tiled_dec = tiled_dec.with_tiled_verification(vscratch)?;
        let prompt = [1_u32, 5, 19, 31, 42, 60];
        let mut seq_logits = Vec::new();
        for &tok in &prompt[..prompt.len() - 1] {
            crate::Decoder::ingest(&mut seq_dec, tok)?;
        }
        seq_dec.evaluate_into(prompt[prompt.len() - 1], &mut seq_logits)?;
        let mut tiled_logits = vec![Vec::new(); prompt.len()];
        tiled_dec.evaluate_verification_block(&prompt, &mut tiled_logits, &|| Ok(()))?;
        assert_eq!(seq_logits.len(), vocab);
        assert_eq!(tiled_logits[prompt.len() - 1].len(), vocab);
        for (i, (&t, &s)) in tiled_logits[prompt.len() - 1]
            .iter()
            .zip(&seq_logits)
            .enumerate()
        {
            assert!(
                (t - s).abs() <= 1e-3,
                "tiled vs seq banded_embed={banded_embed} logit={i}: {t} vs {s}"
            );
        }
    }

    // Negative checks: wrong trellis.version, orphan side tensor, extra band
    let (mut bad_ver, _) = build_four_layer_trellis_test_models(false)?;
    bad_ver
        .metadata
        .insert("trellis.version".to_owned(), MetadataValue::from(2_u32));
    assert!(super::Qwen35::new(bad_ver, 32).is_err());

    let (mut bad_orphan, _) = build_four_layer_trellis_test_models(false)?;
    bad_orphan.tensors.insert(
        "rogue.trellis_s16".to_owned(),
        trellis_test_f16_tensor("rogue.trellis_s16", 2),
    );
    assert!(super::Qwen35::new(bad_orphan, 32).is_err());

    let (mut extra_band, _) = build_four_layer_trellis_test_models(false)?;
    extra_band.tensors.insert(
        "output.band99.weight".to_owned(),
        Tensor {
            name: "output.band99.weight".to_owned(),
            dimensions: vec![emb, 16],
            kind: 45,
            data: crate::model::TensorBytes::Shared(Arc::from(trellis_test_prng_bytes(
                (emb / 16) * 64,
                999,
            ))),
        },
    );
    extra_band.tensors.insert(
        "output.band99.trellis_s16".to_owned(),
        trellis_test_f16_tensor("output.band99.trellis_s16", emb / 16),
    );
    extra_band.tensors.insert(
        "output.band99.trellis_pre".to_owned(),
        trellis_test_f32_tensor("output.band99.trellis_pre", vec![emb], &vec![1.0; emb]),
    );
    extra_band.tensors.insert(
        "output.band99.trellis_post".to_owned(),
        trellis_test_f32_tensor("output.band99.trellis_post", vec![16], &[1.0; 16]),
    );
    extra_band.metadata.insert(
        "trellis.desc.output.band99".to_owned(),
        MetadataValue::Array(MetadataArray::I32(vec![0, 0, 1, 0, 0, 1, 0])),
    );
    assert!(super::Qwen35::new(extra_band, 32).is_err());

    Ok(())
}

fn build_trellis_heterogeneous_multi_rank_model() -> super::Model {
    use bonsai_gguf::{Metadata, MetadataValue};

    let emb = 32_usize;
    let ffn = 64_usize;
    let head_dim = 256_usize;
    let conv_width = 64_usize;
    let mut lora_meta = Metadata::new();
    lora_meta.insert(
        "general.architecture".to_owned(),
        MetadataValue::from("qwen35"),
    );
    lora_meta.insert("general.type".to_owned(), MetadataValue::from("adapter"));
    lora_meta.insert("adapter.type".to_owned(), MetadataValue::from("lora"));
    lora_meta.insert(
        "adapter.lora.alpha".to_owned(),
        MetadataValue::from(12.0_f32),
    );

    let mut lora_tensors = BTreeMap::new();
    // Sparse heterogeneous ranks: blk.0 rank 2, blk.1 omitted, blk.2 rank 3, blk.3 rank 4.
    let specs = [
        ("blk.0.ffn_down.weight", ffn, emb, 2_usize, 0.025_f32),
        ("blk.2.attn_qkv.weight", emb, conv_width, 3, -0.02),
        ("blk.3.ffn_down.weight", ffn, emb, 4, 0.03),
        ("blk.3.attn_q.weight", emb, head_dim * 2, 4, -0.015),
        ("blk.3.attn_k.weight", emb, head_dim, 4, 0.02),
        ("blk.3.attn_v.weight", emb, head_dim, 4, -0.025),
        ("blk.3.attn_output.weight", head_dim, emb, 4, 0.035),
    ];
    for (idx, (target, in_f, out_f, rank, mag)) in specs.into_iter().enumerate() {
        let a_vals: Vec<f32> = (0..in_f * rank)
            .map(|i| if (i + idx) % 2 == 0 { mag } else { -mag * 0.5 })
            .collect();
        let b_vals: Vec<f32> = (0..rank * out_f)
            .map(|i| if (i + idx) % 3 == 0 { mag * 1.2 } else { -mag })
            .collect();
        lora_tensors.insert(
            format!("{target}.lora_a"),
            trellis_test_f32_tensor(&format!("{target}.lora_a"), vec![in_f, rank], &a_vals),
        );
        lora_tensors.insert(
            format!("{target}.lora_b"),
            trellis_test_f32_tensor(&format!("{target}.lora_b"), vec![rank, out_f], &b_vals),
        );
    }
    super::Model {
        identity: "synthetic-trellis-heterogeneous-mr".to_owned(),
        metadata: lora_meta,
        tensors: lora_tensors,
    }
}

fn verify_trellis_heterogeneous_folded_rsq4kvf(
    banded_embed: bool,
    mr_trl: crate::model::lora::MultiRankAdapter,
    vocab: usize,
) -> Result<()> {
    let (trl_seq_m, _) = build_four_layer_trellis_test_models(banded_embed)?;
    let (trl_fold_m, _) = build_four_layer_trellis_test_models(banded_embed)?;
    let mut seq_dec = super::Qwen35::with_adapters_and_kv(
        trl_seq_m,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        Some((mr_trl.clone(), 1.0)),
        super::KvCachePolicy::Rotated4FittedKv,
    )?;
    let scratch = seq_dec.tiled_prefill_scratch_bytes(8)?;
    let fold_base = super::Qwen35::with_adapters_and_kv(
        trl_fold_m,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        Some((mr_trl, 1.0)),
        super::KvCachePolicy::Rotated4FittedKv,
    )?
    .with_tiled_prefill(8, scratch)?;
    let vscratch = fold_base.tiled_verification_scratch_bytes()?;
    let mut fold_dec = fold_base.with_tiled_verification(vscratch)?;

    let mut rows = Vec::new();
    fold_dec.evaluate_verification_block_folded(&[], &[1, 5, 19], &mut rows, &|| Ok(()))?;
    let s1 = crate::Decoder::evaluate(&mut seq_dec, 1)?;
    let s5 = crate::Decoder::evaluate(&mut seq_dec, 5)?;
    for (i, (&g, &s)) in rows[0].iter().zip(&s1).enumerate() {
        assert!(
            (g - s).abs() <= 1e-3,
            "folded r1 tok1 banded={banded_embed} logit={i}: {g} vs {s}"
        );
    }
    for (i, (&g, &s)) in rows[1].iter().zip(&s5).enumerate() {
        assert!(
            (g - s).abs() <= 1e-3,
            "folded r1 tok5 banded={banded_embed} logit={i}: {g} vs {s}"
        );
    }
    fold_dec.commit_folded_verification(2)?;
    fold_dec.evaluate_verification_block_folded(&[1, 5], &[31, 42], &mut rows, &|| Ok(()))?;
    let s31 = crate::Decoder::evaluate(&mut seq_dec, 31)?;
    let s42 = crate::Decoder::evaluate(&mut seq_dec, 42)?;
    assert_eq!(rows[1].len(), vocab);
    for (i, (&g, &s)) in rows[0].iter().zip(&s31).enumerate() {
        assert!(
            (g - s).abs() <= 1e-3,
            "folded r2 tok31 banded={banded_embed} logit={i}: {g} vs {s}"
        );
    }
    for (i, (&g, &s)) in rows[1].iter().zip(&s42).enumerate() {
        assert!(
            (g - s).abs() <= 1e-3,
            "folded r2 tok42 banded={banded_embed} logit={i}: {g} vs {s}"
        );
    }
    fold_dec.commit_folded_verification(2)?;
    fold_dec.flush_folded_verification(&|| Ok(()))?;
    let tail_seq = crate::Decoder::evaluate(&mut seq_dec, 60)?;
    let tail_fold = crate::Decoder::evaluate(&mut fold_dec, 60)?;
    for (i, (&g, &s)) in tail_fold.iter().zip(&tail_seq).enumerate() {
        assert!(
            (g - s).abs() <= 1e-3,
            "post-flush tail banded={banded_embed} logit={i}: {g} vs {s}"
        );
    }
    Ok(())
}

#[test]
fn qwen35_four_layer_trellis_heterogeneous_multi_rank_and_rsq4kvf_parity() -> Result<()> {
    use crate::model::lora::{MultiRankAdapter, MultiRankPolicy};

    let vocab = 64_usize;
    let raw_mr = build_trellis_heterogeneous_multi_rank_model();

    for banded_embed in [false, true] {
        let (trl_model, f32_model) = build_four_layer_trellis_test_models(banded_embed)?;
        let mr_trl =
            MultiRankAdapter::from_model(&trl_model, &raw_mr, MultiRankPolicy::NpuFriendly)?;
        let mr_f32 =
            MultiRankAdapter::from_model(&f32_model, &raw_mr, MultiRankPolicy::NpuFriendly)?;
        assert_eq!(mr_trl.max_rank(), 4);
        assert!(!mr_trl.has_target("blk.1.ffn_down.weight"));

        let (trl_unadapted_model, _) = build_four_layer_trellis_test_models(banded_embed)?;
        let mut trl_unadapted = super::Qwen35::with_adapters_and_kv(
            trl_unadapted_model,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4FittedKv,
        )?;
        let mut trl_dec = super::Qwen35::with_adapters_and_kv(
            trl_model,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            Some((mr_trl.clone(), 0.0)),
            super::KvCachePolicy::Rotated4FittedKv,
        )?;
        let mut f32_dec = super::Qwen35::with_adapters_and_kv(
            f32_model,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            Some((mr_f32, 1.0)),
            super::KvCachePolicy::Rotated4FittedKv,
        )?;

        // Scale 0.0 matches unadapted trellis + rsq4kvf bit-for-bit.
        let trl_zero = crate::Decoder::evaluate(&mut trl_dec, 3)?;
        let trl_base = crate::Decoder::evaluate(&mut trl_unadapted, 3)?;
        assert_eq!(
            trl_zero
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            trl_base
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );

        // Scale 1.0 matches dequantized F32 reference + rsq4kvf across multiple tokens.
        trl_dec.reset_with_adapter_scales(Some(1.0))?;
        for tok in [3_u32, 17, 45] {
            let got = crate::Decoder::evaluate(&mut trl_dec, tok)?;
            let exp = crate::Decoder::evaluate(&mut f32_dec, tok)?;
            if tok == 3 {
                assert_ne!(
                    got.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                    trl_zero
                        .iter()
                        .copied()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>()
                );
            }
            for (i, (&g, &e)) in got.iter().zip(&exp).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-3,
                    "rsq4kvf banded_embed={banded_embed} tok={tok} logit={i}: {g} vs {e}"
                );
            }
        }

        verify_trellis_heterogeneous_folded_rsq4kvf(banded_embed, mr_trl, vocab)?;
    }
    Ok(())
}

#[test]
fn hadamard_metadata_skips_only_deliberately_unloaded_mtp_tensors() -> Result<()> {
    use crate::model::{Model, Tensor, TensorBytes};
    use bonsai_gguf::{Metadata, MetadataArray, MetadataValue};

    let geometry = Geometry {
        embedding: 32,
        feed_forward: 64,
        heads: 1,
        kv_heads: 1,
        head: 256,
        rope: 64,
        rope_sections: [16, 16, 0, 0],
        rope_base: 10_000.0,
        epsilon: 1e-6,
        ssm_head: 16,
        ssm_keys: 1,
        ssm_values: 2,
        convolution: 4,
    };
    let make_weight = |name: &str, cols: usize, rows: usize| -> (String, Tensor) {
        let bytes = vec![0_u8; cols * rows * size_of::<f32>()];
        (
            name.to_owned(),
            Tensor {
                name: name.to_owned(),
                dimensions: vec![cols, rows],
                kind: 0,
                data: TensorBytes::Shared(Arc::from(bytes)),
            },
        )
    };
    let base_metadata = |weight_names: Vec<String>| -> Metadata {
        [
            ("prism.hadamard.version", MetadataValue::U64(1)),
            ("prism.hadamard.block_size", MetadataValue::U64(16)),
            (
                "prism.hadamard.transform",
                MetadataValue::String("normalized-sylvester-walsh-hadamard".to_owned()),
            ),
            (
                "prism.hadamard.axis",
                MetadataValue::String("input-last-dimension".to_owned()),
            ),
            (
                "prism.hadamard.sign_mode",
                MetadataValue::String("identity".to_owned()),
            ),
            (
                "prism.hadamard.weight_names",
                MetadataValue::Array(MetadataArray::String(weight_names)),
            ),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect()
    };

    let mut tensors = BTreeMap::new();
    let (name0, t0) = make_weight("blk.0.ffn_gate.weight", 32, 64);
    tensors.insert(name0, t0);

    // Unloaded MTP block 1 (layer_count = 1, block_count = 2) is skipped cleanly.
    let model_ok = Model {
        identity: "hadamard-mtp-skip-ok".to_owned(),
        metadata: base_metadata(vec![
            "blk.0.ffn_gate.weight".to_owned(),
            "blk.1.nextn.draft_head.weight".to_owned(),
            "blk.1.ffn_gate.weight".to_owned(),
        ]),
        tensors: tensors.clone(),
    };
    let transforms = Transforms::read(&model_ok, &geometry, 1, 2)?;
    assert_eq!(transforms.weights.len(), 1);
    assert!(transforms.weights.contains("blk.0.ffn_gate.weight"));

    // With MTP enabled/absent (layer_count == block_count == 2), missing blk.1 weight fails.
    assert!(Transforms::read(&model_ok, &geometry, 2, 2).is_err());

    // Missing active-layer weight still fails.
    let model_missing_active = Model {
        identity: "hadamard-missing-active".to_owned(),
        metadata: base_metadata(vec![
            "blk.0.ffn_gate.weight".to_owned(),
            "blk.0.ffn_up.weight".to_owned(),
        ]),
        tensors: tensors.clone(),
    };
    assert!(Transforms::read(&model_missing_active, &geometry, 1, 2).is_err());

    // Out-of-range block index fails even when MTP block exists.
    let model_oob = Model {
        identity: "hadamard-oob".to_owned(),
        metadata: base_metadata(vec![
            "blk.0.ffn_gate.weight".to_owned(),
            "blk.2.nextn.draft_head.weight".to_owned(),
        ]),
        tensors: tensors.clone(),
    };
    assert!(Transforms::read(&model_oob, &geometry, 1, 2).is_err());

    // Duplicate skipped MTP entry still fails.
    let model_dup = Model {
        identity: "hadamard-dup-mtp".to_owned(),
        metadata: base_metadata(vec![
            "blk.0.ffn_gate.weight".to_owned(),
            "blk.1.nextn.draft_head.weight".to_owned(),
            "blk.1.nextn.draft_head.weight".to_owned(),
        ]),
        tensors,
    };
    assert!(Transforms::read(&model_dup, &geometry, 1, 2).is_err());
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Comprehensive parity sweep across zero/vanilla/norm-preserving/mid-band decode, tiled prefill, folded verification, alignment trace, and stacked DaisyRose."
)]
fn qwen35_residual_projection_decode_prefill_folded_trellis_and_daisyrose_parity() -> Result<()> {
    use crate::model::lora::{
        MultiRankAdapter, MultiRankPolicy, ResidualProjection, ResidualProjectionConfig,
        ResidualProjectionSites,
    };

    let emb = 32_usize;
    let vocab = 64_usize;
    let raw_vec: Vec<f32> = (0..emb)
        .map(|idx| if idx % 3 == 0 { 1.0 } else { -0.5 })
        .collect();
    let norm = raw_vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    let unit_bytes: Vec<u8> = raw_vec
        .iter()
        .flat_map(|&v| (v / norm).to_le_bytes())
        .collect();
    let residual_dir = ResidualProjection::from_bytes(&unit_bytes, emb)?;

    let raw_mr = build_trellis_heterogeneous_multi_rank_model();

    for banded_embed in [false, true] {
        let (m_base, _) = build_four_layer_trellis_test_models(banded_embed)?;
        let (m_rp, _) = build_four_layer_trellis_test_models(banded_embed)?;
        let (m_tiled, _) = build_four_layer_trellis_test_models(banded_embed)?;
        let (m_fold, _) = build_four_layer_trellis_test_models(banded_embed)?;
        let (m_stacked_seq, _) = build_four_layer_trellis_test_models(banded_embed)?;
        let (m_stacked_tiled, _) = build_four_layer_trellis_test_models(banded_embed)?;

        let mr =
            MultiRankAdapter::from_model(&m_stacked_seq, &raw_mr, MultiRankPolicy::NpuFriendly)?;

        let mut base_dec = super::Qwen35::with_adapters_and_kv(
            m_base,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?;
        let mut rp_dec = super::Qwen35::with_adapters_and_kv(
            m_rp,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(residual_dir.clone(), ResidualProjectionConfig::disabled())?;

        // 1. alpha = 0.0 matches unadapted model bit-for-bit on sequential decode and tiled verify.
        let base_logits = crate::Decoder::evaluate(&mut base_dec, 5)?;
        let rp_zero_logits = crate::Decoder::evaluate(&mut rp_dec, 5)?;
        assert_eq!(
            base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            rp_zero_logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );

        // 2. Compare sequential decode vs tiled verification & folded verification for:
        //    vanilla alpha=1.0, norm-preserving alpha=1.0, and mid-band layer 1..=2.
        let configs = [
            ResidualProjectionConfig {
                alpha: 1.0,
                norm_preserving: false,
                layer_min: None,
                layer_max: None,
                sites: ResidualProjectionSites::ALL,
                threshold: None,
            },
            ResidualProjectionConfig {
                alpha: 1.0,
                norm_preserving: true,
                layer_min: None,
                layer_max: None,
                sites: ResidualProjectionSites::ALL,
                threshold: None,
            },
            ResidualProjectionConfig {
                alpha: 1.0,
                norm_preserving: true,
                layer_min: Some(1),
                layer_max: Some(2),
                sites: ResidualProjectionSites::ALL,
                threshold: None,
            },
        ];

        let mut tiled_base = super::Qwen35::with_adapters_and_kv(
            m_tiled,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(residual_dir.clone(), ResidualProjectionConfig::disabled())?;
        let scratch = tiled_base.tiled_prefill_scratch_bytes(8)?;
        tiled_base = tiled_base.with_tiled_prefill(8, scratch)?;
        let vscratch = tiled_base.tiled_verification_scratch_bytes()?;
        let mut tiled_dec = tiled_base.with_tiled_verification(vscratch)?;

        let mut fold_base = super::Qwen35::with_adapters_and_kv(
            m_fold,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(residual_dir.clone(), ResidualProjectionConfig::disabled())?;
        let fscratch = fold_base.tiled_prefill_scratch_bytes(8)?;
        fold_base = fold_base.with_tiled_prefill(8, fscratch)?;
        let fold_verify_scratch = fold_base.tiled_verification_scratch_bytes()?;
        let mut fold_dec = fold_base.with_tiled_verification(fold_verify_scratch)?;

        let prompt = [1_u32, 5, 19, 31, 42];
        for cfg in configs {
            rp_dec.reset_with_residual_projection(cfg)?;
            tiled_dec.reset_with_residual_projection(cfg)?;
            fold_dec.reset_with_residual_projection(cfg)?;

            let mut seq_all = Vec::with_capacity(prompt.len());
            for &tok in &prompt {
                seq_all.push(crate::Decoder::evaluate(&mut rp_dec, tok)?);
            }

            let mut tiled_rows = vec![Vec::new(); prompt.len()];
            tiled_dec.evaluate_verification_block(&prompt, &mut tiled_rows, &|| Ok(()))?;

            let mut fold_rows = Vec::new();
            fold_dec.evaluate_verification_block_folded(
                &[],
                &prompt[..3],
                &mut fold_rows,
                &|| Ok(()),
            )?;
            fold_dec.commit_folded_verification(3)?;
            fold_dec.flush_folded_verification(&|| Ok(()))?;
            let fold_tail = crate::Decoder::evaluate(&mut fold_dec, prompt[3])?;

            assert_eq!(seq_all[4].len(), vocab);
            for (tok_idx, (seq_row, tiled_row)) in seq_all.iter().zip(tiled_rows.iter()).enumerate()
            {
                for (i, (&s, &t)) in seq_row.iter().zip(tiled_row.iter()).enumerate() {
                    assert!(
                        (s - t).abs() <= 1e-3,
                        "banded={banded_embed} tok_idx={tok_idx} logit={i}: seq={s} vs tiled={t}"
                    );
                }
            }
            for (i, (&s, &f)) in seq_all[3].iter().zip(fold_tail.iter()).enumerate() {
                assert!(
                    (s - f).abs() <= 1e-3,
                    "banded={banded_embed} folded tail logit={i}: seq={s} vs fold={f}"
                );
            }
        }

        // 3. Checkpoint isolation & stacked MultiRankAdapter + ResidualProjection parity.
        rp_dec.reset_with_residual_projection(configs[0])?;
        let cp_cfg0 = crate::Decoder::checkpoint(&rp_dec)?;
        rp_dec.reset_with_residual_projection(configs[1])?;
        assert!(crate::Decoder::restore(&mut rp_dec, &cp_cfg0).is_err());

        let stacked_cfg = configs[1];
        let mut stacked_seq = super::Qwen35::with_adapters_and_kv(
            m_stacked_seq,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            Some((mr.clone(), 1.0)),
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(residual_dir.clone(), stacked_cfg)?;
        let mut stacked_tiled = super::Qwen35::with_adapters_and_kv(
            m_stacked_tiled,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            Some((mr, 1.0)),
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(residual_dir.clone(), stacked_cfg)?;
        let stacked_scratch = stacked_tiled.tiled_prefill_scratch_bytes(8)?;
        stacked_tiled = stacked_tiled.with_tiled_prefill(8, stacked_scratch)?;
        let svscratch = stacked_tiled.tiled_verification_scratch_bytes()?;
        let mut stacked_tiled = stacked_tiled.with_tiled_verification(svscratch)?;

        for &tok in &prompt[..prompt.len() - 1] {
            crate::Decoder::ingest(&mut stacked_seq, tok)?;
        }
        let seq_last = crate::Decoder::evaluate(&mut stacked_seq, prompt[prompt.len() - 1])?;
        let mut tiled_last = vec![Vec::new(); prompt.len()];
        stacked_tiled.evaluate_verification_block(&prompt, &mut tiled_last, &|| Ok(()))?;
        for (i, (&s, &t)) in seq_last
            .iter()
            .zip(tiled_last[prompt.len() - 1].iter())
            .enumerate()
        {
            assert!(
                (s - t).abs() <= 1e-3,
                "stacked MR+RP banded={banded_embed} logit={i}: seq={s} vs tiled={t}"
            );
        }

        // 4. Alignment probe records embedding and all 4 layer alignments cleanly.
        crate::Decoder::reset(&mut stacked_seq)?;
        let mut probe_logits = Vec::new();
        let trace = stacked_seq.evaluate_with_residual_alignment(
            7,
            &residual_dir,
            Some(&mut probe_logits),
        )?;
        assert_eq!(trace.layers.len(), 4);
        assert!(trace.embedding.is_finite());
        assert!(trace.layers.iter().all(|v| v.is_finite() && *v <= 1.0001));
        assert!(
            trace.layers[3] < 1e-4,
            "final projected residual should be ~orthogonal"
        );
    }
    Ok(())
}

#[test]
fn qwen35_residual_projection_threshold_identity_and_bypass() -> Result<()> {
    use crate::model::lora::{
        ResidualProjection, ResidualProjectionConfig, ResidualProjectionSites,
    };

    let emb = 32_usize;
    let mut dir = vec![0.0_f32; emb];
    dir[0] = 1.0;
    let dir_bytes: Vec<u8> = dir.iter().flat_map(|v| v.to_le_bytes()).collect();
    let residual_dir = ResidualProjection::from_bytes(&dir_bytes, emb)?;

    let (m_base, _) = build_four_layer_trellis_test_models(false)?;
    let (m_none, _) = build_four_layer_trellis_test_models(false)?;
    let (m_tau_high, _) = build_four_layer_trellis_test_models(false)?;
    let (m_tau_zero, _) = build_four_layer_trellis_test_models(false)?;

    let base_cfg = ResidualProjectionConfig {
        alpha: 1.0,
        norm_preserving: false,
        layer_min: None,
        layer_max: None,
        sites: ResidualProjectionSites::ALL,
        threshold: None,
    };
    let high_tau_cfg = ResidualProjectionConfig {
        threshold: Some(1000.0),
        ..base_cfg
    };
    let zero_tau_cfg = ResidualProjectionConfig {
        threshold: Some(0.0),
        ..base_cfg
    };

    let mut base_dec = super::Qwen35::with_adapters_and_kv(
        m_base,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?;
    let mut none_dec = super::Qwen35::with_adapters_and_kv(
        m_none,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?
    .with_residual_projection(residual_dir.clone(), base_cfg)?;
    let mut high_dec = super::Qwen35::with_adapters_and_kv(
        m_tau_high,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?
    .with_residual_projection(residual_dir.clone(), high_tau_cfg)?;
    let mut zero_dec = super::Qwen35::with_adapters_and_kv(
        m_tau_zero,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?
    .with_residual_projection(residual_dir, zero_tau_cfg)?;

    // threshold: None preserves exact :residual-proj-v1: identity without :tau:
    assert!(none_dec.identity.contains(":residual-proj-v1:"));
    assert!(!none_dec.identity.contains(":tau:"));
    assert!(high_dec.identity.contains(":tau:"));
    assert_ne!(none_dec.identity, zero_dec.identity);

    // Checkpoint isolation between threshold=None and threshold=Some(0.0)
    let cp_none = crate::Decoder::checkpoint(&none_dec)?;
    assert!(crate::Decoder::restore(&mut zero_dec, &cp_none).is_err());

    // Very high threshold (1000.0) keeps hidden states below tau -> bit-exact match with base model
    let base_logits = crate::Decoder::evaluate(&mut base_dec, 5)?;
    let high_logits = crate::Decoder::evaluate(&mut high_dec, 5)?;
    assert_eq!(
        base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        high_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    let _none_logits = crate::Decoder::evaluate(&mut none_dec, 5)?;
    Ok(())
}

#[test]
fn qwen35_residual_projection_v2_bundle_decode_prefill_and_rollback_parity() -> Result<()> {
    use crate::model::lora::{
        ResidualProjection, ResidualProjectionConfig, ResidualProjectionSites,
        ResidualSteeringBundle, ResidualSteeringEntry,
    };

    let emb = 32_usize;
    let mut d0 = vec![0.0_f32; emb];
    d0[0] = 1.0;
    let mut d1 = vec![0.0_f32; emb];
    d1[1] = 1.0;
    let mut gate = vec![0.0_f32; emb];
    gate[2] = 1.0;
    let sites = ResidualProjectionSites {
        token_embd: false,
        attn_output: true,
        ssm_out: false,
        ffn_down: true,
    };
    let e1 = ResidualSteeringEntry::new(
        1,
        sites,
        true,
        vec![1.0, 0.5],
        vec![0.0, 0.0],
        vec![d0.clone(), d1],
        Some((-100.0, gate)),
    )?;
    let e3 = ResidualSteeringEntry::new(3, sites, false, vec![1.0], vec![0.0], vec![d0], None)?;
    let bundle = ResidualSteeringBundle::from_entries(emb, 4, true, 0, vec![e1, e3])?;
    let v2_proj = ResidualProjection::from_bytes_auto(&bundle.to_bytes()?, emb, 4)?;
    assert!(v2_proj.is_bundle_v2());

    let (m_seq, _) = build_four_layer_trellis_test_models(false)?;
    let (m_tiled, _) = build_four_layer_trellis_test_models(false)?;
    let cfg = ResidualProjectionConfig {
        alpha: 1.0,
        norm_preserving: true,
        ..ResidualProjectionConfig::disabled()
    };
    let mut seq_dec = super::Qwen35::with_adapters_and_kv(
        m_seq,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?
    .with_residual_projection(v2_proj.clone(), cfg)?;
    assert!(seq_dec.residual_projection_is_v2());
    assert!(seq_dec.identity.contains(":residual-proj-v2:"));
    let bad_tau = ResidualProjectionConfig {
        threshold: Some(0.5),
        ..cfg
    };
    assert!(seq_dec.reset_with_residual_projection(bad_tau).is_err());

    let mut tiled_base = super::Qwen35::with_adapters_and_kv(
        m_tiled,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?
    .with_residual_projection(v2_proj, cfg)?;
    let scratch = tiled_base.tiled_prefill_scratch_bytes(8)?;
    tiled_base = tiled_base.with_tiled_prefill(8, scratch)?;
    let vscratch = tiled_base.tiled_verification_scratch_bytes()?;
    let mut tiled_dec = tiled_base.with_tiled_verification(vscratch)?;

    let prompt = [1_u32, 5, 19, 31];
    let mut seq_all = Vec::with_capacity(prompt.len());
    for &tok in &prompt {
        seq_all.push(crate::Decoder::evaluate(&mut seq_dec, tok)?);
    }
    let mut tiled_rows = vec![Vec::new(); prompt.len()];
    tiled_dec.evaluate_verification_block(&prompt, &mut tiled_rows, &|| Ok(()))?;
    for (tok_idx, (seq_row, tiled_row)) in seq_all.iter().zip(tiled_rows.iter()).enumerate() {
        for (i, (&s, &t)) in seq_row.iter().zip(tiled_row.iter()).enumerate() {
            assert!(
                (s - t).abs() <= 1e-3,
                "v2 bundle tok_idx={tok_idx} logit={i}: seq={s} vs tiled={t}"
            );
        }
    }

    let cp = crate::Decoder::checkpoint(&seq_dec)?;
    let after = crate::Decoder::evaluate(&mut seq_dec, 9)?;
    crate::Decoder::restore(&mut seq_dec, &cp)?;
    let resumed = crate::Decoder::evaluate(&mut seq_dec, 9)?;
    assert_eq!(
        after.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        resumed.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies adaptive withdrawal across prefill, decode steps, tiled verification, and checkpoint rollback."
)]
fn qwen35_residual_projection_v2_adaptive_withdrawal_and_rollback() -> Result<()> {
    use crate::model::lora::{
        ResidualProjection, ResidualProjectionConfig, ResidualProjectionSites,
        ResidualSteeringBundle, ResidualSteeringEntry,
    };

    let emb = 32_usize;
    let mut d0 = vec![0.0_f32; emb];
    d0[0] = 1.0;
    let sites = ResidualProjectionSites {
        token_embd: false,
        attn_output: true,
        ssm_out: false,
        ffn_down: true,
    };
    let make_proj = |withdrawal_tokens: u32| -> Result<ResidualProjection> {
        let e1 = ResidualSteeringEntry::new(
            1,
            sites,
            false,
            vec![1.0],
            vec![0.0],
            vec![d0.clone()],
            None,
        )?;
        let e3 = ResidualSteeringEntry::new(
            3,
            sites,
            false,
            vec![1.0],
            vec![0.0],
            vec![d0.clone()],
            None,
        )?;
        let bundle =
            ResidualSteeringBundle::from_entries(emb, 4, false, withdrawal_tokens, vec![e1, e3])?;
        ResidualProjection::from_bytes_auto(&bundle.to_bytes()?, emb, 4)
    };

    let withdraw_proj = make_proj(2)?;
    let always_proj = make_proj(0)?;
    let cfg = ResidualProjectionConfig {
        alpha: 1.0,
        norm_preserving: false,
        ..ResidualProjectionConfig::disabled()
    };

    let (m_base, _) = build_four_layer_trellis_test_models(false)?;
    let (m_withdraw, _) = build_four_layer_trellis_test_models(false)?;
    let (m_always, _) = build_four_layer_trellis_test_models(false)?;
    let (m_tiled, _) = build_four_layer_trellis_test_models(false)?;

    let mut base_dec = super::Qwen35::with_adapters_and_kv(
        m_base,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?;
    let mut withdraw_dec = super::Qwen35::with_adapters_and_kv(
        m_withdraw,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?
    .with_residual_projection(withdraw_proj.clone(), cfg)?;
    let mut always_dec = super::Qwen35::with_adapters_and_kv(
        m_always,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?
    .with_residual_projection(always_proj, cfg)?;
    let mut tiled_base = super::Qwen35::with_adapters_and_kv(
        m_tiled,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?
    .with_residual_projection(withdraw_proj, cfg)?;
    let scratch = tiled_base.tiled_prefill_scratch_bytes(8)?;
    tiled_base = tiled_base.with_tiled_prefill(8, scratch)?;
    let vscratch = tiled_base.tiled_verification_scratch_bytes()?;
    let mut tiled_dec = tiled_base.with_tiled_verification(vscratch)?;

    // 1. Direct boundary check: decode_step = Some(2) >= withdrawal_tokens(2) matches unadapted base bit-exactly.
    withdraw_dec.set_decode_step(Some(2));
    let base_direct = crate::Decoder::evaluate(&mut base_dec, 5)?;
    let withdrawn_direct = crate::Decoder::evaluate(&mut withdraw_dec, 5)?;
    assert_eq!(withdraw_dec.decode_step(), Some(3));
    assert_eq!(
        base_direct.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        withdrawn_direct
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    crate::Decoder::reset(&mut base_dec)?;
    crate::Decoder::reset(&mut withdraw_dec)?;
    assert_eq!(withdraw_dec.decode_step(), None);

    // 2. Full turn: 3-token prefill (decode_step=None -> steers even though prompt_len=3 > 2),
    //    then decode steps 0, 1 (steer) and 2, 3 (withdraw).
    let prompt = [1_u32, 5, 19];
    withdraw_dec.begin_decode_turn(prompt.len());
    tiled_dec.begin_decode_turn(prompt.len());
    for &tok in &prompt {
        assert_eq!(withdraw_dec.decode_step(), None);
        let w = crate::Decoder::evaluate(&mut withdraw_dec, tok)?;
        let a = crate::Decoder::evaluate(&mut always_dec, tok)?;
        let b = crate::Decoder::evaluate(&mut base_dec, tok)?;
        assert_eq!(
            w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_ne!(
            w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    let mut tiled_prefill_logits = Vec::new();
    tiled_dec.ingest_prefill_block_and_evaluate_last_into(
        &prompt,
        &mut tiled_prefill_logits,
        &|| Ok(()),
    )?;
    assert_eq!(withdraw_dec.decode_step(), Some(0));
    assert_eq!(tiled_dec.decode_step(), Some(0));

    // Decode step 0 and 1: steered (matches always_dec bit-exactly).
    let step0_w = crate::Decoder::evaluate(&mut withdraw_dec, 7)?;
    let step0_a = crate::Decoder::evaluate(&mut always_dec, 7)?;
    assert_eq!(withdraw_dec.decode_step(), Some(1));
    assert_eq!(
        step0_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        step0_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    let cp_step1 = crate::Decoder::checkpoint(&withdraw_dec)?;
    let step1_w = crate::Decoder::evaluate(&mut withdraw_dec, 11)?;
    let step1_a = crate::Decoder::evaluate(&mut always_dec, 11)?;
    assert_eq!(withdraw_dec.decode_step(), Some(2));
    assert_eq!(
        step1_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        step1_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Decode step 2 and 3: withdrawn (diverges from always_dec).
    let cp_step2 = crate::Decoder::checkpoint(&withdraw_dec)?;
    let step2_w = crate::Decoder::evaluate(&mut withdraw_dec, 13)?;
    let step2_a = crate::Decoder::evaluate(&mut always_dec, 13)?;
    assert_eq!(withdraw_dec.decode_step(), Some(3));
    assert_ne!(
        step2_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        step2_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let step3_w = crate::Decoder::evaluate(&mut withdraw_dec, 17)?;
    assert_eq!(withdraw_dec.decode_step(), Some(4));

    // Tiled verification across [7, 11, 13, 17] matches sequential steering (steps 0..2) and withdrawal (steps 2..4).
    let mut tiled_rows = vec![Vec::new(); 4];
    tiled_dec.evaluate_verification_block(&[7, 11, 13, 17], &mut tiled_rows, &|| Ok(()))?;
    assert_eq!(tiled_dec.decode_step(), Some(4));
    for (idx, (seq_row, tiled_row)) in [step0_w, step1_w.clone(), step2_w.clone(), step3_w]
        .iter()
        .zip(tiled_rows.iter())
        .enumerate()
    {
        for (i, (&s, &t)) in seq_row.iter().zip(tiled_row.iter()).enumerate() {
            assert!(
                (s - t).abs() <= 1e-3,
                "adaptive withdrawal tiled parity step={idx} logit={i}: seq={s} vs tiled={t}"
            );
        }
    }

    // 3. Rollback restoration: restoring cp_step1 re-enables steering at step 1, and restoring cp_step2 withdraws at step 2.
    crate::Decoder::restore(&mut withdraw_dec, &cp_step1)?;
    assert_eq!(withdraw_dec.decode_step(), Some(1));
    let resumed_step1 = crate::Decoder::evaluate(&mut withdraw_dec, 11)?;
    assert_eq!(
        resumed_step1
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        step1_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    crate::Decoder::restore(&mut withdraw_dec, &cp_step2)?;
    assert_eq!(withdraw_dec.decode_step(), Some(2));
    let resumed_step2 = crate::Decoder::evaluate(&mut withdraw_dec, 13)?;
    assert_eq!(
        resumed_step2
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        step2_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies v2 TokenEmbd site bit application, bit-exact bypass when unset, adaptive withdrawal, and default_norm_preserving."
)]
fn qwen35_residual_projection_v2_token_embd_site_bit_and_norm_preserving_default() -> Result<()> {
    use crate::model::lora::{
        ResidualProjection, ResidualProjectionConfig, ResidualProjectionSites,
        ResidualSteeringBundle, ResidualSteeringEntry,
    };

    let emb = 32_usize;
    let mut d0 = vec![0.0_f32; emb];
    d0[0] = 1.0;

    let embd_sites = ResidualProjectionSites {
        token_embd: true,
        attn_output: false,
        ssm_out: false,
        ffn_down: false,
    };
    let ffn_only_sites = ResidualProjectionSites {
        token_embd: false,
        attn_output: false,
        ssm_out: false,
        ffn_down: true,
    };

    let make_proj = |sites: ResidualProjectionSites,
                     default_np: bool,
                     withdrawal_tokens: u32|
     -> Result<ResidualProjection> {
        let entry = ResidualSteeringEntry::new(
            0,
            sites,
            false,
            vec![1.0],
            vec![0.0],
            vec![d0.clone()],
            None,
        )?;
        let bundle = ResidualSteeringBundle::from_entries(
            emb,
            4,
            default_np,
            withdrawal_tokens,
            vec![entry],
        )?;
        ResidualProjection::from_bytes_auto(&bundle.to_bytes()?, emb, 4)
    };

    let embd_proj = make_proj(embd_sites, true, 2)?;
    let ffn_proj = make_proj(ffn_only_sites, false, 0)?;
    let cfg = ResidualProjectionConfig {
        alpha: 1.0,
        norm_preserving: true,
        ..ResidualProjectionConfig::disabled()
    };

    let (m_base, _) = build_four_layer_trellis_test_models(false)?;
    let (m_embd, _) = build_four_layer_trellis_test_models(false)?;
    let (m_tiled, _) = build_four_layer_trellis_test_models(false)?;
    let (m_ffn, _) = build_four_layer_trellis_test_models(false)?;

    let mut base_dec = super::Qwen35::with_adapters_and_kv(
        m_base,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?;
    let mut embd_dec = super::Qwen35::with_adapters_and_kv(
        m_embd,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?
    .with_residual_projection(embd_proj.clone(), cfg)?;
    let mut ffn_dec = super::Qwen35::with_adapters_and_kv(
        m_ffn,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?
    .with_residual_projection(
        ffn_proj,
        ResidualProjectionConfig {
            norm_preserving: false,
            ..cfg
        },
    )?;

    assert!(!base_dec.residual_projection_default_norm_preserving());
    assert!(embd_dec.residual_projection_default_norm_preserving());
    assert!(!ffn_dec.residual_projection_default_norm_preserving());

    // 1. Embedding lookup with TokenEmbd bit 0 unset bypasses embedding residual bit-exactly;
    //    with TokenEmbd bit 0 set steers embedding residual and matches tiled prefill.
    base_dec.embed_token_hidden(5)?;
    ffn_dec.embed_token_hidden(5)?;
    embd_dec.embed_token_hidden(5)?;
    assert_eq!(
        base_dec
            .workspace
            .hidden
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        ffn_dec
            .workspace
            .hidden
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_ne!(
        base_dec
            .workspace
            .hidden
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        embd_dec
            .workspace
            .hidden
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );

    let mut tiled_base = super::Qwen35::with_adapters_and_kv(
        m_tiled,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?
    .with_residual_projection(embd_proj, cfg)?;
    let scratch = tiled_base.tiled_prefill_scratch_bytes(8)?;
    tiled_base = tiled_base.with_tiled_prefill(8, scratch)?;
    let vscratch = tiled_base.tiled_verification_scratch_bytes()?;
    let mut tiled_dec = tiled_base.with_tiled_verification(vscratch)?;

    let prompt = [1_u32, 5, 19];
    let mut seq_rows = Vec::with_capacity(prompt.len());
    for &tok in &prompt {
        seq_rows.push(crate::Decoder::evaluate(&mut embd_dec, tok)?);
    }
    let mut tiled_rows = vec![Vec::new(); prompt.len()];
    tiled_dec.evaluate_verification_block(&prompt, &mut tiled_rows, &|| Ok(()))?;
    for (tok_idx, (seq_row, tiled_row)) in seq_rows.iter().zip(tiled_rows.iter()).enumerate() {
        for (i, (&s, &t)) in seq_row.iter().zip(tiled_row.iter()).enumerate() {
            assert!(
                (s - t).abs() <= 1e-3,
                "v2 TokenEmbd tok_idx={tok_idx} logit={i}: seq={s} vs tiled={t}"
            );
        }
    }

    // 2. Adaptive withdrawal also gates TokenEmbd bit 0 when decode_step >= withdrawal_tokens.
    crate::Decoder::reset(&mut base_dec)?;
    crate::Decoder::reset(&mut embd_dec)?;
    embd_dec.set_decode_step(Some(2));
    let base_withdrawn = crate::Decoder::evaluate(&mut base_dec, 5)?;
    let embd_withdrawn = crate::Decoder::evaluate(&mut embd_dec, 5)?;
    assert_eq!(
        base_withdrawn
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        embd_withdrawn
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn qwen35_residual_projection_v2_metadata_and_threshold_rejection() -> Result<()> {
    use crate::model::lora::{
        ResidualProjection, ResidualProjectionConfig, ResidualProjectionSites,
        ResidualSteeringBundle, ResidualSteeringEntry,
    };

    let emb = 32_usize;
    let mut d0 = vec![0.0_f32; emb];
    d0[0] = 1.0;
    let v1_bytes: Vec<u8> = d0.iter().flat_map(|v| v.to_le_bytes()).collect();
    let v1_proj = ResidualProjection::from_bytes(&v1_bytes, emb)?;

    let entry = ResidualSteeringEntry::new(
        0,
        ResidualProjectionSites::ALL,
        false,
        vec![1.0],
        vec![0.0],
        vec![d0],
        None,
    )?;
    let bundle = ResidualSteeringBundle::from_entries(emb, 4, true, 0, vec![entry])?;
    let v2_proj = ResidualProjection::from_bytes_auto(&bundle.to_bytes()?, emb, 4)?;

    let (m_base, _) = build_four_layer_trellis_test_models(false)?;
    let (m_v1, _) = build_four_layer_trellis_test_models(false)?;
    let (m_v2, _) = build_four_layer_trellis_test_models(false)?;
    let (m_v2_bad, _) = build_four_layer_trellis_test_models(false)?;

    let base_dec = super::Qwen35::with_adapters_and_kv(
        m_base,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?;
    assert!(!base_dec.residual_projection_is_v2());
    assert!(!base_dec.residual_projection_default_norm_preserving());

    let tau_cfg = ResidualProjectionConfig {
        alpha: 1.0,
        norm_preserving: false,
        threshold: Some(0.25),
        ..ResidualProjectionConfig::disabled()
    };
    let v1_dec = super::Qwen35::with_adapters_and_kv(
        m_v1,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?
    .with_residual_projection(v1_proj, tau_cfg)?;
    assert!(!v1_dec.residual_projection_is_v2());
    assert!(!v1_dec.residual_projection_default_norm_preserving());

    // v2 rejects global threshold at attachment and reset_with_residual_projection.
    assert!(
        super::Qwen35::with_adapters_and_kv(
            m_v2_bad,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )?
        .with_residual_projection(v2_proj.clone(), tau_cfg)
        .is_err()
    );
    let mut v2_dec = super::Qwen35::with_adapters_and_kv(
        m_v2,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?
    .with_residual_projection(v2_proj, ResidualProjectionConfig::disabled())?;
    assert!(v2_dec.residual_projection_is_v2());
    assert!(v2_dec.residual_projection_default_norm_preserving());
    assert!(v2_dec.reset_with_residual_projection(tau_cfg).is_err());
    Ok(())
}

#[test]
fn qwen35_residual_projection_forward_capture_sb2cap01_roundtrip() -> Result<()> {
    let (model, _) = build_four_layer_trellis_test_models(false)?;
    let mut dec = super::Qwen35::with_adapters_and_kv(
        model,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Auto,
        None,
        super::KvCachePolicy::Rotated4,
    )?;
    let tokens = [2_u32, 7, 13];
    let layers = [0_usize, 2, 3];
    let positions = [1_usize, 2];

    let capture = dec.forward_with_residual_capture(&tokens, &layers, &positions)?;
    assert_eq!(capture.dim(), 32);
    assert_eq!(capture.num_layers(), 4);
    assert_eq!(capture.layer_indices(), &layers);
    assert_eq!(capture.token_count(), 2);
    assert_eq!(capture.vectors().len(), 2 * 3 * 32);
    for tok_slot in 0..2 {
        for layer_slot in 0..3 {
            let vec = capture
                .vector(tok_slot, layer_slot)
                .ok_or_else(|| crate::invalid("missing captured vector"))?;
            assert_eq!(vec.len(), 32);
            assert!(vec.iter().all(|v| v.is_finite()));
            assert!(vec.iter().any(|&v| v != 0.0));
        }
    }

    let bytes = capture.to_bytes()?;
    assert_eq!(&bytes[0..8], b"SB2CAP01");
    let parsed = super::ResidualCapture::from_bytes(&bytes)?;
    assert_eq!(parsed, capture);

    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(super::ResidualCapture::from_bytes(&trailing).is_err());
    assert!(super::ResidualCapture::from_bytes(&bytes[..bytes.len() - 1]).is_err());

    // Reject invalid capture arguments without mutating decoder position
    let pos_before = dec.position;
    assert!(
        dec.forward_with_residual_capture(&tokens, &[2, 1], &[2])
            .is_err()
    );
    assert!(
        dec.forward_with_residual_capture(&tokens, &[0], &[3])
            .is_err()
    );
    assert_eq!(dec.position, pos_before);
    Ok(())
}

#[test]
fn qwen35_residual_capture_writers_reconstruct_blocks_and_preserve_state() -> Result<()> {
    use super::{Qwen35, ResidualCapture, ResidualCaptureSite};
    use crate::Decoder as _;

    let make_graph = || {
        Qwen35::with_adapters_and_kv(
            build_four_layer_trellis_test_models(false)?.0,
            32,
            MAX_STATE_BYTES,
            super::MatvecBackend::Auto,
            None,
            super::KvCachePolicy::Rotated4,
        )
    };
    let state_bits = |decoder: &Qwen35| -> Result<Vec<u32>> {
        let mut bits = Vec::new();
        decoder.visit_state(&mut |_, _, row| {
            bits.extend(row.iter().map(|v| v.to_bits()));
            Ok(())
        })?;
        Ok(bits)
    };
    let tokens = [2, 7, 13];
    let layers = [0, 1, 2, 3];
    let positions = [0, 2];
    let mut baseline = make_graph()?;
    for token in tokens {
        baseline.ingest(token)?;
    }
    let expected = state_bits(&baseline)?;
    let continuation = baseline.evaluate(11)?;
    let capture = |site| -> Result<ResidualCapture> {
        let mut decoder = make_graph()?;
        let rows = decoder.forward_with_residual_capture_at(&tokens, &layers, &positions, site)?;
        assert_eq!(rows, ResidualCapture::from_bytes(&rows.to_bytes()?)?);
        assert_eq!(decoder.position, tokens.len());
        assert_eq!(state_bits(&decoder)?, expected);
        assert_eq!(decoder.evaluate(11)?, continuation);
        Ok(rows)
    };
    let attention = capture(ResidualCaptureSite::Attention)?;
    let down = capture(ResidualCaptureSite::FfnDown)?;
    let post = capture(ResidualCaptureSite::PostBlock)?;
    let mut reference = make_graph()?;
    assert_eq!(
        post,
        reference.forward_with_residual_capture(&tokens, &layers, &positions)?
    );
    for (slot, pos) in positions.into_iter().enumerate() {
        reference.embed_token_hidden(usize::try_from(tokens[pos])?)?;
        let mut input = reference.workspace.hidden.as_slice();
        for layer in layers {
            let a = attention
                .vector(slot, layer)
                .ok_or_else(|| crate::invalid("missing attention writer"))?;
            let f = down
                .vector(slot, layer)
                .ok_or_else(|| crate::invalid("missing FFN writer"))?;
            let output = post
                .vector(slot, layer)
                .ok_or_else(|| crate::invalid("missing output"))?;
            for i in 0..input.len() {
                assert_eq!((input[i] + a[i] + f[i]).to_bits(), output[i].to_bits());
            }
            input = output;
        }
    }
    Ok(())
}

#[test]
fn qwen35_residual_capture_writers_precede_their_own_steering() -> Result<()> {
    use super::{Qwen35, ResidualCaptureSite};
    use crate::model::lora::{
        ResidualProjection, ResidualProjectionConfig, ResidualProjectionSites,
    };

    let make_graph = || Qwen35::new(build_four_layer_trellis_test_models(false)?.0, 32);
    for (site, mask, layer) in [
        (ResidualCaptureSite::Attention, 4, 0),
        (ResidualCaptureSite::Attention, 2, 3),
        (ResidualCaptureSite::FfnDown, 8, 3),
    ] {
        let config = ResidualProjectionConfig {
            alpha: 1.0,
            sites: ResidualProjectionSites::from_mask(mask)?,
            layer_min: Some(layer),
            layer_max: Some(layer),
            ..ResidualProjectionConfig::disabled()
        };
        let baseline =
            make_graph()?.forward_with_residual_capture_at(&[5], &[layer], &[0], site)?;
        let index = baseline
            .vectors()
            .iter()
            .position(|&v| v != 0.0)
            .ok_or_else(|| crate::invalid("no nonzero writer coordinate"))?;
        let mut axis = [0_u8; 32 * 4];
        axis[4 * index..4 * index + 4].copy_from_slice(&1.0_f32.to_le_bytes());
        let direction = ResidualProjection::from_bytes(&axis, 32)?;
        let mut steered = make_graph()?.with_residual_projection(direction, config)?;
        assert_eq!(
            steered.forward_with_residual_capture_at(&[5], &[layer], &[0], site)?,
            baseline
        );
    }
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies decode 48-head fused post-GDN grouped Hadamard matches unfused path bit-for-bit, reuses transform buffer, and clears state on nonfinite input."
)]
fn fused_decode_gdn_grouped_hadamard_matches_unfused_and_rejects_nonfinite() -> Result<()> {
    use super::{
        ActiveAdapters, AdapterScratch, AttentionScratch, Evaluation, LayerDelta,
        RecurrentAttention, invalid,
    };
    use crate::kernels::RowParallelism;

    #[cfg(feature = "parallel-rows")]
    let worker_counts = [1_usize, 4];
    #[cfg(not(feature = "parallel-rows"))]
    let worker_counts = [1_usize];

    let embedding = 32_usize;
    let ssm_keys = 16_usize;
    let ssm_values = 48_usize;
    let ssm_head = 128_usize;
    let geometry = Geometry {
        embedding,
        feed_forward: 32,
        heads: 1,
        kv_heads: 1,
        head: 32,
        rope: 4,
        rope_sections: [2, 0, 0, 0],
        rope_base: 10_000.0,
        epsilon: 1e-6,
        ssm_head,
        ssm_keys,
        ssm_values,
        convolution: 4,
    };
    let f32_mat = |name: &str, cols: usize, rows: usize, salt: usize| -> Tensor {
        let mut data = Vec::with_capacity(rows * cols * 4);
        for r in 0..rows {
            for c in 0..cols {
                let v = (f32::from(i8::try_from((r * 7 + c * 11 + salt) % 13).unwrap_or(0)) - 6.0)
                    * 0.03125;
                data.extend_from_slice(&v.to_le_bytes());
            }
        }
        Tensor {
            name: name.to_owned(),
            dimensions: vec![cols, rows],
            kind: 0,
            data: Arc::<[u8]>::from(data).into(),
        }
    };
    let conv_width = geometry.convolution_width();
    let value_width = geometry.value_width();
    let coeffs: Vec<f32> = (0..conv_width * geometry.convolution)
        .map(|i| (f32::from(i8::try_from(i % 11).unwrap_or(0)) - 5.0) * 0.0625)
        .collect();
    let layer = RecurrentAttention {
        qkv: f32_mat("blk.0.attn_qkv.weight", embedding, conv_width, 1),
        gate: f32_mat("blk.0.attn_gate.weight", embedding, value_width, 2),
        beta: f32_mat("blk.0.ssm_beta.weight", embedding, ssm_values, 3),
        alpha: f32_mat("blk.0.ssm_alpha.weight", embedding, ssm_values, 4),
        convolution: crate::kernels::pinned_convolution::Coefficients::new(
            coeffs,
            geometry.convolution,
            true,
        ),
        time_bias: (0..ssm_values)
            .map(|i| (f32::from(u8::try_from(i % 5).unwrap_or(0)) - 2.0) * 0.125)
            .collect(),
        decay: (0..ssm_values)
            .map(|i| f32::mul_add(f32::from(u8::try_from(i % 4).unwrap_or(0)), -0.0625, -0.25))
            .collect(),
        norm: vec![1.125; ssm_head],
        output: f32_mat("blk.0.ssm_out.weight", value_width, embedding, 5),
    };
    let signs: Vec<f32> = (0..value_width)
        .map(|i| if (i * 5 + 1) % 3 == 0 { -1.0 } else { 1.0 })
        .collect();
    let transforms = Transforms {
        block: 1024,
        weights: BTreeSet::from(["blk.0.ssm_out.weight".to_owned()]),
        grouped_values: true,
        signs: BTreeMap::from([(value_width, signs)]),
        ..Transforms::default()
    };
    let input: Vec<f32> = (0..embedding)
        .map(|i| (f32::from(i8::try_from(i % 9).unwrap_or(0)) - 4.0) * 0.0625)
        .collect();
    let history: Vec<f32> = (0..conv_width * (geometry.convolution - 1))
        .map(|i| (f32::from(i8::try_from(i % 7).unwrap_or(0)) - 3.0) * 0.0625)
        .collect();
    let previous: Vec<f32> = (0..ssm_values * ssm_head * ssm_head)
        .map(|i| (f32::from(i8::try_from((i * 3) % 11).unwrap_or(0)) - 5.0) * 0.015_625)
        .collect();

    // Baseline unfused reference (1 worker): run `recurrent_attention_state` then `project_into`.
    let mut ref_proj = ProjectionScratch::default();
    ref_proj.matvec.set_row_parallelism(RowParallelism::new(1)?);
    let mut ref_adapter_scratch = AdapterScratch::default();
    let mut ref_eval = Evaluation {
        geometry: &geometry,
        arithmetic: Arithmetic::PinnedSwift,
        transforms: &transforms,
        position: 0,
        mrope_positions: [0; 4],
        frequencies_ready: false,
        projection: &mut ref_proj,
        adapters: ActiveAdapters::default(),
        adapter_scratch: &mut ref_adapter_scratch,
        executor: None,
    };
    let mut ref_scratch = AttentionScratch::default();
    let mut ref_delta = LayerDelta::Recurrent {
        convolution: Vec::new(),
        matrix: Vec::new(),
    };
    ref_eval.project_group_into(
        [&layer.qkv, &layer.gate, &layer.beta, &layer.alpha],
        &input,
        [
            &mut ref_scratch.projected,
            &mut ref_scratch.gate,
            &mut ref_scratch.beta,
            &mut ref_scratch.alpha,
        ],
    )?;
    ref_eval.recurrent_attention_state(
        &layer,
        &mut ref_scratch.projected,
        Some(&ref_scratch.gate),
        &ref_scratch.beta,
        &ref_scratch.alpha,
        &history,
        &previous,
        &mut ref_delta,
        Some(&mut ref_scratch.attended),
    )?;
    let mut ref_output = Vec::new();
    ref_eval.project_into(&layer.output, &ref_scratch.attended, &mut ref_output)?;
    assert_eq!(ref_eval.projection.transforms, 1);

    for &workers in &worker_counts {
        let mut fused_proj = ProjectionScratch::default();
        fused_proj
            .matvec
            .set_row_parallelism(RowParallelism::new(workers)?);
        let mut fused_adapter_scratch = AdapterScratch::default();
        let mut fused_eval = Evaluation {
            geometry: &geometry,
            arithmetic: Arithmetic::PinnedSwift,
            transforms: &transforms,
            position: 0,
            mrope_positions: [0; 4],
            frequencies_ready: false,
            projection: &mut fused_proj,
            adapters: ActiveAdapters::default(),
            adapter_scratch: &mut fused_adapter_scratch,
            executor: None,
        };
        let mut fused_scratch = AttentionScratch::default();
        let mut fused_delta = LayerDelta::Recurrent {
            convolution: Vec::new(),
            matrix: Vec::new(),
        };
        let mut fused_output = Vec::new();
        fused_eval.recurrent_attention(
            &layer,
            &input,
            &history,
            &previous,
            &mut fused_scratch,
            &mut fused_delta,
            &mut fused_output,
        )?;
        assert_eq!(
            fused_eval.projection.transforms, 0,
            "workers={workers} should reuse fused grouped Hadamard without running Transforms::transform_into"
        );
        assert_eq!(
            fused_output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "decode output mismatch workers={workers}"
        );
        let (
            LayerDelta::Recurrent {
                convolution: fc,
                matrix: fm,
            },
            LayerDelta::Recurrent {
                convolution: rc,
                matrix: rm,
            },
        ) = (&fused_delta, &ref_delta)
        else {
            return Err(invalid("expected recurrent delta"));
        };
        assert_eq!(
            fc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            rc.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            fm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            rm.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Nonfinite input must abort without publishing pre_transformed state.
        let mut bad_previous = previous.clone();
        bad_previous[ssm_values * ssm_head * ssm_head - 1] = f32::NAN;
        let err = fused_eval.recurrent_attention(
            &layer,
            &input,
            &history,
            &bad_previous,
            &mut fused_scratch,
            &mut fused_delta,
            &mut fused_output,
        );
        assert!(err.is_err());
        assert_eq!(fused_eval.projection.pre_transformed_len, None);
        assert!(!fused_eval.projection.pre_transformed_grouped);
    }
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Tests 4-slot LoRA superposition parity, 0.0 bit-exact bypass, checkpoint invalidation, and tiled prefill."
)]
fn qwen35_multi_adapter_stack_superposition_parity_and_zero_bypass_bit_exact() -> Result<()> {
    use crate::Decoder as _;
    use crate::model::{
        Model,
        lora::{MultiRankAdapter, MultiRankExecutionMode, MultiRankPolicy},
    };
    use bonsai_gguf::{Metadata, MetadataValue};

    let emb = 32_usize;
    let ffn = 64_usize;
    let head_dim = 256_usize;
    let heads = 1_usize;
    let q_out = heads * head_dim * 2;

    let make_meta = |alpha: f32| -> Metadata {
        let mut m = Metadata::new();
        m.insert(
            "general.architecture".to_owned(),
            MetadataValue::from("qwen35"),
        );
        m.insert("general.type".to_owned(), MetadataValue::from("adapter"));
        m.insert("adapter.type".to_owned(), MetadataValue::from("lora"));
        m.insert("adapter.lora.alpha".to_owned(), MetadataValue::from(alpha));
        m
    };

    // Build 4 distinct rank-2 adapters (slot 0 primary + slots 1..=3 extras) covering
    // blk.0.ffn_down.weight and blk.3.attn_q.weight, with sparse zeros on slot 1 and slot 3
    // so MultiRankExecutionMode::Auto mixes Dense and SparseA targets in the same stack.
    let mut a_down = [[0.0_f32; 64 * 2]; 4];
    let mut b_down = [[0.0_f32; 2 * 32]; 4];
    let mut a_q = [[0.0_f32; 32 * 2]; 4];
    let mut b_q = [[0.0_f32; 2 * 512]; 4];
    for slot in 0..4_usize {
        let sign = if slot % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
        let base_mag = 0.015_f32 * f32::from(u8::try_from(slot + 1)?);
        if slot == 1 || slot == 3 {
            // Very sparse A so Auto mode compacts into SparseA.
            a_down[slot][slot * 3] = sign * base_mag;
            a_down[slot][ffn + slot * 5 + 1] = -sign * base_mag * 0.5;
            a_q[slot][slot * 2] = sign * base_mag;
            a_q[slot][emb + slot * 3 + 1] = sign * base_mag * 0.75;
        } else {
            for (i, v) in a_down[slot].iter_mut().enumerate() {
                *v = sign * base_mag * if i % 3 == 0 { 1.0 } else { -0.5 };
            }
            for (i, v) in a_q[slot].iter_mut().enumerate() {
                *v = sign * base_mag * if i % 4 == 0 { 0.75 } else { -0.25 };
            }
        }
        for (i, v) in b_down[slot].iter_mut().enumerate() {
            *v = sign * 0.02 * if (i + slot) % 2 == 0 { 1.0 } else { -0.5 };
        }
        for (i, v) in b_q[slot].iter_mut().enumerate() {
            *v = sign * 0.01 * if (i + slot) % 5 == 0 { 1.0 } else { 0.25 };
        }
    }

    let scales = [1.0_f32, 0.5_f32, 1.25_f32, 0.25_f32];
    let (_, base_model_ref) = build_four_layer_trellis_test_models(false)?;
    let mut adapters = Vec::with_capacity(4);
    for slot in 0..4_usize {
        let mut tensors = BTreeMap::new();
        for (name, dims, vals) in [
            (
                "blk.0.ffn_down.weight.lora_a",
                vec![ffn, 2],
                a_down[slot].as_slice(),
            ),
            (
                "blk.0.ffn_down.weight.lora_b",
                vec![2, emb],
                b_down[slot].as_slice(),
            ),
            (
                "blk.3.attn_q.weight.lora_a",
                vec![emb, 2],
                a_q[slot].as_slice(),
            ),
            (
                "blk.3.attn_q.weight.lora_b",
                vec![2, q_out],
                b_q[slot].as_slice(),
            ),
        ] {
            let t = trellis_test_f32_tensor(name, dims, vals);
            tensors.insert(name.to_owned(), t);
        }
        let mr = MultiRankAdapter::from_model_with_mode(
            &base_model_ref,
            &Model {
                identity: format!("stack-slot-{slot}"),
                metadata: make_meta(2.0), // scaling = 2.0 / 2 = 1.0
                tensors,
            },
            MultiRankPolicy::NpuFriendly,
            MultiRankExecutionMode::Auto,
        )?;
        adapters.push(mr);
    }
    assert!(!adapters[0].has_sparse_targets());
    assert!(adapters[1].has_sparse_targets());
    assert!(!adapters[2].has_sparse_targets());
    assert!(adapters[3].has_sparse_targets());

    // Build exact single rank-8 summed LoRA where each slot's B rows are pre-multiplied by scales[slot].
    // With alpha = 8.0 and rank = 8, scaling = 8.0 / 8 = 1.0, so sum_{s=0..4} scales[s] * (B_s * A_s x)
    // equals the stacked application up to f32 rounding order.
    let mut oracle_down_in = Vec::with_capacity(ffn * 8);
    let mut oracle_down_out = Vec::with_capacity(8 * emb);
    let mut oracle_q_in = Vec::with_capacity(emb * 8);
    let mut oracle_q_out = Vec::with_capacity(8 * q_out);
    for slot in 0..4_usize {
        oracle_down_in.extend_from_slice(&a_down[slot]);
        oracle_down_out.extend(b_down[slot].iter().map(|&v| v * scales[slot]));
        oracle_q_in.extend_from_slice(&a_q[slot]);
        oracle_q_out.extend(b_q[slot].iter().map(|&v| v * scales[slot]));
    }
    let summed_mr = MultiRankAdapter::from_model(
        &base_model_ref,
        &Model {
            identity: "stack-summed-oracle".to_owned(),
            metadata: make_meta(8.0),
            tensors: BTreeMap::from([
                (
                    "blk.0.ffn_down.weight.lora_a".to_owned(),
                    trellis_test_f32_tensor(
                        "blk.0.ffn_down.weight.lora_a",
                        vec![ffn, 8],
                        &oracle_down_in,
                    ),
                ),
                (
                    "blk.0.ffn_down.weight.lora_b".to_owned(),
                    trellis_test_f32_tensor(
                        "blk.0.ffn_down.weight.lora_b",
                        vec![8, emb],
                        &oracle_down_out,
                    ),
                ),
                (
                    "blk.3.attn_q.weight.lora_a".to_owned(),
                    trellis_test_f32_tensor(
                        "blk.3.attn_q.weight.lora_a",
                        vec![emb, 8],
                        &oracle_q_in,
                    ),
                ),
                (
                    "blk.3.attn_q.weight.lora_b".to_owned(),
                    trellis_test_f32_tensor(
                        "blk.3.attn_q.weight.lora_b",
                        vec![8, q_out],
                        &oracle_q_out,
                    ),
                ),
            ]),
        },
        MultiRankPolicy::NpuFriendly,
    )?;

    let (m_unadapted, _) = build_four_layer_trellis_test_models(false)?;
    let (m_stacked, _) = build_four_layer_trellis_test_models(false)?;
    let (m_summed, _) = build_four_layer_trellis_test_models(false)?;
    let (m_tiled, _) = build_four_layer_trellis_test_models(false)?;

    let mut unadapted = super::Qwen35::with_adapters_and_kv(
        m_unadapted,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Scalar,
        None,
        super::KvCachePolicy::F16,
    )?;
    let mut stacked = super::Qwen35::with_adapters_and_kv(
        m_stacked,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Scalar,
        Some((adapters[0].clone(), 0.0)),
        super::KvCachePolicy::F16,
    )?
    .with_extra_multi_rank_adapters(vec![
        (adapters[1].clone(), 0.0),
        (adapters[2].clone(), 0.0),
        (adapters[3].clone(), 0.0),
    ])?;
    assert_eq!(stacked.extra_multi_rank_adapter_count(), 3);
    let extra_ids = stacked.extra_multi_rank_adapter_identities();
    assert_eq!(extra_ids.len(), 3);
    assert_eq!(extra_ids[0].0, 1);
    assert!(extra_ids[0].3);
    assert_eq!(extra_ids[1].0, 2);
    assert!(!extra_ids[1].3);
    assert_eq!(extra_ids[2].0, 3);
    assert!(extra_ids[2].3);

    // 4th extra adapter is rejected atomically without mutating state or count.
    let id_before_err = stacked.identity().to_owned();
    assert!(
        stacked
            .attach_extra_multi_rank_adapter(adapters[1].clone(), 0.5)
            .is_err()
    );
    assert_eq!(stacked.extra_multi_rank_adapter_count(), 3);
    assert_eq!(stacked.identity(), id_before_err);

    // Bit-exact 0.0 bypass across all 4 slots.
    for tok in [2_u32, 11, 29] {
        let base_logits = unadapted.evaluate(tok)?;
        let zero_logits = stacked.evaluate(tok)?;
        assert_eq!(
            zero_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "0.0 bypass failed bit-exactness on tok={tok}"
        );
    }

    // Checkpoint captured at scale 0.0 must be rejected after changing any extra scale.
    let cp_zero = stacked.checkpoint()?;
    let identity_at_zero = stacked.identity().to_owned();
    assert!(stacked.set_extra_multi_rank_adapter_scale(0, 0.5).is_err());
    assert!(stacked.set_extra_multi_rank_adapter_scale(4, 0.5).is_err());
    assert!(stacked.set_extra_multi_rank_adapter_scale(1, 2.5).is_err());
    assert_eq!(stacked.identity(), identity_at_zero);

    stacked.set_all_multi_rank_adapter_scales(
        scales[0],
        &[(1, scales[1]), (2, scales[2]), (3, scales[3])],
    )?;
    assert_ne!(stacked.identity(), identity_at_zero);
    assert!(stacked.restore(&cp_zero).is_err());

    let mut summed = super::Qwen35::with_adapters_and_kv(
        m_summed,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Scalar,
        Some((summed_mr, 1.0)),
        super::KvCachePolicy::F16,
    )?;

    let mut stacked_last = Vec::new();
    for tok in [5_u32, 14, 27] {
        stacked_last = stacked.evaluate(tok)?;
        let summed_last = summed.evaluate(tok)?;
        let max_diff = stacked_last
            .iter()
            .zip(&summed_last)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff <= 1e-3,
            "superposition parity exceeded tolerance on tok={tok}: max_diff={max_diff}"
        );
    }

    // Tiled prefill with 4-slot stack matches sequential decode.
    let scratch = stacked.tiled_prefill_scratch_bytes(8)?;
    let mut tiled = super::Qwen35::with_adapters_and_kv(
        m_tiled,
        32,
        MAX_STATE_BYTES,
        super::MatvecBackend::Scalar,
        Some((adapters[0].clone(), scales[0])),
        super::KvCachePolicy::F16,
    )?
    .with_extra_multi_rank_adapters(vec![
        (adapters[1].clone(), scales[1]),
        (adapters[2].clone(), scales[2]),
        (adapters[3].clone(), scales[3]),
    ])?
    .with_tiled_prefill(8, scratch)?;
    let mut tiled_last = Vec::new();
    tiled.ingest_block_and_evaluate_last_into(&[5_u32, 14, 27], &mut tiled_last, &|| Ok(()))?;
    let tiled_max_diff = tiled_last
        .iter()
        .zip(&stacked_last)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        tiled_max_diff <= 1e-4,
        "tiled vs decode stacked LoRA parity max_diff={tiled_max_diff}"
    );
    Ok(())
}
