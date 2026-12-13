//! Parity, TDR chunk-policy, SPIR-V validation, and state-checkpoint tests for
//! [`VulkanBatchedGraphExecutor`].
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use bonsai_adreno_vulkan::{
    AttentionStrategy, CommandBatchRecorder, ProjectionKernelPath, TdrChunkPolicy,
    VulkanBatchedAdapters, VulkanBatchedConfig, VulkanBatchedGraphExecutor, VulkanKvPrecision,
    VulkanMultiRankAdapterSpec, VulkanPq2Executor,
    device::{AdrenoVulkanDevice, BufferId, BufferSpan, ComputeStage},
    spirv,
};
use bonsai_gguf::MetadataValue;
use bonsai_prism_runtime::{
    Decoder,
    graph::{KvCachePolicy, Qwen35},
    kernels::{MatvecBackend, Pq2ProjectionExecutor, Q8Block, Q8KBlock},
    model::{
        Model, Tensor,
        lora::{MultiRankAdapter, MultiRankPolicy},
    },
    runtime::{Limits, Runtime, greedy},
};
use bonsai_ternary::{float_to_half, pack_ptq};

type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;
type ModelResult = Result<Model, Box<dyn std::error::Error + Send + Sync>>;

fn f16_scale(value: f32) -> [u8; 2] {
    float_to_half(value).to_le_bytes()
}

fn f32_tensor(name: &str, dims: &[usize], values: &[f32]) -> Tensor {
    let mut data = Vec::with_capacity(values.len() * 4);
    for &v in values {
        data.extend_from_slice(&v.to_le_bytes());
    }
    Tensor {
        name: name.to_owned(),
        dimensions: dims.to_vec(),
        kind: 0,
        data: Arc::<[u8]>::from(data).into(),
    }
}

fn f16_tensor(name: &str, dims: &[usize], values: &[f32]) -> Tensor {
    let mut data = Vec::with_capacity(values.len() * 2);
    for &v in values {
        data.extend_from_slice(&float_to_half(v).to_le_bytes());
    }
    Tensor {
        name: name.to_owned(),
        dimensions: dims.to_vec(),
        kind: 1,
        data: Arc::<[u8]>::from(data).into(),
    }
}

fn adapter_tensor(name: &str, dims: &[usize], kind: u32, values: &[f32]) -> Result<Tensor, String> {
    match kind {
        0 => Ok(f32_tensor(name, dims, values)),
        1 => Ok(f16_tensor(name, dims, values)),
        other => Err(format!("unsupported adapter test tensor kind {other}")),
    }
}

fn base_adapter_metadata(alpha: f32) -> BTreeMap<String, MetadataValue> {
    let mut metadata = BTreeMap::new();
    metadata.insert(
        "general.architecture".to_owned(),
        MetadataValue::from("qwen35"),
    );
    metadata.insert("general.type".to_owned(), MetadataValue::from("adapter"));
    metadata.insert("adapter.type".to_owned(), MetadataValue::from("lora"));
    metadata.insert("adapter.lora_alpha".to_owned(), MetadataValue::from(alpha));
    metadata
}

fn synthetic_multi_rank_adapter(
    base: &Model,
    identity: &str,
    alpha: f32,
    rank: usize,
    kind: u32,
) -> ModelResult {
    let mut metadata = base_adapter_metadata(alpha);
    metadata.insert("adapter.lora.alpha".to_owned(), MetadataValue::from(alpha));
    let mut tensors = BTreeMap::new();
    let targets = [
        "blk.2.attn_q.weight",
        "blk.2.ffn_gate.weight",
        "blk.2.ffn_down.weight",
    ];
    for (idx, target) in targets.into_iter().enumerate() {
        let base_tensor = base
            .tensors
            .get(target)
            .ok_or_else(|| format!("missing base tensor {target}"))?;
        let [input_dim, output_dim] = base_tensor.dimensions.as_slice() else {
            return Err(format!("base tensor {target} is not 2D").into());
        };
        let a_dims = [*input_dim, rank];
        let b_dims = [rank, *output_dim];
        let a_vals = fill_pattern(input_dim * rank, 0.009, 200 + idx * 2);
        let b_vals = fill_pattern(rank * output_dim, 0.008, 201 + idx * 2);
        let a_name = format!("{target}.lora_a");
        let b_name = format!("{target}.lora_b");
        tensors.insert(
            a_name.clone(),
            adapter_tensor(&a_name, &a_dims, kind, &a_vals)?,
        );
        tensors.insert(
            b_name.clone(),
            adapter_tensor(&b_name, &b_dims, kind, &b_vals)?,
        );
    }
    Ok(Model {
        metadata,
        tensors,
        identity: identity.to_owned(),
    })
}

fn fill_pattern(len: usize, freq: f32, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let s = f32::from(u8::try_from((i + seed * 7) % 29).unwrap_or(0)) - 14.0;
            s * freq
        })
        .collect()
}

fn build_pq2_tensor(name: &str, cols: usize, rows: usize, seed: usize) -> Tensor {
    let blocks_per_row = cols / 128;
    let mut data = Vec::with_capacity(rows * blocks_per_row * 34);
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let scale_val =
                0.015_625_f32 * f32::from(u8::try_from((r + b + seed) % 5 + 1).unwrap_or(1));
            data.extend_from_slice(&f16_scale(scale_val));
            for j in 0..32 {
                let word = match (r + b + j + seed) % 4 {
                    0 => 0x55_u8,
                    1 => 0x9E_u8,
                    2 => 0xE1_u8,
                    _ => 0x1B_u8,
                };
                data.push(word);
            }
        }
    }
    Tensor {
        name: name.to_owned(),
        dimensions: vec![cols, rows],
        kind: 142,
        data: Arc::<[u8]>::from(data).into(),
    }
}

fn build_q8_0_tensor(name: &str, cols: usize, rows: usize, seed: usize) -> Tensor {
    let blocks_per_row = cols / 32;
    let mut data = Vec::with_capacity(rows * blocks_per_row * 34);
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let sign = if (r + b + seed).is_multiple_of(3) {
                -1.0_f32
            } else {
                1.0_f32
            };
            let scale_val = sign
                * 0.007_812_5_f32
                * f32::from(u8::try_from((r + b + seed) % 7 + 1).unwrap_or(1));
            data.extend_from_slice(&f16_scale(scale_val));
            for i in 0..32 {
                let raw = i32::try_from((r * 13 + b * 7 + i * 5 + seed) % 241).unwrap_or(0) - 120;
                data.push(i8::try_from(raw).unwrap_or(0).cast_unsigned());
            }
        }
    }
    Tensor {
        name: name.to_owned(),
        dimensions: vec![cols, rows],
        kind: 8,
        data: Arc::<[u8]>::from(data).into(),
    }
}

fn build_ptq1_tensor(
    name: &str,
    cols: usize,
    rows: usize,
    seed: usize,
) -> Result<Tensor, Box<dyn std::error::Error + Send + Sync>> {
    let blocks_per_row = cols / 128;
    let mut data = Vec::with_capacity(rows * blocks_per_row * 28);
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let mut pq2_block = [0_u8; 34];
            let scale_val =
                0.03125_f32 * f32::from(u8::try_from((r + b + seed) % 4 + 1).unwrap_or(1));
            pq2_block[..2].copy_from_slice(&f16_scale(scale_val));
            for i in 0..128 {
                let code: u8 = match (r + b * 3 + i + seed) % 5 {
                    0 => 2, // +1
                    1 => 0, // -1
                    _ => 1, //  0
                };
                let byte_idx = 2 + i / 4;
                let shift = (i % 4) * 2;
                pq2_block[byte_idx] |= code << shift;
            }
            let packed = pack_ptq(&pq2_block).map_err(|err| format!("pack_ptq failed: {err}"))?;
            data.extend_from_slice(&packed);
        }
    }
    Ok(Tensor {
        name: name.to_owned(),
        dimensions: vec![cols, rows],
        kind: 143,
        data: Arc::<[u8]>::from(data).into(),
    })
}

fn synthetic_hybrid_qwen35_model(identity: &str) -> ModelResult {
    synthetic_hybrid_qwen35_model_with_layout(identity, 256, 256, 32)
}

fn synthetic_hybrid_qwen35_model_with_layout(
    identity: &str,
    embd: usize,
    ffn: usize,
    context_length: u32,
) -> ModelResult {
    synthetic_hybrid_qwen35_model_with_vocab(identity, embd, ffn, context_length, 16, 4)
}

#[expect(
    clippy::too_many_lines,
    reason = "Constructs an explicit synthetic hybrid recurrent-GDN + full-attention Qwen35 test model with configurable dims and context."
)]
fn synthetic_hybrid_qwen35_model_with_vocab(
    identity: &str,
    embd: usize,
    ffn: usize,
    context_length: u32,
    vocab: usize,
    heads: usize,
) -> ModelResult {
    let kv_heads = 2_usize;
    let head = 64_usize;
    let rope = 64_usize;
    let ssm_head = 64_usize;
    let ssm_keys = 2_usize;
    let ssm_values = 4_usize;
    let ssm_inner = ssm_head * ssm_values;
    let conv_k = 4_usize;
    let conv_ch = 2 * ssm_head * ssm_keys + ssm_inner; // 512

    let mut metadata = BTreeMap::new();
    metadata.insert(
        "general.architecture".to_owned(),
        MetadataValue::from("qwen35"),
    );
    metadata.insert(
        "qwen35.context_length".to_owned(),
        MetadataValue::from(context_length),
    );
    metadata.insert("qwen35.block_count".to_owned(), MetadataValue::from(3_u32));
    metadata.insert(
        "qwen35.embedding_length".to_owned(),
        MetadataValue::from(u32::try_from(embd)?),
    );
    metadata.insert(
        "qwen35.feed_forward_length".to_owned(),
        MetadataValue::from(u32::try_from(ffn)?),
    );
    metadata.insert(
        "qwen35.attention.head_count".to_owned(),
        MetadataValue::from(u32::try_from(heads)?),
    );
    metadata.insert(
        "qwen35.attention.head_count_kv".to_owned(),
        MetadataValue::from(u32::try_from(kv_heads)?),
    );
    metadata.insert(
        "qwen35.attention.key_length".to_owned(),
        MetadataValue::from(u32::try_from(head)?),
    );
    metadata.insert(
        "qwen35.attention.value_length".to_owned(),
        MetadataValue::from(u32::try_from(head)?),
    );
    metadata.insert(
        "qwen35.attention.layer_norm_rms_epsilon".to_owned(),
        MetadataValue::from(1e-6_f32),
    );
    metadata.insert(
        "qwen35.rope.dimension_count".to_owned(),
        MetadataValue::from(u32::try_from(rope)?),
    );
    metadata.insert(
        "qwen35.rope.dimension_sections".to_owned(),
        MetadataValue::from(vec![16_u32, 8, 8, 0]),
    );
    metadata.insert(
        "qwen35.rope.freq_base".to_owned(),
        MetadataValue::from(10_000.0_f32),
    );
    metadata.insert(
        "qwen35.ssm.state_size".to_owned(),
        MetadataValue::from(u32::try_from(ssm_head)?),
    );
    metadata.insert(
        "qwen35.ssm.group_count".to_owned(),
        MetadataValue::from(u32::try_from(ssm_keys)?),
    );
    metadata.insert(
        "qwen35.ssm.time_step_rank".to_owned(),
        MetadataValue::from(u32::try_from(ssm_values)?),
    );
    metadata.insert(
        "qwen35.ssm.inner_size".to_owned(),
        MetadataValue::from(u32::try_from(ssm_inner)?),
    );
    metadata.insert(
        "qwen35.ssm.conv_kernel".to_owned(),
        MetadataValue::from(u32::try_from(conv_k)?),
    );
    metadata.insert(
        "qwen35.full_attention_interval".to_owned(),
        MetadataValue::from(3_u32),
    );

    let mut tensors = BTreeMap::new();
    tensors.insert(
        "token_embd.weight".to_owned(),
        f32_tensor(
            "token_embd.weight",
            &[embd, vocab],
            &fill_pattern(embd * vocab, 0.03, 1),
        ),
    );
    tensors.insert(
        "output.weight".to_owned(),
        f32_tensor(
            "output.weight",
            &[embd, vocab],
            &fill_pattern(embd * vocab, 0.02, 2),
        ),
    );
    tensors.insert(
        "output_norm.weight".to_owned(),
        f32_tensor("output_norm.weight", &[embd], &vec![1.0_f32; embd]),
    );

    // Layers 0 and 1: Recurrent GDN.
    for layer_idx in [0_usize, 1] {
        let prefix = format!("blk.{layer_idx}.");
        tensors.insert(
            format!("{prefix}attn_norm.weight"),
            f32_tensor(
                &format!("{prefix}attn_norm.weight"),
                &[embd],
                &vec![1.0; embd],
            ),
        );
        tensors.insert(
            format!("{prefix}post_attention_norm.weight"),
            f32_tensor(
                &format!("{prefix}post_attention_norm.weight"),
                &[embd],
                &vec![1.0; embd],
            ),
        );
        tensors.insert(
            format!("{prefix}attn_qkv.weight"),
            build_pq2_tensor(
                &format!("{prefix}attn_qkv.weight"),
                embd,
                conv_ch,
                layer_idx + 1,
            ),
        );
        tensors.insert(
            format!("{prefix}attn_gate.weight"),
            build_pq2_tensor(
                &format!("{prefix}attn_gate.weight"),
                embd,
                ssm_inner,
                layer_idx + 2,
            ),
        );
        tensors.insert(
            format!("{prefix}ssm_beta.weight"),
            f32_tensor(
                &format!("{prefix}ssm_beta.weight"),
                &[embd, ssm_values],
                &fill_pattern(embd * ssm_values, 0.02, layer_idx + 3),
            ),
        );
        tensors.insert(
            format!("{prefix}ssm_alpha.weight"),
            f32_tensor(
                &format!("{prefix}ssm_alpha.weight"),
                &[embd, ssm_values],
                &fill_pattern(embd * ssm_values, 0.02, layer_idx + 4),
            ),
        );
        tensors.insert(
            format!("{prefix}ssm_conv1d.weight"),
            f32_tensor(
                &format!("{prefix}ssm_conv1d.weight"),
                &[conv_k, conv_ch],
                &fill_pattern(conv_k * conv_ch, 0.05, layer_idx + 5),
            ),
        );
        tensors.insert(
            format!("{prefix}ssm_dt.bias"),
            f32_tensor(
                &format!("{prefix}ssm_dt.bias"),
                &[ssm_values],
                &vec![0.1_f32; ssm_values],
            ),
        );
        tensors.insert(
            format!("{prefix}ssm_a"),
            f32_tensor(
                &format!("{prefix}ssm_a"),
                &[ssm_values],
                &vec![-0.25_f32; ssm_values],
            ),
        );
        tensors.insert(
            format!("{prefix}ssm_norm.weight"),
            f32_tensor(
                &format!("{prefix}ssm_norm.weight"),
                &[ssm_head],
                &vec![1.0_f32; ssm_head],
            ),
        );
        tensors.insert(
            format!("{prefix}ssm_out.weight"),
            build_pq2_tensor(
                &format!("{prefix}ssm_out.weight"),
                ssm_inner,
                embd,
                layer_idx + 6,
            ),
        );
        tensors.insert(
            format!("{prefix}ffn_gate.weight"),
            build_pq2_tensor(
                &format!("{prefix}ffn_gate.weight"),
                embd,
                ffn,
                layer_idx + 7,
            ),
        );
        tensors.insert(
            format!("{prefix}ffn_up.weight"),
            build_pq2_tensor(&format!("{prefix}ffn_up.weight"), embd, ffn, layer_idx + 8),
        );
        tensors.insert(
            format!("{prefix}ffn_down.weight"),
            build_pq2_tensor(
                &format!("{prefix}ffn_down.weight"),
                ffn,
                embd,
                layer_idx + 9,
            ),
        );
    }

    // Layer 2: Full Attention with interleaved Q/Gate, GQA, RoPE, PTQ1 QKV, and PQ2 FFN.
    tensors.insert(
        "blk.2.attn_norm.weight".to_owned(),
        f32_tensor("blk.2.attn_norm.weight", &[embd], &vec![1.0; embd]),
    );
    tensors.insert(
        "blk.2.post_attention_norm.weight".to_owned(),
        f32_tensor(
            "blk.2.post_attention_norm.weight",
            &[embd],
            &vec![1.0; embd],
        ),
    );
    tensors.insert(
        "blk.2.attn_q_norm.weight".to_owned(),
        f32_tensor("blk.2.attn_q_norm.weight", &[head], &vec![1.0; head]),
    );
    tensors.insert(
        "blk.2.attn_k_norm.weight".to_owned(),
        f32_tensor("blk.2.attn_k_norm.weight", &[head], &vec![1.0; head]),
    );
    tensors.insert(
        "blk.2.attn_q.weight".to_owned(),
        build_ptq1_tensor("blk.2.attn_q.weight", embd, heads * head * 2, 11)?,
    );
    tensors.insert(
        "blk.2.attn_k.weight".to_owned(),
        build_ptq1_tensor("blk.2.attn_k.weight", embd, kv_heads * head, 12)?,
    );
    tensors.insert(
        "blk.2.attn_v.weight".to_owned(),
        build_ptq1_tensor("blk.2.attn_v.weight", embd, kv_heads * head, 13)?,
    );
    tensors.insert(
        "blk.2.attn_output.weight".to_owned(),
        build_pq2_tensor("blk.2.attn_output.weight", heads * head, embd, 14),
    );
    tensors.insert(
        "blk.2.ffn_gate.weight".to_owned(),
        build_pq2_tensor("blk.2.ffn_gate.weight", embd, ffn, 15),
    );
    tensors.insert(
        "blk.2.ffn_up.weight".to_owned(),
        build_pq2_tensor("blk.2.ffn_up.weight", embd, ffn, 16),
    );
    tensors.insert(
        "blk.2.ffn_down.weight".to_owned(),
        build_pq2_tensor("blk.2.ffn_down.weight", ffn, embd, 17),
    );

    Ok(Model {
        metadata,
        tensors,
        identity: identity.to_owned(),
    })
}

fn assert_close(actual: &[f32], expected: &[f32], max_tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let mut max_diff = 0.0_f32;
    for (&a, &e) in actual.iter().zip(expected) {
        let diff = (a - e).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff <= max_tol,
        "{label}: max abs diff {max_diff} exceeds tolerance {max_tol}"
    );
}

fn assert_close_rel(actual: &[f32], expected: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let diff = (a - e).abs();
        let allowed = rel_tol.mul_add(a.abs().max(e.abs()), abs_tol);
        assert!(
            diff <= allowed,
            "{label}: idx {idx} abs diff {diff} exceeds allowed {allowed} (actual={a}, expected={e})"
        );
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Validates all single-token, batched, 4-token GEMM, and attention SPIR-V modules."
)]
#[test]
fn spirv_layer_and_helper_modules_pass_structural_validation() {
    let portable_modules = [
        ("rms_norm_f32", spirv::rms_norm_f32()),
        ("rms_norm_batched_f32", spirv::rms_norm_batched_f32()),
        (
            "gated_rms_norm_f32_unpinned",
            spirv::gated_rms_norm_f32(false),
        ),
        ("gated_rms_norm_f32_pinned", spirv::gated_rms_norm_f32(true)),
        ("add_rms_norm_f32", spirv::add_rms_norm_f32()),
        (
            "add_rms_norm_batched_f32",
            spirv::add_rms_norm_batched_f32(),
        ),
        ("residual_add_f32", spirv::residual_add_f32()),
        (
            "residual_add_batched_f32",
            spirv::residual_add_batched_f32(),
        ),
        ("rope_f32", spirv::rope_f32()),
        ("rope_batched_f32", spirv::rope_batched_f32()),
        ("mul_sigmoid_f32", spirv::mul_sigmoid_f32()),
        ("conv1d_silu_f32", spirv::conv1d_silu_f32()),
        ("conv1d_silu_offset_f32", spirv::conv1d_silu_offset_f32()),
        (
            "conv1d_silu_batched_inplace_f32",
            spirv::conv1d_silu_batched_inplace_f32(),
        ),
        ("l2_norm_f32", spirv::l2_norm_f32()),
        (
            "l2_norm_batched_strided_f32",
            spirv::l2_norm_batched_strided_f32(),
        ),
        ("gdn_step_f32", spirv::gdn_step_f32()),
        (
            "gdn_step_batched_token_f32",
            spirv::gdn_step_batched_token_f32(),
        ),
        ("gdn_scan_batched_f32", spirv::gdn_scan_batched_f32()),
        ("gdn_gates_f32", spirv::gdn_gates_f32()),
        ("gdn_gates_batched_f32", spirv::gdn_gates_batched_f32()),
        ("deinterleave_q_gate_f32", spirv::deinterleave_q_gate_f32()),
        (
            "deinterleave_q_gate_batched_f32",
            spirv::deinterleave_q_gate_batched_f32(),
        ),
        (
            "deinterleave_q_gate_rms_norm_rope",
            spirv::deinterleave_q_gate_rms_norm_rope(),
        ),
        ("round_f16_f32", spirv::round_f16_f32()),
        ("kv_append_f32", spirv::kv_append_f32()),
        ("kv_append_batched_f32", spirv::kv_append_batched_f32()),
        ("kv_append_f16", spirv::kv_append_f16()),
        ("kv_append_batched_f16", spirv::kv_append_batched_f16()),
        (
            "rms_norm_rope_kv_append_f16",
            spirv::rms_norm_rope_kv_append_f16(),
        ),
        ("kv_unpack_f16_to_f32", spirv::kv_unpack_f16_to_f32()),
        (
            "quant_q8k_4plane_src",
            spirv::quantize_f32_to_q8k_4plane(false),
        ),
        (
            "quant_q8k_4plane_batched_pinned",
            spirv::quantize_f32_to_q8k_4plane_batched(true),
        ),
        ("quant_q8_0_src", spirv::quantize_f32_to_q8_0(false, false)),
        ("quant_q8_0_pinned", spirv::quantize_f32_to_q8_0(true, true)),
        (
            "quant_q8_0_batched_src",
            spirv::quantize_f32_to_q8_0_batched(false, false),
        ),
        (
            "quant_q8_0_batched_pinned",
            spirv::quantize_f32_to_q8_0_batched(true, false),
        ),
        (
            "quant_q8_0_batched_native",
            spirv::quantize_f32_to_q8_0_batched(true, true),
        ),
        (
            "ffn_hadamard_batched_f32",
            spirv::ffn_hadamard_batched_f32(),
        ),
        ("f32_matvec", spirv::f32_matvec()),
        ("f32_gemm_batched", spirv::f32_gemm_batched()),
        ("mul_f32_elemwise", spirv::mul_f32_elemwise()),
        (
            "mul_f32_elemwise_batched",
            spirv::mul_f32_elemwise_batched(),
        ),
        ("permute_ssm_heads_f32", spirv::permute_ssm_heads_f32()),
        (
            "permute_ssm_heads_batched_f32",
            spirv::permute_ssm_heads_batched_f32(),
        ),
        ("copy_slice_f32", spirv::copy_slice_f32()),
        ("copy_slice_offset_f32", spirv::copy_slice_offset_f32()),
        ("attn_fused_f16prob", spirv::attn_fused_f16prob()),
        (
            "attn_fused_f16prob_f16kv",
            spirv::attn_fused_f16prob_f16kv(),
        ),
        (
            "attn_fused_gqa_prefill_f16kv",
            spirv::attn_fused_gqa_prefill_f16kv(),
        ),
        ("attn_qk_scores", spirv::attn_qk_scores()),
        ("attn_qk_scores_f16kv", spirv::attn_qk_scores_f16kv()),
        ("attn_softmax_f16", spirv::attn_softmax_f16()),
        ("attn_pv_accum", spirv::attn_pv_accum()),
        ("attn_pv_accum_f16kv", spirv::attn_pv_accum_f16kv()),
        ("lora_b_accum_f32", spirv::lora_b_accum_f32()),
        (
            "lora_b_accum_batched_f32",
            spirv::lora_b_accum_batched_f32(),
        ),
        (
            "fused_basis_hadamard1024_q8k_unpinned",
            spirv::fused_basis_hadamard1024_q8k_4plane(false),
        ),
        (
            "fused_basis_hadamard1024_q8k_pinned",
            spirv::fused_basis_hadamard1024_q8k_4plane(true),
        ),
        (
            "swiglu_hadamard1024_q8k_unpinned",
            spirv::swiglu_hadamard1024_q8k_4plane(false),
        ),
        (
            "swiglu_hadamard1024_q8k_pinned",
            spirv::swiglu_hadamard1024_q8k_4plane(true),
        ),
        (
            "fused_basis_hadamard1024_q8_0_src",
            spirv::fused_basis_hadamard1024_q8_0(false, false),
        ),
        (
            "fused_basis_hadamard1024_q8_0_pinned",
            spirv::fused_basis_hadamard1024_q8_0(true, false),
        ),
        (
            "fused_basis_hadamard1024_q8_0_native",
            spirv::fused_basis_hadamard1024_q8_0(true, true),
        ),
        (
            "add_rms_norm_hadamard1024_q8k_unpinned",
            spirv::add_rms_norm_hadamard1024_q8k_4plane_with_subgroup(false, false),
        ),
        (
            "add_rms_norm_hadamard1024_q8k_unpinned_sub",
            spirv::add_rms_norm_hadamard1024_q8k_4plane_with_subgroup(false, true),
        ),
        (
            "add_rms_norm_hadamard1024_q8k_pinned",
            spirv::add_rms_norm_hadamard1024_q8k_4plane_with_subgroup(true, false),
        ),
        (
            "add_rms_norm_hadamard1024_q8k_pinned_sub",
            spirv::add_rms_norm_hadamard1024_q8k_4plane_with_subgroup(true, true),
        ),
        (
            "add_rms_norm_hadamard1024_q8_0_src",
            spirv::add_rms_norm_hadamard1024_q8_0_with_subgroup(false, false, false),
        ),
        (
            "add_rms_norm_hadamard1024_q8_0_src_sub",
            spirv::add_rms_norm_hadamard1024_q8_0_with_subgroup(false, false, true),
        ),
        (
            "add_rms_norm_hadamard1024_q8_0_pinned",
            spirv::add_rms_norm_hadamard1024_q8_0_with_subgroup(true, false, false),
        ),
        (
            "add_rms_norm_hadamard1024_q8_0_pinned_sub",
            spirv::add_rms_norm_hadamard1024_q8_0_with_subgroup(true, false, true),
        ),
        (
            "add_rms_norm_hadamard1024_q8_0_native",
            spirv::add_rms_norm_hadamard1024_q8_0_with_subgroup(true, true, false),
        ),
        (
            "add_rms_norm_hadamard1024_q8_0_native_sub",
            spirv::add_rms_norm_hadamard1024_q8_0_with_subgroup(true, true, true),
        ),
        (
            "pq2_q8k_4tok_false",
            spirv::pq2_q8k_gemm_4tok_coalesced(false, false, false),
        ),
        (
            "pq2_q8k_16tok_false",
            spirv::pq2_q8k_gemm_16tok_coalesced(false, false, false),
        ),
        ("vocab_argmax_stage1", spirv::vocab_argmax_stage1()),
        (
            "vocab_argmax_stage1_subgroup",
            spirv::vocab_argmax_stage1_with_subgroup(true),
        ),
        ("vocab_argmax_stage2", spirv::vocab_argmax_stage2()),
        (
            "vocab_argmax_stage2_subgroup",
            spirv::vocab_argmax_stage2_with_subgroup(true),
        ),
        (
            "pq2_q8k_16tok_false_fused_res",
            spirv::pq2_q8k_gemm_16tok_coalesced(false, true, true),
        ),
        (
            "pq2_q8_0_4tok_false",
            spirv::pq2_q8_0_gemm_4tok_coalesced(false),
        ),
        (
            "ptq1_q8_0_4tok_false_src",
            spirv::ptq1_q8_0_gemm_4tok_coalesced(false, false),
        ),
        (
            "ptq1_q8_0_4tok_false_pin",
            spirv::ptq1_q8_0_gemm_4tok_coalesced(false, true),
        ),
        (
            "ptq1_q8_0_16tok_false_src",
            spirv::ptq1_q8_0_gemm_16tok_coalesced(false, false),
        ),
        (
            "ptq1_q8_0_16tok_false_pin",
            spirv::ptq1_q8_0_gemm_16tok_coalesced(false, true),
        ),
        ("q8_0_q8_0_false", spirv::q8_0_q8_0_gemv_coalesced(false)),
        (
            "q8_0_q8_0_4tok_false",
            spirv::q8_0_q8_0_gemm_4tok_coalesced(false),
        ),
        (
            "q8_0_q8_0_16tok_false",
            spirv::q8_0_q8_0_gemm_16tok_coalesced(false),
        ),
        (
            "pq2_q8k_gate_up_swiglu_gemv_portable_unpinned",
            spirv::pq2_q8k_gate_up_swiglu_gemv_coalesced(false, false, false),
        ),
        (
            "pq2_q8k_gate_up_swiglu_gemv_portable_pinned",
            spirv::pq2_q8k_gate_up_swiglu_gemv_coalesced(false, true, true),
        ),
        (
            "pq2_q8k_gate_up_swiglu_4tok_portable_unpinned",
            spirv::pq2_q8k_gate_up_swiglu_4tok_coalesced(false, false, false),
        ),
        (
            "pq2_q8k_gate_up_swiglu_4tok_portable_pinned",
            spirv::pq2_q8k_gate_up_swiglu_4tok_coalesced(false, true, true),
        ),
        (
            "pq2_q8_0_gate_up_swiglu_gemv_portable_source",
            spirv::pq2_q8_0_gate_up_swiglu_gemv_coalesced(false, false),
        ),
        (
            "pq2_q8_0_gate_up_swiglu_gemv_portable_pinned",
            spirv::pq2_q8_0_gate_up_swiglu_gemv_coalesced(false, true),
        ),
        (
            "pq2_q8_0_gate_up_swiglu_4tok_portable_source",
            spirv::pq2_q8_0_gate_up_swiglu_4tok_coalesced(false, false),
        ),
        (
            "pq2_q8_0_gate_up_swiglu_4tok_portable_pinned",
            spirv::pq2_q8_0_gate_up_swiglu_4tok_coalesced(false, true),
        ),
        (
            "ptq1_q8_0_gate_up_swiglu_gemv_portable_source",
            spirv::ptq1_q8_0_gate_up_swiglu_gemv_coalesced(false, false, false),
        ),
        (
            "ptq1_q8_0_gate_up_swiglu_gemv_portable_pinned",
            spirv::ptq1_q8_0_gate_up_swiglu_gemv_coalesced(false, true, true),
        ),
        (
            "ptq1_q8_0_gate_up_swiglu_4tok_portable_source",
            spirv::ptq1_q8_0_gate_up_swiglu_4tok_coalesced(false, false, false),
        ),
        (
            "ptq1_q8_0_gate_up_swiglu_4tok_portable_pinned",
            spirv::ptq1_q8_0_gate_up_swiglu_4tok_coalesced(false, true, true),
        ),
        ("f32_gemm_32tok_vec4", spirv::f32_gemm_32tok_vec4()),
        (
            "f32_gemm_32tok_vec4_sub",
            spirv::f32_gemm_32tok_vec4_with_subgroup(true),
        ),
        (
            "conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32",
            spirv::conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32(),
        ),
        (
            "conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32_sub",
            spirv::conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32_with_subgroup(true),
        ),
    ];
    for (name, words) in portable_modules {
        assert_eq!(
            spirv::validate_spirv_module(&words, Some(false)),
            Ok(()),
            "portable SPIR-V validation failed for {name}"
        );
    }
    for (name, words) in [
        (
            "pq2_q8k_gemv_sdot",
            spirv::pq2_q8k_gemv_coalesced(true, true, false),
        ),
        (
            "pq2_q8k_4tok_sdot",
            spirv::pq2_q8k_gemm_4tok_coalesced(true, false, false),
        ),
        (
            "pq2_q8k_16tok_sdot",
            spirv::pq2_q8k_gemm_16tok_coalesced(true, false, false),
        ),
        (
            "pq2_q8k_16tok_sdot_fused_res",
            spirv::pq2_q8k_gemm_16tok_coalesced(true, true, true),
        ),
        (
            "pq2_q8_0_4tok_sdot",
            spirv::pq2_q8_0_gemm_4tok_coalesced(true),
        ),
        (
            "ptq1_q8_0_4tok_sdot_src",
            spirv::ptq1_q8_0_gemm_4tok_coalesced(true, false),
        ),
        (
            "ptq1_q8_0_4tok_sdot_pin",
            spirv::ptq1_q8_0_gemm_4tok_coalesced(true, true),
        ),
        (
            "ptq1_q8_0_16tok_sdot_src",
            spirv::ptq1_q8_0_gemm_16tok_coalesced(true, false),
        ),
        (
            "ptq1_q8_0_16tok_sdot_pin",
            spirv::ptq1_q8_0_gemm_16tok_coalesced(true, true),
        ),
        ("q8_0_q8_0_sdot", spirv::q8_0_q8_0_gemv_coalesced(true)),
        (
            "q8_0_q8_0_4tok_sdot",
            spirv::q8_0_q8_0_gemm_4tok_coalesced(true),
        ),
        (
            "q8_0_q8_0_16tok_sdot",
            spirv::q8_0_q8_0_gemm_16tok_coalesced(true),
        ),
        (
            "pq2_q8k_gate_up_swiglu_gemv_sdot_unpinned",
            spirv::pq2_q8k_gate_up_swiglu_gemv_coalesced(true, false, false),
        ),
        (
            "pq2_q8k_gate_up_swiglu_gemv_sdot_pinned",
            spirv::pq2_q8k_gate_up_swiglu_gemv_coalesced(true, true, true),
        ),
        (
            "pq2_q8k_gate_up_swiglu_4tok_sdot_unpinned",
            spirv::pq2_q8k_gate_up_swiglu_4tok_coalesced(true, false, false),
        ),
        (
            "pq2_q8k_gate_up_swiglu_4tok_sdot_pinned",
            spirv::pq2_q8k_gate_up_swiglu_4tok_coalesced(true, true, true),
        ),
        (
            "pq2_q8_0_gate_up_swiglu_gemv_sdot_source",
            spirv::pq2_q8_0_gate_up_swiglu_gemv_coalesced(true, false),
        ),
        (
            "pq2_q8_0_gate_up_swiglu_gemv_sdot_pinned",
            spirv::pq2_q8_0_gate_up_swiglu_gemv_coalesced(true, true),
        ),
        (
            "pq2_q8_0_gate_up_swiglu_4tok_sdot_source",
            spirv::pq2_q8_0_gate_up_swiglu_4tok_coalesced(true, false),
        ),
        (
            "pq2_q8_0_gate_up_swiglu_4tok_sdot_pinned",
            spirv::pq2_q8_0_gate_up_swiglu_4tok_coalesced(true, true),
        ),
        (
            "ptq1_q8_0_gate_up_swiglu_gemv_sdot_source",
            spirv::ptq1_q8_0_gate_up_swiglu_gemv_coalesced(true, false, false),
        ),
        (
            "ptq1_q8_0_gate_up_swiglu_gemv_sdot_pinned",
            spirv::ptq1_q8_0_gate_up_swiglu_gemv_coalesced(true, true, true),
        ),
        (
            "ptq1_q8_0_gate_up_swiglu_4tok_sdot_source",
            spirv::ptq1_q8_0_gate_up_swiglu_4tok_coalesced(true, false, false),
        ),
        (
            "ptq1_q8_0_gate_up_swiglu_4tok_sdot_pinned",
            spirv::ptq1_q8_0_gate_up_swiglu_4tok_coalesced(true, true, true),
        ),
    ] {
        assert_eq!(
            spirv::validate_spirv_module(&words, Some(true)),
            Ok(()),
            "OpSDot SPIR-V validation failed for {name}"
        );
    }
    assert_eq!(
        spirv::extract_local_size(&spirv::fused_basis_hadamard1024_q8k_4plane(true)),
        Ok([256, 1, 1])
    );
    assert_eq!(
        spirv::extract_local_size(&spirv::add_rms_norm_hadamard1024_q8k_4plane_with_subgroup(
            true, false
        )),
        Ok([256, 1, 1])
    );
    assert_eq!(
        spirv::extract_local_size(&spirv::add_rms_norm_hadamard1024_q8_0_with_subgroup(
            true, true, true
        )),
        Ok([256, 1, 1])
    );
    assert_eq!(
        spirv::extract_local_size(&spirv::pq2_q8k_gemm_16tok_coalesced(true, false, false)),
        Ok([64, 8, 1])
    );
    assert_eq!(
        spirv::extract_local_size(&spirv::q8_0_q8_0_gemm_16tok_coalesced(false)),
        Ok([64, 8, 1])
    );
    assert_eq!(
        spirv::extract_local_size(&spirv::ptq1_q8_0_gemm_16tok_coalesced(true, true)),
        Ok([64, 8, 1])
    );
    assert_eq!(
        spirv::extract_local_size(&spirv::f32_gemm_32tok_vec4_with_subgroup(true)),
        Ok([64, 8, 1])
    );
    assert_eq!(
        spirv::extract_local_size(
            &spirv::conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32_with_subgroup(true)
        ),
        Ok([64, 1, 1])
    );
}

#[test]
fn command_batch_recorder_starts_empty_and_rejects_zero_chunk_limit() -> TestResult {
    let mut rec = CommandBatchRecorder::new();
    assert!(rec.is_empty());
    assert_eq!(rec.len(), 0);
    assert_eq!(rec.total_descriptors(), 0);
    assert_eq!(rec.intra_batch_barrier_count(), 0);
    assert!(rec.split_chunks(0).is_err());
    assert_eq!(rec.split_chunks(8)?.len(), 0);
    assert_eq!(rec.identity_sha256()?, rec.identity_sha256()?);
    rec.clear();
    assert!(rec.is_empty());
    Ok(())
}

#[test]
fn tdr_chunk_policy_enforces_bounds_and_cuts_64_layer_submits() -> TestResult {
    let default = TdrChunkPolicy::default();
    assert_eq!(default.layers_per_submit, 8);
    assert!(default.expected_submits_for_layers(64)? <= 8);
    assert_eq!(
        default.layer_chunk_ranges(64)?,
        vec![0..8, 8..16, 16..24, 24..32, 32..40, 40..48, 48..56, 56..64]
    );
    assert_eq!(
        TdrChunkPolicy::new(1, 512)?.expected_submits_for_layers(64)?,
        64
    );

    assert!(TdrChunkPolicy::new(0, 2048).is_err());
    assert!(TdrChunkPolicy::new(65, 2048).is_err());
    assert!(TdrChunkPolicy::new(8, 0).is_err());
    assert!(TdrChunkPolicy::new(8, 4097).is_err());
    Ok(())
}

#[test]
fn synthetic_hybrid_model_builds_and_config_defaults_are_well_formed() -> TestResult {
    let model = synthetic_hybrid_qwen35_model("offline-hybrid-parity-check")?;
    let mut cpu = Qwen35::new(model, 16)?;
    let l0 = cpu.evaluate(0)?;
    assert_eq!(l0.len(), 16);
    assert!(l0.iter().all(|v| v.is_finite()));

    let cfg = VulkanBatchedConfig::default();
    assert_eq!(cfg.kv_precision, VulkanKvPrecision::Fp16);
    assert_eq!(cfg.tdr_policy.layers_per_submit, 8);
    assert_eq!(cfg.prefill_tile_tokens, 64);
    assert_eq!(cfg.kv_precision.name(), "fp16");
    assert_eq!(VulkanKvPrecision::Fp32.name(), "fp32");

    // Odd-128 width synthetic hybrid model builds cleanly for PQ2_0 x Q8_0 / PTQ1_0 x Q8_0 parity.
    let odd_model =
        synthetic_hybrid_qwen35_model_with_layout("offline-odd128-hybrid", 384, 384, 32)?;
    let mut cpu_odd = Qwen35::new(odd_model, 16)?;
    let odd_l0 = cpu_odd.evaluate(0)?;
    assert_eq!(odd_l0.len(), 16);
    assert!(odd_l0.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_batched_hybrid_graph_matches_cpu_qwen35_and_controls_submit_count() -> TestResult {
    let cpu_model = synthetic_hybrid_qwen35_model("live-batched-hybrid-parity")?;
    let gpu_model_batched = synthetic_hybrid_qwen35_model("live-batched-hybrid-parity")?;
    let gpu_model_single = synthetic_hybrid_qwen35_model("live-batched-hybrid-parity")?;
    let gpu_model_fp32kv = synthetic_hybrid_qwen35_model("live-batched-hybrid-parity")?;

    let mut cpu = Qwen35::new(cpu_model, 16)?;
    let mut batched =
        VulkanBatchedGraphExecutor::open(&gpu_model_batched, VulkanBatchedConfig::default())?;
    let id1 = batched.identity_sha256().to_owned();

    // Token 0: evaluate across all 3 layers (2 recurrent GDN + 1 full attention) in 1 GPU submit.
    let cpu_t0 = cpu.evaluate(0)?;
    let gpu_t0 = batched.evaluate_token(0)?;
    assert_close(&gpu_t0, &cpu_t0, 1e-4, "batched hybrid token 0 (fp16 kv)");
    assert_eq!(batched.submits_completed(), 1);
    assert_eq!(batched.position(), 1);

    // Checkpoint after token 0, advance through ingest + token 2, verify CPU parity, then restore.
    let cp0 = batched.checkpoint()?;
    assert_eq!(cp0.position(), 1);
    assert_eq!(cp0.layer_count(), 3);

    cpu.ingest(1)?;
    batched.ingest_token(1)?;
    assert_eq!(batched.submits_completed(), 2);

    let cpu_t2 = cpu.evaluate(2)?;
    let gpu_t2 = batched.evaluate_token(2)?;
    assert_close(
        &gpu_t2,
        &cpu_t2,
        1e-4,
        "batched hybrid token 2 after ingest",
    );
    assert_eq!(batched.submits_completed(), 3);

    // Restore back to checkpoint after token 0 and verify deterministic replay at position 1.
    batched.restore(&cp0)?;
    assert_eq!(batched.position(), 1);
    let gpu_t1 = batched.evaluate_token(1)?;
    let mut cpu_replay = Qwen35::new(
        synthetic_hybrid_qwen35_model("live-batched-hybrid-parity")?,
        16,
    )?;
    let _ = cpu_replay.evaluate(0)?;
    let cpu_t1 = cpu_replay.evaluate(1)?;
    assert_close(&gpu_t1, &cpu_t1, 1e-4, "batched hybrid restore token 1");

    // Reset back to position 0 and confirm identical logits to initial token 0.
    batched.reset()?;
    assert_eq!(batched.position(), 0);
    let gpu_t0_reset = batched.evaluate_token(0)?;
    assert_close(&gpu_t0_reset, &gpu_t0, 1e-5, "batched hybrid reset replay");
    assert!(!batched.is_faulted());

    // Verify `layers_per_submit = 1` splits the 3-layer token into 3 submits while producing identical logits.
    let cfg_1layer = VulkanBatchedConfig {
        tdr_policy: TdrChunkPolicy::new(1, 1024)?,
        ..VulkanBatchedConfig::default()
    };
    let mut chunked_1 = VulkanBatchedGraphExecutor::open(&gpu_model_single, cfg_1layer)?;
    let chunked_t0 = chunked_1.evaluate_token(0)?;
    assert_close(&chunked_t0, &gpu_t0, 1e-5, "1-layer chunking vs 8-layer");
    assert_eq!(chunked_1.submits_completed(), 3);
    assert_ne!(chunked_1.identity_sha256(), id1);

    // Verify Fp32 KV storage precision path also matches CPU.
    let cfg_fp32 = VulkanBatchedConfig {
        kv_precision: VulkanKvPrecision::Fp32,
        ..VulkanBatchedConfig::default()
    };
    let mut fp32_kv = VulkanBatchedGraphExecutor::open(&gpu_model_fp32kv, cfg_fp32)?;
    let fp32_t0 = fp32_kv.evaluate_token(0)?;
    assert_close(&fp32_t0, &cpu_t0, 1e-4, "fp32 kv token 0");
    assert_eq!(fp32_kv.submits_completed(), 1);

    Ok(())
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_direct_f16kv_attention_strategies_match_cpu_qwen35() -> TestResult {
    for (label, strategy) in [
        ("direct-f16kv-fused", AttentionStrategy::ForceFused),
        (
            "direct-f16kv-decomposed",
            AttentionStrategy::ForceDecomposed,
        ),
    ] {
        let cpu_model = synthetic_hybrid_qwen35_model(label)?;
        let gpu_model = synthetic_hybrid_qwen35_model(label)?;
        let mut cpu = Qwen35::with_adapters_and_kv(
            cpu_model,
            16,
            64 * 1024 * 1024,
            MatvecBackend::Auto,
            None,
            KvCachePolicy::F16,
        )?;
        let mut gpu = VulkanBatchedGraphExecutor::open(
            &gpu_model,
            VulkanBatchedConfig {
                kv_precision: VulkanKvPrecision::Fp16,
                attention_strategy: strategy,
                ..VulkanBatchedConfig::default()
            },
        )?;
        let cpu_t0 = cpu.evaluate(0)?;
        let gpu_t0 = gpu.evaluate_token(0)?;
        assert_close(&gpu_t0, &cpu_t0, 1e-4, &format!("{label} token 0"));

        cpu.ingest(1)?;
        gpu.ingest_token(1)?;
        cpu.ingest(2)?;
        gpu.ingest_token(2)?;

        let cpu_t3 = cpu.evaluate(3)?;
        let gpu_t3 = gpu.evaluate_token(3)?;
        assert_close(&gpu_t3, &cpu_t3, 1e-4, &format!("{label} token 3"));
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Tests MultiRank GPU LoRA parity, 0.0 bypass, scale invalidation, and F32 multi-rank."
)]
#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_lora_multi_rank_and_dynamic_scale_match_cpu_qwen35() -> TestResult {
    let base_id = "live-lora-parity";
    let cpu_model_adapted = synthetic_hybrid_qwen35_model(base_id)?;
    let gpu_model_adapted = synthetic_hybrid_qwen35_model(base_id)?;
    let mr_model = synthetic_multi_rank_adapter(&cpu_model_adapted, "mr-f16-lora-id", 2.0, 4, 1)?;
    let mr_gpu_model =
        synthetic_multi_rank_adapter(&gpu_model_adapted, "mr-f16-lora-id", 2.0, 4, 1)?;

    let cpu_mr =
        MultiRankAdapter::from_model(&cpu_model_adapted, &mr_model, MultiRankPolicy::AnyLinear)?;
    let mut cpu_adapted = Qwen35::with_adapters_and_kv(
        cpu_model_adapted,
        16,
        64 * 1024 * 1024,
        MatvecBackend::Auto,
        Some((cpu_mr, 1.25)),
        KvCachePolicy::F16,
    )?;

    let mut gpu = VulkanBatchedGraphExecutor::open_with_adapters(
        &gpu_model_adapted,
        VulkanBatchedConfig::default(),
        VulkanBatchedAdapters {
            multi_rank: Some(VulkanMultiRankAdapterSpec {
                adapter: &mr_gpu_model,
                policy: MultiRankPolicy::AnyLinear,
                scale: 1.25,
            }),
            residual_projection: None,
        },
    )?;
    assert_eq!(gpu.multi_rank_scale(), Some(1.25));
    let id_adapted = gpu.identity_sha256().to_owned();

    let ref_t0 = cpu_adapted.evaluate(0)?;
    let gpu_t0 = gpu.evaluate_token(0)?;
    assert_close(&gpu_t0, &ref_t0, 2e-4, "multi-rank lora token 0");
    let saved_snap = gpu.checkpoint()?;

    cpu_adapted.ingest(1)?;
    gpu.ingest_token(1)?;
    let ref_t2 = cpu_adapted.evaluate(2)?;
    let gpu_t2 = gpu.evaluate_token(2)?;
    assert_close(&gpu_t2, &ref_t2, 2e-4, "multi-rank lora token 2");

    // Fast-path `scale == 0.0` bypass must change identity, invalidate stale checkpoints,
    // and match unadapted base CPU logits cleanly.
    gpu.reset_with_adapter_scales(Some(0.0))?;
    assert_eq!(gpu.multi_rank_scale(), Some(0.0));
    let id_zero = gpu.identity_sha256().to_owned();
    assert_ne!(id_zero, id_adapted);
    assert!(gpu.restore(&saved_snap).is_err());

    let mut cpu_base = Qwen35::with_adapters_and_kv(
        synthetic_hybrid_qwen35_model(base_id)?,
        16,
        64 * 1024 * 1024,
        MatvecBackend::Auto,
        None,
        KvCachePolicy::F16,
    )?;
    let cpu_base_t0 = cpu_base.evaluate(0)?;
    let gpu_zero_t0 = gpu.evaluate_token(0)?;
    assert_close(&gpu_zero_t0, &cpu_base_t0, 1e-4, "scale 0.0 bypass token 0");
    let cpu_base_t1 = cpu_base.evaluate(1)?;
    let gpu_zero_t1 = gpu.evaluate_token(1)?;
    assert_close(&gpu_zero_t1, &cpu_base_t1, 1e-4, "scale 0.0 bypass token 1");

    // Dynamic scale updates invalidate identity and reproduce updated CPU reference after reset.
    gpu.set_multi_rank_scale(1.0)?;
    let id_one = gpu.identity_sha256().to_owned();
    assert_ne!(id_one, id_zero);
    assert_ne!(id_one, id_adapted);
    gpu.reset()?;
    assert_eq!(gpu.identity_sha256(), id_one);

    // Reject invalid scales and verify error does not mutate configured scales.
    assert!(gpu.set_multi_rank_scale(-0.1).is_err());
    assert!(gpu.set_multi_rank_scale(2.5).is_err());
    assert!(gpu.set_multi_rank_scale(f32::NAN).is_err());
    assert_eq!(gpu.multi_rank_scale(), Some(1.0));

    let base_cpu2 = synthetic_hybrid_qwen35_model(base_id)?;
    let mr_2 = synthetic_multi_rank_adapter(&base_cpu2, "mr-f16-lora-id", 2.0, 4, 1)?;
    let mut cpu_updated = Qwen35::with_adapters_and_kv(
        base_cpu2,
        16,
        64 * 1024 * 1024,
        MatvecBackend::Auto,
        Some((
            MultiRankAdapter::from_model(&gpu_model_adapted, &mr_2, MultiRankPolicy::AnyLinear)?,
            1.0,
        )),
        KvCachePolicy::F16,
    )?;
    let cpu_upd_t0 = cpu_updated.evaluate(0)?;
    let gpu_upd_t0 = gpu.evaluate_token(0)?;
    assert_close(&gpu_upd_t0, &cpu_upd_t0, 2e-4, "rescaled lora token 0");

    // Verify F32 multi-rank adapter path.
    let f32_host_model = synthetic_hybrid_qwen35_model("mr-f32-base")?;
    let f32_device_model = synthetic_hybrid_qwen35_model("mr-f32-base")?;
    let mr_f32 = synthetic_multi_rank_adapter(&f32_host_model, "mr-f32-lora-id", 3.0, 4, 0)?;
    let mut cpu_mr_f32 = Qwen35::with_adapters_and_kv(
        f32_host_model,
        16,
        64 * 1024 * 1024,
        MatvecBackend::Auto,
        Some((
            MultiRankAdapter::from_model(&f32_device_model, &mr_f32, MultiRankPolicy::AnyLinear)?,
            1.25,
        )),
        KvCachePolicy::F16,
    )?;
    let mut gpu_mr_f32 = VulkanBatchedGraphExecutor::open_with_adapters(
        &f32_device_model,
        VulkanBatchedConfig::default(),
        VulkanBatchedAdapters {
            multi_rank: Some(VulkanMultiRankAdapterSpec {
                adapter: &mr_f32,
                policy: MultiRankPolicy::AnyLinear,
                scale: 1.25,
            }),
            residual_projection: None,
        },
    )?;
    let cpu_f32_t0 = cpu_mr_f32.evaluate(0)?;
    let gpu_f32_t0 = gpu_mr_f32.evaluate_token(0)?;
    assert_close(&gpu_f32_t0, &cpu_f32_t0, 2e-4, "f32 multi-rank token 0");
    Ok(())
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_decoder_trait_and_runtime_parity() -> TestResult {
    let cpu_model = synthetic_hybrid_qwen35_model("decoder-trait-parity")?;
    let gpu_model = synthetic_hybrid_qwen35_model("decoder-trait-parity")?;
    let limited_model = synthetic_hybrid_qwen35_model("decoder-trait-limit")?;

    let mut cpu = Qwen35::new(cpu_model, 16)?;
    let mut gpu = VulkanBatchedGraphExecutor::open(&gpu_model, VulkanBatchedConfig::default())?;

    assert_eq!(Decoder::vocab_size(&gpu), 16);
    assert_ne!(Decoder::identity(&gpu), "");
    Decoder::admit_work(&gpu, 2, 1)?;

    let mut gpu_logits = Vec::new();
    Decoder::evaluate_into(&mut gpu, 0, &mut gpu_logits)?;
    let cpu_t0 = cpu.evaluate(0)?;
    assert_close(&gpu_logits, &cpu_t0, 1e-4, "Decoder::evaluate_into token 0");

    let mut cp = Decoder::checkpoint(&gpu)?;
    Decoder::ingest_block(&mut gpu, &[1, 2], &|| Ok(()))?;
    cpu.ingest(1)?;
    cpu.ingest(2)?;

    let mut finite_logits = Vec::new();
    Decoder::evaluate_finite_into(&mut gpu, 3, &mut finite_logits)?;
    let cpu_t3 = cpu.evaluate(3)?;
    assert_close(
        &finite_logits,
        &cpu_t3,
        1e-4,
        "Decoder::ingest_block + evaluate_finite_into",
    );

    Decoder::checkpoint_into(&gpu, &mut cp)?;
    assert!(Decoder::checkpoint_bytes(&gpu) > 0);
    Decoder::restore(&mut gpu, &cp)?;
    Decoder::reset(&mut gpu)?;
    let reset_logits = Decoder::evaluate(&mut gpu, 0)?;
    assert_close(&reset_logits, &cpu_t0, 1e-4, "Decoder::reset + evaluate");

    // Verify Runtime::new accepts VulkanBatchedGraphExecutor cleanly.
    Decoder::reset(&mut gpu)?;
    let cp_bytes = Decoder::checkpoint_bytes(&gpu).max(4096);
    let _runtime = Runtime::new(
        gpu,
        Limits {
            context_tokens: 16,
            checkpoints: 2,
            checkpoint_bytes: cp_bytes.saturating_mul(8),
        },
    )?;

    // Verify `evaluate_into` clears stale output buffer when exceeding `context_limit`.
    let mut limited = VulkanBatchedGraphExecutor::open(
        &limited_model,
        VulkanBatchedConfig {
            context_limit: Some(1),
            ..VulkanBatchedConfig::default()
        },
    )?;
    let mut err_logits = vec![42.0_f32; 4];
    Decoder::evaluate_into(&mut limited, 0, &mut err_logits)?;
    assert!(Decoder::evaluate_into(&mut limited, 1, &mut err_logits).is_err());
    assert_eq!(err_logits, Vec::<f32>::new());
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Tests batched ingest parity across Fp16/Fp32 KV caches, tile sizes 1..=19, submit amortization, and checkpoint identity."
)]
#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_batched_prefill_matches_sequential_ingest_and_checkpoint() -> TestResult {
    let invalid_zero = synthetic_hybrid_qwen35_model("invalid-tile-0")?;
    assert!(
        VulkanBatchedGraphExecutor::open(
            &invalid_zero,
            VulkanBatchedConfig {
                prefill_tile_tokens: 0,
                ..VulkanBatchedConfig::default()
            },
        )
        .is_err()
    );
    let invalid_over = synthetic_hybrid_qwen35_model("invalid-tile-257")?;
    assert!(
        VulkanBatchedGraphExecutor::open(
            &invalid_over,
            VulkanBatchedConfig {
                prefill_tile_tokens: bonsai_prism_runtime::MAX_PREFILL_BLOCK_TOKENS + 1,
                ..VulkanBatchedConfig::default()
            },
        )
        .is_err()
    );

    let full_seq: [u32; 19] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 3, 7, 11,
    ];
    for kv_precision in [VulkanKvPrecision::Fp16, VulkanKvPrecision::Fp32] {
        let mut seq_1tok_exec = VulkanBatchedGraphExecutor::open(
            &synthetic_hybrid_qwen35_model("batched-vs-seq-base")?,
            VulkanBatchedConfig {
                kv_precision,
                prefill_tile_tokens: 1,
                ..VulkanBatchedConfig::default()
            },
        )?;
        let mut cpu = Qwen35::with_adapters_and_kv(
            synthetic_hybrid_qwen35_model("batched-vs-seq-base")?,
            32,
            64 * 1024 * 1024,
            MatvecBackend::Auto,
            None,
            KvCachePolicy::F16,
        )?;
        let mut seq_refs = Vec::new();
        for &len in &[1_usize, 3, 4, 7, 8, 16, 19] {
            seq_1tok_exec.reset()?;
            cpu.reset()?;
            let tokens = &full_seq[..len];
            let seq_submits_before = seq_1tok_exec.submits_completed();
            for &tok in tokens {
                seq_1tok_exec.ingest_token(tok)?;
                cpu.ingest(tok)?;
            }
            let seq_submits = seq_1tok_exec.submits_completed() - seq_submits_before;
            let seq_logits = seq_1tok_exec.evaluate_token(2)?;
            let cpu_logits = cpu.evaluate(2)?;
            assert_close_rel(&seq_logits, &cpu_logits, 5e-3, 5e-3, "seq vs cpu reference");
            seq_refs.push((len, seq_submits, seq_logits, cpu_logits));
        }

        for &tile_cfg in &[8_usize, 16] {
            let tile_config = VulkanBatchedConfig {
                kv_precision,
                prefill_tile_tokens: tile_cfg,
                ..VulkanBatchedConfig::default()
            };
            let mut same_cfg_seq = VulkanBatchedGraphExecutor::open(
                &synthetic_hybrid_qwen35_model("batched-vs-seq-base")?,
                tile_config.clone(),
            )?;
            let mut bat_exec = VulkanBatchedGraphExecutor::open(
                &synthetic_hybrid_qwen35_model("batched-vs-seq-base")?,
                tile_config,
            )?;

            for (len, seq_submits, seq_logits, cpu_logits) in &seq_refs {
                let len = *len;
                let tokens = &full_seq[..len];
                same_cfg_seq.reset()?;
                bat_exec.reset()?;

                for &tok in tokens {
                    same_cfg_seq.ingest_token(tok)?;
                }
                let seq_cp = same_cfg_seq.checkpoint()?;

                let submits_before = bat_exec.submits_completed();
                Decoder::ingest_block(&mut bat_exec, tokens, &|| Ok(()))?;
                let bat_submits = bat_exec.submits_completed() - submits_before;
                assert_eq!(bat_exec.position(), len);
                if len >= 4 {
                    assert!(
                        bat_submits < *seq_submits,
                        "expected submit amortization for len={len}, tile={tile_cfg}: bat={bat_submits} seq={seq_submits}"
                    );
                }

                let bat_cp = bat_exec.checkpoint()?;
                assert_eq!(bat_cp.position(), seq_cp.position());
                assert_eq!(bat_cp.layer_count(), seq_cp.layer_count());
                assert_eq!(
                    bat_cp.identity_sha256()?,
                    seq_cp.identity_sha256()?,
                    "checkpoint SHA-256 mismatch for len={len} tile={tile_cfg} {kv_precision:?}"
                );
                let bat_logits = bat_exec.evaluate_token(2)?;
                assert_close(
                    &bat_logits,
                    seq_logits,
                    1e-5,
                    &format!("batched vs sequential len={len} tile={tile_cfg} {kv_precision:?}"),
                );
                assert_close_rel(
                    &bat_logits,
                    cpu_logits,
                    5e-3,
                    5e-3,
                    &format!("batched vs cpu len={len} tile={tile_cfg} {kv_precision:?}"),
                );
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Tests odd-128 Q8_0 4-token GEMM, MultiRank LoRA, zero-scale bypass, sub-tiled attention fallback, and cancellation rollback."
)]
#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_batched_prefill_odd128_q8_0_lora_subtile_and_cancellation() -> TestResult {
    // 1. Odd-128 column hybrid model + MultiRank LoRA across T=1, 3, 7, 16.
    let base_seq_model = synthetic_hybrid_qwen35_model_with_layout("odd128-lora", 384, 384, 32)?;
    let base_bat_model = synthetic_hybrid_qwen35_model_with_layout("odd128-lora", 384, 384, 32)?;
    let mr_model = synthetic_multi_rank_adapter(&base_seq_model, "mr-odd128", 2.0, 4, 1)?;
    let make_adapters = || VulkanBatchedAdapters {
        multi_rank: Some(VulkanMultiRankAdapterSpec {
            adapter: &mr_model,
            policy: MultiRankPolicy::AnyLinear,
            scale: 1.25,
        }),
        residual_projection: None,
    };

    let mut seq_exec = VulkanBatchedGraphExecutor::open_with_adapters(
        &base_seq_model,
        VulkanBatchedConfig {
            prefill_tile_tokens: 1,
            ..VulkanBatchedConfig::default()
        },
        make_adapters(),
    )?;
    let mut bat_exec = VulkanBatchedGraphExecutor::open_with_adapters(
        &base_bat_model,
        VulkanBatchedConfig {
            prefill_tile_tokens: 16,
            ..VulkanBatchedConfig::default()
        },
        make_adapters(),
    )?;

    let tokens: [u32; 7] = [0, 2, 4, 6, 8, 10, 12];
    for &t in &tokens {
        seq_exec.ingest_token(t)?;
    }
    bat_exec.ingest_tokens_batched(&tokens)?;
    assert_eq!(bat_exec.position(), seq_exec.position());
    let seq_logits = seq_exec.evaluate_token(5)?;
    let bat_logits = bat_exec.evaluate_token(5)?;
    assert_close(&bat_logits, &seq_logits, 2e-4, "odd128 lora batched vs seq");

    // Zero-scale LoRA bypass in batched mode must match unadapted sequential base.
    seq_exec.reset_with_adapter_scales(Some(0.0))?;
    bat_exec.reset_with_adapter_scales(Some(0.0))?;
    for &t in &tokens[..4] {
        seq_exec.ingest_token(t)?;
    }
    bat_exec.ingest_tokens_batched(&tokens[..4])?;
    let seq_zero = seq_exec.evaluate_token(1)?;
    let bat_zero = bat_exec.evaluate_token(1)?;
    assert_close(&bat_zero, &seq_zero, 1e-4, "odd128 zero-scale batched");

    // 2. Tight scratch budget forcing attention sub-tiling (score_tokens < tile_tokens)
    //    with Decomposed3Stage attention on context_length=1024 (1-tok score = 16 KiB).
    let sub_model = synthetic_hybrid_qwen35_model_with_layout("subtile-attn", 384, 384, 1024)?;
    let mut subtile_exec = VulkanBatchedGraphExecutor::open(
        &sub_model,
        VulkanBatchedConfig {
            prefill_tile_tokens: 8,
            attention_strategy: AttentionStrategy::ForceDecomposed,
            scratch_budget_bytes: 450 * 1024,
            ..VulkanBatchedConfig::default()
        },
    )?;
    let mut sub_seq = VulkanBatchedGraphExecutor::open(
        &synthetic_hybrid_qwen35_model_with_layout("subtile-attn", 384, 384, 1024)?,
        VulkanBatchedConfig {
            prefill_tile_tokens: 1,
            attention_strategy: AttentionStrategy::ForceDecomposed,
            ..VulkanBatchedConfig::default()
        },
    )?;
    let sub_tokens: [u32; 5] = [1, 3, 5, 7, 9];
    for &t in &sub_tokens {
        sub_seq.ingest_token(t)?;
    }
    subtile_exec.ingest_tokens_batched(&sub_tokens)?;
    assert_close(
        &subtile_exec.evaluate_token(2)?,
        &sub_seq.evaluate_token(2)?,
        1e-4,
        "sub-tiled decomposed attention parity",
    );

    // 3. Cancellation & fault rollback: pre-tile cancellation leaves state intact; mid-tile
    //    cancellation with `layers_per_submit = 1` latches inconsistent state until `restore`.
    let mut cancel_exec = VulkanBatchedGraphExecutor::open(
        &synthetic_hybrid_qwen35_model("cancel-test")?,
        VulkanBatchedConfig {
            tdr_policy: TdrChunkPolicy::new(1, 2048)?,
            prefill_tile_tokens: 4,
            ..VulkanBatchedConfig::default()
        },
    )?;
    cancel_exec.ingest_tokens_batched(&[0, 1])?;
    let good_cp = cancel_exec.checkpoint()?;

    let err_before = Decoder::ingest_block(&mut cancel_exec, &[2, 3, 4], &|| {
        Err("pre-tile cancel".into())
    });
    assert!(err_before.is_err());
    assert_eq!(cancel_exec.position(), 2);
    let _ = cancel_exec.evaluate_token(2)?;

    cancel_exec.restore(&good_cp)?;
    let checks = AtomicUsize::new(0);
    let err_mid = Decoder::ingest_block(&mut cancel_exec, &[2, 3, 4], &|| {
        let count = checks.fetch_add(1, Ordering::Relaxed);
        if count >= 1 {
            return Err("mid-tile cancel".into());
        }
        Ok(())
    });
    assert!(err_mid.is_err());
    assert!(cancel_exec.evaluate_token(2).is_err());
    cancel_exec.restore(&good_cp)?;
    assert_eq!(cancel_exec.position(), 2);
    assert_eq!(cancel_exec.evaluate_token(2)?.len(), 16);
    Ok(())
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Scalar reference preserves exact left-to-right (w_scale * a_scale) * isum rounding."
)]
fn cpu_q8_0_q8_0_reference(tensor: &Tensor, activation: &[Q8Block]) -> Vec<f32> {
    let cols = tensor.dimensions[0];
    let rows = tensor.dimensions[1];
    let blocks_per_row = cols / 32;
    let row_bytes = blocks_per_row * 34;
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut acc = 0.0_f32;
        for (b, act) in activation.iter().enumerate() {
            let off = r * row_bytes + b * 34;
            let scale_bits = u16::from_le_bytes([tensor.data[off], tensor.data[off + 1]]);
            let w_scale = bonsai_ternary::half_to_float(scale_bits);
            let mut isum = 0_i32;
            for (i, &av) in act.values.iter().enumerate() {
                let wv = i8::from_le_bytes([tensor.data[off + 2 + i]]);
                isum += i32::from(wv) * i32::from(av);
            }
            // All Q8_0 32-elem integer dot sums satisfy |isum| <= 32*128*127 = 520_192, which fits in i16*32768 + i16 exact f32.
            let hi = isum >> 15;
            let lo = isum - (hi << 15);
            let exact_f32 = f32::from(i16::try_from(hi).unwrap_or(0)) * 32768.0_f32
                + f32::from(i16::try_from(lo).unwrap_or(0));
            acc += (w_scale * act.scale) * exact_f32;
        }
        out.push(acc);
    }
    out
}

fn clone_with_q8_0_weights(base: &Model, seed: usize) -> Model {
    let mut tensors = base.tensors.clone();
    let embd = tensors["output.weight"].dimensions[0];
    let vocab = tensors["output.weight"].dimensions[1];
    tensors.insert(
        "output.weight".to_owned(),
        build_q8_0_tensor("output.weight", embd, vocab, seed + 1),
    );
    // Mix Q8_0 with PQ2 (`ffn_up`) and PTQ1 (`attn_q`, `attn_v`) inside sibling projection groups.
    let ffn = tensors["blk.0.ffn_gate.weight"].dimensions[1];
    tensors.insert(
        "blk.0.ffn_gate.weight".to_owned(),
        build_q8_0_tensor("blk.0.ffn_gate.weight", embd, ffn, seed + 2),
    );
    let ssm_values = tensors["blk.1.ssm_alpha.weight"].dimensions[1];
    tensors.insert(
        "blk.1.ssm_alpha.weight".to_owned(),
        build_q8_0_tensor("blk.1.ssm_alpha.weight", embd, ssm_values, seed + 3),
    );
    let kv_width = tensors["blk.2.attn_k.weight"].dimensions[1];
    tensors.insert(
        "blk.2.attn_k.weight".to_owned(),
        build_q8_0_tensor("blk.2.attn_k.weight", embd, kv_width, seed + 4),
    );
    Model {
        metadata: base.metadata.clone(),
        tensors,
        identity: format!("{}-q8_0", base.identity),
    }
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_q8_0_direct_projection_matches_cpu() -> TestResult {
    // Direct Q8_0 x Q8_0 projection parity on both OpSDot and Portable fallback with non-64 rows
    // and non-128-multiple width (`cols = 160`, `rows = 71`).
    let tensor = build_q8_0_tensor("direct.q8_0", 160, 71, 9);
    let act: Vec<Q8Block> = (0..5)
        .map(|b| {
            let values = std::array::from_fn(|i| {
                let raw = i32::try_from((b * 17 + i * 9) % 251).unwrap_or(0) - 125;
                i8::try_from(raw).unwrap_or(0)
            });
            Q8Block {
                scale: 0.015_625_f32 * f32::from(u8::try_from(b + 1).unwrap_or(1)),
                sum: 0.0,
                values,
            }
        })
        .collect();
    let expected = cpu_q8_0_q8_0_reference(&tensor, &act);

    for path in [
        ProjectionKernelPath::IntegerDotPacked4x8,
        ProjectionKernelPath::PortableIntegerFallback,
    ] {
        let mut exec = match VulkanPq2Executor::open_with_path(path, 64 * 1024 * 1024) {
            Ok(e) => e,
            Err(bonsai_adreno_vulkan::Error::Unsupported)
                if path == ProjectionKernelPath::IntegerDotPacked4x8 =>
            {
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        assert!(exec.supports_q8(&tensor));
        assert_eq!(exec.prewarm_tensors(&[&tensor])?, 1);
        let mut out = Vec::new();
        exec.project_q8(&tensor, &act, false, &mut out)?;
        assert_eq!(out.len(), expected.len());
        for (idx, (&a, &e)) in out.iter().zip(&expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{path:?} direct Q8_0 row {idx} bit mismatch: {a} != {e}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_q8_0_coalesced_projection_and_lm_head_matches_cpu() -> TestResult {
    // End-to-end graph parity with Q8_0 output.weight (lm_head) + mixed sibling groups,
    // both single-token and batched multi-token (T = 5), pinned and unpinned, sdot and portable.
    let base = synthetic_hybrid_qwen35_model_with_layout("q8-0-hybrid", 256, 256, 32)?;
    let q8_model = clone_with_q8_0_weights(&base, 17);

    for pinned in [false, true] {
        for path in [
            ProjectionKernelPath::IntegerDotPacked4x8,
            ProjectionKernelPath::PortableIntegerFallback,
        ] {
            let mut cpu = (!pinned)
                .then(|| Qwen35::new(clone_with_q8_0_weights(&base, 17), 16))
                .transpose()?;
            let mut seq_exec = match VulkanBatchedGraphExecutor::open(
                &q8_model,
                VulkanBatchedConfig {
                    kernel_path: Some(path),
                    pinned_arithmetic: Some(pinned),
                    prefill_tile_tokens: 1,
                    ..VulkanBatchedConfig::default()
                },
            ) {
                Ok(e) => e,
                Err(bonsai_adreno_vulkan::Error::Unsupported)
                    if path == ProjectionKernelPath::IntegerDotPacked4x8 =>
                {
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            let mut bat_exec = VulkanBatchedGraphExecutor::open(
                &q8_model,
                VulkanBatchedConfig {
                    kernel_path: Some(path),
                    pinned_arithmetic: Some(pinned),
                    prefill_tile_tokens: 16,
                    ..VulkanBatchedConfig::default()
                },
            )?;

            let prompt = [0_u32, 3, 5, 7, 9];
            for &tok in &prompt {
                if let Some(cpu_ref) = cpu.as_mut() {
                    cpu_ref.ingest(tok)?;
                }
                seq_exec.ingest_token(tok)?;
            }
            bat_exec.ingest_tokens_batched(&prompt)?;

            let seq_logits = seq_exec.evaluate_token(4)?;
            let bat_logits = bat_exec.evaluate_token(4)?;

            if let Some(cpu_ref) = cpu.as_mut() {
                let cpu_logits = cpu_ref.evaluate(4)?;
                assert_close_rel(
                    &seq_logits,
                    &cpu_logits,
                    5e-3,
                    5e-3,
                    &format!("Q8_0 seq vs cpu pinned={pinned} {path:?}"),
                );
            }
            assert_close(
                &bat_logits,
                &seq_logits,
                1e-5,
                &format!("Q8_0 bat vs seq pinned={pinned} {path:?}"),
            );
        }
    }
    Ok(())
}

fn synthetic_gdn_edge_model(
    identity: &str,
    ssm_head: usize,
    ssm_keys: usize,
    ssm_values: usize,
    conv_k: usize,
) -> ModelResult {
    let mut model = synthetic_hybrid_qwen35_model_with_layout(identity, 256, 256, 32)?;
    let embd = 256_usize;
    let ssm_inner = ssm_head * ssm_values;
    let conv_ch = 2 * ssm_head * ssm_keys + ssm_inner;
    model
        .metadata
        .insert("qwen35.block_count".to_owned(), MetadataValue::from(1_u32));
    model.metadata.insert(
        "qwen35.attention.recurrent_layers".to_owned(),
        MetadataValue::from(vec![true]),
    );
    model.metadata.insert(
        "qwen35.ssm.state_size".to_owned(),
        MetadataValue::from(u32::try_from(ssm_head)?),
    );
    model.metadata.insert(
        "qwen35.ssm.group_count".to_owned(),
        MetadataValue::from(u32::try_from(ssm_keys)?),
    );
    model.metadata.insert(
        "qwen35.ssm.time_step_rank".to_owned(),
        MetadataValue::from(u32::try_from(ssm_values)?),
    );
    model.metadata.insert(
        "qwen35.ssm.inner_size".to_owned(),
        MetadataValue::from(u32::try_from(ssm_inner)?),
    );
    model.metadata.insert(
        "qwen35.ssm.conv_kernel".to_owned(),
        MetadataValue::from(u32::try_from(conv_k)?),
    );
    model
        .tensors
        .retain(|k, _| !k.starts_with("blk.1.") && !k.starts_with("blk.2."));
    model.tensors.insert(
        "blk.0.attn_qkv.weight".to_owned(),
        build_pq2_tensor("blk.0.attn_qkv.weight", embd, conv_ch, 21),
    );
    model.tensors.insert(
        "blk.0.attn_gate.weight".to_owned(),
        build_pq2_tensor("blk.0.attn_gate.weight", embd, ssm_inner, 22),
    );
    model.tensors.insert(
        "blk.0.ssm_beta.weight".to_owned(),
        f32_tensor(
            "blk.0.ssm_beta.weight",
            &[embd, ssm_values],
            &fill_pattern(embd * ssm_values, 0.02, 23),
        ),
    );
    model.tensors.insert(
        "blk.0.ssm_alpha.weight".to_owned(),
        f32_tensor(
            "blk.0.ssm_alpha.weight",
            &[embd, ssm_values],
            &fill_pattern(embd * ssm_values, 0.02, 24),
        ),
    );
    model.tensors.insert(
        "blk.0.ssm_conv1d.weight".to_owned(),
        f32_tensor(
            "blk.0.ssm_conv1d.weight",
            &[conv_k, conv_ch],
            &fill_pattern(conv_k * conv_ch, 0.05, 25),
        ),
    );
    model.tensors.insert(
        "blk.0.ssm_dt.bias".to_owned(),
        f32_tensor(
            "blk.0.ssm_dt.bias",
            &[ssm_values],
            &vec![0.1_f32; ssm_values],
        ),
    );
    model.tensors.insert(
        "blk.0.ssm_a".to_owned(),
        f32_tensor("blk.0.ssm_a", &[ssm_values], &vec![-0.25_f32; ssm_values]),
    );
    model.tensors.insert(
        "blk.0.ssm_norm.weight".to_owned(),
        f32_tensor(
            "blk.0.ssm_norm.weight",
            &[ssm_head],
            &vec![1.0_f32; ssm_head],
        ),
    );
    model.tensors.insert(
        "blk.0.ssm_out.weight".to_owned(),
        build_pq2_tensor("blk.0.ssm_out.weight", ssm_inner, embd, 26),
    );
    Ok(model)
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_batched_gdn_scan_and_conv1d_edge_geometries_match_sequential() -> TestResult {
    let prompt = [0_u32, 3, 6, 9, 12, 2];
    for (ssm_head, ssm_keys, ssm_values, conv_k) in [
        (64_usize, 2_usize, 4_usize, 1_usize), // conv_k = 1 (0 history taps)
        (128, 1, 2, 8),                        // conv_k = 8 (7 history taps), 2 floats/lane
        (256, 1, 2, 4),                        // ssm_head = 256 (4 floats/lane)
        (64, 2, 4, 9),                         // conv_k = 9 (>8 serial fallback)
    ] {
        let id = format!("gdn-edge-h{ssm_head}-k{conv_k}");
        let cpu_model = synthetic_gdn_edge_model(&id, ssm_head, ssm_keys, ssm_values, conv_k)?;
        let gpu_seq_model = synthetic_gdn_edge_model(&id, ssm_head, ssm_keys, ssm_values, conv_k)?;
        let gpu_bat_model = synthetic_gdn_edge_model(&id, ssm_head, ssm_keys, ssm_values, conv_k)?;

        let mut cpu = Qwen35::new(cpu_model, 16)?;
        let cfg = VulkanBatchedConfig {
            prefill_tile_tokens: 16,
            ..VulkanBatchedConfig::default()
        };
        let mut seq_exec = VulkanBatchedGraphExecutor::open(&gpu_seq_model, cfg.clone())?;
        let mut bat_exec = VulkanBatchedGraphExecutor::open(&gpu_bat_model, cfg)?;

        for &tok in &prompt {
            cpu.ingest(tok)?;
            seq_exec.ingest_token(tok)?;
        }
        bat_exec.ingest_tokens_batched(&prompt)?;

        let seq_cp = seq_exec.checkpoint()?;
        let bat_cp = bat_exec.checkpoint()?;
        assert_eq!(
            bat_cp.identity_sha256()?,
            seq_cp.identity_sha256()?,
            "GDN checkpoint SHA-256 mismatch for ssm_head={ssm_head}, conv_k={conv_k}"
        );

        let cpu_logits = cpu.evaluate(5)?;
        let seq_logits = seq_exec.evaluate_token(5)?;
        let bat_logits = bat_exec.evaluate_token(5)?;
        assert_close(
            &bat_logits,
            &seq_logits,
            1e-5,
            &format!("bat vs seq ssm_head={ssm_head} conv_k={conv_k}"),
        );
        assert_close_rel(
            &bat_logits,
            &cpu_logits,
            5e-3,
            5e-3,
            &format!("bat vs cpu ssm_head={ssm_head} conv_k={conv_k}"),
        );
    }
    Ok(())
}

fn assert_bits_eq(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}: idx {idx} bit mismatch ({a} vs {e})"
        );
    }
}

fn repack_test_32b_coalesced(raw: &[u8], cols: usize, rows: usize, block_cols: usize) -> Vec<u32> {
    let blocks_per_row = cols / block_cols;
    let row_bytes = blocks_per_row * 34;
    let row_groups = rows.div_ceil(64);
    let mut dst = vec![0_u32; row_groups * blocks_per_row * 544];
    for rg in 0..row_groups {
        let r_base = rg * 64;
        for blk in 0..blocks_per_row {
            let tile_off = (rg * blocks_per_row + blk) * 544;
            let blk_off = blk * 34;
            for pair in 0..32 {
                let r_ev = r_base + pair * 2;
                let r_od = r_ev + 1;
                let s_ev = if r_ev < rows {
                    let b = &raw[r_ev * row_bytes + blk_off..];
                    u16::from_le_bytes([b[0], b[1]])
                } else {
                    0
                };
                let s_od = if r_od < rows {
                    let b = &raw[r_od * row_bytes + blk_off..];
                    u16::from_le_bytes([b[0], b[1]])
                } else {
                    0
                };
                dst[tile_off + pair] = u32::from(s_ev) | (u32::from(s_od) << 16);
            }
            for lane in 0..64 {
                let r = r_base + lane;
                if r >= rows {
                    continue;
                }
                let block = &raw[r * row_bytes + blk_off..][..34];
                for half_j in 0..2 {
                    for c in 0..4 {
                        let word_j = half_j * 4 + c;
                        let c_off = 2 + word_j * 4;
                        dst[tile_off + 32 + (half_j * 64 + lane) * 4 + c] = u32::from_le_bytes([
                            block[c_off],
                            block[c_off + 1],
                            block[c_off + 2],
                            block[c_off + 3],
                        ]);
                    }
                }
            }
        }
    }
    dst
}

fn repack_test_ptq1_coalesced(raw: &[u8], cols: usize, rows: usize) -> Vec<u32> {
    let blocks_per_row = cols / 128;
    let row_bytes = blocks_per_row * 28;
    let row_groups = rows.div_ceil(64);
    let mut dst = vec![0_u32; row_groups * blocks_per_row * 448];
    for rg in 0..row_groups {
        let r_base = rg * 64;
        for blk in 0..blocks_per_row {
            let tile_off = (rg * blocks_per_row + blk) * 448;
            let blk_off = blk * 28;
            for lane in 0..64 {
                let r = r_base + lane;
                if r >= rows {
                    continue;
                }
                let block = &raw[r * row_bytes + blk_off..][..28];
                for (w_idx, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
                    dst[tile_off + w_idx * 64 + lane] = u32::from_le_bytes(*chunk);
                }
            }
        }
    }
    dst
}

fn build_q8k_4plane_words(cols: usize, tokens: usize) -> (Vec<Q8KBlock>, Vec<u32>) {
    let q8k_per_tok = cols / 256;
    let mut blocks = Vec::with_capacity(tokens * q8k_per_tok);
    let mut words = Vec::with_capacity(tokens * q8k_per_tok * 72);
    for t in 0..tokens {
        for b in 0..q8k_per_tok {
            let mut values = [0_i8; 256];
            let mut sums = [0_i16; 16];
            for (i, slot) in values.iter_mut().enumerate() {
                let v = if i == 0 && (t + b).is_multiple_of(2) {
                    i8::MIN
                } else if i == 255 {
                    i8::MAX
                } else {
                    let raw = i32::try_from((i * 11 + t * 17 + b * 5) % 197).unwrap_or(0) - 98;
                    i8::try_from(raw).unwrap_or(0)
                };
                *slot = v;
                sums[i / 16] += i16::from(v);
            }
            let sign = if (t + b).is_multiple_of(2) { 1.0 } else { -1.0 };
            let scale =
                sign * (0.015_625_f32 * f32::from(u8::try_from((t + b) % 7 + 1).unwrap_or(1)));
            let blk = Q8KBlock {
                scale,
                values,
                sums,
            };
            for half in 0..2 {
                let hvals = &blk.values[half * 128..(half + 1) * 128];
                let hsum: i32 = blk.sums[half * 8..(half + 1) * 8]
                    .iter()
                    .map(|&s| i32::from(s))
                    .sum();
                words.push(blk.scale.to_bits());
                words.push((64 * hsum).cast_unsigned());
                words.push(0);
                words.push(0);
                for chunk4 in hvals.as_chunks::<4>().0 {
                    words.push(u32::from_le_bytes([
                        chunk4[0].cast_unsigned(),
                        chunk4[1].cast_unsigned(),
                        chunk4[2].cast_unsigned(),
                        chunk4[3].cast_unsigned(),
                    ]));
                }
            }
            blocks.push(blk);
        }
    }
    (blocks, words)
}

fn build_q8_0_words(cols: usize, tokens: usize) -> Vec<u32> {
    let blocks_per_tok = cols / 32;
    let mut words = Vec::with_capacity(tokens * blocks_per_tok * 12);
    for t in 0..tokens {
        for b in 0..blocks_per_tok {
            let sign = if (t + b).is_multiple_of(2) { 1.0 } else { -1.0 };
            let scale =
                sign * (0.031_25_f32 * f32::from(u8::try_from((t + b) % 5 + 1).unwrap_or(1)));
            words.push(scale.to_bits());
            words.push(0);
            words.push(0);
            words.push(0);
            for j in 0..8 {
                let b0 =
                    i8::try_from(i32::try_from((t * 7 + b * 3 + j * 4) % 181).unwrap_or(0) - 90)
                        .unwrap_or(0);
                let b1 =
                    i8::try_from(i32::try_from((t * 5 + b * 9 + j * 3) % 181).unwrap_or(0) - 90)
                        .unwrap_or(0);
                let b2 =
                    i8::try_from(i32::try_from((t * 3 + b * 7 + j * 5) % 181).unwrap_or(0) - 90)
                        .unwrap_or(0);
                let b3 =
                    i8::try_from(i32::try_from((t * 11 + b * 2 + j * 6) % 181).unwrap_or(0) - 90)
                        .unwrap_or(0);
                words.push(u32::from_le_bytes([
                    b0.cast_unsigned(),
                    b1.cast_unsigned(),
                    b2.cast_unsigned(),
                    b3.cast_unsigned(),
                ]));
            }
        }
    }
    words
}

fn clone_model(model: &Model) -> Model {
    Model {
        metadata: model.metadata.clone(),
        tensors: model.tensors.clone(),
        identity: model.identity.clone(),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Encodes and executes both unfused and fused Hadamard1024+quant paths in a single batch."
)]
fn verify_fused_hadamard_case(
    dev: &mut AdrenoVulkanDevice,
    base_rec: &CommandBatchRecorder,
    fused_pipe: bonsai_adreno_vulkan::device::PipelineId,
    unfused_pipe: bonsai_adreno_vulkan::device::PipelineId,
    src_buf: BufferId,
    sign_buf: BufferId,
    rot_tmp: BufferId,
    fused_out: BufferId,
    unfused_out: BufferId,
    unfused_push: [u32; 2],
    unfused_grid: [u32; 3],
    fused_push: &[u32; 7],
    tokens: u32,
    byte_len: usize,
    label: &str,
) -> TestResult {
    let mut rec = base_rec.clone();
    rec.push_barrier(
        unfused_pipe,
        &[BufferSpan::whole(rot_tmp), BufferSpan::whole(unfused_out)],
        &unfused_push,
        unfused_grid,
    );
    rec.push_barrier(
        fused_pipe,
        &[
            BufferSpan::whole(src_buf),
            BufferSpan::whole(sign_buf),
            BufferSpan::whole(fused_out),
        ],
        fused_push,
        [2, tokens, 1],
    );
    dev.submit_compute_batch(&rec)?;

    let mut f_bytes = vec![0_u8; byte_len];
    let mut u_bytes = vec![0_u8; byte_len];
    dev.read_buffer_bytes(fused_out, &mut f_bytes)?;
    dev.read_buffer_bytes(unfused_out, &mut u_bytes)?;
    assert_eq!(f_bytes, u_bytes, "{label}");
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Encodes unfused PermuteSSM + MulSign + Hadamard1024 chain for token batch parity."
)]
fn build_basis_unfused_batch(
    p_perm: bonsai_adreno_vulkan::device::PipelineId,
    p_mul: bonsai_adreno_vulkan::device::PipelineId,
    p_had: bonsai_adreno_vulkan::device::PipelineId,
    src_buf: BufferId,
    sign_buf: BufferId,
    perm_tmp: BufferId,
    sign_tmp: BufferId,
    rot_tmp: BufferId,
    cols_u32: u32,
    norm_bits: u32,
    use_sign: u32,
    use_perm: u32,
    kh: u32,
    rep: u32,
    hd: u32,
    tokens: u32,
) -> CommandBatchRecorder {
    let mut base_rec = CommandBatchRecorder::new();
    let mut cur = src_buf;
    if use_perm == 1 {
        base_rec.push_barrier(
            p_perm,
            &[BufferSpan::whole(cur), BufferSpan::whole(perm_tmp)],
            &[kh, rep, hd, tokens],
            [cols_u32.div_ceil(64), tokens, 1],
        );
        cur = perm_tmp;
    }
    if use_sign == 1 {
        base_rec.push_barrier(
            p_mul,
            &[
                BufferSpan::whole(cur),
                BufferSpan::whole(sign_buf),
                BufferSpan::whole(sign_tmp),
            ],
            &[cols_u32, tokens],
            [cols_u32.div_ceil(64), tokens, 1],
        );
        cur = sign_tmp;
    }
    base_rec.push_barrier(
        p_had,
        &[BufferSpan::whole(cur), BufferSpan::whole(rot_tmp)],
        &[1024, norm_bits, 2, tokens],
        [2, tokens, 1],
    );
    base_rec
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies Q8K and Q8_0 fused Hadamard1024+quant across signs, permutation, and token counts."
)]
fn live_fused_hadamard1024_quant_matches_unfused_zero_ulp() -> TestResult {
    let mut dev = AdrenoVulkanDevice::open()?;
    let cols = 2048_usize;
    let cols_u32 = 2048_u32;
    let max_tokens = 17_usize;
    let (kh, rep, hd) = (2_u32, 2_u32, 512_u32);
    let norm_bits = (1.0_f32 / 32.0_f32).to_bits();

    let src_vals: Vec<f32> = (0..max_tokens * cols)
        .map(|i| {
            let phase = i32::try_from(i % 257).unwrap_or(0) - 128;
            f32::from(i16::try_from(phase).unwrap_or(0)) * 0.013_75_f32
        })
        .collect();
    let sign_vals: Vec<f32> = (0..cols)
        .map(|i| {
            if (i * 7 + 3) % 5 < 2 {
                -1.0_f32
            } else {
                1.0_f32
            }
        })
        .collect();

    let f32_bytes = u64::try_from(max_tokens * cols * 4)?;
    let src_buf = dev.create_storage_buffer(f32_bytes)?;
    let sign_buf = dev.create_storage_buffer(u64::try_from(cols * 4)?)?;
    let perm_tmp = dev.create_storage_buffer(f32_bytes)?;
    let sign_tmp = dev.create_storage_buffer(f32_bytes)?;
    let rot_tmp = dev.create_storage_buffer(f32_bytes)?;
    let fused_q8k =
        dev.create_storage_buffer(u64::try_from(max_tokens * (cols / 128) * 36 * 4)?)?;
    let unfused_q8k =
        dev.create_storage_buffer(u64::try_from(max_tokens * (cols / 128) * 36 * 4)?)?;
    let fused_q8_0 =
        dev.create_storage_buffer(u64::try_from(max_tokens * (cols / 32) * 12 * 4)?)?;
    let unfused_q8_0 =
        dev.create_storage_buffer(u64::try_from(max_tokens * (cols / 32) * 12 * 4)?)?;

    dev.write_buffer_f32(src_buf, &src_vals)?;
    dev.write_buffer_f32(sign_buf, &sign_vals)?;
    let mut initial_src_bytes = vec![0_u8; src_vals.len() * 4];
    dev.read_buffer_bytes(src_buf, &mut initial_src_bytes)?;

    let p_perm = dev.create_compute_pipeline(&spirv::permute_ssm_heads_batched_f32(), 2, 4)?;
    let p_mul = dev.create_compute_pipeline(&spirv::mul_f32_elemwise_batched(), 3, 2)?;
    let p_had = dev.create_compute_pipeline(&spirv::ffn_hadamard_batched_f32(), 2, 4)?;
    let q8k_variant_pipes = [false, true].map(|pinned| {
        (
            pinned,
            dev.create_compute_pipeline(&spirv::quantize_f32_to_q8k_4plane(pinned), 2, 2),
            dev.create_compute_pipeline(&spirv::fused_basis_hadamard1024_q8k_4plane(pinned), 3, 7),
        )
    });
    let q8_0_variant_pipes = [(false, false), (true, false), (true, true)].map(|(pin, nat)| {
        (
            pin,
            nat,
            dev.create_compute_pipeline(&spirv::quantize_f32_to_q8_0_batched(pin, nat), 2, 2),
            dev.create_compute_pipeline(&spirv::fused_basis_hadamard1024_q8_0(pin, nat), 3, 7),
        )
    });

    for (tokens, use_sign, use_perm) in [(1_u32, 0_u32, 0_u32), (8, 1, 0), (17, 1, 1)] {
        let base_rec = build_basis_unfused_batch(
            p_perm, p_mul, p_had, src_buf, sign_buf, perm_tmp, sign_tmp, rot_tmp, cols_u32,
            norm_bits, use_sign, use_perm, kh, rep, hd, tokens,
        );
        let fused_push = [cols_u32, norm_bits, use_sign, use_perm, kh, rep, hd];

        for (pinned, pipe_uq8k, pipe_fq8k) in &q8k_variant_pipes {
            let uq8k = (*pipe_uq8k).clone()?;
            let fq8k = (*pipe_fq8k).clone()?;
            let byte_len = usize::try_from(tokens)? * (cols / 128) * 36 * 4;
            verify_fused_hadamard_case(
                &mut dev,
                &base_rec,
                fq8k,
                uq8k,
                src_buf,
                sign_buf,
                rot_tmp,
                fused_q8k,
                unfused_q8k,
                [cols_u32, tokens],
                [cols_u32 / 256, tokens, 1],
                &fused_push,
                tokens,
                byte_len,
                &format!(
                    "fused Hadamard1024 Q8K T={tokens} s={use_sign} p={use_perm} pin={pinned}"
                ),
            )?;
        }

        for (pinned, native, pipe_uq8, pipe_fq8) in &q8_0_variant_pipes {
            let uq8 = (*pipe_uq8).clone()?;
            let fq8 = (*pipe_fq8).clone()?;
            let q8_blocks = cols_u32 / 32;
            let byte_len = usize::try_from(tokens)? * (cols / 32) * 12 * 4;
            verify_fused_hadamard_case(
                &mut dev,
                &base_rec,
                fq8,
                uq8,
                src_buf,
                sign_buf,
                rot_tmp,
                fused_q8_0,
                unfused_q8_0,
                [q8_blocks, tokens],
                [q8_blocks.div_ceil(64), tokens, 1],
                &fused_push,
                tokens,
                byte_len,
                &format!(
                    "fused Hadamard1024 Q8_0 T={tokens} s={use_sign} p={use_perm} pin={pinned} nat={native}"
                ),
            )?;
        }
    }

    let mut after_src_bytes = vec![0_u8; src_vals.len() * 4];
    dev.read_buffer_bytes(src_buf, &mut after_src_bytes)?;
    assert_eq!(
        after_src_bytes, initial_src_bytes,
        "fused Hadamard1024 shader must not mutate src_buf (protects LoRA adapters)"
    );
    Ok(())
}

fn verify_pq2_executor_tokens_zero_ulp(
    pq2_tensor: &Tensor,
    q8k_blocks: &[Q8KBlock],
    cols: usize,
    rows: usize,
    max_t: usize,
) -> TestResult {
    for path in [
        ProjectionKernelPath::IntegerDotPacked4x8,
        ProjectionKernelPath::PortableIntegerFallback,
    ] {
        let mut pq2_exec = match VulkanPq2Executor::open_with_path(path, 64 * 1024 * 1024) {
            Ok(e) => e,
            Err(bonsai_adreno_vulkan::Error::Unsupported)
                if path == ProjectionKernelPath::IntegerDotPacked4x8 =>
            {
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        assert_eq!(pq2_exec.prewarm_tensors(&[pq2_tensor])?, 1);
        for fused in [false, true] {
            let mut single_ref = Vec::with_capacity(max_t * rows);
            let q8k_per_tok = cols / 256;
            for t in 0..max_t {
                let mut single = Vec::new();
                pq2_exec.project(
                    pq2_tensor,
                    &q8k_blocks[t * q8k_per_tok..(t + 1) * q8k_per_tok],
                    fused,
                    &mut single,
                )?;
                single_ref.extend_from_slice(&single);
            }
            for &t in &[1_usize, 3, 8, 15, 16, 17] {
                let mut out = Vec::new();
                pq2_exec.project_pq2_q8k_tokens(
                    pq2_tensor,
                    &q8k_blocks[..t * q8k_per_tok],
                    t,
                    fused,
                    &mut out,
                )?;
                assert_bits_eq(
                    &out,
                    &single_ref[..t * rows],
                    &format!("{path:?} pq2_q8k_tokens T={t} fused={fused}"),
                );
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Tests coalesced shared-memory PQ2 and Q8_0 variants against 1-tok GEMV at 0 ULP."
)]
fn verify_coalesced_16tok_and_ptq1_for_mode(
    dev: &mut AdrenoVulkanDevice,
    use_sdot: bool,
    cols: usize,
    rows: usize,
    rows_u32: u32,
    b_pq2: BufferId,
    b_q8_0: BufferId,
    b_ptq1: BufferId,
    b_act_k: BufferId,
    b_act_8: BufferId,
    b_res: BufferId,
    b_out_ref: BufferId,
    b_out_4: BufferId,
    b_out_16: BufferId,
) -> TestResult {
    let row_tiles = rows_u32.div_ceil(64);
    let blk_128 = u32::try_from(cols / 128)?;
    let blk_32 = u32::try_from(cols / 32)?;
    let act_w_k = blk_128 * 36;
    let act_w_8 = blk_32 * 12;

    for fused in [false, true] {
        let p_ref = dev.create_compute_pipeline(
            &spirv::pq2_q8k_gemv_coalesced(use_sdot, fused, true),
            4,
            4,
        )?;
        let p_16 = dev.create_compute_pipeline(
            &spirv::pq2_q8k_gemm_16tok_coalesced(use_sdot, fused, true),
            4,
            4,
        )?;
        let p_32 = dev.create_compute_pipeline(
            &spirv::pq2_q8k_gemm_32tok_128x32_coalesced(use_sdot, fused, true),
            4,
            4,
        )?;
        for &t in &[1_u32, 3, 8, 15, 16, 17] {
            let count = usize::try_from(t)? * rows;
            let mut ref_out = vec![0.0_f32; count];
            let mut g16_out = vec![0.0_f32; count];
            dev.submit_compute_stages(&[
                ComputeStage {
                    pipeline: p_ref,
                    buffers: &[b_pq2, b_act_k, b_out_ref, b_res],
                    push_u32s: &[rows_u32, blk_128, t, act_w_k],
                    workgroups: [row_tiles, t, 1],
                },
                ComputeStage {
                    pipeline: p_16,
                    buffers: &[b_pq2, b_act_k, b_out_16, b_res],
                    push_u32s: &[rows_u32, blk_128, t, act_w_k],
                    workgroups: [row_tiles, t.div_ceil(16), 1],
                },
                ComputeStage {
                    pipeline: p_32,
                    buffers: &[b_pq2, b_act_k, b_out_4, b_res],
                    push_u32s: &[rows_u32, blk_128, t, act_w_k],
                    workgroups: [t.div_ceil(32), rows_u32.div_ceil(128), 1],
                },
            ])?;
            dev.read_buffer_f32(b_out_ref, &mut ref_out)?;
            dev.read_buffer_f32(b_out_16, &mut g16_out)?;
            assert_bits_eq(
                &g16_out,
                &ref_out,
                &format!("pq2_q8k 16tok res sdot={use_sdot} fused={fused} T={t}"),
            );
            dev.read_buffer_f32(b_out_4, &mut g16_out)?;
            assert_bits_eq(
                &g16_out,
                &ref_out,
                &format!("pq2_q8k 128x32 res sdot={use_sdot} fused={fused} T={t}"),
            );
        }
    }

    let p_q8_ref = dev.create_compute_pipeline(&spirv::q8_0_q8_0_gemv_coalesced(use_sdot), 3, 4)?;
    let p_q8_16 =
        dev.create_compute_pipeline(&spirv::q8_0_q8_0_gemm_16tok_coalesced(use_sdot), 3, 4)?;
    for &t in &[1_u32, 3, 8, 15, 16, 17] {
        let count = usize::try_from(t)? * rows;
        let mut ref_out = vec![0.0_f32; count];
        let mut g16_out = vec![0.0_f32; count];
        dev.submit_compute_stages(&[
            ComputeStage {
                pipeline: p_q8_ref,
                buffers: &[b_q8_0, b_act_8, b_out_ref],
                push_u32s: &[rows_u32, blk_32, t, act_w_8],
                workgroups: [row_tiles, t, 1],
            },
            ComputeStage {
                pipeline: p_q8_16,
                buffers: &[b_q8_0, b_act_8, b_out_16],
                push_u32s: &[rows_u32, blk_32, t, act_w_8],
                workgroups: [row_tiles, t.div_ceil(16), 1],
            },
        ])?;
        dev.read_buffer_f32(b_out_ref, &mut ref_out)?;
        dev.read_buffer_f32(b_out_16, &mut g16_out)?;
        assert_bits_eq(
            &g16_out,
            &ref_out,
            &format!("q8_0_q8_0 16tok sdot={use_sdot} T={t}"),
        );
    }

    verify_ptq1_streaming_4_and_16tok(
        dev, use_sdot, rows, rows_u32, blk_128, act_w_8, row_tiles, b_ptq1, b_act_8, b_out_ref,
        b_out_4, b_out_16,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Tests streaming 4-tok and 16-tok PTQ1 x Q8_0 kernels against 1-tok GEMV reference at 0 ULP."
)]
fn verify_ptq1_streaming_4_and_16tok(
    dev: &mut AdrenoVulkanDevice,
    use_sdot: bool,
    rows: usize,
    rows_u32: u32,
    blk_128: u32,
    act_w_8: u32,
    row_tiles: u32,
    b_ptq1: BufferId,
    b_act_8: BufferId,
    b_out_ref: BufferId,
    b_out_4: BufferId,
    b_out_16: BufferId,
) -> TestResult {
    for pinned in [false, true] {
        let p_ptq_ref =
            dev.create_compute_pipeline(&spirv::ptq1_q8_0_gemv_coalesced(use_sdot, pinned), 3, 4)?;
        let p_ptq_4 = dev.create_compute_pipeline(
            &spirv::ptq1_q8_0_gemm_4tok_coalesced(use_sdot, pinned),
            3,
            4,
        )?;
        let p_ptq_16 = dev.create_compute_pipeline(
            &spirv::ptq1_q8_0_gemm_16tok_coalesced(use_sdot, pinned),
            3,
            4,
        )?;
        for &t in &[1_u32, 3, 8, 15, 16, 17] {
            let count = usize::try_from(t)? * rows;
            let mut ref_out = vec![0.0_f32; count];
            let mut g4_out = vec![0.0_f32; count];
            let mut g16_out = vec![0.0_f32; count];
            dev.submit_compute_stages(&[
                ComputeStage {
                    pipeline: p_ptq_ref,
                    buffers: &[b_ptq1, b_act_8, b_out_ref],
                    push_u32s: &[rows_u32, blk_128, t, act_w_8],
                    workgroups: [row_tiles, t, 1],
                },
                ComputeStage {
                    pipeline: p_ptq_4,
                    buffers: &[b_ptq1, b_act_8, b_out_4],
                    push_u32s: &[rows_u32, blk_128, t, act_w_8],
                    workgroups: [row_tiles, t.div_ceil(4), 1],
                },
                ComputeStage {
                    pipeline: p_ptq_16,
                    buffers: &[b_ptq1, b_act_8, b_out_16],
                    push_u32s: &[rows_u32, blk_128, t, act_w_8],
                    workgroups: [row_tiles, t.div_ceil(16), 1],
                },
            ])?;
            dev.read_buffer_f32(b_out_ref, &mut ref_out)?;
            dev.read_buffer_f32(b_out_4, &mut g4_out)?;
            dev.read_buffer_f32(b_out_16, &mut g16_out)?;
            assert_bits_eq(
                &g4_out,
                &ref_out,
                &format!("ptq1 4tok streaming sdot={use_sdot} pinned={pinned} T={t}"),
            );
            assert_bits_eq(
                &g16_out,
                &ref_out,
                &format!("ptq1 16tok streaming sdot={use_sdot} pinned={pinned} T={t}"),
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_16tok_shared_gemm_and_streaming_ptq1_zero_ulp_parity() -> TestResult {
    let cols = 512_usize;
    let rows = 131_usize;
    let rows_u32 = 131_u32;
    let max_t = 17_usize;
    let pq2_tensor = build_pq2_tensor("gemm16.pq2", cols, rows, 3);
    let q8_0_tensor = build_q8_0_tensor("gemm16.q8_0", cols, rows, 5);
    let ptq1_tensor = build_ptq1_tensor("gemm16.ptq1", cols, rows, 7)?;
    let (q8k_blocks, q8k_words) = build_q8k_4plane_words(cols, max_t);
    let q8_0_words = build_q8_0_words(cols, max_t);
    let res_vals = fill_pattern(max_t * rows, 0.05, 19);

    verify_pq2_executor_tokens_zero_ulp(&pq2_tensor, &q8k_blocks, cols, rows, max_t)?;

    let mut dev = AdrenoVulkanDevice::open()?;
    let sdot_supported = dev.capabilities().supports_integer_dot_4x8();
    let pq2_coal = repack_test_32b_coalesced(&pq2_tensor.data, cols, rows, 128);
    let q8_0_coal = repack_test_32b_coalesced(&q8_0_tensor.data, cols, rows, 32);
    let ptq1_coal = repack_test_ptq1_coalesced(&ptq1_tensor.data, cols, rows);

    let b_pq2 = dev.create_storage_buffer(u64::try_from(pq2_coal.len() * 4)?)?;
    let b_q8_0 = dev.create_storage_buffer(u64::try_from(q8_0_coal.len() * 4)?)?;
    let b_ptq1 = dev.create_storage_buffer(u64::try_from(ptq1_coal.len() * 4)?)?;
    let b_act_k = dev.create_storage_buffer(u64::try_from(q8k_words.len() * 4)?)?;
    let b_act_8 = dev.create_storage_buffer(u64::try_from(q8_0_words.len() * 4)?)?;
    let b_res = dev.create_storage_buffer(u64::try_from(res_vals.len() * 4)?)?;
    let b_out_ref = dev.create_storage_buffer(u64::try_from(max_t * rows * 4)?)?;
    let b_out_4 = dev.create_storage_buffer(u64::try_from(max_t * rows * 4)?)?;
    let b_out_16 = dev.create_storage_buffer(u64::try_from(max_t * rows * 4)?)?;

    dev.write_buffer_u32(b_pq2, &pq2_coal)?;
    dev.write_buffer_u32(b_q8_0, &q8_0_coal)?;
    dev.write_buffer_u32(b_ptq1, &ptq1_coal)?;
    dev.write_buffer_u32(b_act_k, &q8k_words)?;
    dev.write_buffer_u32(b_act_8, &q8_0_words)?;
    dev.write_buffer_f32(b_res, &res_vals)?;

    let sdot_modes = if sdot_supported {
        vec![false, true]
    } else {
        vec![false]
    };
    for use_sdot in sdot_modes {
        verify_coalesced_16tok_and_ptq1_for_mode(
            &mut dev, use_sdot, cols, rows, rows_u32, b_pq2, b_q8_0, b_ptq1, b_act_k, b_act_8,
            b_res, b_out_ref, b_out_4, b_out_16,
        )?;
    }
    Ok(())
}

fn synthetic_hadamard1024_hybrid_model(identity: &str) -> ModelResult {
    let embd = 1024_usize;
    let ffn = 1024_usize;
    let mut model = synthetic_hybrid_qwen35_model_with_layout(identity, embd, ffn, 64)?;
    let signs: Vec<i32> = (0..embd)
        .map(|i| if (i * 5 + 1) % 3 == 0 { -1 } else { 1 })
        .collect();
    let mut rotated_weights: Vec<String> = Vec::new();
    for layer in 0..3 {
        let p = format!("blk.{layer}.");
        for suffix in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
            rotated_weights.push(format!("{p}{suffix}"));
        }
        if layer < 2 {
            rotated_weights.push(format!("{p}attn_qkv.weight"));
            rotated_weights.push(format!("{p}attn_gate.weight"));
        } else {
            for suffix in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                rotated_weights.push(format!("{p}{suffix}"));
            }
        }
    }
    model.metadata.insert(
        "prism.hadamard.version".to_owned(),
        MetadataValue::from(1_u32),
    );
    model.metadata.insert(
        "prism.hadamard.block_size".to_owned(),
        MetadataValue::from(1024_u32),
    );
    model.metadata.insert(
        "prism.hadamard.transform".to_owned(),
        MetadataValue::from("normalized-sylvester-walsh-hadamard"),
    );
    model.metadata.insert(
        "prism.hadamard.axis".to_owned(),
        MetadataValue::from("input-last-dimension"),
    );
    model.metadata.insert(
        "prism.hadamard.weight_names".to_owned(),
        MetadataValue::from(rotated_weights),
    );
    model.metadata.insert(
        "prism.hadamard.sign_mode".to_owned(),
        MetadataValue::from("explicit"),
    );
    model.metadata.insert(
        "prism.hadamard.sign_widths".to_owned(),
        MetadataValue::from(vec![1024_u32]),
    );
    model.metadata.insert(
        "prism.hadamard.sign_values".to_owned(),
        MetadataValue::from(signs),
    );
    Ok(model)
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_prefill_16tok_fused_h1024_and_decode_gdn_hybrid_parity() -> TestResult {
    let prompt_all: [u32; 17] = [0, 3, 6, 9, 12, 2, 5, 8, 11, 14, 1, 4, 7, 10, 13, 15, 2];
    let base_model = synthetic_hadamard1024_hybrid_model("h1024-hybrid-16tok")?;
    let q8_model = clone_with_q8_0_weights(&base_model, 29);

    for model in [&base_model, &q8_model] {
        let mut cpu = Qwen35::with_adapters_and_kv(
            clone_model(model),
            64,
            64 * 1024 * 1024,
            MatvecBackend::Auto,
            None,
            KvCachePolicy::F16,
        )?;
        let mut seq_exec = VulkanBatchedGraphExecutor::open(
            model,
            VulkanBatchedConfig {
                prefill_tile_tokens: 16,
                ..VulkanBatchedConfig::default()
            },
        )?;
        let mut bat_exec = VulkanBatchedGraphExecutor::open(
            model,
            VulkanBatchedConfig {
                prefill_tile_tokens: 16,
                ..VulkanBatchedConfig::default()
            },
        )?;

        for &len in &[8_usize, 15, 16, 17] {
            let prompt = &prompt_all[..len];
            cpu.reset()?;
            seq_exec.reset()?;
            bat_exec.reset()?;

            for &tok in prompt {
                cpu.ingest(tok)?;
                seq_exec.ingest_token(tok)?;
            }
            bat_exec.ingest_tokens_batched(prompt)?;
            assert_eq!(
                bat_exec.checkpoint()?.identity_sha256()?,
                seq_exec.checkpoint()?.identity_sha256()?,
                "prefill T={len} checkpoint mismatch"
            );

            // Exercise register-resident single-token GDN decode + evaluate_finite_into after prefill.
            for &dec_tok in &[4_u32, 9] {
                cpu.ingest(dec_tok)?;
                seq_exec.ingest_token(dec_tok)?;
                bat_exec.ingest_token(dec_tok)?;
            }
            assert_eq!(
                bat_exec.checkpoint()?.identity_sha256()?,
                seq_exec.checkpoint()?.identity_sha256()?,
                "post-decode T={len} checkpoint mismatch"
            );

            let cpu_logits = cpu.evaluate(11)?;
            let seq_logits = seq_exec.evaluate_token(11)?;
            let mut bat_out = Vec::new();
            let finite = Decoder::evaluate_finite_into(&mut bat_exec, 11, &mut bat_out)?;
            assert_close(
                finite.as_slice(),
                &seq_logits,
                1e-4,
                &format!("bat vs seq h1024 hybrid T={len}"),
            );
            assert_close_rel(
                finite.as_slice(),
                &cpu_logits,
                5e-3,
                5e-3,
                &format!("bat vs cpu h1024 hybrid T={len}"),
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_fused_block_and_evaluate_last_tile32_parity() -> TestResult {
    let prompt_all: [u32; 37] = [
        0, 3, 6, 9, 12, 2, 5, 8, 11, 14, 1, 4, 7, 10, 13, 15, 2, 7, 11, 1, 4, 9, 13, 6, 10, 14, 3,
        8, 12, 5, 0, 15, 2, 9, 4, 11, 6,
    ];
    let base_model = synthetic_hadamard1024_hybrid_model("h1024-fused-eval-last-32")?;
    let q8_model = clone_with_q8_0_weights(&base_model, 41);

    for model in [&base_model, &q8_model] {
        let mut seq_exec = VulkanBatchedGraphExecutor::open(model, VulkanBatchedConfig::default())?;
        let mut fused_exec =
            VulkanBatchedGraphExecutor::open(model, VulkanBatchedConfig::default())?;

        for &len in &[1_usize, 5, 16, 32, 37] {
            let prompt = &prompt_all[..len];
            seq_exec.reset()?;
            fused_exec.reset()?;

            for &tok in &prompt[..len - 1] {
                seq_exec.ingest_token(tok)?;
            }
            let seq_logits = seq_exec.evaluate_token(prompt[len - 1])?;

            let mut fused_logits = Vec::new();
            fused_exec.ingest_block_and_evaluate_last_into(prompt, &mut fused_logits)?;

            assert_close(
                &fused_logits,
                &seq_logits,
                1e-4,
                &format!("fused block+last vs seq T={len}"),
            );
            assert_eq!(
                fused_exec.checkpoint()?.identity_sha256()?,
                seq_exec.checkpoint()?.identity_sha256()?,
                "fused block+last checkpoint mismatch T={len}"
            );

            // Continue one sequential decode step to confirm post-fused-prefill KV/GDN state.
            let next_seq = seq_exec.evaluate_token(7)?;
            let next_fused = fused_exec.evaluate_token(7)?;
            assert_close(
                &next_fused,
                &next_seq,
                1e-4,
                &format!("post fused block+last decode T={len}"),
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_incremental_checkpoint_append_rollback_and_branch_fallback_parity() -> TestResult {
    let model = synthetic_hadamard1024_hybrid_model("h1024-incr-ckpt")?;
    let mut exec = VulkanBatchedGraphExecutor::open(&model, VulkanBatchedConfig::default())?;
    let mut ref_exec = VulkanBatchedGraphExecutor::open(&model, VulkanBatchedConfig::default())?;

    let prefix: [u32; 8] = [1, 3, 5, 7, 9, 11, 13, 15];
    exec.ingest_tokens_batched(&prefix)?;
    ref_exec.ingest_tokens_batched(&prefix)?;
    let ckpt_prefix = exec.checkpoint()?;
    assert_eq!(ckpt_prefix.kv_prefix_watermark(), 8);

    // Branch A extends [8..12) and saves mid-branch checkpoint, then extends [12..14).
    exec.ingest_tokens_batched(&[2, 4, 6, 8])?;
    let mut recycled = ckpt_prefix.clone();
    exec.checkpoint_into(&mut recycled)?;
    assert_eq!(recycled.position(), 12);
    assert_eq!(
        recycled.identity_sha256()?,
        exec.checkpoint()?.identity_sha256()?
    );
    exec.ingest_tokens_batched(&[10, 12])?;

    // Append-only rollback to prefix (pos=8) skips KV copy cleanly and diverges onto Branch B.
    exec.restore(&ckpt_prefix)?;
    assert_eq!(exec.kv_fast_restores(), 1);
    assert_eq!(exec.kv_full_restores(), 0);
    exec.ingest_tokens_batched(&[0, 2, 4, 6])?;
    ref_exec.ingest_tokens_batched(&[0, 2, 4, 6])?;
    assert_close(
        &exec.evaluate_token(14)?,
        &ref_exec.evaluate_token(14)?,
        1e-4,
        "append-only rollback branch B parity",
    );

    // Roll back to prefix a second time (Turn 3) -> still fast-restores prefix [0..8).
    exec.restore(&ckpt_prefix)?;
    assert_eq!(exec.kv_fast_restores(), 2);

    // Roll back to mid-Branch-A checkpoint `recycled` whose [8..12) was overwritten by Branch B:
    // must automatically take full KV restore fallback and stay bit-identical to fresh Branch A!
    exec.restore(&recycled)?;
    assert_eq!(exec.kv_full_restores(), 1);
    let mut branch_a_ref =
        VulkanBatchedGraphExecutor::open(&model, VulkanBatchedConfig::default())?;
    branch_a_ref.ingest_tokens_batched(&[1, 3, 5, 7, 9, 11, 13, 15, 2, 4, 6, 8])?;
    assert_close(
        &exec.evaluate_token(10)?,
        &branch_a_ref.evaluate_token(10)?,
        1e-4,
        "branch divergence full KV restore fallback parity",
    );
    Ok(())
}

fn read_buffer_words(
    dev: &AdrenoVulkanDevice,
    buf: BufferId,
    word_count: usize,
) -> Result<Vec<u32>, Box<dyn std::error::Error + Send + Sync>> {
    let mut bytes = vec![0_u8; word_count * 4];
    dev.read_buffer_bytes(buf, &mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect())
}

fn verify_live_gated_rms_norm_parity(
    dev: &mut AdrenoVulkanDevice,
    use_subgroup: bool,
) -> TestResult {
    for pinned in [false, true] {
        let p_norm =
            dev.create_compute_pipeline(&spirv::rms_norm_f32_with_subgroup(use_subgroup), 3, 2)?;
        let p_swiglu = dev.create_compute_pipeline(&spirv::ffn_swiglu_f32(pinned), 3, 1)?;
        let p_fused = dev.create_compute_pipeline(
            &spirv::gated_rms_norm_f32_with_subgroup(pinned, use_subgroup),
            4,
            2,
        )?;
        for (rows, dim) in [(1_usize, 128_usize), (48, 128), (12, 256)] {
            let total = rows * dim;
            let x_vals = fill_pattern(total, 0.017, 5);
            let gate_vals = fill_pattern(total, 0.023, 11);
            let weight_vals = fill_pattern(dim, 0.031, 3);
            let buf_x = dev.create_storage_buffer(u64::try_from(total * 4)?)?;
            let buf_gate = dev.create_storage_buffer(u64::try_from(total * 4)?)?;
            let buf_weight = dev.create_storage_buffer(u64::try_from(dim * 4)?)?;
            let buf_tmp = dev.create_storage_buffer(u64::try_from(total * 4)?)?;
            let buf_unref = dev.create_storage_buffer(u64::try_from(total * 4)?)?;
            let buf_fused = dev.create_storage_buffer(u64::try_from(total * 4)?)?;
            dev.write_buffer_f32(buf_x, &x_vals)?;
            dev.write_buffer_f32(buf_gate, &gate_vals)?;
            dev.write_buffer_f32(buf_weight, &weight_vals)?;

            let dim_u = u32::try_from(dim)?;
            let rows_u = u32::try_from(rows)?;
            let total_u = u32::try_from(total)?;
            let eps_bits = 1e-6_f32.to_bits();
            let mut rec = CommandBatchRecorder::new();
            rec.push_barrier(
                p_norm,
                &[
                    BufferSpan::whole(buf_x),
                    BufferSpan::whole(buf_weight),
                    BufferSpan::whole(buf_tmp),
                ],
                &[dim_u, eps_bits],
                [1, rows_u, 1],
            );
            rec.push_barrier(
                p_swiglu,
                &[
                    BufferSpan::whole(buf_gate),
                    BufferSpan::whole(buf_tmp),
                    BufferSpan::whole(buf_unref),
                ],
                &[total_u],
                [total_u.div_ceil(64), 1, 1],
            );
            rec.push_barrier(
                p_fused,
                &[
                    BufferSpan::whole(buf_x),
                    BufferSpan::whole(buf_weight),
                    BufferSpan::whole(buf_gate),
                    BufferSpan::whole(buf_fused),
                ],
                &[dim_u, eps_bits],
                [1, rows_u, 1],
            );
            dev.submit_compute_batch(&rec)?;

            let mut out_ref = vec![0.0_f32; total];
            let mut out_fus = vec![0.0_f32; total];
            dev.read_buffer_f32(buf_unref, &mut out_ref)?;
            dev.read_buffer_f32(buf_fused, &mut out_fus)?;
            assert_bits_eq(
                &out_fus,
                &out_ref,
                &format!("gated_rms_norm pin={pinned} rows={rows} dim={dim}"),
            );
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Verifies fused K RMSNorm+RoPE+FP16 KV append against unfused stages at 0 ULP."
)]
fn verify_live_full_attn_key_prep_parity(
    dev: &mut AdrenoVulkanDevice,
    use_subgroup: bool,
) -> TestResult {
    let p_norm =
        dev.create_compute_pipeline(&spirv::rms_norm_f32_with_subgroup(use_subgroup), 3, 2)?;
    let p_rope_1 = dev.create_compute_pipeline(&spirv::rope_f32(), 2, 4)?;
    let p_rope_n = dev.create_compute_pipeline(&spirv::rope_batched_f32(), 2, 5)?;
    let p_kva_1 = dev.create_compute_pipeline(&spirv::kv_append_f16(), 3, 3)?;
    let p_kva_n = dev.create_compute_pipeline(&spirv::kv_append_batched_f16(), 2, 3)?;
    let p_fused = dev.create_compute_pipeline(
        &spirv::rms_norm_rope_kv_append_f16_with_subgroup(use_subgroup),
        5,
        7,
    )?;
    let buf_decode_params = dev.create_storage_buffer(16)?;

    for (tokens, kv_heads, head_dim, rope_dim, start_pos) in [
        (1_usize, 2_usize, 256_usize, 64_usize, 5_usize),
        (7, 2, 256, 64, 13),
        (4, 2, 128, 128, 0),
    ] {
        let tok_u = u32::try_from(tokens)?;
        let kvh_u = u32::try_from(kv_heads)?;
        let hd_u = u32::try_from(head_dim)?;
        let rope_u = u32::try_from(rope_dim)?;
        let pos_u = u32::try_from(start_pos)?;
        let eps_bits = 1e-6_f32.to_bits();
        let kv_w = kv_heads * head_dim;
        let total_slots = start_pos + tokens;

        let input_vals = fill_pattern(tokens * kv_w, 0.019, 7);
        let norm_weights = fill_pattern(head_dim, 0.029, 3);
        let freqs: Vec<f32> = (0..tokens * (rope_dim / 2))
            .flat_map(|i| {
                let ang = f32::from(u16::try_from(i % 97).unwrap_or(0)) * 0.05;
                [ang.cos(), ang.sin()]
            })
            .collect();

        let buf_ref = dev.create_storage_buffer(u64::try_from(input_vals.len() * 4)?)?;
        let buf_fus = dev.create_storage_buffer(u64::try_from(input_vals.len() * 4)?)?;
        let buf_norm = dev.create_storage_buffer(u64::try_from(head_dim * 4)?)?;
        let buf_freqs = dev.create_storage_buffer(u64::try_from(freqs.len() * 4)?)?;
        let cache_words = total_slots * (kv_w / 2);
        let buf_cache_ref = dev.create_storage_buffer(u64::try_from(cache_words * 4)?)?;
        let buf_cache_fus = dev.create_storage_buffer(u64::try_from(cache_words * 4)?)?;

        dev.write_buffer_f32(buf_ref, &input_vals)?;
        dev.write_buffer_f32(buf_fus, &input_vals)?;
        dev.write_buffer_f32(buf_norm, &norm_weights)?;
        dev.write_buffer_f32(buf_freqs, &freqs)?;
        dev.write_buffer_u32(buf_cache_ref, &vec![0_u32; cache_words])?;
        dev.write_buffer_u32(buf_cache_fus, &vec![0_u32; cache_words])?;
        dev.write_buffer_u32(
            buf_decode_params,
            &[pos_u, u32::try_from(total_slots)?, pos_u, 1],
        )?;

        let mut rec = CommandBatchRecorder::new();
        rec.push_barrier(
            p_norm,
            &[
                BufferSpan::whole(buf_ref),
                BufferSpan::whole(buf_norm),
                BufferSpan::whole(buf_ref),
            ],
            &[hd_u, eps_bits],
            [1, tok_u * kvh_u, 1],
        );
        if tokens == 1 {
            rec.push_barrier(
                p_rope_1,
                &[BufferSpan::whole(buf_ref), BufferSpan::whole(buf_freqs)],
                &[kvh_u, hd_u, rope_u, 1],
                [hd_u.div_ceil(64), kvh_u, 1],
            );
            rec.push_barrier(
                p_kva_1,
                &[
                    BufferSpan::whole(buf_ref),
                    BufferSpan::whole(buf_cache_ref),
                    BufferSpan::whole(buf_decode_params),
                ],
                &[u32::try_from(kv_w)?, pos_u, 1],
                [(u32::try_from(kv_w)? / 2).div_ceil(64), 1, 1],
            );
        } else {
            rec.push_barrier(
                p_rope_n,
                &[BufferSpan::whole(buf_ref), BufferSpan::whole(buf_freqs)],
                &[kvh_u, hd_u, rope_u, 1, tok_u],
                [hd_u.div_ceil(64), kvh_u, tok_u],
            );
            rec.push_barrier(
                p_kva_n,
                &[BufferSpan::whole(buf_ref), BufferSpan::whole(buf_cache_ref)],
                &[u32::try_from(kv_w)?, pos_u, tok_u],
                [(u32::try_from(kv_w)? / 2).div_ceil(64), tok_u, 1],
            );
        }
        rec.push_barrier(
            p_fused,
            &[
                BufferSpan::whole(buf_fus),
                BufferSpan::whole(buf_norm),
                BufferSpan::whole(buf_freqs),
                BufferSpan::whole(buf_cache_fus),
                BufferSpan::whole(buf_decode_params),
            ],
            &[
                kvh_u,
                hd_u,
                rope_u,
                eps_bits,
                pos_u,
                tok_u,
                u32::from(tokens == 1),
            ],
            [1, kvh_u, tok_u],
        );
        dev.submit_compute_batch(&rec)?;

        let kc_ref = read_buffer_words(dev, buf_cache_ref, cache_words)?;
        let kc_fus = read_buffer_words(dev, buf_cache_fus, cache_words)?;
        assert_eq!(
            kc_fus, kc_ref,
            "rms_norm_rope_kv_append_f16 mismatch T={tokens}"
        );
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Verifies fused Q deinterleave+RMSNorm+RoPE against unfused stages at 0 ULP."
)]
fn verify_live_full_attn_query_prep_parity(
    dev: &mut AdrenoVulkanDevice,
    use_subgroup: bool,
) -> TestResult {
    let p_norm =
        dev.create_compute_pipeline(&spirv::rms_norm_f32_with_subgroup(use_subgroup), 3, 2)?;
    let p_rope_1 = dev.create_compute_pipeline(&spirv::rope_f32(), 2, 4)?;
    let p_rope_n = dev.create_compute_pipeline(&spirv::rope_batched_f32(), 2, 5)?;
    let p_deint_1 = dev.create_compute_pipeline(&spirv::deinterleave_q_gate_f32(), 3, 2)?;
    let p_deint_n = dev.create_compute_pipeline(&spirv::deinterleave_q_gate_batched_f32(), 3, 3)?;
    let p_fused = dev.create_compute_pipeline(
        &spirv::deinterleave_q_gate_rms_norm_rope_with_subgroup(use_subgroup),
        5,
        6,
    )?;

    for (tokens, heads, head_dim, rope_dim) in [
        (1_usize, 12_usize, 256_usize, 64_usize),
        (7, 12, 256, 64),
        (4, 8, 128, 128),
    ] {
        let tok_u = u32::try_from(tokens)?;
        let heads_u = u32::try_from(heads)?;
        let hd_u = u32::try_from(head_dim)?;
        let rope_u = u32::try_from(rope_dim)?;
        let eps_bits = 1e-6_f32.to_bits();
        let q_w = heads * head_dim;

        let packed_vals = fill_pattern(tokens * 2 * q_w, 0.013, 19);
        let norm_weights = fill_pattern(head_dim, 0.037, 9);
        let freqs: Vec<f32> = (0..tokens * (rope_dim / 2))
            .flat_map(|i| {
                let ang = f32::from(u16::try_from(i % 97).unwrap_or(0)) * 0.05;
                [ang.cos(), ang.sin()]
            })
            .collect();

        let buf_packed = dev.create_storage_buffer(u64::try_from(packed_vals.len() * 4)?)?;
        let buf_norm = dev.create_storage_buffer(u64::try_from(head_dim * 4)?)?;
        let buf_freqs = dev.create_storage_buffer(u64::try_from(freqs.len() * 4)?)?;
        let buf_out_ref = dev.create_storage_buffer(u64::try_from(tokens * q_w * 4)?)?;
        let buf_gate_ref = dev.create_storage_buffer(u64::try_from(tokens * q_w * 4)?)?;
        let buf_out_fus = dev.create_storage_buffer(u64::try_from(tokens * q_w * 4)?)?;
        let buf_gate_fus = dev.create_storage_buffer(u64::try_from(tokens * q_w * 4)?)?;

        dev.write_buffer_f32(buf_packed, &packed_vals)?;
        dev.write_buffer_f32(buf_norm, &norm_weights)?;
        dev.write_buffer_f32(buf_freqs, &freqs)?;

        let mut rec = CommandBatchRecorder::new();
        if tokens == 1 {
            rec.push_barrier(
                p_deint_1,
                &[
                    BufferSpan::whole(buf_packed),
                    BufferSpan::whole(buf_out_ref),
                    BufferSpan::whole(buf_gate_ref),
                ],
                &[heads_u, hd_u],
                [u32::try_from(q_w)?.div_ceil(64), 1, 1],
            );
        } else {
            rec.push_barrier(
                p_deint_n,
                &[
                    BufferSpan::whole(buf_packed),
                    BufferSpan::whole(buf_out_ref),
                    BufferSpan::whole(buf_gate_ref),
                ],
                &[heads_u, hd_u, tok_u],
                [u32::try_from(q_w)?.div_ceil(64), tok_u, 1],
            );
        }
        rec.push_barrier(
            p_norm,
            &[
                BufferSpan::whole(buf_out_ref),
                BufferSpan::whole(buf_norm),
                BufferSpan::whole(buf_out_ref),
            ],
            &[hd_u, eps_bits],
            [1, tok_u * heads_u, 1],
        );
        if tokens == 1 {
            rec.push_barrier(
                p_rope_1,
                &[BufferSpan::whole(buf_out_ref), BufferSpan::whole(buf_freqs)],
                &[heads_u, hd_u, rope_u, 1],
                [hd_u.div_ceil(64), heads_u, 1],
            );
        } else {
            rec.push_barrier(
                p_rope_n,
                &[BufferSpan::whole(buf_out_ref), BufferSpan::whole(buf_freqs)],
                &[heads_u, hd_u, rope_u, 1, tok_u],
                [hd_u.div_ceil(64), heads_u, tok_u],
            );
        }
        rec.push_barrier(
            p_fused,
            &[
                BufferSpan::whole(buf_packed),
                BufferSpan::whole(buf_norm),
                BufferSpan::whole(buf_freqs),
                BufferSpan::whole(buf_out_fus),
                BufferSpan::whole(buf_gate_fus),
            ],
            &[heads_u, hd_u, rope_u, eps_bits, 1, tok_u],
            [1, heads_u, tok_u],
        );
        dev.submit_compute_batch(&rec)?;

        let mut out_ref = vec![0.0_f32; tokens * q_w];
        let mut out_fus = vec![0.0_f32; tokens * q_w];
        let mut gate_ref = vec![0.0_f32; tokens * q_w];
        let mut gate_fus = vec![0.0_f32; tokens * q_w];
        dev.read_buffer_f32(buf_out_ref, &mut out_ref)?;
        dev.read_buffer_f32(buf_out_fus, &mut out_fus)?;
        dev.read_buffer_f32(buf_gate_ref, &mut gate_ref)?;
        dev.read_buffer_f32(buf_gate_fus, &mut gate_fus)?;
        assert_bits_eq(
            &out_fus,
            &out_ref,
            &format!("deinterleave_q_gate_rms_norm_rope Q T={tokens}"),
        );
        assert_bits_eq(
            &gate_fus,
            &gate_ref,
            &format!("deinterleave_q_gate_rms_norm_rope gate T={tokens}"),
        );
    }
    Ok(())
}

fn verify_live_swiglu_h1024_q8k_parity(
    dev: &mut AdrenoVulkanDevice,
    use_subgroup: bool,
) -> TestResult {
    let cols = 2048_usize;
    let cols_u = 2048_u32;
    let max_t = 9_usize;
    let gate_vals = fill_pattern(max_t * cols, 0.021, 5);
    let up_vals = fill_pattern(max_t * cols, 0.017, 13);
    let sign_vals: Vec<f32> = (0..cols)
        .map(|i| {
            if (i * 5 + 1) % 3 == 0 {
                -1.0_f32
            } else {
                1.0_f32
            }
        })
        .collect();
    let b_gate = dev.create_storage_buffer(u64::try_from(gate_vals.len() * 4)?)?;
    let b_up = dev.create_storage_buffer(u64::try_from(up_vals.len() * 4)?)?;
    let b_sign = dev.create_storage_buffer(u64::try_from(cols * 4)?)?;
    let b_mid_ref = dev.create_storage_buffer(u64::try_from(max_t * cols * 4)?)?;
    let b_mid_fus = dev.create_storage_buffer(u64::try_from(max_t * cols * 4)?)?;
    let q8k_words = max_t * (cols / 128) * 36;
    let b_q8k_ref = dev.create_storage_buffer(u64::try_from(q8k_words * 4)?)?;
    let b_q8k_fus = dev.create_storage_buffer(u64::try_from(q8k_words * 4)?)?;
    dev.write_buffer_f32(b_gate, &gate_vals)?;
    dev.write_buffer_f32(b_up, &up_vals)?;
    dev.write_buffer_f32(b_sign, &sign_vals)?;

    let norm_bits = (1.0_f32 / 32.0_f32).to_bits();
    for pinned in [false, true] {
        let p_swiglu = dev.create_compute_pipeline(&spirv::ffn_swiglu_f32(pinned), 3, 1)?;
        let p_h_ref = dev.create_compute_pipeline(
            &spirv::fused_basis_hadamard1024_q8k_4plane_with_subgroup(pinned, use_subgroup),
            3,
            7,
        )?;
        let p_h_fus = dev.create_compute_pipeline(
            &spirv::swiglu_hadamard1024_q8k_4plane_with_subgroup(pinned, use_subgroup),
            5,
            4,
        )?;
        for (tokens, has_signs, write_mid) in [(1_usize, 1_u32, 0_u32), (9, 1, 1), (4, 0, 1)] {
            let tok_u = u32::try_from(tokens)?;
            let total_u = tok_u * cols_u;
            let mut rec = CommandBatchRecorder::new();
            rec.push_barrier(
                p_swiglu,
                &[
                    BufferSpan::whole(b_gate),
                    BufferSpan::whole(b_up),
                    BufferSpan::whole(b_mid_ref),
                ],
                &[total_u],
                [total_u.div_ceil(64), 1, 1],
            );
            rec.push_barrier(
                p_h_ref,
                &[
                    BufferSpan::whole(b_mid_ref),
                    BufferSpan::whole(b_sign),
                    BufferSpan::whole(b_q8k_ref),
                ],
                &[cols_u, norm_bits, has_signs, 0, 1, 1, 1],
                [cols_u / 1024, tok_u, 1],
            );
            rec.push_barrier(
                p_h_fus,
                &[
                    BufferSpan::whole(b_gate),
                    BufferSpan::whole(b_up),
                    BufferSpan::whole(b_sign),
                    BufferSpan::whole(b_q8k_fus),
                    BufferSpan::whole(b_mid_fus),
                ],
                &[cols_u, norm_bits, has_signs, write_mid],
                [cols_u / 1024, tok_u, 1],
            );
            dev.submit_compute_batch(&rec)?;

            let words = tokens * (cols / 128) * 36;
            let q_ref = read_buffer_words(dev, b_q8k_ref, words)?;
            let q_fus = read_buffer_words(dev, b_q8k_fus, words)?;
            assert_eq!(
                q_fus, q_ref,
                "swiglu_hadamard1024_q8k mismatch pin={pinned} T={tokens} s={has_signs}"
            );
            if write_mid != 0 {
                let mut m_ref = vec![0.0_f32; tokens * cols];
                let mut m_fus = vec![0.0_f32; tokens * cols];
                dev.read_buffer_f32(b_mid_ref, &mut m_ref)?;
                dev.read_buffer_f32(b_mid_fus, &mut m_fus)?;
                assert_bits_eq(
                    &m_fus,
                    &m_ref,
                    &format!("swiglu_hadamard1024_q8k mid_out pin={pinned} T={tokens}"),
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_fused_gdn_norm_attn_qk_and_swiglu_h1024_match_unfused_zero_ulp() -> TestResult {
    let mut dev = AdrenoVulkanDevice::open()?;
    let use_subgroup = dev.capabilities().wave64_subgroup_shuffle;
    verify_live_gated_rms_norm_parity(&mut dev, use_subgroup)?;
    verify_live_full_attn_key_prep_parity(&mut dev, use_subgroup)?;
    verify_live_full_attn_query_prep_parity(&mut dev, use_subgroup)?;
    verify_live_swiglu_h1024_q8k_parity(&mut dev, use_subgroup)
}

#[expect(
    clippy::too_many_lines,
    reason = "Tests 2-stage GPU vocab_argmax across tie-breaking, Qwen3.5 248320 vocab, NaN/Inf rejection, and full executor evaluate_argmax parity."
)]
#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_gpu_vocab_argmax_matches_cpu_greedy_and_rejects_nonfinite() -> TestResult {
    let mut dev = AdrenoVulkanDevice::open()?;
    let max_vocab = 248_320_usize;
    let max_partials = max_vocab.div_ceil(256);
    let b_logits = dev.create_storage_buffer(u64::try_from(max_vocab * 4)?)?;
    let b_partials = dev.create_storage_buffer(u64::try_from(max_partials * 3 * 4)?)?;
    let b_out = dev.create_readback_storage_buffer(4096)?;

    let mut subgroup_modes = vec![false];
    if dev.capabilities().wave64_subgroup_shuffle {
        subgroup_modes.push(true);
    }

    for use_subgroup in subgroup_modes {
        let p_s1 = dev.create_compute_pipeline(
            &spirv::vocab_argmax_stage1_with_subgroup(use_subgroup),
            2,
            1,
        )?;
        let p_s2 = dev.create_compute_pipeline(
            &spirv::vocab_argmax_stage2_with_subgroup(use_subgroup),
            2,
            1,
        )?;

        for &vocab in &[1_usize, 63, 64, 65, 255, 256, 257, 1025, max_vocab] {
            let mut vals: Vec<f32> = (0..vocab)
                .map(|i| {
                    let s = i16::try_from((i * 17 + 5) % 97).unwrap_or(0) - 48;
                    f32::mul_add(f32::from(s), 0.125, -10.0)
                })
                .collect();
            if vocab >= 4 {
                vals[1] = 42.25;
                vals[vocab - 1] = 42.25;
            }
            if vocab >= 300 {
                vals[64] = 42.25;
                vals[257] = 42.25;
            }

            let expected = greedy(&vals)?;
            dev.write_buffer_f32(b_logits, &vals)?;

            let vocab_u = u32::try_from(vocab)?;
            let wg_u = vocab_u.div_ceil(256).max(1);
            let mut rec = CommandBatchRecorder::new();
            rec.push_barrier(
                p_s1,
                &[BufferSpan::whole(b_logits), BufferSpan::whole(b_partials)],
                &[vocab_u],
                [wg_u, 1, 1],
            );
            rec.push_barrier(
                p_s2,
                &[BufferSpan::whole(b_partials), BufferSpan::whole(b_out)],
                &[wg_u],
                [1, 1, 1],
            );
            dev.submit_compute_batch(&rec)?;

            let mut raw = [0_u8; 12];
            dev.read_buffer_bytes(b_out, &mut raw)?;
            let max_bits = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            let best_idx = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
            let non_finite = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
            assert_eq!(
                non_finite, 0,
                "unexpected non-finite flag subgroup={use_subgroup} vocab={vocab}"
            );
            assert_eq!(
                best_idx, expected,
                "vocab_argmax mismatch subgroup={use_subgroup} vocab={vocab}"
            );
            assert_eq!(
                max_bits,
                vals[usize::try_from(expected)?].to_bits(),
                "vocab_argmax max_bits mismatch subgroup={use_subgroup} vocab={vocab}"
            );
        }

        // Verify -0.0 vs +0.0 tie-breaking retains lowest index.
        let mut zero_tie = vec![-5.0_f32; 512];
        zero_tie[73] = -0.0_f32;
        zero_tie[301] = 0.0_f32;
        let expected_zero = greedy(&zero_tie)?;
        assert_eq!(expected_zero, 73);
        dev.write_buffer_f32(b_logits, &zero_tie)?;
        let mut rec = CommandBatchRecorder::new();
        rec.push_barrier(
            p_s1,
            &[BufferSpan::whole(b_logits), BufferSpan::whole(b_partials)],
            &[512],
            [2, 1, 1],
        );
        rec.push_barrier(
            p_s2,
            &[BufferSpan::whole(b_partials), BufferSpan::whole(b_out)],
            &[2],
            [1, 1, 1],
        );
        dev.submit_compute_batch(&rec)?;
        let mut raw = [0_u8; 12];
        dev.read_buffer_bytes(b_out, &mut raw)?;
        assert_eq!(u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]), 0);
        assert_eq!(u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]), 73);

        // Compare literal encodings across workgroups, including values a floating-point
        // comparison could flush and tie with zero on some drivers.
        for (first, second) in [
            (0x8000_0000, 0x0000_0001),
            (0x0000_0001, 0x0000_0002),
            (0x8000_0002, 0x8000_0001),
        ] {
            let mut words = vec![(-5.0_f32).to_bits(); 512];
            words[73] = first;
            words[301] = second;
            dev.write_buffer_u32(b_logits, &words)?;
            dev.submit_compute_batch(&rec)?;
            dev.read_buffer_bytes(b_out, &mut raw)?;
            assert_eq!(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]), second);
            assert_eq!(u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]), 301);
            assert_eq!(u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]), 0);
        }

        // Verify all-negative including -f32::MAX works cleanly.
        let mut extreme_neg = vec![f32::MIN; 257];
        extreme_neg[256] = -1e38_f32;
        dev.write_buffer_f32(b_logits, &extreme_neg)?;
        let mut rec = CommandBatchRecorder::new();
        rec.push_barrier(
            p_s1,
            &[BufferSpan::whole(b_logits), BufferSpan::whole(b_partials)],
            &[257],
            [2, 1, 1],
        );
        rec.push_barrier(
            p_s2,
            &[BufferSpan::whole(b_partials), BufferSpan::whole(b_out)],
            &[2],
            [1, 1, 1],
        );
        dev.submit_compute_batch(&rec)?;
        dev.read_buffer_bytes(b_out, &mut raw)?;
        assert_eq!(u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]), 0);
        assert_eq!(u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]), 256);

        // Verify IEEE-754 non-finite detection (+inf, -inf, qNaN, sNaN) anywhere in vocab.
        for (label, pos, bad_bits) in [
            ("pos_inf_last", 1024_usize, 0x7F80_0000_u32),
            ("neg_inf_first", 0, 0xFF80_0000),
            ("qnan_mid", 513, 0x7FC0_0000),
            ("snan_tail", 1023, 0x7F80_0001),
        ] {
            let mut words = vec![1.0_f32.to_bits(); 1025];
            words[10] = f32::MAX.to_bits();
            words[pos] = bad_bits;
            dev.write_buffer_u32(b_logits, &words)?;
            let mut rec = CommandBatchRecorder::new();
            rec.push_barrier(
                p_s1,
                &[BufferSpan::whole(b_logits), BufferSpan::whole(b_partials)],
                &[1025],
                [5, 1, 1],
            );
            rec.push_barrier(
                p_s2,
                &[BufferSpan::whole(b_partials), BufferSpan::whole(b_out)],
                &[5],
                [1, 1, 1],
            );
            dev.submit_compute_batch(&rec)?;
            dev.read_buffer_bytes(b_out, &mut raw)?;
            let nf = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
            assert_ne!(
                nf, 0,
                "expected non-finite flag for {label} subgroup={use_subgroup}"
            );
        }
    }

    // End-to-end VulkanBatchedGraphExecutor::evaluate_argmax parity against evaluate_token + sampling::greedy.
    let gpu_model_ref = synthetic_hybrid_qwen35_model("live-vocab-argmax")?;
    let gpu_model_fast = synthetic_hybrid_qwen35_model("live-vocab-argmax")?;
    let mut exec_ref =
        VulkanBatchedGraphExecutor::open(&gpu_model_ref, VulkanBatchedConfig::default())?;
    let mut exec_fast =
        VulkanBatchedGraphExecutor::open(&gpu_model_fast, VulkanBatchedConfig::default())?;

    let logits_t0 = exec_ref.evaluate_token(0)?;
    let argmax_t0 = exec_fast
        .evaluate_argmax(0)
        .map_err(|err| format!("evaluate_argmax token 0 failed: {err}"))?;
    assert_eq!(argmax_t0, greedy(&logits_t0)?);
    assert_eq!(exec_fast.submits_completed(), 1);
    assert_eq!(exec_fast.position(), 1);

    exec_ref.ingest_token(1)?;
    exec_fast.ingest_token(1)?;

    // Token 2 hits cached decode CBs for `LogitOutputMode::Argmax`!
    let logits_t2 = exec_ref.evaluate_token(2)?;
    let argmax_t2 = exec_fast
        .evaluate_argmax(2)
        .map_err(|err| format!("evaluate_argmax token 2 failed: {err}"))?;
    assert_eq!(argmax_t2, greedy(&logits_t2)?);
    assert_eq!(exec_fast.submits_completed(), 3);
    assert_eq!(exec_fast.position(), 3);

    let prompt = [0, 1, 2];
    exec_ref.reset()?;
    exec_fast.reset()?;
    let mut final_logits = Vec::new();
    exec_ref.ingest_block_and_evaluate_last_into(&prompt, &mut final_logits)?;
    assert!(matches!(
        exec_fast.ingest_block_and_evaluate_last_argmax_with_check(&prompt, &mut || {
            Err(bonsai_adreno_vulkan::Error::Cancelled)
        }),
        Err(bonsai_adreno_vulkan::Error::Cancelled)
    ));
    assert_eq!(exec_fast.position(), 0);
    let compact =
        exec_fast.ingest_block_and_evaluate_last_argmax_with_check(&prompt, &mut || Ok(()))?;
    assert_eq!(compact, greedy(&final_logits)?);
    assert_eq!(exec_fast.position(), prompt.len());
    assert_eq!(
        exec_fast.evaluate_token(compact)?,
        exec_ref.evaluate_token(compact)?
    );

    // Overflowing output_norm triggers IEEE-754 non-finite detection in evaluate_argmax and latches inconsistency.
    let mut bad_model = synthetic_hybrid_qwen35_model("live-vocab-argmax-nonfinite")?;
    let embed = bad_model.tensors["output_norm.weight"].dimensions[0];
    bad_model.tensors.insert(
        "output_norm.weight".to_owned(),
        f32_tensor("output_norm.weight", &[embed], &vec![1e38_f32; embed]),
    );
    let mut bad_exec =
        VulkanBatchedGraphExecutor::open(&bad_model, VulkanBatchedConfig::default())?;
    assert!(bad_exec.evaluate_argmax(0).is_err());
    assert!(bad_exec.evaluate_argmax(0).is_err());

    Ok(())
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_compact_top_k_matches_full_logits_across_vocabulary_tiles() -> TestResult {
    // Exercise both the ordinary attention path and cacheable 12:2 GQA.
    for heads in [4, 12] {
        check_compact_top_k_against_full_logits(heads)?;
    }
    Ok(())
}

fn check_compact_top_k_against_full_logits(heads: usize) -> TestResult {
    let model =
        synthetic_hybrid_qwen35_model_with_vocab("live-vocab-top-k", 256, 256, 80, 4097, heads)?;
    let mut full = VulkanBatchedGraphExecutor::open(&model, VulkanBatchedConfig::default())?;
    let config = VulkanBatchedConfig {
        compact_sampled_top_k: true,
        ..VulkanBatchedConfig::default()
    };
    let mut compact = VulkanBatchedGraphExecutor::open(&model, config)?;
    assert_eq!(full.max_compact_top_k(), 1);
    assert_eq!(compact.max_compact_top_k(), 20);
    if heads == 12 {
        // Reuse direct decode twice, switch to split-K at 64 and reuse
        // that program before replacing the cutoff and switching back.
        let prompt = [1; 61];
        full.ingest_tokens_batched(&prompt)?;
        compact.ingest_tokens_batched(&prompt)?;
    }
    for (token, count) in [
        (0, 3),
        (1, 3),
        (2, 3),
        (3, 3),
        (4, 9),
        (5, 21),
        (6, 21),
        (7, 3),
    ] {
        let expected = full.evaluate_token(token)?;
        let mut ranked: Vec<_> = expected.iter().copied().enumerate().collect();
        ranked.sort_unstable_by(|(left_id, left), (right_id, right)| {
            right
                .partial_cmp(left)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left_id.cmp(right_id))
        });
        let mut observed = vec![(0, 0.0); count];
        compact.evaluate_compact_top_k(token, &mut observed)?;
        for ((expected_id, expected_value), (id, value)) in ranked.into_iter().zip(observed) {
            assert_eq!(usize::try_from(id)?, expected_id);
            assert_eq!(value.to_bits(), expected_value.to_bits());
        }
        let mut materialized = Vec::new();
        compact.read_current_finite_logits(&mut materialized)?;
        assert_bits_eq(&materialized, &expected, "compact vocabulary full readback");
        assert_eq!(compact.position(), full.position());
    }
    Ok(())
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_short_verifier_matches_every_serial_logit_row_and_complete_state() -> TestResult {
    let model = synthetic_hybrid_qwen35_model("live-short-verifier")?;
    let mut gpu = VulkanBatchedGraphExecutor::open(
        &model,
        VulkanBatchedConfig {
            verification_tile_tokens: 8,
            ..VulkanBatchedConfig::default()
        },
    )?;
    assert_eq!(gpu.batched_evaluation_capacity(), 8);
    let _ = gpu.evaluate_token(0)?;
    let prefix = gpu.checkpoint()?;
    let proposed = [1, 2, 0, 1, 2, 1, 0, 2];
    let mut rows = Vec::new();
    for width in 2..=proposed.len() {
        let draft = &proposed[..width];
        gpu.evaluate_batch_into(draft, &mut rows, &|| Ok(()))?;
        assert_eq!(rows.len(), width);
        let batched_state = gpu.checkpoint()?.identity_sha256()?;
        gpu.restore(&prefix)?;
        for (&token, batched) in draft.iter().zip(&rows) {
            let serial = gpu.evaluate_token(token)?;
            assert_eq!(serial.len(), batched.len());
            for (&expected, &actual) in serial.iter().zip(batched) {
                assert_eq!(expected.to_bits(), actual.to_bits(), "draft width {width}");
            }
        }
        assert_eq!(batched_state, gpu.checkpoint()?.identity_sha256()?);
        gpu.restore(&prefix)?;
    }
    assert!(
        gpu.evaluate_batch_into(&proposed, &mut rows, &|| {
            Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "verifier cancelled").into())
        })
        .is_err()
    );
    let empty: [Vec<f32>; 0] = [];
    assert_eq!(rows, empty);
    assert_eq!(
        gpu.checkpoint()?.identity_sha256()?,
        prefix.identity_sha256()?
    );
    Ok(())
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_add_rms_norm_hadamard1024_decode_with_lora_parity() -> TestResult {
    let base_model = synthetic_hadamard1024_hybrid_model("h1024-fused-norm-lora")?;
    let mr_model = synthetic_multi_rank_adapter(&base_model, "mr-h1024-id", 2.0, 4, 1)?;
    let cpu_mr = MultiRankAdapter::from_model(&base_model, &mr_model, MultiRankPolicy::AnyLinear)?;
    let mut cpu = Qwen35::with_adapters_and_kv(
        clone_model(&base_model),
        64,
        64 * 1024 * 1024,
        MatvecBackend::Auto,
        Some((cpu_mr, 1.25)),
        KvCachePolicy::F16,
    )?;
    let mut gpu = VulkanBatchedGraphExecutor::open_with_adapters(
        &base_model,
        VulkanBatchedConfig::default(),
        VulkanBatchedAdapters {
            multi_rank: Some(VulkanMultiRankAdapterSpec {
                adapter: &mr_model,
                policy: MultiRankPolicy::AnyLinear,
                scale: 1.25,
            }),
            residual_projection: None,
        },
    )?;

    // Exercise both single-token decode (tokens=1) and 3-token verify (tokens=3) via fused norm+FWHT+quant.
    cpu.ingest(2)?;
    cpu.ingest(5)?;
    cpu.ingest(8)?;
    let cpu_logits = cpu.evaluate(11)?;

    gpu.ingest_tokens_batched(&[2, 5, 8])?;
    let gpu_logits = gpu.evaluate_token(11)?;
    assert_close_rel(
        &gpu_logits,
        &cpu_logits,
        5e-3,
        1e-2,
        "fused add_rms_norm_hadamard1024 with LoRA",
    );
    Ok(())
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_fused_ffn_gate_up_swiglu_decode_and_4tok_parity() -> TestResult {
    // Case 1: Hadamard1024 PQ2 FFN with 4-token verify (4tok fused) + 1-token decode (GEMV fused).
    let pq2_h1024 = synthetic_hadamard1024_hybrid_model("fused-ffn-pq2-h1024")?;
    let mut cpu_pq2 = Qwen35::with_adapters_and_kv(
        clone_model(&pq2_h1024),
        64,
        64 * 1024 * 1024,
        MatvecBackend::Auto,
        None,
        KvCachePolicy::F16,
    )?;
    let mut gpu_pq2 = VulkanBatchedGraphExecutor::open(&pq2_h1024, VulkanBatchedConfig::default())?;
    for tok in [1_u32, 3, 5, 7] {
        cpu_pq2.ingest(tok)?;
    }
    let cpu_pq2_logits = cpu_pq2.evaluate(9)?;
    gpu_pq2.ingest_tokens_batched(&[1, 3, 5, 7])?;
    let gpu_pq2_logits = gpu_pq2.evaluate_token(9)?;
    assert_close_rel(
        &gpu_pq2_logits,
        &cpu_pq2_logits,
        5e-3,
        1e-2,
        "fused PQ2 gate+up+SwiGLU 4tok+decode parity",
    );

    // Case 2: PTQ1 FFN weights (256-wide non-Hadamard1024) for 4-token + 1-token decode parity.
    let mut ptq1_model = synthetic_hybrid_qwen35_model("fused-ffn-ptq1")?;
    for layer in 0..3 {
        for (idx, suffix) in ["ffn_gate.weight", "ffn_up.weight"].into_iter().enumerate() {
            let name = format!("blk.{layer}.{suffix}");
            ptq1_model.tensors.insert(
                name.clone(),
                build_ptq1_tensor(&name, 256, 256, 30 + layer * 2 + idx)?,
            );
        }
    }
    let mut cpu_ptq1 = Qwen35::with_adapters_and_kv(
        clone_model(&ptq1_model),
        32,
        64 * 1024 * 1024,
        MatvecBackend::Auto,
        None,
        KvCachePolicy::F16,
    )?;
    let mut gpu_ptq1 =
        VulkanBatchedGraphExecutor::open(&ptq1_model, VulkanBatchedConfig::default())?;
    for tok in [2_u32, 4, 6, 8] {
        cpu_ptq1.ingest(tok)?;
    }
    let cpu_ptq1_logits = cpu_ptq1.evaluate(10)?;
    gpu_ptq1.ingest_tokens_batched(&[2, 4, 6, 8])?;
    let gpu_ptq1_logits = gpu_ptq1.evaluate_token(10)?;
    assert_close_rel(
        &gpu_ptq1_logits,
        &cpu_ptq1_logits,
        5e-3,
        1e-2,
        "fused PTQ1 gate+up+SwiGLU 4tok+decode parity",
    );

    // Case 3: Active LoRA fallback parity when ffn_gate/ffn_up carry non-zero LoRA adapters.
    let mr_model = synthetic_multi_rank_adapter(&ptq1_model, "mr-fused-ffn-fallback", 2.0, 4, 1)?;
    let cpu_mr = MultiRankAdapter::from_model(&ptq1_model, &mr_model, MultiRankPolicy::AnyLinear)?;
    let mut cpu_lora = Qwen35::with_adapters_and_kv(
        clone_model(&ptq1_model),
        32,
        64 * 1024 * 1024,
        MatvecBackend::Auto,
        Some((cpu_mr, 1.0)),
        KvCachePolicy::F16,
    )?;
    let mut gpu_lora = VulkanBatchedGraphExecutor::open_with_adapters(
        &ptq1_model,
        VulkanBatchedConfig::default(),
        VulkanBatchedAdapters {
            multi_rank: Some(VulkanMultiRankAdapterSpec {
                adapter: &mr_model,
                policy: MultiRankPolicy::AnyLinear,
                scale: 1.0,
            }),
            residual_projection: None,
        },
    )?;
    cpu_lora.ingest(1)?;
    let cpu_lora_logits = cpu_lora.evaluate(3)?;
    gpu_lora.ingest_token(1)?;
    let gpu_lora_logits = gpu_lora.evaluate_token(3)?;
    assert_close_rel(
        &gpu_lora_logits,
        &cpu_lora_logits,
        5e-3,
        1e-2,
        "fused FFN fallback with active LoRA",
    );
    Ok(())
}

fn verify_live_f32_32tok_vec4_parity(dev: &mut AdrenoVulkanDevice, use_sub: bool) -> TestResult {
    let p_gemm4 =
        dev.create_compute_pipeline(&spirv::f32_gemm_batched_vec4_with_subgroup(use_sub), 3, 3)?;
    let p_gemm32 =
        dev.create_compute_pipeline(&spirv::f32_gemm_32tok_vec4_with_subgroup(use_sub), 3, 3)?;

    for &(cols, rows, tokens) in &[(5120_usize, 48_usize, 37_usize), (260, 32, 19)] {
        let weights = fill_pattern(rows * cols, 0.37, 13);
        let inputs = fill_pattern(tokens * cols, 0.41, 29);
        let w_buf = dev.create_storage_buffer(u64::try_from(weights.len() * 4)?)?;
        let x_buf = dev.create_storage_buffer(u64::try_from(inputs.len() * 4)?)?;
        let out4_buf = dev.create_storage_buffer(u64::try_from(tokens * rows * 4)?)?;
        let out32_buf = dev.create_storage_buffer(u64::try_from(tokens * rows * 4)?)?;
        dev.write_buffer_f32(w_buf, &weights)?;
        dev.write_buffer_f32(x_buf, &inputs)?;

        let cols_u = u32::try_from(cols)?;
        let rows_u = u32::try_from(rows)?;
        let tok_u = u32::try_from(tokens)?;
        dev.submit_compute(
            p_gemm4,
            &[w_buf, x_buf, out4_buf],
            &[cols_u, rows_u, tok_u],
            [rows_u, tok_u.div_ceil(4), 1],
        )?;
        dev.submit_compute(
            p_gemm32,
            &[w_buf, x_buf, out32_buf],
            &[cols_u, rows_u, tok_u],
            [rows_u, tok_u.div_ceil(32), 1],
        )?;

        let mut out4 = vec![0.0_f32; tokens * rows];
        let mut out32 = vec![0.0_f32; tokens * rows];
        dev.read_buffer_f32(out4_buf, &mut out4)?;
        dev.read_buffer_f32(out32_buf, &mut out32)?;
        assert_bits_eq(
            &out32,
            &out4,
            &format!("f32_gemm_32tok_vec4 cols={cols} rows={rows} tok={tokens} sub={use_sub}"),
        );
    }
    Ok(())
}

fn verify_live_fused_conv1d_l2_norm_parity(
    dev: &mut AdrenoVulkanDevice,
    use_sub: bool,
) -> TestResult {
    let p_conv =
        dev.create_compute_pipeline(&spirv::conv1d_silu_batched_inplace_tap_major_k4_f32(), 3, 2)?;
    let p_l2 = dev.create_compute_pipeline(
        &spirv::l2_norm_batched_strided_f32_with_subgroup(use_sub),
        1,
        5,
    )?;
    let p_fused = dev.create_compute_pipeline(
        &spirv::conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32_with_subgroup(use_sub),
        3,
        4,
    )?;

    let qk_heads = 32_usize;
    let v_heads = 48_usize;
    let ssm_head = 128_usize;
    let channels = (qk_heads + v_heads) * ssm_head;
    let tokens = 17_usize;
    let eps = 1e-6_f32;

    let qkv_init = fill_pattern(tokens * channels, 0.29, 7);
    let state_init = fill_pattern(3 * channels, 0.31, 19);
    let conv_w = fill_pattern(4 * channels, 0.23, 43);

    let qkv_ref_buf = dev.create_storage_buffer(u64::try_from(qkv_init.len() * 4)?)?;
    let state_ref_buf = dev.create_storage_buffer(u64::try_from(state_init.len() * 4)?)?;
    let qkv_fused_buf = dev.create_storage_buffer(u64::try_from(qkv_init.len() * 4)?)?;
    let state_fused_buf = dev.create_storage_buffer(u64::try_from(state_init.len() * 4)?)?;
    let w_buf = dev.create_storage_buffer(u64::try_from(conv_w.len() * 4)?)?;

    dev.write_buffer_f32(qkv_ref_buf, &qkv_init)?;
    dev.write_buffer_f32(state_ref_buf, &state_init)?;
    dev.write_buffer_f32(qkv_fused_buf, &qkv_init)?;
    dev.write_buffer_f32(state_fused_buf, &state_init)?;
    dev.write_buffer_f32(w_buf, &conv_w)?;

    let ch_u = u32::try_from(channels)?;
    let tok_u = u32::try_from(tokens)?;
    let qk_u = u32::try_from(qk_heads)?;
    let hd_u = u32::try_from(ssm_head)?;
    let eps_bits = eps.to_bits();

    dev.submit_compute(
        p_conv,
        &[qkv_ref_buf, state_ref_buf, w_buf],
        &[ch_u, tok_u],
        [ch_u.div_ceil(64), 1, 1],
    )?;
    dev.submit_compute(
        p_l2,
        &[qkv_ref_buf],
        &[qk_u, hd_u, eps_bits, ch_u, tok_u],
        [1, qk_u, tok_u],
    )?;
    dev.submit_compute(
        p_fused,
        &[qkv_fused_buf, state_fused_buf, w_buf],
        &[ch_u, tok_u, qk_u, eps_bits],
        [ch_u / 128, 1, 1],
    )?;

    let mut qkv_ref = vec![0.0_f32; qkv_init.len()];
    let mut qkv_fused = vec![0.0_f32; qkv_init.len()];
    let mut st_ref = vec![0.0_f32; state_init.len()];
    let mut st_fused = vec![0.0_f32; state_init.len()];
    dev.read_buffer_f32(qkv_ref_buf, &mut qkv_ref)?;
    dev.read_buffer_f32(qkv_fused_buf, &mut qkv_fused)?;
    dev.read_buffer_f32(state_ref_buf, &mut st_ref)?;
    dev.read_buffer_f32(state_fused_buf, &mut st_fused)?;
    assert_bits_eq(
        &qkv_fused,
        &qkv_ref,
        &format!("fused conv1d+l2_norm qkv sub={use_sub}"),
    );
    assert_bits_eq(
        &st_fused,
        &st_ref,
        &format!("fused conv1d+l2_norm conv_state sub={use_sub}"),
    );
    Ok(())
}

#[test]
#[ignore = "Requires physical Qualcomm Adreno Vulkan Windows ARM64 hardware"]
fn live_f32_32tok_vec4_and_fused_conv1d_l2_norm_zero_ulp_parity() -> TestResult {
    let mut dev = AdrenoVulkanDevice::open()?;
    let supports_sub = dev.capabilities().wave64_subgroup_shuffle;
    let subgroup_modes: &[bool] = if supports_sub {
        &[false, true]
    } else {
        &[false]
    };
    for &use_sub in subgroup_modes {
        verify_live_f32_32tok_vec4_parity(&mut dev, use_sub)?;
        verify_live_fused_conv1d_l2_norm_parity(&mut dev, use_sub)?;
    }
    Ok(())
}
